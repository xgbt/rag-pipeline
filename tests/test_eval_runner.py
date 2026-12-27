"""M6 EvalRunner 与 RRF 融合的离线手算验证测试。"""

from __future__ import annotations

import pytest
from pydantic import JsonValue

from rag_pipeline.clients.errors import EmbeddingClientError
from rag_pipeline.errors import ContractValidationError
from rag_pipeline.eval import EvalRunner, reciprocal_rank_fusion
from rag_pipeline.fingerprints import ChunkingSignature, EmbeddingSignature
from rag_pipeline.schema import GoldenCase, SearchHit
from tests.fakes import FakeSearchRepository


def make_hit(
    chunk_id: str,
    *,
    section_id: str = "section-1",
    source_uri: str = "docs/a.md",
    score: float = 0.9,
    raw_content: str = "训练内容",
    metadata: dict[str, JsonValue] | None = None,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        section_id=section_id,
        source_uri=source_uri,
        version_id="version-1",
        raw_content=raw_content,
        context_prefix="[文档]",
        metadata=metadata or {},
        score=float(score),
    )


def make_case(
    case_id: str,
    *,
    expected_chunk_ids: list[str] | None = None,
    expected_section_ids: list[str] | None = None,
    metadata_filters: dict[str, JsonValue] | None = None,
    dataset_version: str = "v1",
    tags: list[str] | None = None,
    question_type: str = "",
) -> GoldenCase:
    return GoldenCase(
        case_id=case_id,
        question=f"问题 {case_id}",
        expected_chunk_ids=expected_chunk_ids or [],
        expected_section_ids=expected_section_ids or [],
        metadata_filters=metadata_filters or {},
        dataset_version=dataset_version,
        tags=tags or [],
        question_type=question_type,
    )


def make_runner(
    repository: FakeSearchRepository,
    *,
    embed_questions: object = None,
    clock_values: list[float] | None = None,
    parser_versions: list[str] | None = None,
) -> EvalRunner:
    clock_iter = iter(clock_values or [])
    embedder = embed_questions or (lambda questions: [[1.0, 0.0] for _ in questions])
    return EvalRunner(
        repository=repository,
        embed_questions=embedder,  # type: ignore[arg-type]
        embedding_signature=EmbeddingSignature(
            model_name="test-model",
            dimension=2,
            vector_version="v1",
        ),
        chunking_signature=ChunkingSignature(
            max_tokens=500,
            overlap_ratio=0.15,
            tokenizer_signature="heuristic-v1",
        ),
        code_version="0.1.0",
        parser_versions=parser_versions or ["markdown@1/native"],
        top_k=5,
        candidate_limit=20,
        rrf_k=60,
        clock=lambda: next(clock_iter, 0.0),
    )


def test_reciprocal_rank_fusion_combines_stages_and_truncates() -> None:
    hit_a = make_hit("chunk-a", score=0.9)
    hit_b = make_hit("chunk-b", score=0.8)
    hit_c = make_hit("chunk-c", score=0.7)

    fused = reciprocal_rank_fusion([hit_a, hit_b], [hit_b, hit_c], rrf_k=60, limit=2)

    assert [hit.chunk_id for hit in fused] == ["chunk-b", "chunk-a"]
    assert fused[0].fused_score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].vector_rank == 2
    assert fused[0].vector_score == 0.8
    assert fused[0].keyword_rank == 1
    assert fused[0].keyword_score == 0.8
    assert fused[1].fused_score == pytest.approx(1 / 61)
    assert fused[1].vector_rank == 1
    assert fused[1].keyword_rank is None

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], rrf_k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], limit=0)


def test_eval_runner_hand_computable_metrics_groups_and_bad_cases() -> None:
    repository = FakeSearchRepository(
        vector_results=[
            [
                make_hit("chunk-1", score=0.99, raw_content="深蹲  膝盖\n对齐"),
                make_hit("chunk-2", score=0.8),
            ],
            [
                make_hit(
                    "chunk-3",
                    section_id="section-9",
                    source_uri="docs/b.md",
                    score=0.7,
                    raw_content="多行\n  内容",
                )
            ],
            [make_hit("chunk-4", section_id="section-4", score=0.5)],
        ],
        keyword_results=[
            [make_hit("chunk-2", score=0.6)],
            [],
            [make_hit("chunk-4", section_id="section-4", score=0.3)],
        ],
    )
    cases = [
        make_case(
            "case-a",
            expected_chunk_ids=["chunk-1"],
            metadata_filters={"category": "strength"},
            tags=["alpha"],
            question_type="fact",
        ),
        make_case(
            "case-b",
            expected_section_ids=["section-9"],
            dataset_version="v2",
            tags=["alpha", "beta"],
            question_type="fact",
        ),
        make_case(
            "case-c",
            expected_chunk_ids=["chunk-missing"],
            metadata_filters={"tags": {"muscle_groups": ["股四头肌"]}},
            tags=[],
            question_type="edge",
        ),
    ]
    embedded_questions: list[list[str]] = []

    def embed_questions(questions: object) -> list[list[float]]:
        assert isinstance(questions, list)
        embedded_questions.append(list(questions))
        return [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]

    runner = make_runner(
        repository,
        embed_questions=embed_questions,
        clock_values=[0.0, 0.002, 1.0, 1.004, 2.0, 2.006],
        parser_versions=["pdf@2/native", "markdown@1/native", "markdown@1/native"],
    )

    report = runner.run(cases)

    assert embedded_questions == [[case.question for case in cases]]
    assert report.code_version == "0.1.0"
    assert report.dataset_versions == ["v1", "v2"]
    assert report.parser_versions == ["markdown@1/native", "pdf@2/native"]
    assert report.embedding_model_name == "test-model"
    assert report.embedding_dimension == 2
    assert report.embedding_vector_version == "v1"
    assert report.chunk_max_tokens == 500
    assert report.chunk_overlap_ratio == 0.15
    assert report.tokenizer_signature == "heuristic-v1"
    assert report.case_count == 3
    assert report.recall_at_k == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx(0.5)
    assert report.avg_latency_ms == pytest.approx(4.0)
    assert report.p95_latency_ms == pytest.approx(6.0)

    assert repository.vector_calls[0]["query_vector"] == [1.0, 0.0]
    assert repository.vector_calls[0]["limit"] == 20
    assert repository.vector_calls[0]["metadata_filters"] == {"category": "strength"}
    assert repository.vector_calls[1]["metadata_filters"] is None
    assert repository.vector_calls[2]["metadata_filters"] == {
        "tags": {"muscle_groups": ["股四头肌"]}
    }
    assert repository.keyword_calls[0]["query_text"] == "问题 case-a"

    first = report.cases[0]
    assert first.recall_at_k == 1.0
    assert first.reciprocal_rank == 0.5
    assert first.relevant_rank == 2
    assert [hit.chunk_id for hit in first.hits] == ["chunk-2", "chunk-1"]
    assert first.hits[0].rank == 1
    assert first.hits[0].vector_rank == 2
    assert first.hits[0].keyword_rank == 1
    assert first.hits[0].relevant is False
    assert first.hits[1].rank == 2
    assert first.hits[1].vector_rank == 1
    assert first.hits[1].keyword_rank is None
    assert first.hits[1].relevant is True
    assert first.hits[1].content_excerpt == "深蹲 膝盖 对齐"

    second = report.cases[1]
    assert second.recall_at_k == 1.0
    assert second.reciprocal_rank == 1.0
    assert second.relevant_rank == 1
    assert second.hits[0].relevant is True
    assert second.hits[0].content_excerpt == "多行 内容"

    third = report.cases[2]
    assert third.recall_at_k == 0.0
    assert third.reciprocal_rank == 0.0
    assert third.relevant_rank is None
    assert third.hits[0].vector_rank == 1
    assert third.hits[0].keyword_rank == 1
    assert third.hits[0].relevant is False
    assert [case.case_id for case in report.bad_cases] == ["case-c"]

    assert list(report.groups) == ["tag:alpha", "tag:beta", "type:edge", "type:fact"]
    alpha = report.groups["tag:alpha"]
    assert alpha.case_count == 2
    assert alpha.recall_at_k == pytest.approx(1.0)
    assert alpha.mrr == pytest.approx(0.75)
    assert alpha.avg_latency_ms == pytest.approx(3.0)
    edge = report.groups["type:edge"]
    assert edge.case_count == 1
    assert edge.recall_at_k == 0.0
    assert edge.mrr == 0.0


def test_eval_runner_counts_partial_expected_evidence_recall() -> None:
    repository = FakeSearchRepository(
        vector_results=[[make_hit("chunk-1", section_id="section-1")]],
        keyword_results=[[]],
    )
    case = make_case(
        "case-partial",
        expected_chunk_ids=["chunk-1", "chunk-2"],
        expected_section_ids=["section-1"],
    )

    report = make_runner(repository).run([case])

    assert report.cases[0].recall_at_k == pytest.approx(2 / 3)
    assert report.cases[0].reciprocal_rank == 1.0
    assert [item.case_id for item in report.bad_cases] == ["case-partial"]


def test_eval_runner_wraps_embedding_failures_and_checks_contract() -> None:
    repository = FakeSearchRepository()

    def failing_embed(_questions: object) -> list[list[float]]:
        raise EmbeddingClientError("服务不可用", error_type="server_error", retryable=True)

    case = make_case("c1", expected_chunk_ids=["chunk-1"])

    with pytest.raises(ContractValidationError, match="向量化失败"):
        make_runner(repository, embed_questions=failing_embed).run([case])

    with pytest.raises(ContractValidationError, match="数量不符合请求"):
        make_runner(
            repository,
            embed_questions=lambda _questions: [],
        ).run([case])

    with pytest.raises(ContractValidationError, match="向量不符合配置契约"):
        make_runner(
            repository,
            embed_questions=lambda _questions: [[1.0]],
        ).run([case])


def test_eval_runner_rejects_empty_or_duplicate_cases() -> None:
    repository = FakeSearchRepository()
    runner = make_runner(repository)
    case = make_case("c1", expected_chunk_ids=["chunk-1"])

    with pytest.raises(ContractValidationError, match="不能为空"):
        runner.run([])

    with pytest.raises(ContractValidationError, match="不能重复"):
        runner.run([case, case])
