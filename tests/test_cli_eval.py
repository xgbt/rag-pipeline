"""CLI `eval` 的离线端到端测试：报告、阈值门禁与基线回归。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from rag_pipeline.cli import app
from rag_pipeline.clients.http import HttpResponse
from rag_pipeline.schema import EvalReport, GoldenCase, ParserInfo, SearchHit
from tests.fakes import FakeSearchRepository


class FakeQuestionTransport:
    def __init__(self, *, model: str = "test-model") -> None:
        self.model = model
        self.calls: list[dict[str, object]] = []

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, JsonValue],
        timeout: float,
    ) -> HttpResponse:
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": dict(payload),
                "timeout": timeout,
            }
        )
        inputs = payload["input"]
        assert isinstance(inputs, list)
        body = {
            "model": self.model,
            "data": [
                {"index": index, "embedding": [float(index + 1), 0.5]}
                for index, _ in enumerate(inputs)
            ],
        }
        return HttpResponse(
            status_code=200,
            body=json.dumps(body).encode("utf-8"),
        )


def eval_env(base_url: str = "http://fake.local/v1") -> dict[str, str]:
    return {
        "SILICONFLOW_API_KEY": "test-key",
        "RAG_EMBEDDING_API_BASE_URL": base_url,
        "RAG_EMBEDDING_MODEL_NAME": "test-model",
        "RAG_EMBEDDING_DIMENSION": "2",
        "RAG_EMBEDDING_BATCH_SIZE": "32",
    }


def install_search_repository(
    monkeypatch: pytest.MonkeyPatch,
    repository: FakeSearchRepository,
) -> FakeSearchRepository:
    monkeypatch.setattr("rag_pipeline.cli._create_repository", lambda settings: repository)
    return repository


def install_transport(
    monkeypatch: pytest.MonkeyPatch,
    transport: FakeQuestionTransport,
) -> FakeQuestionTransport:
    monkeypatch.setattr(
        "rag_pipeline.clients.siliconflow.UrllibHttpTransport",
        lambda: transport,
    )
    return transport


def make_case(
    case_id: str,
    *,
    expected_chunk_ids: list[str],
    tags: list[str] | None = None,
    question_type: str = "fact",
    metadata_filters: dict[str, JsonValue] | None = None,
) -> GoldenCase:
    return GoldenCase(
        case_id=case_id,
        question=f"问题 {case_id}",
        expected_chunk_ids=expected_chunk_ids,
        metadata_filters=metadata_filters or {},
        dataset_version="v1",
        tags=tags or ["alpha"],
        question_type=question_type,
    )


def write_dataset(path: Path, cases: list[GoldenCase]) -> Path:
    path.write_text(
        "\n".join(case.model_dump_json() for case in cases) + "\n",
        encoding="utf-8",
    )
    return path


def make_hit(chunk_id: str, *, section_id: str = "section-1") -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        section_id=section_id,
        source_uri="docs/a.md",
        version_id="version-1",
        raw_content=f"{chunk_id} 的训练内容",
        context_prefix="[文档]",
        metadata={"tags": {"training_types": ["力量训练"]}},
        score=0.9,
    )


def test_cli_eval_generates_report_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = install_search_repository(
        monkeypatch,
        FakeSearchRepository(
            vector_results=[[make_hit("chunk-1")], [make_hit("chunk-2")]],
            keyword_results=[[], []],
            parser_infos=[
                ParserInfo(name="markdown", version="1", route="native"),
                ParserInfo(name="markdown", version="1", route="native"),
                ParserInfo(
                    name="ocr",
                    version="2",
                    route="ocr",
                    fallback_reason="scanned",
                ),
            ],
        ),
    )
    transport = install_transport(monkeypatch, FakeQuestionTransport())
    dataset = write_dataset(
        tmp_path / "golden.jsonl",
        [
            make_case(
                "case-1",
                expected_chunk_ids=["chunk-1"],
                metadata_filters={"category": "strength"},
            ),
            make_case("case-2", expected_chunk_ids=["chunk-2"]),
        ],
    )
    report_path = tmp_path / "report" / "report.json"

    result = CliRunner().invoke(
        app,
        ["eval", str(dataset), "--output", str(report_path)],
        env=eval_env(),
    )

    assert result.exit_code == 0, result.output
    assert "Recall@5: 1.0000" in result.output
    assert "MRR: 1.0000" in result.output
    assert "Bad Case: 0 条" in result.output
    assert "解析器: markdown@1/native, ocr@2/ocr(scanned)" in result.output
    assert f"报告: {report_path}" in result.output
    assert "test-key" not in result.output

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    report = EvalReport.model_validate(payload)
    assert report.code_version == "0.1.0"
    assert report.dataset_versions == ["v1"]
    assert report.case_count == 2
    assert report.top_k == 5
    assert report.candidate_limit == 20
    assert report.rrf_k == 60
    assert report.embedding_model_name == "test-model"
    assert report.embedding_dimension == 2
    assert report.embedding_vector_version == "v1"
    assert report.recall_at_k == 1.0
    assert report.mrr == 1.0
    assert report.bad_cases == []
    assert report.groups["tag:alpha"].case_count == 2
    assert report.groups["tag:alpha"].recall_at_k == 1.0
    assert report.groups["type:fact"].case_count == 2

    assert len(transport.calls) == 1
    request = transport.calls[0]
    assert request["headers"] == {
        "Authorization": "Bearer test-key",
        "Content-Type": "application/json",
    }
    payload_request = request["payload"]
    assert isinstance(payload_request, dict)
    assert payload_request["model"] == "test-model"
    assert payload_request["input"] == ["问题 case-1", "问题 case-2"]
    assert repository.vector_calls[0]["metadata_filters"] == {"category": "strength"}
    assert repository.vector_calls[1]["metadata_filters"] is None
    assert repository.keyword_calls[0]["query_text"] == "问题 case-1"


def test_cli_eval_json_outputs_pure_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_search_repository(
        monkeypatch,
        FakeSearchRepository(
            vector_results=[[make_hit("chunk-1")]],
            keyword_results=[[make_hit("chunk-1")]],
        ),
    )
    install_transport(monkeypatch, FakeQuestionTransport())
    dataset = write_dataset(
        tmp_path / "golden.jsonl",
        [make_case("case-1", expected_chunk_ids=["chunk-1"])],
    )
    report_path = tmp_path / "report.json"

    result = CliRunner().invoke(
        app,
        ["eval", "--dataset", str(dataset), "--json", "--output", str(report_path)],
        env=eval_env(),
    )

    assert result.exit_code == 0, result.output
    assert "数据集:" not in result.output
    payload = json.loads(result.output)
    assert EvalReport.model_validate(payload).case_count == 1
    assert payload["cases"][0]["hits"][0]["vector_rank"] == 1
    assert payload["cases"][0]["hits"][0]["keyword_rank"] == 1
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload


def test_cli_eval_requires_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_search_repository(monkeypatch, FakeSearchRepository())
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.delenv("RAG_EMBEDDING_API_KEY", raising=False)
    dataset = write_dataset(
        tmp_path / "golden.jsonl",
        [make_case("case-1", expected_chunk_ids=["chunk-1"])],
    )
    report_path = tmp_path / "report.json"

    result = CliRunner().invoke(
        app,
        ["eval", str(dataset), "--output", str(report_path)],
        env={
            "RAG_EMBEDDING_API_BASE_URL": "http://fake.local/v1",
            "RAG_EMBEDDING_MODEL_NAME": "test-model",
            "RAG_EMBEDDING_DIMENSION": "2",
        },
    )

    assert result.exit_code == 1
    assert "validation_failed" in result.output
    assert "缺少硅基流动 Embedding API Key" in result.output
    assert not report_path.exists()


def test_cli_eval_threshold_failure_writes_report_and_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_search_repository(
        monkeypatch,
        FakeSearchRepository(
            vector_results=[[make_hit("chunk-other", section_id="section-other")]],
            keyword_results=[[]],
        ),
    )
    install_transport(monkeypatch, FakeQuestionTransport())
    dataset = write_dataset(
        tmp_path / "golden.jsonl",
        [make_case("case-miss", expected_chunk_ids=["chunk-1"])],
    )
    report_path = tmp_path / "report.json"

    result = CliRunner().invoke(
        app,
        [
            "eval",
            str(dataset),
            "--output",
            str(report_path),
            "--min-recall",
            "0.9",
            "--min-mrr",
            "0.9",
        ],
        env=eval_env(),
    )

    assert result.exit_code == 1
    assert "Bad Case: 1 条" in result.output
    assert "评测门禁失败" in result.output
    assert "低于阈值" in result.output
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    report = EvalReport.model_validate(payload)
    assert report.recall_at_k == 0.0
    assert report.mrr == 0.0
    assert [case.case_id for case in report.bad_cases] == ["case-miss"]
    assert payload["bad_cases"][0]["hits"][0]["chunk_id"] == "chunk-other"


def test_cli_eval_baseline_regression_and_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_transport(monkeypatch, FakeQuestionTransport())
    dataset = write_dataset(
        tmp_path / "golden.jsonl",
        [make_case("case-1", expected_chunk_ids=["chunk-1"])],
    )
    baseline_path = tmp_path / "baseline.json"
    install_search_repository(
        monkeypatch,
        FakeSearchRepository(
            vector_results=[[make_hit("chunk-1")]],
            keyword_results=[[]],
        ),
    )

    first = CliRunner().invoke(
        app,
        ["eval", str(dataset), "--output", str(baseline_path)],
        env=eval_env(),
    )
    assert first.exit_code == 0, first.output

    install_search_repository(
        monkeypatch,
        FakeSearchRepository(
            vector_results=[[make_hit("chunk-other", section_id="section-other")]],
            keyword_results=[[]],
        ),
    )
    regressed = CliRunner().invoke(
        app,
        [
            "eval",
            str(dataset),
            "--output",
            str(tmp_path / "regressed.json"),
            "--baseline",
            str(baseline_path),
        ],
        env=eval_env(),
    )

    assert regressed.exit_code == 1
    assert "低于基线" in regressed.output
    assert (tmp_path / "regressed.json").exists()

    install_search_repository(
        monkeypatch,
        FakeSearchRepository(
            vector_results=[[make_hit("chunk-1")]],
            keyword_results=[[]],
        ),
    )
    passed = CliRunner().invoke(
        app,
        [
            "eval",
            str(dataset),
            "--output",
            str(tmp_path / "passed.json"),
            "--baseline",
            str(baseline_path),
        ],
        env=eval_env(),
    )
    assert passed.exit_code == 0, passed.output
