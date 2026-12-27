"""EvalRunner：向量化问题、执行混合检索并计算 Recall@K / MRR 与 Bad Case。"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence

from rag_pipeline.clients.errors import EmbeddingClientError
from rag_pipeline.clients.vectors import normalize_embedding_vector
from rag_pipeline.errors import ContractValidationError
from rag_pipeline.eval.retrieval import FusedHit, reciprocal_rank_fusion
from rag_pipeline.fingerprints import ChunkingSignature, EmbeddingSignature
from rag_pipeline.repository.base import SearchRepository
from rag_pipeline.schema import (
    EvalCaseResult,
    EvalGroupMetrics,
    EvalHit,
    EvalReport,
    GoldenCase,
)

QuestionEmbedder = Callable[[Sequence[str]], list[list[float]]]


class EvalRunner:
    """对 Golden Dataset 执行与在线服务同构的检索评测并输出结构化报告。"""

    def __init__(
        self,
        *,
        repository: SearchRepository,
        embed_questions: QuestionEmbedder,
        embedding_signature: EmbeddingSignature,
        chunking_signature: ChunkingSignature,
        code_version: str,
        parser_versions: Sequence[str] = (),
        top_k: int = 5,
        candidate_limit: int = 20,
        rrf_k: int = 60,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """校验评测参数；embed_questions 与 repository 均可注入替身做离线评测。"""
        normalized_code_version = code_version.strip()
        if not normalized_code_version:
            raise ValueError("code_version must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if candidate_limit < top_k:
            raise ValueError("candidate_limit must be greater than or equal to top_k")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self._repository = repository
        self._embed_questions = embed_questions
        self._embedding_signature = embedding_signature
        self._chunking_signature = chunking_signature
        self._code_version = normalized_code_version
        self._parser_versions = tuple(
            sorted({version.strip() for version in parser_versions if version.strip()})
        )
        self._top_k = top_k
        self._candidate_limit = candidate_limit
        self._rrf_k = rrf_k
        self._clock = clock

    def run(self, cases: Sequence[GoldenCase]) -> EvalReport:
        """执行完整评测；不访问网络除了通过注入的 embed_questions 回调。"""
        case_list = list(cases)
        if not case_list:
            raise ContractValidationError("评测用例不能为空")
        seen_ids: set[str] = set()
        for case in case_list:
            if case.case_id in seen_ids:
                raise ContractValidationError(
                    "评测用例 case_id 不能重复",
                    details={"case_id": case.case_id},
                )
            seen_ids.add(case.case_id)

        vectors = self._embed_question_vectors([case.question for case in case_list])
        results = [
            self._evaluate_case(case, vector)
            for case, vector in zip(case_list, vectors, strict=True)
        ]
        return self._build_report(case_list, results)

    def _embed_question_vectors(self, questions: list[str]) -> list[list[float]]:
        """向量化评测问题并校验数量、维度与有限数值。"""
        try:
            raw_vectors = self._embed_questions(questions)
        except EmbeddingClientError as exc:
            raise ContractValidationError(
                "评测问题向量化失败",
                details={"error_type": exc.error_type, "message": exc.message},
            ) from exc
        if len(raw_vectors) != len(questions):
            raise ContractValidationError(
                "Embedding 返回的问题向量数量不符合请求",
                details={"expected": len(questions), "actual": len(raw_vectors)},
            )

        normalized: list[list[float]] = []
        for raw_vector in raw_vectors:
            try:
                normalized.append(
                    normalize_embedding_vector(
                        raw_vector,
                        dimension=self._embedding_signature.dimension,
                    )
                )
            except EmbeddingClientError as exc:
                raise ContractValidationError(
                    "评测问题向量不符合配置契约",
                    details={"error_type": exc.error_type, "details": exc.details},
                ) from exc
        return normalized

    def _evaluate_case(self, case: GoldenCase, question_vector: Sequence[float]) -> EvalCaseResult:
        """单用例执行向量+关键词检索与 RRF，按 Top-K 计算 Recall 与倒数排名。

        Recall = 命中期望 chunk/section 数 / 期望 chunk+section 总数；
        Reciprocal Rank 取首个相关命中排名的倒数，无相关命中为 0。
        """
        filters = case.metadata_filters or None
        started = self._clock()
        vector_hits = self._repository.vector_search(
            question_vector,
            limit=self._candidate_limit,
            metadata_filters=filters,
        )
        keyword_hits = self._repository.keyword_search(
            case.question,
            limit=self._candidate_limit,
            metadata_filters=filters,
        )
        fused_hits = reciprocal_rank_fusion(
            vector_hits,
            keyword_hits,
            rrf_k=self._rrf_k,
            limit=self._top_k,
        )
        latency_ms = (self._clock() - started) * 1000.0

        expected_chunks = set(case.expected_chunk_ids)
        expected_sections = set(case.expected_section_ids)
        relevant_rank: int | None = None
        eval_hits: list[EvalHit] = []
        for rank, fused_hit in enumerate(fused_hits, start=1):
            relevant = (
                fused_hit.chunk_id in expected_chunks or fused_hit.section_id in expected_sections
            )
            if relevant and relevant_rank is None:
                relevant_rank = rank
            eval_hits.append(_to_eval_hit(fused_hit, rank=rank, relevant=relevant))

        matched_chunks = expected_chunks & {hit.chunk_id for hit in fused_hits}
        matched_sections = expected_sections & {hit.section_id for hit in fused_hits}
        recall = (len(matched_chunks) + len(matched_sections)) / (
            len(expected_chunks) + len(expected_sections)
        )
        reciprocal_rank = 1.0 / relevant_rank if relevant_rank is not None else 0.0
        return EvalCaseResult(
            case_id=case.case_id,
            question=case.question,
            expected_chunk_ids=list(case.expected_chunk_ids),
            expected_section_ids=list(case.expected_section_ids),
            metadata_filters=dict(case.metadata_filters),
            dataset_version=case.dataset_version,
            tags=list(case.tags),
            question_type=case.question_type,
            recall_at_k=recall,
            reciprocal_rank=reciprocal_rank,
            relevant_rank=relevant_rank,
            latency_ms=latency_ms,
            hits=eval_hits,
        )

    def _build_report(
        self,
        cases: Sequence[GoldenCase],
        results: list[EvalCaseResult],
    ) -> EvalReport:
        """汇总整体/分组指标、p95 延迟与 Bad Case（Recall < 1）。"""
        latencies = [result.latency_ms for result in results]
        return EvalReport(
            code_version=self._code_version,
            dataset_versions=sorted({case.dataset_version for case in cases}),
            case_count=len(results),
            top_k=self._top_k,
            candidate_limit=self._candidate_limit,
            rrf_k=self._rrf_k,
            embedding_model_name=self._embedding_signature.model_name,
            embedding_dimension=self._embedding_signature.dimension,
            embedding_vector_version=self._embedding_signature.vector_version,
            chunk_max_tokens=self._chunking_signature.max_tokens,
            chunk_overlap_ratio=self._chunking_signature.overlap_ratio,
            tokenizer_signature=self._chunking_signature.tokenizer_signature,
            parser_versions=list(self._parser_versions),
            recall_at_k=_mean([result.recall_at_k for result in results]),
            mrr=_mean([result.reciprocal_rank for result in results]),
            avg_latency_ms=_mean(latencies),
            p95_latency_ms=_percentile(latencies, 0.95),
            groups=self._group_metrics(results),
            cases=results,
            bad_cases=[result for result in results if result.recall_at_k < 1.0],
        )

    @staticmethod
    def _group_metrics(results: Sequence[EvalCaseResult]) -> dict[str, EvalGroupMetrics]:
        """按 ``tag:*`` 与 ``type:*`` 分组汇总指标，便于定位薄弱场景。"""
        buckets: dict[str, list[EvalCaseResult]] = {}
        for result in results:
            keys = [f"tag:{tag}" for tag in result.tags]
            if result.question_type:
                keys.append(f"type:{result.question_type}")
            for key in keys:
                buckets.setdefault(key, []).append(result)
        return {
            key: EvalGroupMetrics(
                case_count=len(bucket),
                recall_at_k=_mean([item.recall_at_k for item in bucket]),
                mrr=_mean([item.reciprocal_rank for item in bucket]),
                avg_latency_ms=_mean([item.latency_ms for item in bucket]),
            )
            for key, bucket in sorted(buckets.items())
        }


def _to_eval_hit(fused_hit: FusedHit, *, rank: int, relevant: bool) -> EvalHit:
    """把融合候选转为报告中的命中记录，正文压缩并截断为 200 字符摘要。"""
    excerpt = " ".join(fused_hit.raw_content.split())
    return EvalHit(
        rank=rank,
        chunk_id=fused_hit.chunk_id,
        section_id=fused_hit.section_id,
        source_uri=fused_hit.source_uri,
        fused_score=fused_hit.fused_score,
        vector_rank=fused_hit.vector_rank,
        vector_score=fused_hit.vector_score,
        keyword_rank=fused_hit.keyword_rank,
        keyword_score=fused_hit.keyword_score,
        relevant=relevant,
        content_excerpt=excerpt[:200],
    )


def _mean(values: Sequence[float]) -> float:
    """返回非空序列均值（调用方保证用例非空）。"""
    return sum(values) / len(values)


def _percentile(values: Sequence[float], fraction: float) -> float:
    """最近秩法计算分位数，例如 fraction=0.95 取 ceil(0.95*n) 位。"""
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]
