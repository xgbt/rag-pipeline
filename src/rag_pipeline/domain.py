"""领域层：契约重导出、值对象、纯领域策略与端口。

域模型定义集中在 ``schema.py`` 与 ``fingerprints.py``；本模块提供发布、评测、
向量校验等纯领域规则，并重导出常用模型，避免调用方在多个模块间来回跳转。
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast, runtime_checkable

from pydantic import JsonValue, ValidationError

from rag_pipeline.errors import ContractValidationError, VersionConflictError
from rag_pipeline.fingerprints import (
    DEFAULT_CHUNKING_SIGNATURE,
    DEFAULT_EMBEDDING_SIGNATURE,
    ChunkConfig,
    ChunkingSignature,
    EmbeddingSignature,
    canonical_json,
    compute_chunk_hash,
    compute_doc_hash,
    parser_signature,
    sha256_fingerprint,
)
from rag_pipeline.schema import (
    SCHEMA_VERSION,
    SHA256,
    ActiveVersion,
    ChunkDraft,
    ChunkIdentity,
    ChunkOutcome,
    ContractModel,
    DeltaPlan,
    Doc,
    DocumentVersionScope,
    EmbeddingBatchResult,
    EmbeddingFailure,
    EmbeddingRecord,
    EvalCaseResult,
    EvalGroupMetrics,
    EvalHit,
    EvalReport,
    FiniteFloat,
    GoldenCase,
    Identifier,
    MetricScore,
    NonEmptyText,
    PageMapping,
    ParsedDocument,
    ParserInfo,
    ParseWarning,
    ReadyChunk,
    SchemaVersion,
    SearchHit,
    SectionNode,
    VersionPublication,
)


class EmbeddingClientError(Exception):
    """保留稳定错误类型、重试语义与 JSON 安全上下文的向量服务异常。"""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "contract_error",
        retryable: bool = False,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None:
        """初始化结构化异常；不包含原文或 API Key。"""
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.retryable = retryable
        self.details: dict[str, JsonValue] = dict(details or {})


def normalize_embedding_vector(values: object, *, dimension: int) -> list[float]:
    """校验单条向量并统一为 float32 可表示值。"""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if not isinstance(values, list):
        raise EmbeddingClientError("Embedding 向量必须是数组")
    if len(values) != dimension:
        raise EmbeddingClientError(
            "Embedding 向量维度不符合配置",
            details={"expected": dimension, "actual": len(values)},
        )
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise EmbeddingClientError("Embedding 向量只能包含数值")

    try:
        packed = struct.pack(f"<{dimension}f", *(float(value) for value in values))
        normalized = list(struct.unpack(f"<{dimension}f", packed))
    except (OverflowError, struct.error) as exc:
        raise EmbeddingClientError("Embedding 向量无法表示为 float32") from exc
    if not all(math.isfinite(value) for value in normalized):
        raise EmbeddingClientError("Embedding 向量包含非有限数值")
    return normalized


@runtime_checkable
class DeadLetterSink(Protocol):
    """Embedding 最终失败记录的输出端口。"""

    def write(self, failures: Sequence[EmbeddingFailure]) -> None:
        """持久化失败记录；实现不得包含密钥或切片正文。"""
        ...


def plan_delta(
    document: ParsedDocument,
    chunks: Sequence[ChunkDraft],
    active_version: ActiveVersion | None,
    *,
    chunking_signature: ChunkingSignature = DEFAULT_CHUNKING_SIGNATURE,
    embedding_signature: EmbeddingSignature = DEFAULT_EMBEDDING_SIGNATURE,
) -> DeltaPlan:
    """比较当前切片与生效版本，生成确定性的只读增量计划。"""
    current_chunks = tuple(chunks)
    current_ids = _validate_current_chunk_ids(current_chunks, embedding_signature)
    active_hashes = _active_chunk_hashes(document, active_version)

    unchanged: list[str] = []
    pending_embed: list[ChunkDraft] = []
    for chunk in current_chunks:
        active_hash = active_hashes.get(chunk.chunk_id)
        if active_hash is not None and active_hash == chunk.chunk_hash:
            unchanged.append(chunk.chunk_id)
        else:
            pending_embed.append(chunk)

    obsolete_ids = [
        chunk.chunk_id
        for chunk in (active_version.chunks if active_version is not None else ())
        if chunk.chunk_id not in current_ids
    ]
    doc_hash = compute_doc_hash(document, chunking_signature)
    return DeltaPlan(
        document=DocumentVersionScope(
            source_uri=document.source_uri,
            base_version_id=active_version.version_id if active_version is not None else None,
            target_version_id=None,
            doc_hash=doc_hash,
        ),
        unchanged=unchanged,
        pending_embed=pending_embed,
        obsolete_ids=obsolete_ids,
    )


def _validate_current_chunk_ids(
    chunks: tuple[ChunkDraft, ...],
    embedding_signature: EmbeddingSignature,
) -> set[str]:
    """校验本轮切片 ID 唯一且 chunk_hash 与当前 Embedding 身份一致。"""
    chunk_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in chunk_ids:
            raise ContractValidationError(
                "本次切片结果包含重复 chunk_id",
                details={"chunk_id": chunk.chunk_id},
            )
        expected_hash = compute_chunk_hash(
            chunk.embedding_text,
            chunk.metadata,
            embedding_signature,
        )
        if chunk.chunk_hash != expected_hash:
            raise ContractValidationError(
                "切片 chunk_hash 与当前 Embedding 配置不匹配",
                details={"chunk_id": chunk.chunk_id},
            )
        chunk_ids.add(chunk.chunk_id)
    return chunk_ids


def _active_chunk_hashes(
    document: ParsedDocument,
    active_version: ActiveVersion | None,
) -> dict[str, str]:
    """校验生效版本归属当前文档，并返回 ``chunk_id -> chunk_hash`` 视图。"""
    if active_version is None:
        return {}
    if active_version.source_uri != document.source_uri:
        raise ContractValidationError(
            "生效版本不属于当前逻辑文档",
            details={
                "document_source_uri": document.source_uri,
                "active_source_uri": active_version.source_uri,
            },
        )
    return {chunk.chunk_id: chunk.chunk_hash for chunk in active_version.chunks}


def is_current_document(
    active_version: ActiveVersion | None,
    plan: DeltaPlan,
) -> bool:
    """判断数据库生效版本是否已与本次文档和切片完全一致。"""
    if active_version is None:
        return False
    active_ids = {chunk.chunk_id for chunk in active_version.chunks}
    return (
        active_version.source_uri == plan.document.source_uri
        and active_version.doc_hash == plan.document.doc_hash
        and not plan.pending_embed
        and not plan.obsolete_ids
        and set(plan.unchanged) == active_ids
    )


def build_version_id(plan: DeltaPlan, ready_chunks: Sequence[ReadyChunk]) -> str:
    """基于发布内容生成确定性版本 ID，支持响应丢失后的幂等重试。"""
    payload = cast(
        JsonValue,
        {
            "source_uri": plan.document.source_uri,
            "doc_hash": plan.document.doc_hash,
            "base_version_id": plan.document.base_version_id,
            "unchanged_ids": sorted(plan.unchanged),
            "obsolete_ids": sorted(plan.obsolete_ids),
            "ready_chunks": [
                {
                    "chunk_id": ready.draft.chunk_id,
                    "chunk_hash": ready.draft.chunk_hash,
                }
                for ready in sorted(ready_chunks, key=lambda item: item.draft.chunk_id)
            ],
        },
    )
    return f"ver-{sha256_fingerprint(payload)}"


def build_version_publication(
    document: ParsedDocument,
    plan: DeltaPlan,
    embedding_result: EmbeddingBatchResult,
) -> VersionPublication:
    """校验 Embedding 结果与增量计划一一对应后构造可发布版本。"""
    if document.source_uri != plan.document.source_uri:
        raise ContractValidationError(
            "发布文档与增量计划来源不一致",
            details={
                "document_source_uri": document.source_uri,
                "plan_source_uri": plan.document.source_uri,
            },
        )
    if not embedding_result.complete:
        raise ContractValidationError(
            "存在 Embedding 失败，禁止发布文档版本",
            details={"failure_count": len(embedding_result.failures)},
        )

    ready_by_id: dict[str, ReadyChunk] = {}
    for ready in embedding_result.ready_chunks:
        chunk_id = ready.draft.chunk_id
        if chunk_id in ready_by_id:
            raise ContractValidationError(
                "Embedding 结果包含重复 chunk_id",
                details={"chunk_id": chunk_id},
            )
        ready_by_id[chunk_id] = ready

    pending_ids = {chunk.chunk_id for chunk in plan.pending_embed}
    if set(ready_by_id) != pending_ids:
        raise ContractValidationError(
            "Embedding 结果与待向量化切片集合不一致",
            details={
                "missing_chunk_ids": cast(JsonValue, sorted(pending_ids - set(ready_by_id))),
                "unexpected_chunk_ids": cast(
                    JsonValue,
                    sorted(set(ready_by_id) - pending_ids),
                ),
            },
        )

    ordered_ready: list[ReadyChunk] = []
    for chunk in plan.pending_embed:
        ready = ready_by_id[chunk.chunk_id]
        if ready.draft != chunk:
            raise ContractValidationError(
                "Embedding 结果关联的切片草稿与增量计划不一致",
                details={"chunk_id": chunk.chunk_id},
            )
        ordered_ready.append(ready)

    version_id = build_version_id(plan, ordered_ready)
    try:
        return VersionPublication(
            document=document,
            version_id=version_id,
            base_version_id=plan.document.base_version_id,
            doc_hash=plan.document.doc_hash,
            ready_chunks=ordered_ready,
            unchanged_ids=list(plan.unchanged),
            obsolete_ids=list(plan.obsolete_ids),
        )
    except ValidationError as exc:
        raise ContractValidationError(
            "构造版本发布契约失败",
            details={"error_count": len(exc.errors())},
        ) from exc


def validate_base_partition(
    publication: VersionPublication,
    base_chunks: Mapping[str, tuple[str, str]],
) -> None:
    """校验发布请求对基线切片的覆盖是完整且互不重叠的分区。"""
    base_ids = set(base_chunks)
    unchanged_ids = set(publication.unchanged_ids)
    obsolete_ids = set(publication.obsolete_ids)
    ready_ids = {chunk.draft.chunk_id for chunk in publication.ready_chunks}

    unknown_base_ids = (unchanged_ids | obsolete_ids) - base_ids
    if unknown_base_ids:
        raise ContractValidationError(
            "发布请求包含基线版本中不存在的切片 ID",
            details={"chunk_ids": cast(JsonValue, sorted(unknown_base_ids))},
        )

    dropped_ids = base_ids - unchanged_ids - obsolete_ids - ready_ids
    if dropped_ids:
        raise ContractValidationError(
            "发布请求遗漏基线版本切片，必须以 unchanged、ready 或 obsolete 显式覆盖",
            details={"chunk_ids": cast(JsonValue, sorted(dropped_ids))},
        )

    section_ids = {section.section_id for section in publication.document.sections}
    unknown_unchanged_sections = {
        base_chunks[chunk_id][1]
        for chunk_id in unchanged_ids
        if base_chunks[chunk_id][1] not in section_ids
    }
    if unknown_unchanged_sections:
        raise ContractValidationError(
            "复用切片引用的 Section 不在新版本文档中",
            details={"section_ids": cast(JsonValue, sorted(unknown_unchanged_sections))},
        )


def validate_publication_models(publication: VersionPublication) -> None:
    """校验单个文档版本内的所有新向量只使用一种 Embedding 模型。"""
    models = {chunk.embedding.model_name for chunk in publication.ready_chunks}
    if len(models) > 1:
        raise ContractValidationError(
            "单个文档版本只能使用一种 Embedding 模型",
            details={"model_names": cast(JsonValue, sorted(models))},
        )


def validate_idempotent_replay(
    publication: VersionPublication,
    *,
    current_doc_hash: str | None,
    active_hashes: Mapping[str, str],
) -> None:
    """校验相同 version_id 重放时的 doc_hash 与切片身份完全一致。"""
    if current_doc_hash != publication.doc_hash:
        raise VersionConflictError(
            "相同 version_id 已生效但 doc_hash 不一致",
            details={
                "source_uri": publication.document.source_uri,
                "version_id": publication.version_id,
            },
        )

    ready_hashes = {
        chunk.draft.chunk_id: chunk.draft.chunk_hash for chunk in publication.ready_chunks
    }
    expected_ids = set(ready_hashes) | set(publication.unchanged_ids)
    if set(active_hashes) != expected_ids or any(
        active_hashes[chunk_id] != chunk_hash for chunk_id, chunk_hash in ready_hashes.items()
    ):
        raise VersionConflictError(
            "相同 version_id 已生效但切片身份不一致",
            details={
                "source_uri": publication.document.source_uri,
                "version_id": publication.version_id,
            },
        )


@dataclass(frozen=True, slots=True)
class FusedHit:
    """RRF 融合后的候选切片，保留向量/关键词两路的排名与原始分数。"""

    chunk_id: str
    section_id: str
    source_uri: str
    version_id: str
    raw_content: str
    context_prefix: str
    metadata: dict[str, JsonValue]
    fused_score: float
    vector_rank: int | None = None
    vector_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None


@dataclass(slots=True)
class _Accumulator:
    """融合过程中按 ``(source_uri, chunk_id)`` 累计的单候选状态。"""

    hit: SearchHit
    fused_score: float = 0.0
    vector_rank: int | None = None
    vector_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None


def reciprocal_rank_fusion(
    vector_hits: Sequence[SearchHit],
    keyword_hits: Sequence[SearchHit],
    *,
    rrf_k: int = 60,
    limit: int | None = None,
) -> list[FusedHit]:
    """融合两路有序候选：score = Σ 1/(k + rank)，同分按两路排名与 ID 确定性排序。"""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive when provided")

    entries: dict[tuple[str, str], _Accumulator] = {}
    for rank, hit in enumerate(vector_hits, start=1):
        entry = entries.setdefault((hit.source_uri, hit.chunk_id), _Accumulator(hit=hit))
        entry.vector_rank = rank
        entry.vector_score = hit.score
        entry.fused_score += 1.0 / (rrf_k + rank)
    for rank, hit in enumerate(keyword_hits, start=1):
        entry = entries.setdefault((hit.source_uri, hit.chunk_id), _Accumulator(hit=hit))
        entry.keyword_rank = rank
        entry.keyword_score = hit.score
        entry.fused_score += 1.0 / (rrf_k + rank)

    ordered = sorted(
        entries.values(),
        key=lambda entry: (
            -entry.fused_score,
            entry.vector_rank or float("inf"),
            entry.keyword_rank or float("inf"),
            entry.hit.source_uri,
            entry.hit.chunk_id,
        ),
    )
    selected = ordered if limit is None else ordered[:limit]
    return [
        FusedHit(
            chunk_id=entry.hit.chunk_id,
            section_id=entry.hit.section_id,
            source_uri=entry.hit.source_uri,
            version_id=entry.hit.version_id,
            raw_content=entry.hit.raw_content,
            context_prefix=entry.hit.context_prefix,
            metadata=dict(entry.hit.metadata),
            fused_score=entry.fused_score,
            vector_rank=entry.vector_rank,
            vector_score=entry.vector_score,
            keyword_rank=entry.keyword_rank,
            keyword_score=entry.keyword_score,
        )
        for entry in selected
    ]


def evaluate_gates(
    report: EvalReport,
    *,
    min_recall: float | None,
    min_mrr: float | None,
    baseline: EvalReport | None,
) -> list[str]:
    """返回不满足阈值或基线时的中文门禁失败列表；空列表表示全部通过。"""
    failures: list[str] = []
    if min_recall is not None and report.recall_at_k < min_recall:
        failures.append(f"Recall@{report.top_k} {report.recall_at_k:.4f} 低于阈值 {min_recall:.4f}")
    if min_mrr is not None and report.mrr < min_mrr:
        failures.append(f"MRR {report.mrr:.4f} 低于阈值 {min_mrr:.4f}")
    if baseline is not None:
        if report.recall_at_k + 1e-12 < baseline.recall_at_k:
            failures.append(
                f"Recall@{report.top_k} {report.recall_at_k:.4f} "
                f"低于基线 {baseline.recall_at_k:.4f}"
            )
        if report.mrr + 1e-12 < baseline.mrr:
            failures.append(f"MRR {report.mrr:.4f} 低于基线 {baseline.mrr:.4f}")
    return failures


__all__ = [
    "DEFAULT_CHUNKING_SIGNATURE",
    "DEFAULT_EMBEDDING_SIGNATURE",
    "SCHEMA_VERSION",
    "SHA256",
    "ActiveVersion",
    "ChunkConfig",
    "ChunkDraft",
    "ChunkIdentity",
    "ChunkOutcome",
    "ChunkingSignature",
    "ContractModel",
    "DeadLetterSink",
    "DeltaPlan",
    "Doc",
    "DocumentVersionScope",
    "EmbeddingBatchResult",
    "EmbeddingClientError",
    "EmbeddingFailure",
    "EmbeddingRecord",
    "EmbeddingSignature",
    "EvalCaseResult",
    "EvalGroupMetrics",
    "EvalHit",
    "EvalReport",
    "FiniteFloat",
    "FusedHit",
    "GoldenCase",
    "Identifier",
    "MetricScore",
    "NonEmptyText",
    "PageMapping",
    "ParseWarning",
    "ParsedDocument",
    "ParserInfo",
    "ReadyChunk",
    "SchemaVersion",
    "SearchHit",
    "SectionNode",
    "VersionPublication",
    "build_version_id",
    "build_version_publication",
    "canonical_json",
    "compute_chunk_hash",
    "compute_doc_hash",
    "evaluate_gates",
    "is_current_document",
    "normalize_embedding_vector",
    "parser_signature",
    "plan_delta",
    "reciprocal_rank_fusion",
    "sha256_fingerprint",
    "validate_base_partition",
    "validate_idempotent_replay",
    "validate_publication_models",
]
