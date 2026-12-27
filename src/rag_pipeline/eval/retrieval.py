"""混合检索 RRF 融合：与在线检索服务保持一致的倒数排名融合公式。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from rag_pipeline.schema import SearchHit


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
