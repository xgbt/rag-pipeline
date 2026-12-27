"""M5 摄取编排：把增量计划、Embedding 结果与原子发布串起来。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from pydantic import JsonValue, ValidationError

from rag_pipeline.errors import ContractValidationError
from rag_pipeline.fingerprints import sha256_fingerprint
from rag_pipeline.pipeline.delta import DeltaPlanner
from rag_pipeline.pipeline.embedding import EmbeddingBatchResult
from rag_pipeline.repository.base import Repository
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkDraft,
    DeltaPlan,
    ParsedDocument,
    ReadyChunk,
    VersionPublication,
)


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


@dataclass(slots=True)
class IngestPipeline:
    """M3 Delta 规划与 M5 Repository 发布的最小编排边界。"""

    repository: Repository
    planner: DeltaPlanner

    def plan(
        self,
        document: ParsedDocument,
        chunks: Sequence[ChunkDraft],
    ) -> tuple[ActiveVersion | None, DeltaPlan]:
        """只读当前生效版本并生成 DeltaPlan。"""
        active_version = self.repository.get_active_version(document.source_uri)
        return (
            active_version,
            self.planner.plan_against(document, chunks, active_version),
        )

    def publish(
        self,
        document: ParsedDocument,
        plan: DeltaPlan,
        embedding_result: EmbeddingBatchResult,
    ) -> VersionPublication:
        """校验向量结果并原子发布新版本。"""
        publication = build_version_publication(document, plan, embedding_result)
        self.repository.publish_version(publication)
        return publication
