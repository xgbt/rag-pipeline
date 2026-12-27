"""M3 增量计划：只读比较当前生效版本并分类切片。"""

from __future__ import annotations

from collections.abc import Sequence

from rag_pipeline.errors import ContractValidationError
from rag_pipeline.fingerprints import (
    DEFAULT_CHUNKING_SIGNATURE,
    DEFAULT_EMBEDDING_SIGNATURE,
    ChunkingSignature,
    EmbeddingSignature,
    compute_chunk_hash,
    compute_doc_hash,
)
from rag_pipeline.repository.base import Repository
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkDraft,
    DeltaPlan,
    DocumentVersionScope,
    ParsedDocument,
)


class DeltaPlanner:
    """基于单个逻辑文档的生效版本生成只读增量计划。"""

    def __init__(
        self,
        *,
        repository: Repository | None = None,
        chunking_signature: ChunkingSignature | None = None,
        embedding_signature: EmbeddingSignature | None = None,
    ) -> None:
        """repository 仅用于便捷 ``plan()``；显式传入生效版本时可用 ``plan_against()``。"""
        self._repository = repository
        self._chunking_signature = chunking_signature or DEFAULT_CHUNKING_SIGNATURE
        self._embedding_signature = embedding_signature or DEFAULT_EMBEDDING_SIGNATURE

    def plan(self, document: ParsedDocument, chunks: Sequence[ChunkDraft]) -> DeltaPlan:
        """读取当前文档的生效版本并生成计划；不调用任何写接口。"""
        active_version = (
            self._repository.get_active_version(document.source_uri)
            if self._repository is not None
            else None
        )
        return self.plan_against(document, chunks, active_version)

    def plan_against(
        self,
        document: ParsedDocument,
        chunks: Sequence[ChunkDraft],
        active_version: ActiveVersion | None,
    ) -> DeltaPlan:
        """对给定生效版本执行确定性 Diff，供执行链路和离线测试复用。"""
        current_chunks = tuple(chunks)
        current_ids = self._current_chunk_ids(current_chunks)
        active_hashes = self._validate_active_version(document, active_version)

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
        doc_hash = compute_doc_hash(document, self._chunking_signature)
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

    def _current_chunk_ids(self, chunks: tuple[ChunkDraft, ...]) -> set[str]:
        """校验本次切片 ID 唯一且 chunk_hash 与当前 Embedding 身份一致。"""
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
                self._embedding_signature,
            )
            if chunk.chunk_hash != expected_hash:
                raise ContractValidationError(
                    "切片 chunk_hash 与当前 Embedding 配置不匹配",
                    details={"chunk_id": chunk.chunk_id},
                )
            chunk_ids.add(chunk.chunk_id)
        return chunk_ids

    @staticmethod
    def _validate_active_version(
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
