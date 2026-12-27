"""M3 DeltaPlanner 增量分类、作用域与只读行为测试。"""

from __future__ import annotations

import pytest

from rag_pipeline.chunkers import ChunkConfig, HierarchicalChunker
from rag_pipeline.errors import ContractValidationError
from rag_pipeline.fingerprints import EmbeddingSignature, compute_chunk_hash
from rag_pipeline.pipeline import DeltaPlanner
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkDraft,
    ChunkIdentity,
    ParsedDocument,
    ParserInfo,
    VersionPublication,
)

CHUNK_CONFIG = ChunkConfig(max_tokens=80, overlap_ratio=0.0)
TOKENIZER_SIGNATURE = "heuristic-v1"
DEFAULT_EMBEDDING = EmbeddingSignature()


class RecordingRepository:
    """记录读取与写入调用，证明规划阶段只读当前文档基线。"""

    def __init__(self, active_version: ActiveVersion | None = None) -> None:
        self.active_version = active_version
        self.read_calls: list[str] = []
        self.publish_calls: list[VersionPublication] = []

    def get_active_version(self, source_uri: str) -> ActiveVersion | None:
        self.read_calls.append(source_uri)
        if self.active_version is None:
            return None
        if self.active_version.source_uri != source_uri:
            return None
        return self.active_version

    def publish_version(self, publication: VersionPublication) -> None:
        self.publish_calls.append(publication)


def make_document(
    markdown: str,
    *,
    source_uri: str = "docs/guide.md",
) -> ParsedDocument:
    return ParsedDocument(
        source_uri=source_uri,
        title="训练指南",
        normalized_markdown=markdown,
        parser_info=ParserInfo(name="markdown", version="test", route="native"),
    )


def chunk_document(
    markdown: str,
    *,
    source_uri: str = "docs/guide.md",
    embedding_signature: EmbeddingSignature = DEFAULT_EMBEDDING,
) -> tuple[ParsedDocument, tuple[ChunkDraft, ...]]:
    outcome = HierarchicalChunker(
        config=CHUNK_CONFIG,
        embedding_signature=embedding_signature,
    ).chunk_document(make_document(markdown, source_uri=source_uri))
    return outcome.document, outcome.chunks


def make_planner(
    *,
    repository: RecordingRepository | None = None,
    embedding_signature: EmbeddingSignature = DEFAULT_EMBEDDING,
) -> DeltaPlanner:
    return DeltaPlanner(
        repository=repository,
        chunking_signature=CHUNK_CONFIG.fingerprint(TOKENIZER_SIGNATURE),
        embedding_signature=embedding_signature,
    )


def make_active_version(
    document: ParsedDocument,
    chunks: tuple[ChunkDraft, ...],
    *,
    version_id: str = "version-1",
) -> ActiveVersion:
    plan = make_planner().plan_against(document, chunks, None)
    return ActiveVersion(
        source_uri=document.source_uri,
        version_id=version_id,
        doc_hash=plan.document.doc_hash,
        chunks=[
            ChunkIdentity(chunk_id=chunk.chunk_id, chunk_hash=chunk.chunk_hash) for chunk in chunks
        ],
    )


def test_plan_without_active_version_marks_all_chunks_pending() -> None:
    document, chunks = chunk_document("# 力量\n\n深蹲。\n\n# 有氧\n\n快走。")

    plan = make_planner().plan_against(document, chunks, None)

    assert len(chunks) == 2
    assert plan.document.source_uri == document.source_uri
    assert plan.document.base_version_id is None
    assert plan.document.target_version_id is None
    assert len(plan.document.doc_hash) == 64
    assert plan.unchanged == []
    assert [chunk.chunk_id for chunk in plan.pending_embed] == [chunk.chunk_id for chunk in chunks]
    assert plan.obsolete_ids == []


def test_unchanged_document_has_zero_pending_and_no_repository_write() -> None:
    document, chunks = chunk_document("# 力量\n\n深蹲。\n\n# 有氧\n\n快走。")
    active = make_active_version(document, chunks)
    repository = RecordingRepository(active)

    plan = make_planner(repository=repository).plan(document, chunks)

    assert plan.unchanged == [chunk.chunk_id for chunk in chunks]
    assert plan.pending_embed == []
    assert plan.obsolete_ids == []
    assert plan.document.base_version_id == active.version_id
    assert repository.read_calls == [document.source_uri]
    assert repository.publish_calls == []


def test_changed_paragraph_only_pends_affected_chunk_and_obsoletes_old_id() -> None:
    original_document, original_chunks = chunk_document("# 力量\n\n深蹲。\n\n# 有氧\n\n快走。")
    active = make_active_version(original_document, original_chunks)
    changed_document, changed_chunks = chunk_document("# 力量\n\n深蹲。\n\n# 有氧\n\n慢跑。")

    plan = make_planner().plan_against(changed_document, changed_chunks, active)

    assert plan.unchanged == [original_chunks[0].chunk_id]
    assert [chunk.chunk_id for chunk in plan.pending_embed] == [changed_chunks[1].chunk_id]
    assert plan.obsolete_ids == [original_chunks[1].chunk_id]


def test_deleted_section_marks_its_old_chunks_obsolete() -> None:
    original_document, original_chunks = chunk_document("# 力量\n\n深蹲。\n\n# 有氧\n\n快走。")
    active = make_active_version(original_document, original_chunks)
    changed_document, changed_chunks = chunk_document("# 力量\n\n深蹲。")

    plan = make_planner().plan_against(changed_document, changed_chunks, active)

    assert plan.unchanged == [original_chunks[0].chunk_id]
    assert plan.pending_embed == []
    assert plan.obsolete_ids == [original_chunks[1].chunk_id]


def test_same_chunk_id_with_changed_hash_is_pending_not_obsolete() -> None:
    document, chunks = chunk_document("# 力量\n\n深蹲。\n\n# 有氧\n\n快走。")
    active = make_active_version(document, chunks)
    changed_metadata = {**chunks[1].metadata, "review_version": "v2"}
    changed_chunk = chunks[1].model_copy(
        update={
            "metadata": changed_metadata,
            "chunk_hash": compute_chunk_hash(
                chunks[1].embedding_text,
                changed_metadata,
                DEFAULT_EMBEDDING,
            ),
        }
    )

    plan = make_planner().plan_against(
        document,
        (chunks[0], changed_chunk),
        active,
    )

    assert plan.unchanged == [chunks[0].chunk_id]
    assert [chunk.chunk_id for chunk in plan.pending_embed] == [chunks[1].chunk_id]
    assert plan.obsolete_ids == []


def test_embedding_signature_change_invalidates_all_existing_chunks() -> None:
    document, old_chunks = chunk_document(
        "# 力量\n\n深蹲。\n\n# 有氧\n\n快走。",
        embedding_signature=DEFAULT_EMBEDDING,
    )
    active = make_active_version(document, old_chunks)
    new_signature = EmbeddingSignature(
        model_name="bge-m3",
        dimension=768,
        vector_version="v2",
    )
    new_document, new_chunks = chunk_document(
        document.normalized_markdown,
        embedding_signature=new_signature,
    )

    assert [chunk.chunk_id for chunk in new_chunks] == [chunk.chunk_id for chunk in old_chunks]
    plan = make_planner(embedding_signature=new_signature).plan_against(
        new_document,
        new_chunks,
        active,
    )

    assert plan.unchanged == []
    assert [chunk.chunk_id for chunk in plan.pending_embed] == [
        chunk.chunk_id for chunk in new_chunks
    ]
    assert plan.obsolete_ids == []


def test_active_version_from_another_document_is_rejected() -> None:
    other_document, other_chunks = chunk_document(
        "# 其他\n\n内容。",
        source_uri="docs/other.md",
    )
    active = make_active_version(other_document, other_chunks)
    document, chunks = chunk_document("# 当前\n\n内容。")

    with pytest.raises(ContractValidationError, match="不属于当前逻辑文档"):
        make_planner().plan_against(document, chunks, active)


def test_chunk_hash_must_match_planner_embedding_signature() -> None:
    document, chunks = chunk_document("# 力量\n\n深蹲。")
    other_signature = EmbeddingSignature(model_name="other-model", dimension=2048)

    with pytest.raises(ContractValidationError, match="chunk_hash"):
        make_planner(embedding_signature=other_signature).plan_against(document, chunks, None)


def test_duplicate_chunk_ids_are_rejected() -> None:
    document, chunks = chunk_document("# 力量\n\n深蹲。")

    with pytest.raises(ContractValidationError, match="重复 chunk_id"):
        make_planner().plan_against(document, (chunks[0], chunks[0]), None)
