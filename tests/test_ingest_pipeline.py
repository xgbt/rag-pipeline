"""M5 摄取编排：版本 ID、发布组装与当前版本判定测试。"""

from __future__ import annotations

import pytest

from rag_pipeline.errors import ContractValidationError
from rag_pipeline.pipeline import (
    EmbeddingBatchResult,
    EmbeddingFailure,
    build_version_id,
    build_version_publication,
    is_current_document,
)
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkIdentity,
    DeltaPlan,
    DocumentVersionScope,
    ReadyChunk,
)
from tests.factories import (
    CHUNK_HASH,
    make_delta_plan,
    make_parsed_document,
    make_ready_chunk,
)


def test_build_version_publication_uses_plan_and_ready_chunks() -> None:
    document = make_parsed_document()
    plan = make_delta_plan()
    result = EmbeddingBatchResult(
        ready_chunks=(make_ready_chunk(),),
        failures=(),
    )

    publication = build_version_publication(document, plan, result)

    assert publication.document == document
    assert publication.base_version_id == "version-1"
    assert publication.doc_hash == plan.document.doc_hash
    assert publication.ready_chunks == [make_ready_chunk()]
    assert publication.unchanged_ids == ["chunk-0"]
    assert publication.obsolete_ids == ["chunk-old"]
    assert publication.version_id.startswith("ver-")
    assert publication.version_id == build_version_id(plan, result.ready_chunks)


def test_build_version_id_is_order_independent_for_ready_chunks() -> None:
    plan = make_delta_plan()
    first = make_ready_chunk()
    second = ReadyChunk(
        draft=first.draft.model_copy(update={"chunk_id": "chunk-2"}),
        embedding=first.embedding.model_copy(update={"chunk_id": "chunk-2"}),
    )

    assert build_version_id(plan, [first, second]) == build_version_id(plan, [second, first])


def test_build_version_publication_rejects_embedding_failures() -> None:
    plan = make_delta_plan()
    failure = EmbeddingFailure(
        source_uri="docs/example.md",
        chunk_id="chunk-1",
        chunk_hash=CHUNK_HASH,
        attempts=1,
        error_type="api_rejected",
        message="rejected",
        retryable=False,
    )

    with pytest.raises(ContractValidationError, match="禁止发布"):
        build_version_publication(
            make_parsed_document(),
            plan,
            EmbeddingBatchResult(ready_chunks=(), failures=(failure,)),
        )


def test_build_version_publication_requires_exact_pending_set() -> None:
    plan = make_delta_plan()
    unexpected = make_ready_chunk().model_copy(
        update={
            "draft": make_ready_chunk().draft.model_copy(update={"chunk_id": "chunk-2"}),
            "embedding": make_ready_chunk().embedding.model_copy(update={"chunk_id": "chunk-2"}),
        }
    )

    with pytest.raises(ContractValidationError, match="集合不一致"):
        build_version_publication(
            make_parsed_document(),
            plan,
            EmbeddingBatchResult(ready_chunks=(unexpected,), failures=()),
        )


def test_is_current_document_requires_matching_doc_hash_and_chunk_ids() -> None:
    plan = make_delta_plan()
    active = ActiveVersion(
        source_uri=plan.document.source_uri,
        version_id="version-1",
        doc_hash=plan.document.doc_hash,
        chunks=[
            ChunkIdentity(chunk_id=chunk_id, chunk_hash=chunk_hash)
            for chunk_id, chunk_hash in [("chunk-0", "c" * 64)]
        ],
    )
    current_plan = DeltaPlan(
        document=DocumentVersionScope(
            source_uri=plan.document.source_uri,
            base_version_id=active.version_id,
            doc_hash=active.doc_hash,
        ),
        unchanged=["chunk-0"],
    )

    assert is_current_document(active, current_plan)
    assert not is_current_document(None, current_plan)
    assert not is_current_document(active, plan)
