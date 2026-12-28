"""领域发布策略：基线分区、模型一致性与幂等重放校验。"""

from __future__ import annotations

import pytest

from rag_pipeline.domain import (
    validate_base_partition,
    validate_idempotent_replay,
    validate_publication_models,
)
from rag_pipeline.errors import ContractValidationError, VersionConflictError
from rag_pipeline.schema import ReadyChunk, VersionPublication
from tests.factories import (
    CHUNK_HASH,
    DOC_HASH,
    make_parsed_document,
    make_ready_chunk,
    make_version_publication,
)


def test_base_partition_accepts_complete_disjoint_partition() -> None:
    publication = make_version_publication()

    validate_base_partition(
        publication,
        {
            "chunk-0": (CHUNK_HASH, "section-1"),
            "chunk-1": (CHUNK_HASH, "section-2"),
            "chunk-old": (CHUNK_HASH, "section-2"),
        },
    )


def test_base_partition_rejects_dropped_base_chunk() -> None:
    publication = make_version_publication()

    with pytest.raises(ContractValidationError, match="遗漏基线版本切片"):
        validate_base_partition(
            publication,
            {
                "chunk-0": (CHUNK_HASH, "section-1"),
                "chunk-1": (CHUNK_HASH, "section-2"),
                "chunk-old": (CHUNK_HASH, "section-2"),
                "chunk-dropped": (CHUNK_HASH, "section-2"),
            },
        )


def test_base_partition_rejects_carried_chunk_with_missing_section() -> None:
    publication = make_version_publication()

    with pytest.raises(ContractValidationError, match="Section 不在新版本文档中"):
        validate_base_partition(
            publication,
            {
                "chunk-0": (CHUNK_HASH, "missing-section"),
                "chunk-1": (CHUNK_HASH, "section-2"),
                "chunk-old": (CHUNK_HASH, "section-2"),
            },
        )


def test_publication_rejects_mixed_embedding_models() -> None:
    first = make_ready_chunk()
    second = ReadyChunk(
        draft=first.draft.model_copy(update={"chunk_id": "chunk-2"}),
        embedding=first.embedding.model_copy(
            update={"chunk_id": "chunk-2", "model_name": "other-model"}
        ),
    )
    publication = VersionPublication(
        document=make_parsed_document(),
        version_id="version-2",
        doc_hash=DOC_HASH,
        ready_chunks=[first, second],
    )

    with pytest.raises(ContractValidationError, match="一种 Embedding 模型"):
        validate_publication_models(publication)


def test_idempotent_replay_rejects_changed_doc_hash() -> None:
    publication = make_version_publication()

    with pytest.raises(VersionConflictError, match="doc_hash"):
        validate_idempotent_replay(
            publication,
            current_doc_hash="c" * 64,
            active_hashes={"chunk-0": CHUNK_HASH, "chunk-1": CHUNK_HASH},
        )


def test_idempotent_replay_rejects_changed_chunk_identity() -> None:
    publication = make_version_publication()

    with pytest.raises(VersionConflictError, match="切片身份"):
        validate_idempotent_replay(
            publication,
            current_doc_hash=DOC_HASH,
            active_hashes={"chunk-0": CHUNK_HASH, "chunk-1": "c" * 64},
        )
