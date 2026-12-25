from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from rag_pipeline.schema import (
    ActiveVersion,
    ChunkDraft,
    ChunkIdentity,
    DeltaPlan,
    Doc,
    DocumentVersionScope,
    EmbeddingRecord,
    GoldenCase,
    PageMapping,
    ParsedDocument,
    ParserInfo,
    ReadyChunk,
    SectionNode,
    VersionPublication,
)
from tests.factories import (
    CHUNK_HASH,
    DOC_HASH,
    make_chunk_draft,
    make_delta_plan,
    make_golden_case,
    make_parsed_document,
    make_ready_chunk,
    make_version_publication,
)


def make_models_for_round_trip() -> list[BaseModel]:
    return [
        Doc(source_uri="sources/sample.pdf", raw_content=b"\x00\xffbinary", metadata={"x": 1}),
        make_parsed_document(),
        make_chunk_draft(),
        make_delta_plan(),
        make_ready_chunk(),
        ActiveVersion(
            source_uri="docs/example.md",
            version_id="version-1",
            doc_hash=DOC_HASH,
            chunks=[ChunkIdentity(chunk_id="chunk-1", chunk_hash=CHUNK_HASH)],
        ),
        make_version_publication(),
        make_golden_case(),
    ]


@pytest.mark.parametrize(
    "model", make_models_for_round_trip(), ids=lambda item: type(item).__name__
)
def test_contracts_round_trip_through_json(model: BaseModel) -> None:
    payload = model.model_dump_json()

    restored = type(model).model_validate_json(payload)

    assert restored == model


def test_doc_binary_content_uses_base64_in_json() -> None:
    doc = Doc(source_uri="source.pdf", raw_content=b"\x00\xffbinary")

    payload = json.loads(doc.model_dump_json())

    assert payload["raw_content"] == "AP9iaW5hcnk="
    assert Doc.model_validate_json(doc.model_dump_json()).raw_content == b"\x00\xffbinary"


def test_contract_version_is_strict_and_extra_fields_are_forbidden() -> None:
    with pytest.raises(ValidationError):
        SectionNode(
            schema_version="9.9.9",
            section_id="s1",
            level=1,
            order=0,
            content="text",
        )

    with pytest.raises(ValidationError):
        Doc(source_uri="demo.md", raw_content=b"hello", unexpected=True)


def test_parsed_document_rejects_invalid_section_hierarchies() -> None:
    parser_info = ParserInfo(name="markdown", route="native")

    with pytest.raises(ValidationError, match="must be unique"):
        ParsedDocument(
            source_uri="demo.md",
            normalized_markdown="demo",
            parser_info=parser_info,
            sections=[
                SectionNode(section_id="same", level=1, order=0, content="a"),
                SectionNode(section_id="same", level=1, order=1, content="b"),
            ],
        )

    with pytest.raises(ValidationError, match="unknown parent"):
        ParsedDocument(
            source_uri="demo.md",
            normalized_markdown="demo",
            parser_info=parser_info,
            sections=[
                SectionNode(
                    section_id="child",
                    parent_id="missing",
                    level=2,
                    order=0,
                    content="a",
                )
            ],
        )

    with pytest.raises(ValidationError, match="cycles"):
        ParsedDocument(
            source_uri="demo.md",
            normalized_markdown="demo",
            parser_info=parser_info,
            sections=[
                SectionNode(
                    section_id="a",
                    parent_id="b",
                    level=1,
                    order=0,
                    content="a",
                ),
                SectionNode(
                    section_id="b",
                    parent_id="a",
                    level=2,
                    order=1,
                    content="b",
                ),
            ],
        )


def test_page_ranges_require_complete_ordered_values() -> None:
    with pytest.raises(ValidationError, match="provided together"):
        SectionNode(section_id="s1", level=1, order=0, content="text", page_start=2)

    with pytest.raises(ValidationError, match="greater than or equal"):
        PageMapping(
            markdown_start=10,
            markdown_end=5,
            page_start=1,
            page_end=1,
        )

    with pytest.raises(ValidationError, match="greater than or equal"):
        SectionNode(
            section_id="s1",
            level=1,
            order=0,
            content="text",
            page_start=3,
            page_end=2,
        )


@pytest.mark.parametrize(
    "vector",
    [[0.1], [0.1, float("nan")], [0.1, float("inf")]],
)
def test_embedding_record_rejects_invalid_vectors(vector: list[float]) -> None:
    with pytest.raises(ValidationError):
        EmbeddingRecord(
            chunk_id="chunk-1",
            chunk_hash=CHUNK_HASH,
            model_name="bge-m3",
            dimension=2,
            vector=vector,
        )


def test_ready_chunk_must_reference_its_own_embedding() -> None:
    draft = make_chunk_draft()
    embedding = EmbeddingRecord(
        chunk_id="another-chunk",
        chunk_hash=CHUNK_HASH,
        model_name="bge-m3",
        dimension=2,
        vector=[0.25, 0.75],
    )

    with pytest.raises(ValidationError, match="chunk_id must match"):
        ReadyChunk(draft=draft, embedding=embedding)


def test_delta_plan_and_publication_validate_references() -> None:
    with pytest.raises(ValidationError, match="duplicate chunk IDs"):
        DeltaPlan(
            document=DocumentVersionScope(source_uri="demo.md", doc_hash=DOC_HASH),
            unchanged=["chunk-1", "chunk-1"],
        )

    with pytest.raises(ValidationError, match="must be disjoint"):
        DeltaPlan(
            document=DocumentVersionScope(source_uri="demo.md", doc_hash=DOC_HASH),
            unchanged=["chunk-1"],
            obsolete_ids=["chunk-1"],
        )

    publication = make_version_publication()
    bad_chunk = ChunkDraft(
        chunk_id="chunk-2",
        section_id="missing-section",
        raw_content="text",
        embedding_text="text",
        chunk_hash=CHUNK_HASH,
    )
    bad_ready_chunk = ReadyChunk(
        draft=bad_chunk,
        embedding=EmbeddingRecord(
            chunk_id="chunk-2",
            chunk_hash=CHUNK_HASH,
            model_name="bge-m3",
            dimension=2,
            vector=[0.25, 0.75],
        ),
    )

    with pytest.raises(ValidationError, match="unknown section"):
        VersionPublication(
            document=publication.document,
            version_id="version-3",
            doc_hash=DOC_HASH,
            ready_chunks=[bad_ready_chunk],
        )

    with pytest.raises(ValidationError, match="must be disjoint"):
        VersionPublication(
            document=publication.document,
            version_id="version-3",
            base_version_id="version-1",
            doc_hash=DOC_HASH,
            unchanged_ids=["chunk-old"],
            obsolete_ids=["chunk-old"],
        )

    with pytest.raises(ValidationError, match="base_version_id is required"):
        VersionPublication(
            document=publication.document,
            version_id="version-3",
            doc_hash=DOC_HASH,
            unchanged_ids=["chunk-0"],
        )


def test_golden_case_requires_expected_evidence() -> None:
    with pytest.raises(ValidationError, match="at least one chunk or section"):
        GoldenCase(
            case_id="case-1",
            question="How should I train?",
            dataset_version="v1",
        )


def test_golden_example_file_matches_contract() -> None:
    example_path = Path(__file__).parents[1] / "eval" / "golden.example.jsonl"

    cases = [
        GoldenCase.model_validate_json(line)
        for line in example_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(cases) == 1
    assert cases[0].case_id == "squat-knee-001"
