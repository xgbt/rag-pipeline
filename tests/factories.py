from __future__ import annotations

from rag_pipeline.schema import (
    ChunkDraft,
    DeltaPlan,
    DocumentVersionScope,
    EmbeddingRecord,
    GoldenCase,
    PageMapping,
    ParsedDocument,
    ParserInfo,
    ParseWarning,
    ReadyChunk,
    SectionNode,
    VersionPublication,
)

DOC_HASH = "a" * 64
CHUNK_HASH = "b" * 64


def make_parsed_document() -> ParsedDocument:
    return ParsedDocument(
        source_uri="docs/example.md",
        title="Example",
        normalized_markdown="# Training\n\n## Squat\n\nKeep your knees aligned.",
        sections=[
            SectionNode(
                section_id="section-1",
                level=1,
                order=0,
                title="Training",
                content="Training",
            ),
            SectionNode(
                section_id="section-2",
                parent_id="section-1",
                level=2,
                order=1,
                title="Squat",
                content="Keep your knees aligned.",
                page_start=2,
                page_end=2,
            ),
        ],
        page_mappings=[
            PageMapping(
                markdown_start=0,
                markdown_end=42,
                page_start=1,
                page_end=2,
            )
        ],
        parser_info=ParserInfo(name="markdown", version="1", route="native"),
        warnings=[
            ParseWarning(
                code="table_too_large",
                message="table kept intact and requires manual review",
                page=2,
            )
        ],
        metadata={"language": "en"},
    )


def make_chunk_draft() -> ChunkDraft:
    return ChunkDraft(
        chunk_id="chunk-1",
        section_id="section-2",
        raw_content="Keep your knees aligned.",
        context_prefix="[Example > Training > Squat]",
        embedding_text="[Example > Training > Squat] Keep your knees aligned.",
        metadata={"tags": ["squat"]},
        chunk_hash=CHUNK_HASH,
    )


def make_ready_chunk() -> ReadyChunk:
    return ReadyChunk(
        draft=make_chunk_draft(),
        embedding=EmbeddingRecord(
            chunk_id="chunk-1",
            chunk_hash=CHUNK_HASH,
            model_name="bge-m3",
            dimension=2,
            vector=[0.25, 0.75],
        ),
    )


def make_delta_plan() -> DeltaPlan:
    return DeltaPlan(
        document=DocumentVersionScope(
            source_uri="docs/example.md",
            base_version_id="version-1",
            target_version_id="version-2",
            doc_hash=DOC_HASH,
        ),
        unchanged=["chunk-0"],
        pending_embed=[make_chunk_draft()],
        obsolete_ids=["chunk-old"],
    )


def make_version_publication() -> VersionPublication:
    return VersionPublication(
        document=make_parsed_document(),
        version_id="version-2",
        base_version_id="version-1",
        doc_hash=DOC_HASH,
        ready_chunks=[make_ready_chunk()],
        unchanged_ids=["chunk-0"],
        obsolete_ids=["chunk-old"],
    )


def make_golden_case() -> GoldenCase:
    return GoldenCase(
        case_id="case-1",
        question="深蹲时膝盖应该怎么放？",
        expected_chunk_ids=["chunk-1"],
        expected_section_ids=["section-2"],
        metadata_filters={"language": "en"},
        dataset_version="2026-12-25",
    )
