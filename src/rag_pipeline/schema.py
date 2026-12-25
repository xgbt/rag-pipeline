"""Versioned contracts shared across ingestion, evaluation, and persistence."""

from __future__ import annotations

import base64
import binascii
import math
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_serializer,
    field_validator,
    model_validator,
)

SchemaVersion = Literal["0.1.0"]
SCHEMA_VERSION: Final[SchemaVersion] = "0.1.0"

Identifier = Annotated[str, Field(min_length=1)]
NonEmptyText = Annotated[str, Field(min_length=1)]
SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ContractModel(BaseModel):
    """Base for immutable, versioned, JSON-safe boundary contracts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        str_strip_whitespace=True,
        validate_default=True,
    )

    schema_version: SchemaVersion = SCHEMA_VERSION


class Doc(ContractModel):
    """Raw input document supplied to a parser.

    ``raw_content`` is represented as bytes in Python and as base64 text in JSON so
    binary formats can cross process boundaries without lossy decoding.
    """

    source_uri: Identifier
    title: str = ""
    media_type: Identifier = "text/plain"
    raw_content: bytes
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("raw_content", mode="before")
    @classmethod
    def _decode_raw_content(cls, value: object) -> object:
        if not isinstance(value, str):
            return value

        try:
            return base64.b64decode(value.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error) as exc:
            raise ValueError("raw_content must be valid base64 text in JSON") from exc

    @field_serializer("raw_content", when_used="json")
    def _encode_raw_content(self, value: bytes) -> str:
        return base64.b64encode(value).decode("ascii")


class PageMapping(ContractModel):
    """Maps a character range in normalized Markdown to source pages."""

    markdown_start: int = Field(ge=0)
    markdown_end: int = Field(ge=0)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_ranges(self) -> Self:
        if self.markdown_end < self.markdown_start:
            raise ValueError("markdown_end must be greater than or equal to markdown_start")
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


class ParserInfo(ContractModel):
    """Identifies the parser path used for a document."""

    name: Identifier
    version: Identifier | None = None
    route: Identifier
    fallback_reason: NonEmptyText | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class ParseWarning(ContractModel):
    """A non-fatal parser finding that callers must preserve or surface."""

    code: Identifier
    message: NonEmptyText
    page: int | None = Field(default=None, ge=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class SectionNode(ContractModel):
    """A stable node in the parsed document's section hierarchy."""

    section_id: Identifier
    parent_id: Identifier | None = None
    level: int = Field(ge=0)
    order: int = Field(ge=0)
    title: str | None = None
    content: str
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_page_range(self) -> Self:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must be provided together")
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


class ParsedDocument(ContractModel):
    """Normalized parser output shared by every file format."""

    source_uri: Identifier
    title: str = ""
    normalized_markdown: str
    sections: list[SectionNode] = Field(default_factory=list)
    page_mappings: list[PageMapping] = Field(default_factory=list)
    parser_info: ParserInfo
    warnings: list[ParseWarning] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_section_hierarchy(self) -> Self:
        nodes = {section.section_id: section for section in self.sections}
        if len(nodes) != len(self.sections):
            raise ValueError("section_id values must be unique within a parsed document")

        for section in self.sections:
            if section.parent_id is not None and section.parent_id not in nodes:
                raise ValueError(
                    f"section {section.section_id!r} references unknown parent "
                    f"{section.parent_id!r}"
                )
            if section.parent_id == section.section_id:
                raise ValueError(f"section {section.section_id!r} cannot parent itself")

            visited = {section.section_id}
            parent_id = section.parent_id
            while parent_id is not None:
                if parent_id in visited:
                    raise ValueError("section hierarchy must not contain cycles")
                visited.add(parent_id)
                parent_id = nodes[parent_id].parent_id

        return self


class ChunkDraft(ContractModel):
    """A deterministic chunk candidate before embedding."""

    chunk_id: Identifier
    section_id: Identifier
    raw_content: NonEmptyText
    context_prefix: str = ""
    embedding_text: NonEmptyText
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    chunk_hash: SHA256


class ChunkIdentity(ContractModel):
    """The minimum identity needed to compare an active chunk with a draft."""

    chunk_id: Identifier
    chunk_hash: SHA256


class DocumentVersionScope(ContractModel):
    """Document and version boundary for a delta-planning task."""

    source_uri: Identifier
    base_version_id: Identifier | None = None
    target_version_id: Identifier | None = None
    doc_hash: SHA256


class DeltaPlan(ContractModel):
    """The read-only plan produced before any embedding or persistence work."""

    document: DocumentVersionScope
    unchanged: list[Identifier] = Field(default_factory=list)
    pending_embed: list[ChunkDraft] = Field(default_factory=list)
    obsolete_ids: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> Self:
        groups = {
            "unchanged": list(self.unchanged),
            "pending_embed": [chunk.chunk_id for chunk in self.pending_embed],
            "obsolete_ids": list(self.obsolete_ids),
        }
        for group_name, identifiers in groups.items():
            if len(identifiers) != len(set(identifiers)):
                raise ValueError(f"{group_name} must not contain duplicate chunk IDs")

        group_sets = [set(identifiers) for identifiers in groups.values()]
        for index, group_identifiers in enumerate(group_sets):
            for other in group_sets[index + 1 :]:
                if overlap := group_identifiers & other:
                    raise ValueError(
                        f"delta groups must be disjoint; overlapping chunk IDs: {sorted(overlap)}"
                    )
        return self


class EmbeddingRecord(ContractModel):
    """A validated vector response associated with one chunk draft."""

    chunk_id: Identifier
    chunk_hash: SHA256
    model_name: Identifier
    dimension: int = Field(gt=0)
    vector: list[float]

    @model_validator(mode="after")
    def _validate_vector(self) -> Self:
        if len(self.vector) != self.dimension:
            raise ValueError(
                f"vector length {len(self.vector)} does not match dimension {self.dimension}"
            )
        if not all(math.isfinite(value) for value in self.vector):
            raise ValueError("vector values must all be finite")
        return self


class ReadyChunk(ContractModel):
    """A chunk draft and its verified embedding, ready for publication."""

    draft: ChunkDraft
    embedding: EmbeddingRecord

    @model_validator(mode="after")
    def _validate_embedding_identity(self) -> Self:
        if self.draft.chunk_id != self.embedding.chunk_id:
            raise ValueError("embedding chunk_id must match the draft chunk_id")
        if self.draft.chunk_hash != self.embedding.chunk_hash:
            raise ValueError("embedding chunk_hash must match the draft chunk_hash")
        return self


class ActiveVersion(ContractModel):
    """The active persisted version used as the baseline for a later ingestion."""

    source_uri: Identifier
    version_id: Identifier
    doc_hash: SHA256
    chunks: list[ChunkIdentity] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_chunk_ids(self) -> Self:
        identifiers = [chunk.chunk_id for chunk in self.chunks]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("active version must not contain duplicate chunk IDs")
        return self


class VersionPublication(ContractModel):
    """Everything a repository needs to atomically publish one document version."""

    document: ParsedDocument
    version_id: Identifier
    base_version_id: Identifier | None = None
    doc_hash: SHA256
    ready_chunks: list[ReadyChunk] = Field(default_factory=list)
    unchanged_ids: list[Identifier] = Field(default_factory=list)
    obsolete_ids: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_publication(self) -> Self:
        section_ids = {section.section_id for section in self.document.sections}
        chunk_ids = [ready_chunk.draft.chunk_id for ready_chunk in self.ready_chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("ready_chunks must not contain duplicate chunk IDs")
        if len(self.unchanged_ids) != len(set(self.unchanged_ids)):
            raise ValueError("unchanged_ids must not contain duplicate chunk IDs")
        if len(self.obsolete_ids) != len(set(self.obsolete_ids)):
            raise ValueError("obsolete_ids must not contain duplicate chunk IDs")
        if (self.unchanged_ids or self.obsolete_ids) and self.base_version_id is None:
            raise ValueError("base_version_id is required when carrying or obsoleting chunks")

        groups = [set(chunk_ids), set(self.unchanged_ids), set(self.obsolete_ids)]
        for index, identifiers in enumerate(groups):
            for other in groups[index + 1 :]:
                if overlap := identifiers & other:
                    raise ValueError(
                        "publication groups must be disjoint; "
                        f"overlapping chunk IDs: {sorted(overlap)}"
                    )

        for ready_chunk in self.ready_chunks:
            if ready_chunk.draft.section_id not in section_ids:
                raise ValueError(
                    f"chunk {ready_chunk.draft.chunk_id!r} references unknown section "
                    f"{ready_chunk.draft.section_id!r}"
                )
        return self


class GoldenCase(ContractModel):
    """One retrieval evaluation row stored in ``eval/golden.jsonl``."""

    case_id: Identifier
    question: NonEmptyText
    expected_chunk_ids: list[Identifier] = Field(default_factory=list)
    expected_section_ids: list[Identifier] = Field(default_factory=list)
    metadata_filters: dict[str, JsonValue] = Field(default_factory=dict)
    dataset_version: Identifier
    notes: str = ""

    @model_validator(mode="after")
    def _validate_expectations(self) -> Self:
        if not self.expected_chunk_ids and not self.expected_section_ids:
            raise ValueError("a golden case must expect at least one chunk or section")
        if len(self.expected_chunk_ids) != len(set(self.expected_chunk_ids)):
            raise ValueError("expected_chunk_ids must not contain duplicates")
        if len(self.expected_section_ids) != len(set(self.expected_section_ids)):
            raise ValueError("expected_section_ids must not contain duplicates")
        return self
