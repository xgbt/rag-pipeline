"""领域版本化契约与纯数据值对象（schema 0.1.0）。"""

from __future__ import annotations

import base64
import binascii
import math
from dataclasses import dataclass, field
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
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
MetricScore = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class ContractModel(BaseModel):
    """不可变、带版本且 JSON 安全的边界契约基类。"""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        str_strip_whitespace=True,
        validate_default=True,
    )

    schema_version: SchemaVersion = SCHEMA_VERSION


def _validate_chunk_groups(
    groups: dict[str, list[str]],
    *,
    disjoint_prefix: str,
) -> None:
    """校验切片 ID 分组内唯一且组间互不相交，供 DeltaPlan 与 VersionPublication 复用。"""
    for group_name, identifiers in groups.items():
        if len(identifiers) != len(set(identifiers)):
            raise ValueError(f"{group_name} must not contain duplicate chunk IDs")

    group_sets = [set(identifiers) for identifiers in groups.values()]
    for index, group_identifiers in enumerate(group_sets):
        for other in group_sets[index + 1 :]:
            if overlap := group_identifiers & other:
                raise ValueError(
                    f"{disjoint_prefix} groups must be disjoint; "
                    f"overlapping chunk IDs: {sorted(overlap)}"
                )


class Doc(ContractModel):
    """提供给解析器的原始输入文档。

    ``raw_content`` 在 Python 中使用 bytes，在 JSON 中使用 base64 文本，
    使二进制格式可以无损跨进程传输。
    """

    source_uri: Identifier
    title: str = ""
    media_type: Identifier = "text/plain"
    raw_content: bytes
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("raw_content", mode="before")
    @classmethod
    def _decode_raw_content(cls, value: object) -> object:
        """JSON 传输层把 base64 原文还原为 bytes。"""
        if not isinstance(value, str):
            return value

        try:
            return base64.b64decode(value.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error) as exc:
            raise ValueError("raw_content must be valid base64 text in JSON") from exc

    @field_serializer("raw_content", when_used="json")
    def _encode_raw_content(self, value: bytes) -> str:
        """JSON 序列化时把 bytes 编码为 base64 文本。"""
        return base64.b64encode(value).decode("ascii")


class PageMapping(ContractModel):
    """把规范化 Markdown 的字符区间映射到源文档页码。"""

    markdown_start: int = Field(ge=0)
    markdown_end: int = Field(ge=0)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_ranges(self) -> Self:
        """区间上下界必须单调不减。"""
        if self.markdown_end < self.markdown_start:
            raise ValueError("markdown_end must be greater than or equal to markdown_start")
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


class ParserInfo(ContractModel):
    """标识文档实际使用的解析路径。"""

    name: Identifier
    version: Identifier | None = None
    route: Identifier
    fallback_reason: NonEmptyText | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class ParseWarning(ContractModel):
    """解析阶段的非致命发现，调用方需要保留或显式呈现。"""

    code: Identifier
    message: NonEmptyText
    page: int | None = Field(default=None, ge=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class SectionNode(ContractModel):
    """解析文档章节层级中的稳定节点。"""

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
        """页码起止必须成对出现且 end >= start。"""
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
    """所有文件格式共享的规范化解析输出。"""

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
        """校验 section_id 唯一、父节点存在且层级无环。"""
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
    """向量化之前的确定性切片候选。"""

    chunk_id: Identifier
    section_id: Identifier
    raw_content: NonEmptyText
    context_prefix: str = ""
    embedding_text: NonEmptyText
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    chunk_hash: SHA256


class ChunkIdentity(ContractModel):
    """比较生效切片与草稿切片所需的最小身份信息。"""

    chunk_id: Identifier
    chunk_hash: SHA256


class DocumentVersionScope(ContractModel):
    """增量计划任务对应的文档与版本边界。"""

    source_uri: Identifier
    base_version_id: Identifier | None = None
    target_version_id: Identifier | None = None
    doc_hash: SHA256


class DeltaPlan(ContractModel):
    """在向量化与持久化之前生成的只读增量计划。"""

    document: DocumentVersionScope
    unchanged: list[Identifier] = Field(default_factory=list)
    pending_embed: list[ChunkDraft] = Field(default_factory=list)
    obsolete_ids: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> Self:
        """三类切片分组必须各自唯一且互不相交，保证 Diff 覆盖无歧义。"""
        _validate_chunk_groups(
            {
                "unchanged": list(self.unchanged),
                "pending_embed": [chunk.chunk_id for chunk in self.pending_embed],
                "obsolete_ids": list(self.obsolete_ids),
            },
            disjoint_prefix="delta",
        )
        return self


class EmbeddingRecord(ContractModel):
    """与单个切片草稿关联且已校验的向量结果。"""

    chunk_id: Identifier
    chunk_hash: SHA256
    model_name: Identifier
    dimension: int = Field(gt=0)
    vector: list[float]

    @model_validator(mode="after")
    def _validate_vector(self) -> Self:
        """向量长度必须等于声明维度且所有分量为有限数值。"""
        if len(self.vector) != self.dimension:
            raise ValueError(
                f"vector length {len(self.vector)} does not match dimension {self.dimension}"
            )
        if not all(math.isfinite(value) for value in self.vector):
            raise ValueError("vector values must all be finite")
        return self


class ReadyChunk(ContractModel):
    """切片草稿及其已校验向量，可进入发布阶段。"""

    draft: ChunkDraft
    embedding: EmbeddingRecord

    @model_validator(mode="after")
    def _validate_embedding_identity(self) -> Self:
        """向量记录必须与所属切片草稿的 chunk_id 和 chunk_hash 一致。"""
        if self.draft.chunk_id != self.embedding.chunk_id:
            raise ValueError("embedding chunk_id must match the draft chunk_id")
        if self.draft.chunk_hash != self.embedding.chunk_hash:
            raise ValueError("embedding chunk_hash must match the draft chunk_hash")
        return self


class ActiveVersion(ContractModel):
    """已持久化的生效版本，用作后续增量摄取的基线。"""

    source_uri: Identifier
    version_id: Identifier
    doc_hash: SHA256
    chunks: list[ChunkIdentity] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_chunk_ids(self) -> Self:
        """生效版本内 chunk_id 必须唯一。"""
        identifiers = [chunk.chunk_id for chunk in self.chunks]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("active version must not contain duplicate chunk IDs")
        return self


class VersionPublication(ContractModel):
    """仓库原子发布单个文档版本所需的全部信息。"""

    document: ParsedDocument
    version_id: Identifier
    base_version_id: Identifier | None = None
    doc_hash: SHA256
    ready_chunks: list[ReadyChunk] = Field(default_factory=list)
    unchanged_ids: list[Identifier] = Field(default_factory=list)
    obsolete_ids: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_publication(self) -> Self:
        """校验发布分组唯一且互斥、复用/淘汰切片必须有基线、新切片归属已知章节。"""
        section_ids = {section.section_id for section in self.document.sections}
        if (self.unchanged_ids or self.obsolete_ids) and self.base_version_id is None:
            raise ValueError("base_version_id is required when carrying or obsoleting chunks")
        _validate_chunk_groups(
            {
                "ready_chunks": [ready_chunk.draft.chunk_id for ready_chunk in self.ready_chunks],
                "unchanged_ids": list(self.unchanged_ids),
                "obsolete_ids": list(self.obsolete_ids),
            },
            disjoint_prefix="publication",
        )

        for ready_chunk in self.ready_chunks:
            if ready_chunk.draft.section_id not in section_ids:
                raise ValueError(
                    f"chunk {ready_chunk.draft.chunk_id!r} references unknown section "
                    f"{ready_chunk.draft.section_id!r}"
                )
        return self


class GoldenCase(ContractModel):
    """``eval/golden.jsonl`` 中的一行检索评测用例。"""

    case_id: Identifier
    question: NonEmptyText
    expected_chunk_ids: list[Identifier] = Field(default_factory=list)
    expected_section_ids: list[Identifier] = Field(default_factory=list)
    metadata_filters: dict[str, JsonValue] = Field(default_factory=dict)
    dataset_version: Identifier
    tags: list[Identifier] = Field(default_factory=list)
    question_type: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def _validate_expectations(self) -> Self:
        """每条用例至少期望一个 chunk/section，且期望列表与标签不得重复。"""
        if not self.expected_chunk_ids and not self.expected_section_ids:
            raise ValueError("a golden case must expect at least one chunk or section")
        if len(self.expected_chunk_ids) != len(set(self.expected_chunk_ids)):
            raise ValueError("expected_chunk_ids must not contain duplicates")
        if len(self.expected_section_ids) != len(set(self.expected_section_ids)):
            raise ValueError("expected_section_ids must not contain duplicates")
        if len(self.tags) != len(set(self.tags)):
            raise ValueError("tags must not contain duplicates")
        return self


class SearchHit(ContractModel):
    """混合检索单路查询返回的候选切片。"""

    chunk_id: Identifier
    section_id: Identifier
    source_uri: Identifier
    version_id: Identifier
    raw_content: NonEmptyText
    context_prefix: str = ""
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    score: FiniteFloat


class EvalHit(ContractModel):
    """RRF 融合后进入 Top-K 的切片及其检索阶段信息。"""

    rank: int = Field(ge=1)
    chunk_id: Identifier
    section_id: Identifier
    source_uri: Identifier
    fused_score: FiniteFloat
    vector_rank: int | None = Field(default=None, ge=1)
    vector_score: FiniteFloat | None = None
    keyword_rank: int | None = Field(default=None, ge=1)
    keyword_score: FiniteFloat | None = None
    relevant: bool
    content_excerpt: str = ""


class EvalCaseResult(ContractModel):
    """单条评测用例的指标与 Top-K 命中详情。"""

    case_id: Identifier
    question: NonEmptyText
    expected_chunk_ids: list[Identifier] = Field(default_factory=list)
    expected_section_ids: list[Identifier] = Field(default_factory=list)
    metadata_filters: dict[str, JsonValue] = Field(default_factory=dict)
    dataset_version: Identifier
    tags: list[Identifier] = Field(default_factory=list)
    question_type: str = ""
    recall_at_k: MetricScore
    reciprocal_rank: MetricScore
    relevant_rank: int | None = Field(default=None, ge=1)
    latency_ms: FiniteFloat = Field(ge=0.0)
    hits: list[EvalHit] = Field(default_factory=list)


class EvalGroupMetrics(ContractModel):
    """按标签或题型切片的聚合指标。"""

    case_count: int = Field(gt=0)
    recall_at_k: MetricScore
    mrr: MetricScore
    avg_latency_ms: FiniteFloat = Field(ge=0.0)


class EvalReport(ContractModel):
    """离线检索评测的结构化报告，包含配置版本、指标、分组与 Bad Case。"""

    code_version: Identifier
    dataset_versions: list[Identifier] = Field(min_length=1)
    case_count: int = Field(gt=0)
    top_k: int = Field(gt=0)
    candidate_limit: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    embedding_model_name: Identifier
    embedding_dimension: int = Field(gt=0)
    embedding_vector_version: Identifier
    chunk_max_tokens: int = Field(gt=0)
    chunk_overlap_ratio: FiniteFloat = Field(ge=0.0, lt=1.0)
    tokenizer_signature: Identifier
    parser_versions: list[str] = Field(default_factory=list)
    recall_at_k: MetricScore
    mrr: MetricScore
    avg_latency_ms: FiniteFloat = Field(ge=0.0)
    p95_latency_ms: FiniteFloat = Field(ge=0.0)
    groups: dict[str, EvalGroupMetrics] = Field(default_factory=dict)
    cases: list[EvalCaseResult] = Field(min_length=1)
    bad_cases: list[EvalCaseResult] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ChunkOutcome:
    """切片结果：已填充 sections 与切片告警的文档，以及切片草稿元组。"""

    document: ParsedDocument
    chunks: tuple[ChunkDraft, ...]


@dataclass(frozen=True, slots=True)
class EmbeddingFailure:
    """单个切片最终失败后的死信记录，不包含原文或密钥。"""

    source_uri: str
    chunk_id: str
    chunk_hash: str
    attempts: int
    error_type: str
    message: str
    retryable: bool
    details: dict[str, JsonValue] = field(default_factory=dict)

    def to_dict(self) -> dict[str, JsonValue]:
        """转换为死信 JSONL 字段；不包含切片正文或密钥。"""
        return {
            "source_uri": self.source_uri,
            "chunk_id": self.chunk_id,
            "chunk_hash": self.chunk_hash,
            "attempts": self.attempts,
            "error_type": self.error_type,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    """一次批量向量化的成功与失败结果。"""

    ready_chunks: tuple[ReadyChunk, ...]
    failures: tuple[EmbeddingFailure, ...]

    @property
    def complete(self) -> bool:
        """只有零失败时，文档才具备进入发布阶段的条件。"""
        return not self.failures
