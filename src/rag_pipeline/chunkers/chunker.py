"""M2 层级切片：按章节树组织切片、表格保护、上下文前缀与切片指纹。

纯文本/表格切分算法位于 ``splitting``，章节树构建位于 ``sections``；
本模块负责遍历章节、管理切片序号与重叠边界，并产出 ``ChunkDraft`` 契约。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import JsonValue

from rag_pipeline.chunkers.sections import build_sections
from rag_pipeline.chunkers.splitting import (
    pack_units,
    split_blocks,
    split_table,
    split_units,
)
from rag_pipeline.chunkers.tokens import HeuristicTokenCounter
from rag_pipeline.fingerprints import (
    DEFAULT_EMBEDDING_SIGNATURE,
    ChunkingSignature,
    EmbeddingSignature,
    compute_chunk_hash,
)
from rag_pipeline.schema import ChunkDraft, ParsedDocument, ParseWarning, SectionNode
from rag_pipeline.strategies import MetadataExtractor, TokenCounter


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    """切片参数；默认值对应 M2 基线（500 Token 上限、15% 块内重叠）。"""

    max_tokens: int = 500
    overlap_ratio: float = 0.15

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0.0 <= self.overlap_ratio < 1.0:
            raise ValueError("overlap_ratio must be within [0, 1)")

    def fingerprint(self, tokenizer_signature: str) -> ChunkingSignature:
        """生成用于 doc_hash 的不可变切片参数身份。"""
        return ChunkingSignature(
            max_tokens=self.max_tokens,
            overlap_ratio=self.overlap_ratio,
            tokenizer_signature=tokenizer_signature,
        )


@dataclass(frozen=True, slots=True)
class ChunkOutcome:
    """切片结果：已填充 sections 与切片告警的文档，以及切片草稿元组。"""

    document: ParsedDocument
    chunks: tuple[ChunkDraft, ...]


def _heading_path(section: SectionNode, nodes: dict[str, SectionNode]) -> list[str]:
    """沿 parent_id 向上回溯，返回从最浅层到当前节点的标题路径。"""
    titles: list[str] = []
    current: SectionNode | None = section
    while current is not None:
        if current.title:
            titles.append(current.title)
        current = nodes.get(current.parent_id) if current.parent_id else None
    titles.reverse()
    return titles


def _context_prefix(title: str, path: Sequence[str]) -> str:
    """生成 ``[文档标题 > H1 > H2]`` 形式的上下文前缀，相邻重复标题只保留一次。"""
    segments: list[str] = []
    for raw in (title, *path):
        segment = raw.strip()
        if segment and (not segments or segments[-1] != segment):
            segments.append(segment)
    return f"[{' > '.join(segments)}]" if segments else ""


def _chunk_id(source_uri: str, section_id: str, raw_content: str, occurrence: int) -> str:
    """按来源、章节、原始内容与同内容出现序号生成内容寻址 chunk_id。"""
    seed = f"{source_uri}\n{section_id}\n{raw_content}\n{occurrence}"
    return f"chk-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"


class HierarchicalChunker:
    """按章节树切片：章节内递归下切、块内重叠、表格独立成块并附上下文前缀。"""

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        config: ChunkConfig | None = None,
        metadata_extractor: MetadataExtractor | None = None,
        embedding_signature: EmbeddingSignature | None = None,
    ) -> None:
        self._counter = token_counter or HeuristicTokenCounter()
        self._config = config or ChunkConfig()
        self._metadata_extractor = metadata_extractor
        self._embedding_signature = embedding_signature or DEFAULT_EMBEDDING_SIGNATURE

    def chunk(self, document: ParsedDocument) -> Sequence[ChunkDraft]:
        """满足 ``Chunker`` Protocol：只返回切片列表。"""
        return self.chunk_document(document).chunks

    def chunk_document(self, document: ParsedDocument) -> ChunkOutcome:
        """构建章节树并逐章节切片，返回填充了 sections 与告警的文档。"""
        if not document.sections:
            document = build_sections(document)
        nodes = {section.section_id: section for section in document.sections}
        chunks: list[ChunkDraft] = []
        warnings: list[ParseWarning] = []
        # occurrence 用于同章节内完全相同内容的消歧，保证 chunk_id 稳定且不重复。
        occurrences: dict[tuple[str, str], int] = {}
        for section in document.sections:
            prefix = _context_prefix(document.title, _heading_path(section, nodes))
            section_chunks, section_warnings = self._chunk_section(
                document, section, prefix, occurrences
            )
            chunks.extend(section_chunks)
            warnings.extend(section_warnings)
        if warnings:
            document = document.model_copy(update={"warnings": [*document.warnings, *warnings]})
        return ChunkOutcome(document=document, chunks=tuple(chunks))

    def _chunk_section(
        self,
        document: ParsedDocument,
        section: SectionNode,
        prefix: str,
        occurrences: dict[tuple[str, str], int],
    ) -> tuple[list[ChunkDraft], list[ParseWarning]]:
        """对单个章节切片：表格独立成块，文本单元按 Token 预算打包。"""
        blocks = split_blocks(section.content)
        if not blocks:
            return [], []
        # 前缀会计入 embedding_text 的总预算，因此正文预算需先扣除前缀与换行。
        budget = max(1, self._config.max_tokens - self._counter.count(f"{prefix}\n"))
        overlap_tokens = int(budget * self._config.overlap_ratio)
        drafts: list[ChunkDraft] = []
        warnings: list[ParseWarning] = []
        units: list[str] = []
        chunk_index = 0

        def emit(raw_content: str, *, standalone: bool, table_split: bool = False) -> None:
            """将一段原始内容构建为 ChunkDraft，并递增当前章节内的块索引。"""
            nonlocal chunk_index
            metadata: dict[str, JsonValue] = {
                "chunk_index": chunk_index,
                "is_standalone": standalone,
            }
            if table_split:
                metadata["table_split"] = True
            drafts.append(
                self._build_chunk(document, section, raw_content, prefix, metadata, occurrences)
            )
            chunk_index += 1

        def flush_units() -> None:
            """将当前累积的文本单元按预算打包为块，并清空累积列表。"""
            nonlocal units
            if not units:
                return
            # 重叠只在同一 Section 内连续文本块之间生效；表格边界会先 flush 再独立成块。
            for raw_content in pack_units(units, self._counter, budget, overlap_tokens):
                emit(raw_content, standalone=False)
            units = []

        for block in blocks:
            if block.kind == "table":
                flush_units()
                table_chunks, table_split = split_table(block.text, self._counter, budget)
                for raw_content in table_chunks:
                    emit(raw_content, standalone=True, table_split=table_split)
                if table_split:
                    warnings.append(
                        ParseWarning(
                            code="chunk_table_split",
                            message="表格超过 Token 上限，已按行切分并在每块重复表头",
                            metadata={
                                "section_id": section.section_id,
                                "chunks": len(table_chunks),
                            },
                        )
                    )
            else:
                units.extend(split_units(block.text, self._counter, budget))
        flush_units()
        return drafts, warnings

    def _build_chunk(
        self,
        document: ParsedDocument,
        section: SectionNode,
        raw_content: str,
        prefix: str,
        metadata: dict[str, JsonValue],
        occurrences: dict[tuple[str, str], int],
    ) -> ChunkDraft:
        """构造单个切片草稿，并在合并领域标签后重新计算 chunk_hash。"""
        embedding_text = f"{prefix}\n{raw_content}" if prefix else raw_content
        key = (section.section_id, raw_content)
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1
        chunk_id = _chunk_id(document.source_uri, section.section_id, raw_content, occurrence)
        enriched_metadata: dict[str, JsonValue] = {
            **metadata,
            "token_count": self._counter.count(embedding_text),
        }

        def build(final_metadata: dict[str, JsonValue]) -> ChunkDraft:
            return ChunkDraft(
                chunk_id=chunk_id,
                section_id=section.section_id,
                raw_content=raw_content,
                context_prefix=prefix,
                embedding_text=embedding_text,
                metadata=final_metadata,
                chunk_hash=compute_chunk_hash(
                    embedding_text,
                    final_metadata,
                    self._embedding_signature,
                ),
            )

        draft = build(enriched_metadata)
        if self._metadata_extractor is None:
            return draft
        tags = self._metadata_extractor.extract(document, draft)
        if not tags:
            return draft
        # 标签参与 metadata 与 chunk_hash：词典版本变化会触发重新向量化。
        return build({**enriched_metadata, **tags})
