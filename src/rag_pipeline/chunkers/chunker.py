"""M2 层级切片：章节内递归下切、块内重叠、表格保护与上下文前缀。"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue

from rag_pipeline.chunkers.sections import build_sections, update_fence
from rag_pipeline.chunkers.tokens import HeuristicTokenCounter
from rag_pipeline.fingerprints import (
    DEFAULT_EMBEDDING_SIGNATURE,
    ChunkingSignature,
    EmbeddingSignature,
    compute_chunk_hash,
)
from rag_pipeline.schema import ChunkDraft, ParsedDocument, ParseWarning, SectionNode
from rag_pipeline.strategies.base import MetadataExtractor, TokenCounter

_TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|\n+|(?<=\.)\s+")


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    """切片参数；默认值对应 ROADMAP M2（500 Token 上限、15% 块内重叠）。"""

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
    """切片结果：填充 sections 并附带表格拆分告警的文档与切片列表。"""

    document: ParsedDocument
    chunks: tuple[ChunkDraft, ...]


@dataclass(frozen=True, slots=True)
class _Block:
    kind: Literal["text", "table"]
    text: str


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return False
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    return bool(cells) and all(_TABLE_SEPARATOR_CELL_RE.match(cell) for cell in cells)


def _split_blocks(content: str) -> list[_Block]:
    """把章节正文拆成段落块与表格块，围栏代码块内的内容不参与表格识别。"""
    blocks: list[_Block] = []
    paragraph: list[str] = []
    fence: str | None = None

    def flush_paragraph() -> None:
        if paragraph:
            text = "\n".join(paragraph).strip()
            if text:
                blocks.append(_Block("text", text))
            paragraph.clear()

    lines = content.split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        fence, is_fence = update_fence(fence, line)
        if is_fence:
            paragraph.append(line)
            index += 1
            continue
        if (
            fence is None
            and line.strip().startswith("|")
            and index + 1 < len(lines)
            and _is_table_separator(lines[index + 1])
        ):
            flush_paragraph()
            table_lines = [line]
            index += 1
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            blocks.append(_Block("table", "\n".join(table_lines)))
            continue
        if fence is None and not line.strip():
            flush_paragraph()
            index += 1
            continue
        paragraph.append(line)
        index += 1
    flush_paragraph()
    return blocks


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _hard_split(text: str, counter: TokenCounter, budget: int) -> list[str]:
    """按 Token 预算二分硬切，作为段落与句子仍超限时的兜底。"""
    pieces: list[str] = []
    start = 0
    while start < len(text):
        low, high = 1, len(text) - start
        while low < high:
            middle = (low + high + 1) // 2
            if counter.count(text[start : start + middle]) <= budget:
                low = middle
            else:
                high = middle - 1
        piece = text[start : start + low].strip()
        if piece:
            pieces.append(piece)
        start += low
    return pieces


def _split_units(text: str, counter: TokenCounter, budget: int) -> list[str]:
    """段落 -> 句子 -> 硬切，产出不超过预算的最小切分单元。"""
    if counter.count(text) <= budget:
        return [text]
    units: list[str] = []
    for sentence in _split_sentences(text):
        if counter.count(sentence) <= budget:
            units.append(sentence)
        else:
            units.extend(_hard_split(sentence, counter, budget))
    return units


def _tail_for_overlap(text: str, counter: TokenCounter, overlap_tokens: int) -> str:
    if overlap_tokens <= 0 or not text:
        return ""
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if counter.count(text[len(text) - middle :]) <= overlap_tokens:
            low = middle
        else:
            high = middle - 1
    return text[len(text) - low :].strip() if low else ""


def _pack_units(
    units: Sequence[str],
    counter: TokenCounter,
    budget: int,
    overlap_tokens: int,
) -> list[str]:
    """贪心打包同章节内的文本块，相邻块携带上一块尾部作为重叠。"""
    chunks: list[str] = []
    overlap = ""
    separator_tokens = counter.count("\n\n")
    index = 0
    while index < len(units):
        parts: list[str] = [overlap] if overlap else []
        tokens = counter.count(overlap)
        start_index = index
        while index < len(units):
            unit = units[index]
            extra = counter.count(unit) + (separator_tokens if parts else 0)
            if tokens + extra > budget:
                break
            parts.append(unit)
            tokens += extra
            index += 1
        if index == start_index:
            # 重叠占满预算时去掉重叠重试，单元本身不超过预算，必然能推进
            overlap = ""
            continue
        chunk_text = "\n\n".join(parts)
        chunks.append(chunk_text)
        overlap = _tail_for_overlap(chunk_text, counter, overlap_tokens)
    return chunks


def _split_table(
    table_text: str,
    counter: TokenCounter,
    budget: int,
) -> tuple[list[str], bool]:
    """整表不拆；超过预算时按行切分并在每块重复表头。"""
    if counter.count(table_text) <= budget:
        return [table_text], False
    lines = table_text.split("\n")
    header = "\n".join(lines[:2])
    rows = lines[2:]
    if not rows or counter.count(header) >= budget:
        return _hard_split(table_text, counter, budget), True
    row_budget = max(1, budget - counter.count(header) - 1)
    groups: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for row in rows:
        row_tokens = counter.count(row) + 1
        if row_tokens > row_budget:
            if current:
                groups.append(current)
                current = []
                current_tokens = 0
            groups.extend([piece] for piece in _hard_split(row, counter, row_budget))
            continue
        if current and current_tokens + row_tokens > row_budget:
            groups.append(current)
            current = []
            current_tokens = 0
        current.append(row)
        current_tokens += row_tokens
    if current:
        groups.append(current)
    return [f"{header}\n" + "\n".join(group) for group in groups], True


def _heading_path(section: SectionNode, nodes: dict[str, SectionNode]) -> list[str]:
    titles: list[str] = []
    current: SectionNode | None = section
    while current is not None:
        if current.title:
            titles.append(current.title)
        current = nodes.get(current.parent_id) if current.parent_id else None
    titles.reverse()
    return titles


def _context_prefix(title: str, path: Sequence[str]) -> str:
    """根据文档标题与章节路径生成去重后的上下文前缀。"""
    segments: list[str] = []
    for raw in (title, *path):
        segment = raw.strip()
        if segment and (not segments or segments[-1] != segment):
            segments.append(segment)
    return f"[{' > '.join(segments)}]" if segments else ""


def _chunk_id(source_uri: str, section_id: str, raw_content: str, occurrence: int) -> str:
    """根据来源、章节、原始内容及出现次数生成内容寻址的块 ID。"""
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
        return self.chunk_document(document).chunks

    def chunk_document(self, document: ParsedDocument) -> ChunkOutcome:
        """构建章节树并切片，返回填充了 sections 与解析告警的文档。"""
        if not document.sections:
            document = build_sections(document)
        nodes = {section.section_id: section for section in document.sections}
        chunks: list[ChunkDraft] = []
        warnings: list[ParseWarning] = []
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
        blocks = _split_blocks(section.content)
        if not blocks:
            return [], []
        budget = max(1, self._config.max_tokens - self._counter.count(f"{prefix}\n"))
        overlap_tokens = int(budget * self._config.overlap_ratio)
        drafts: list[ChunkDraft] = []
        warnings: list[ParseWarning] = []
        units: list[str] = []
        chunk_index = 0

        def emit(raw_content: str, *, standalone: bool, table_split: bool = False) -> None:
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
            nonlocal units
            if not units:
                return
            for raw_content in _pack_units(units, self._counter, budget, overlap_tokens):
                emit(raw_content, standalone=False)
            units = []

        for block in blocks:
            if block.kind == "table":
                flush_units()
                table_chunks, table_split = _split_table(block.text, self._counter, budget)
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
                units.extend(_split_units(block.text, self._counter, budget))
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
        embedding_text = f"{prefix}\n{raw_content}" if prefix else raw_content
        key = (section.section_id, raw_content)
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1
        chunk_id = _chunk_id(document.source_uri, section.section_id, raw_content, occurrence)

        def make_draft(meta: dict[str, JsonValue]) -> ChunkDraft:
            return ChunkDraft(
                chunk_id=chunk_id,
                section_id=section.section_id,
                raw_content=raw_content,
                context_prefix=prefix,
                embedding_text=embedding_text,
                metadata=meta,
                chunk_hash=compute_chunk_hash(
                    embedding_text,
                    meta,
                    self._embedding_signature,
                ),
            )

        enriched: dict[str, JsonValue] = {
            **metadata,
            "token_count": self._counter.count(embedding_text),
        }
        draft = make_draft(enriched)
        if self._metadata_extractor is not None:
            tags = self._metadata_extractor.extract(document, draft)
            if tags:
                draft = make_draft({**enriched, **tags})
        return draft
