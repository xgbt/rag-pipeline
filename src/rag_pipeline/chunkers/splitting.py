"""M2 文本与表格的纯切分原语：块识别、递归下切、重叠打包与表格按行拆分。

本模块不依赖 ``ParsedDocument`` 契约，只处理字符串与 Token 预算，
便于单独理解和测试；章节遍历、上下文前缀、指纹与 metadata 由 ``chunker`` 负责。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rag_pipeline.chunkers.sections import update_fence
from rag_pipeline.strategies import TokenCounter

_TABLE_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|\n+|(?<=\.)\s+")
_OVERLAP_PUNCT_BOUNDARY_RE = re.compile(r"[。！？!?；;，,、：:]\s*|\n+")
_OVERLAP_SPACE_BOUNDARY_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Block:
    """章节正文中的一个内容块：普通文本段落或完整 Markdown 管道表。"""

    kind: Literal["text", "table"]
    text: str


def is_table_separator(line: str) -> bool:
    """判断一行是否为 Markdown 管道表的分隔行（如 ``| --- | --- |``）。"""
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return False
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    return bool(cells) and all(_TABLE_SEPARATOR_CELL_RE.match(cell) for cell in cells)


def split_blocks(content: str) -> list[Block]:
    """把章节正文拆成文本块与表格块；围栏代码块内的内容不参与表格识别。"""
    blocks: list[Block] = []
    paragraph: list[str] = []
    fence: str | None = None

    def flush_paragraph() -> None:
        if paragraph:
            text = "\n".join(paragraph).strip()
            if text:
                blocks.append(Block("text", text))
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
        # 仅当表头下一行是分隔行时才认定为表格，避免把普通竖线文本误判为表格。
        if (
            fence is None
            and line.strip().startswith("|")
            and index + 1 < len(lines)
            and is_table_separator(lines[index + 1])
        ):
            flush_paragraph()
            table_lines = [line]
            index += 1
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            blocks.append(Block("table", "\n".join(table_lines)))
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
    """按中英文句末标点与换行切分句子。"""
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def hard_split(text: str, counter: TokenCounter, budget: int) -> list[str]:
    """按 Token 预算二分查找最长前缀硬切，作为段落与句子仍超限时的兜底。"""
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


def split_units(text: str, counter: TokenCounter, budget: int) -> list[str]:
    """段落 -> 句子 -> 硬切，产出每个都不超过预算的最小切分单元。"""
    if counter.count(text) <= budget:
        return [text]
    units: list[str] = []
    for sentence in _split_sentences(text):
        if counter.count(sentence) <= budget:
            units.append(sentence)
        else:
            units.extend(hard_split(sentence, counter, budget))
    return units


def _prefer_overlap_boundary(candidate: str) -> str:
    """优先从句末/分句或空白边界开始重叠，避免下一块从词句中间截断。"""
    for pattern in (_OVERLAP_PUNCT_BOUNDARY_RE, _OVERLAP_SPACE_BOUNDARY_RE):
        for match in pattern.finditer(candidate):
            suffix = candidate[match.end() :].strip()
            if suffix:
                return suffix
    return candidate.strip()


def tail_for_overlap(text: str, counter: TokenCounter, overlap_tokens: int) -> str:
    """二分找出不超过重叠预算的最长尾部文本，并尽量对齐自然边界。

    先找到预算内最长的字符后缀；若该后缀从句子/词中间开始，则向后收缩到
    首个句末、分句或空白边界之后。找不到可用边界时保留原后缀，保证重叠预算
    仍被充分利用且不会丢失内容。
    """
    if overlap_tokens <= 0 or not text:
        return ""
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if counter.count(text[len(text) - middle :]) <= overlap_tokens:
            low = middle
        else:
            high = middle - 1
    if low == 0:
        return ""
    return _prefer_overlap_boundary(text[len(text) - low :])


def pack_units(
    units: Sequence[str],
    counter: TokenCounter,
    budget: int,
    overlap_tokens: int,
) -> list[str]:
    """贪心打包同章节内的文本单元，相邻块携带上一块尾部作为重叠。"""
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
            # 重叠占满预算时去掉重叠重试；单元本身不超过预算，必然能推进。
            overlap = ""
            continue
        chunk_text = "\n\n".join(parts)
        chunks.append(chunk_text)
        overlap = tail_for_overlap(chunk_text, counter, overlap_tokens)
    return chunks


def split_table(
    table_text: str,
    counter: TokenCounter,
    budget: int,
) -> tuple[list[str], bool]:
    """整表保持独立；超过预算时按行切分并在每块重复表头。

    返回 ``(切分后的块列表, 是否发生拆分)``，调用方据此追加 ``chunk_table_split`` 告警。
    """
    if counter.count(table_text) <= budget:
        return [table_text], False
    lines = table_text.split("\n")
    header = "\n".join(lines[:2])
    rows = lines[2:]
    if not rows or counter.count(header) >= budget:
        return hard_split(table_text, counter, budget), True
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
            groups.extend([piece] for piece in hard_split(row, counter, row_budget))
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
