"""从规范化 Markdown 构建章节树并填充 ``ParsedDocument.sections``。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from rag_pipeline.domain import PageMapping, ParsedDocument, SectionNode

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


@dataclass(frozen=True, slots=True)
class _Heading:
    """扫描到的 ATX 标题及其在 Markdown 中的字符偏移。"""

    level: int
    title: str
    line_start: int
    body_start: int


def update_fence(fence: str | None, line: str) -> tuple[str | None, bool]:
    """根据当前围栏状态判断该行是否为围栏分隔行，并返回更新后的状态。"""
    match = _FENCE_RE.match(line)
    if match is None:
        return fence, False
    marker = match.group(1)[0] * 3
    if fence is None:
        return marker, True
    return (None if fence == marker else fence), True


def _scan_headings(text: str) -> list[_Heading]:
    """扫描 ATX 标题，跳过围栏代码块中的伪标题。"""
    headings: list[_Heading] = []
    offset = 0
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n")
        fence, is_fence = update_fence(fence, content)
        if is_fence:
            offset += len(line)
            continue
        if fence is None and (match := _HEADING_RE.match(content)):
            headings.append(
                _Heading(
                    level=len(match.group(1)),
                    title=match.group(2).strip(),
                    line_start=offset,
                    body_start=offset + len(line),
                )
            )
        offset += len(line)
    return headings


def _trimmed(text: str, start: int, end: int) -> tuple[str, int, int]:
    """去除区间文本首尾空白，并返回修剪后的文本及其在原文中的区间。"""
    segment = text[start:end]
    stripped = segment.strip()
    if not stripped:
        return "", start, start
    left = len(segment) - len(segment.lstrip())
    return stripped, start + left, start + left + len(stripped)


def _page_range(
    mappings: list[PageMapping],
    start: int,
    end: int,
) -> tuple[int | None, int | None]:
    """根据 Markdown 字符区间与页码映射的交集，返回覆盖的起止页码。"""
    if end <= start:
        return None, None
    pages = [item for item in mappings if item.markdown_start < end and item.markdown_end > start]
    if not pages:
        return None, None
    return min(item.page_start for item in pages), max(item.page_end for item in pages)


def build_sections(document: ParsedDocument) -> ParsedDocument:
    """按标题层级构建章节树；``content`` 只保存本节点直属正文，不含子章节。"""
    text = document.normalized_markdown
    headings = _scan_headings(text)
    nodes: list[SectionNode] = []
    occurrences: dict[tuple[str | None, str | None], int] = {}

    def next_id(parent_id: str | None, title: str | None) -> str:
        """按父节点、标题与同名兄弟序号生成稳定 section_id。"""
        key = (parent_id, title)
        index = occurrences.get(key, 0)
        occurrences[key] = index + 1
        seed = f"{parent_id or document.source_uri}\n{title or ''}\n{index}"
        return f"sec-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"

    root_id = next_id(None, None)
    preamble_end = headings[0].line_start if headings else len(text)
    root_content, root_start, root_end = _trimmed(text, 0, preamble_end)
    root_page_start, root_page_end = _page_range(document.page_mappings, root_start, root_end)
    nodes.append(
        SectionNode(
            section_id=root_id,
            level=0,
            order=0,
            content=root_content,
            page_start=root_page_start,
            page_end=root_page_end,
        )
    )

    stack: list[tuple[int, str]] = [(0, root_id)]
    for index, heading in enumerate(headings):
        while stack[-1][0] >= heading.level:
            stack.pop()
        parent_id = stack[-1][1]
        section_id = next_id(parent_id, heading.title)
        body_end = headings[index + 1].line_start if index + 1 < len(headings) else len(text)
        content, _, body_span_end = _trimmed(text, heading.body_start, body_end)
        span_end = body_span_end if content else heading.body_start
        page_start, page_end = _page_range(document.page_mappings, heading.line_start, span_end)
        nodes.append(
            SectionNode(
                section_id=section_id,
                parent_id=parent_id,
                level=heading.level,
                order=index + 1,
                title=heading.title,
                content=content,
                page_start=page_start,
                page_end=page_end,
            )
        )
        stack.append((heading.level, section_id))

    return document.model_copy(update={"sections": nodes})
