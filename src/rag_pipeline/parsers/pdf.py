"""M1 PyMuPDF 原生 PDF 解析器：逐页提取正文并把表格还原为 Markdown 管道表。

路由决策由 ``pdf_probe`` 完成；本模块只处理 ``native`` 路径：
- 按版面坐标排序正文行与表格块，移除已被表格覆盖的重复文本行；
- 拼接相邻页边缘延续的跨页表格并去重重复表头；
- 合并单元格按锚点保留内容、覆盖位置留空，并记录近似告警。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import cast

import pymupdf
from pydantic import JsonValue

from rag_pipeline.domain import Doc, ParsedDocument, ParserInfo, ParseWarning
from rag_pipeline.parsers.common import (
    apply_ocr_fallback,
    assemble_page_ranges,
    normalize_line_endings,
    package_version,
    render_markdown_table,
)
from rag_pipeline.parsers.ocr import RapidOCRPDFParser
from rag_pipeline.parsers.pdf_probe import (
    CROSS_PAGE_EDGE_RATIO,
    PDFProbeResult,
    probe_pdf,
)
from rag_pipeline.parsers.pdf_support import (
    extract_pdf_metadata,
    find_page_tables,
    open_pdf,
    resolve_pdf_title,
)
from rag_pipeline.strategies.base import Parser

# 表格还原参数：文本行与表格区域重叠超过该比例即视为表格内容，从纯文本中移除。
TABLE_TEXT_OVERLAP_RATIO = 0.5
# 单行单列的“表格”多为版面误判，不参与结构还原。
TABLE_MIN_ROWS = 2
TABLE_MIN_COLS = 2


@dataclass(frozen=True, slots=True)
class _TableData:
    """表格还原结果：行列文本与版式位置。"""

    rows: tuple[tuple[str, ...], ...]
    top_ratio: float
    bottom_ratio: float
    merged_cells: int


@dataclass(frozen=True, slots=True)
class _TextBlock:
    """版面上的单个正文文本行及其包围盒、所属文本块与字号。"""

    text: str
    top: float
    left: float
    right: float
    bottom: float
    block_index: int
    font_size: float


@dataclass(frozen=True, slots=True)
class _TableBlock:
    """版面上的表格块及其包围盒。"""

    data: _TableData
    top: float
    left: float
    right: float
    bottom: float


type _PageBlock = _TextBlock | _TableBlock


def _normalize_pdf_page_text(text: str) -> str:
    """去除每行首尾空白并压缩多余空行。"""
    normalized = normalize_line_endings(text)
    lines = [line.strip() for line in normalized.split("\n")]
    joined = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", joined)


def _extract_table(
    table: pymupdf.table.Table,
    *,
    page_height: float,
) -> _TableData | None:
    """把 PyMuPDF 表格对象还原为行列文本，并记录合并单元格数量。"""
    try:
        raw_rows = table.extract()
    except Exception:
        return None
    if len(raw_rows) < TABLE_MIN_ROWS or len(raw_rows[0]) < TABLE_MIN_COLS:
        return None
    merged_cells = sum(1 for row in raw_rows for cell in row if cell is None)
    # 合并单元格的覆盖位置为 None，按锚点单元格保留内容、其余列留空。
    rows = tuple(tuple("" if cell is None else cell for cell in row) for row in raw_rows)
    _, y0, _, y1 = (float(value) for value in table.bbox)
    return _TableData(
        rows=rows,
        top_ratio=max(0.0, min(1.0, y0 / page_height)),
        bottom_ratio=max(0.0, min(1.0, y1 / page_height)),
        merged_cells=merged_cells,
    )


def _intersection_area(first: pymupdf.Rect, second: pymupdf.Rect) -> float:
    """计算两个矩形交集面积。"""
    x0 = max(first.x0, second.x0)
    y0 = max(first.y0, second.y0)
    x1 = min(first.x1, second.x1)
    y1 = min(first.y1, second.y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _belongs_to_table(block: pymupdf.Rect, tables: list[pymupdf.Rect]) -> bool:
    """判断文本行是否已被表格结构覆盖，覆盖时才从纯文本中移除。"""
    block_area = (block.x1 - block.x0) * (block.y1 - block.y0)
    if block_area <= 0:
        return False
    return any(
        _intersection_area(block, table_rect) / block_area >= TABLE_TEXT_OVERLAP_RATIO
        for table_rect in tables
    )


def _page_text_blocks(page: pymupdf.Page, tables: list[pymupdf.Rect]) -> list[_TextBlock]:
    """逐行提取非表格文本，并保留 PyMuPDF 文本块序号与字号。"""
    blocks: list[_TextBlock] = []
    for block_index, block in enumerate(page.get_text("dict")["blocks"]):
        if int(block.get("type", 0)) != 0:
            continue
        for line in block.get("lines", []):
            bbox = line["bbox"]
            rect = pymupdf.Rect(bbox)
            if _belongs_to_table(rect, tables):
                continue
            spans = cast(list[dict[str, object]], line.get("spans", []))
            text = "".join(cast(str, span.get("text", "")) for span in spans).strip()
            if not text:
                continue
            font_size = max(
                (float(cast(float, span.get("size", 0.0))) for span in spans),
                default=0.0,
            )
            blocks.append(
                _TextBlock(
                    text=text,
                    top=float(rect.y0),
                    left=float(rect.x0),
                    right=float(rect.x1),
                    bottom=float(rect.y1),
                    block_index=block_index,
                    font_size=font_size,
                )
            )
    return blocks


def _merged_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """合并重叠或相接的一维区间，用于识别版面空白带。"""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def _projection_gaps(
    intervals: list[tuple[float, float]],
    *,
    min_gap: float,
) -> list[tuple[float, float]]:
    """返回投影区间之间宽度不小于 ``min_gap`` 的空白带。"""
    merged = _merged_intervals(intervals)
    return [
        (previous[1], current[0])
        for previous, current in pairwise(merged)
        if current[0] - previous[1] >= min_gap
    ]


def _split_by_gap(
    blocks: list[_PageBlock],
    gap: tuple[float, float],
    *,
    vertical: bool,
) -> tuple[list[_PageBlock], list[_PageBlock]]:
    """按空白带中点切分块集合；空白带内没有块，因此不会拆散单个块。"""
    cut = (gap[0] + gap[1]) / 2.0
    before: list[_PageBlock] = []
    after: list[_PageBlock] = []
    for block in blocks:
        coordinate = block.top if vertical else block.left
        (before if coordinate < cut else after).append(block)
    return before, after


def _order_columns(
    blocks: list[_PageBlock],
    *,
    page_width: float,
) -> list[_PageBlock] | None:
    """尝试按栏间垂直空白恢复双栏阅读顺序；无法可靠分栏时返回 None。"""
    if len(blocks) < 2:
        return None
    min_x_gap = max(10.0, page_width * 0.02)
    x_gaps = _projection_gaps(
        [(block.left, block.right) for block in blocks],
        min_gap=min_x_gap,
    )
    if not x_gaps:
        return None
    widest_gap = max(x_gaps, key=lambda gap: gap[1] - gap[0])

    left_group: list[_PageBlock] = []
    right_group: list[_PageBlock] = []
    spanning: list[_PageBlock] = []
    for block in blocks:
        if block.right <= widest_gap[0]:
            left_group.append(block)
        elif block.left >= widest_gap[1]:
            right_group.append(block)
        else:
            spanning.append(block)
    if not left_group or not right_group:
        return None

    column_top = max(
        min(block.top for block in left_group),
        min(block.top for block in right_group),
    )
    column_bottom = min(
        max(block.bottom for block in left_group),
        max(block.bottom for block in right_group),
    )
    if column_bottom - column_top <= 0:
        return None

    above: list[_PageBlock] = []
    below: list[_PageBlock] = []
    separators: list[_PageBlock] = []
    left_column: list[_PageBlock] = []
    right_column: list[_PageBlock] = []
    for block in blocks:
        if block in spanning:
            if block.bottom <= column_top:
                above.append(block)
            elif block.top >= column_bottom:
                below.append(block)
            else:
                separators.append(block)
        elif block.bottom <= column_top:
            above.append(block)
        elif block.top >= column_bottom:
            below.append(block)
        elif block.top >= column_top and block.bottom <= column_bottom:
            (left_column if block in left_group else right_column).append(block)
        else:
            separators.append(block)
    if not left_column or not right_column:
        return None

    ordered = sorted(above, key=lambda block: (block.top, block.left))
    remaining_left = sorted(left_column, key=lambda block: (block.top, block.left))
    remaining_right = sorted(right_column, key=lambda block: (block.top, block.left))
    for separator in sorted(separators, key=lambda block: (block.top, block.left)):
        left_before = [block for block in remaining_left if block.top < separator.top]
        right_before = [block for block in remaining_right if block.top < separator.top]
        ordered.extend(left_before)
        ordered.extend(right_before)
        ordered.append(separator)
        remaining_left = [block for block in remaining_left if block.top >= separator.top]
        remaining_right = [block for block in remaining_right if block.top >= separator.top]
    ordered.extend(remaining_left)
    ordered.extend(remaining_right)
    ordered.extend(sorted(below, key=lambda block: (block.top, block.left)))
    return ordered


def _order_page_blocks(blocks: list[_PageBlock], *, page_width: float) -> list[_PageBlock]:
    """按 XY-cut 版面投影恢复阅读顺序，避免双栏 PDF 左右栏逐行交错。

    优先识别贯穿页面的栏间垂直空白并划分左右栏，跨栏块作为分隔带；无法可靠
    分栏时再按全页宽水平空白带切分标题/正文/页脚，最后回退到 ``(top, left)``
    的稳定排序。
    """
    if len(blocks) <= 1:
        return list(blocks)
    column_order = _order_columns(blocks, page_width=page_width)
    if column_order is not None:
        return column_order

    text_heights = [block.bottom - block.top for block in blocks if isinstance(block, _TextBlock)]
    reference_height = sorted(text_heights)[len(text_heights) // 2] if text_heights else 1.0
    min_y_gap = max(5.0, reference_height * 0.6)
    y_gaps = _projection_gaps(
        [(block.top, block.bottom) for block in blocks],
        min_gap=min_y_gap,
    )
    if y_gaps:
        widest_y_gap = max(y_gaps, key=lambda gap: gap[1] - gap[0])
        upper, lower = _split_by_gap(blocks, widest_y_gap, vertical=True)
        if upper and lower:
            return _order_page_blocks(upper, page_width=page_width) + _order_page_blocks(
                lower, page_width=page_width
            )

    min_x_gap = max(10.0, page_width * 0.02)
    x_gaps = _projection_gaps(
        [(block.left, block.right) for block in blocks],
        min_gap=min_x_gap,
    )
    if x_gaps:
        widest_x_gap = max(x_gaps, key=lambda gap: gap[1] - gap[0])
        left, right = _split_by_gap(blocks, widest_x_gap, vertical=False)
        if left and right:
            return _order_page_blocks(left, page_width=page_width) + _order_page_blocks(
                right, page_width=page_width
            )

    return sorted(blocks, key=lambda block: (block.top, block.left, block.right, block.bottom))


def _page_blocks(page: pymupdf.Page) -> tuple[list[_PageBlock], int, bool]:
    """还原单页的表格与正文块，返回块列表、合并单元格数量与探测失败标记。"""
    page_rect = page.rect
    page_height = float(page_rect.height)

    table_probe_failed = False
    table_blocks: list[_TableBlock] = []
    table_rects: list[pymupdf.Rect] = []
    try:
        finder = find_page_tables(page)
    except Exception:
        finder = None
        table_probe_failed = True
    if finder is not None:
        for table in finder.tables:
            data = _extract_table(table, page_height=page_height)
            if data is None:
                continue
            rect = pymupdf.Rect(table.bbox)
            table_blocks.append(
                _TableBlock(
                    data=data,
                    top=float(rect.y0),
                    left=float(rect.x0),
                    right=float(rect.x1),
                    bottom=float(rect.y1),
                )
            )
            table_rects.append(rect)

    # 正文行与表格块按版面空白投影恢复阅读顺序，避免双栏 PDF 左右栏逐行交错。
    blocks: list[_PageBlock] = [*_page_text_blocks(page, table_rects), *table_blocks]
    ordered_blocks = _order_page_blocks(blocks, page_width=float(page_rect.width))
    merged_cells = sum(block.data.merged_cells for block in table_blocks)
    return ordered_blocks, merged_cells, table_probe_failed


def _stitch_page_tables(pages: list[tuple[int, list[_PageBlock]]]) -> tuple[int, set[int]]:
    """把相邻页边缘延续的表格拼成一张表，返回拼接次数与被并页页码。"""
    stitched = 0
    absorbed: set[int] = set()
    for (_, previous_blocks), (page_no, current_blocks) in pairwise(pages):
        if not previous_blocks or not current_blocks:
            continue
        tail = previous_blocks[-1]
        head = current_blocks[0]
        if not isinstance(tail, _TableBlock) or not isinstance(head, _TableBlock):
            continue
        if len(tail.data.rows[0]) != len(head.data.rows[0]):
            continue
        if (
            tail.data.bottom_ratio < 1.0 - CROSS_PAGE_EDGE_RATIO
            or head.data.top_ratio > CROSS_PAGE_EDGE_RATIO
        ):
            continue

        # 续页重复了表头时只保留一份，否则续页首行就是数据行。
        repeated_header = head.data.rows[0] == tail.data.rows[0]
        extra_rows = head.data.rows[1:] if repeated_header else head.data.rows
        previous_blocks[-1] = replace(
            tail,
            data=replace(
                tail.data,
                rows=(*tail.data.rows, *extra_rows),
                bottom_ratio=head.data.bottom_ratio,
                merged_cells=tail.data.merged_cells + head.data.merged_cells,
            ),
        )
        current_blocks.pop(0)
        if not current_blocks:
            absorbed.add(page_no)
        stitched += 1
    return stitched, absorbed


def _is_cjk_char(char: str) -> bool:
    """判断字符是否属于常用 CJK 统一表意文字区间。"""
    return "\u4e00" <= char <= "\u9fff"


def _join_text_lines(lines: list[str]) -> str:
    """把同一段落的 PDF 折行合并为连续文本；中文直接拼接，英文补一个空格。"""
    joined = ""
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if not joined:
            joined = line
            continue
        if joined.endswith("-") and len(line) > 1 and line[0].islower() and line[1].islower():
            joined = joined[:-1] + line
        elif (
            (_is_cjk_char(joined[-1]) and _is_cjk_char(line[0]))
            or joined[-1] in "，。！？；：、（）《》【】"
            or line[0] in "，。！？；：、（）《》【】"
        ):
            joined += line
        else:
            joined += " " + line
    return joined


def _should_merge_text_lines(
    previous: _TextBlock,
    current: _TextBlock,
    *,
    reference_height: float,
) -> bool:
    """判断相邻文本行是否属于同一段，避免把标题、分栏或新段落黏在一起。"""
    vertical_gap = current.top - previous.bottom
    max_line_gap = max(4.0, reference_height * 0.5)
    if vertical_gap < -1.0 or vertical_gap > max_line_gap:
        return False
    if previous.block_index == current.block_index:
        return True
    if (
        previous.font_size > 0
        and current.font_size > 0
        and abs(previous.font_size - current.font_size)
        > max(previous.font_size, current.font_size) * 0.15
    ):
        return False
    return abs(current.left - previous.left) <= max(12.0, reference_height)


def _looks_like_heading(block: _TextBlock, *, heading_threshold: float | None) -> bool:
    """按字号与长度保守识别 PDF 章节标题，避免把正文误升为 Markdown 标题。"""
    if heading_threshold is None or block.font_size < heading_threshold:
        return False
    text = block.text.strip()
    if not text or len(text) > 80:
        return False
    if text.endswith(("。", ".", "！", "!", "？", "?", "；", ";")):
        return False
    return not text.isdigit() and not re.fullmatch(r"第\s*\d+\s*页", text)


def _render_page_blocks(
    blocks: list[_PageBlock],
    *,
    heading_threshold: float | None = None,
    skip_first_text: bool = False,
) -> str:
    """按版面顺序渲染页面块，合并同段折行并识别章节标题。"""
    parts: list[str] = []
    pending_lines: list[str] = []
    previous_text: _TextBlock | None = None
    first_text_skipped = not skip_first_text
    text_heights = [block.bottom - block.top for block in blocks if isinstance(block, _TextBlock)]
    reference_height = sorted(text_heights)[len(text_heights) // 2] if text_heights else 1.0

    def flush_text() -> None:
        nonlocal pending_lines, previous_text
        if pending_lines:
            rendered = _join_text_lines(pending_lines)
            if rendered:
                parts.append(rendered)
        pending_lines = []
        previous_text = None

    for block in blocks:
        if isinstance(block, _TableBlock):
            flush_text()
            rendered = render_markdown_table(block.data.rows)
            if rendered:
                parts.append(rendered)
            continue
        if not first_text_skipped:
            first_text_skipped = True
            is_heading = False
        else:
            is_heading = _looks_like_heading(block, heading_threshold=heading_threshold)
        if is_heading:
            flush_text()
            parts.append(f"## {block.text.strip()}")
            continue
        if previous_text is not None and not _should_merge_text_lines(
            previous_text,
            block,
            reference_height=reference_height,
        ):
            flush_text()
        pending_lines.append(block.text)
        previous_text = block
    flush_text()
    return _normalize_pdf_page_text("\n\n".join(parts))


def _table_warnings(
    probe: PDFProbeResult,
    *,
    merged_cells: int,
    failed_pages: list[int],
) -> list[ParseWarning]:
    """汇总原生解析的版式告警：复杂表格、探测失败页与合并单元格近似。"""
    warnings: list[ParseWarning] = []
    if (probe_warning := probe.parser_warning()) is not None:
        warnings.append(probe_warning)
    for page_no in failed_pages:
        warnings.append(
            ParseWarning(
                code="pdf_table_probe_failed",
                message="表格结构探测失败，该页表格已按纯文本保留，结构可能不完整",
                page=page_no,
            )
        )
    if merged_cells:
        warnings.append(
            ParseWarning(
                code="pdf_table_merged_cells",
                message=(
                    "表格含合并单元格，已按锚点单元格近似还原为等宽管道表，合并区域的其余列留空"
                ),
                metadata={"merged_cells": merged_cells},
            )
        )
    return warnings


def _parse_native_pdf(doc: Doc, probe: PDFProbeResult) -> ParsedDocument:
    """逐页解析原生 PDF，拼接跨页表格并组装 ``ParsedDocument``。"""
    document = open_pdf(doc.raw_content, source_uri=doc.source_uri)
    try:
        pages: list[tuple[int, list[_PageBlock]]] = []
        merged_cells = 0
        failed_pages: list[int] = []
        for page_index in range(probe.page_count):
            blocks, page_merged, table_probe_failed = _page_blocks(document[page_index])
            merged_cells += page_merged
            if table_probe_failed:
                failed_pages.append(page_index + 1)
            pages.append((page_index + 1, blocks))

        stitched, absorbed_pages = _stitch_page_tables(pages)
        text_font_sizes = [
            block.font_size
            for _, blocks in pages
            for block in blocks
            if isinstance(block, _TextBlock) and block.font_size > 0
        ]
        body_font_size = (
            sorted(text_font_sizes)[len(text_font_sizes) // 2] if text_font_sizes else 0.0
        )
        heading_threshold = body_font_size * 1.15 if body_font_size > 0 else None
        first_text_page = next(
            (
                page_no
                for page_no, blocks in pages
                if any(isinstance(block, _TextBlock) for block in blocks)
            ),
            None,
        )
        segments: list[tuple[int, int, str]] = []
        for page_no, blocks in pages:
            page_text = _render_page_blocks(
                blocks,
                heading_threshold=heading_threshold,
                skip_first_text=page_no == first_text_page,
            )
            if page_text:
                segments.append((page_no, page_no, page_text))
            elif page_no in absorbed_pages and segments:
                # 续页内容已并入起始页的跨页表格，页码区间随之扩展。
                page_start, _, previous_text = segments[-1]
                segments[-1] = (page_start, page_no, previous_text)

        normalized_markdown, page_mappings = assemble_page_ranges(segments)
        extracted_metadata = extract_pdf_metadata(document)
        table_count = sum(
            1 for _, blocks in pages for block in blocks if isinstance(block, _TableBlock)
        )
    finally:
        document.close()

    first_page_text = next((text for _, _, text in segments), "")
    metadata = {**doc.metadata, **extracted_metadata, "page_count": probe.page_count}
    title = resolve_pdf_title(
        doc,
        metadata=extracted_metadata,
        fallback_text=first_page_text,
    )
    table_metadata: dict[str, JsonValue] = {
        "count": table_count,
        "merged_cells": merged_cells,
        "cross_page_stitched": stitched,
    }

    return ParsedDocument(
        source_uri=doc.source_uri,
        title=title,
        normalized_markdown=normalized_markdown,
        page_mappings=page_mappings,
        parser_info=ParserInfo(
            name="pymupdf",
            version=package_version("pymupdf"),
            route="native",
            metadata={"probe": probe.metadata(), "tables": table_metadata},
        ),
        warnings=_table_warnings(probe, merged_cells=merged_cells, failed_pages=failed_pages),
        metadata=metadata,
    )


class PDFParser:
    """按探针结果选择 PyMuPDF 原生提取或轻量 OCR。"""

    def __init__(self, *, ocr_parser: Parser | None = None) -> None:
        self._ocr_parser = ocr_parser or RapidOCRPDFParser()

    def parse(self, doc: Doc) -> ParsedDocument:
        """先探针路由；OCR 路径补齐实际路由、fallback 原因与告警。"""
        probe = probe_pdf(doc.raw_content, source_uri=doc.source_uri)
        if probe.route == "ocr":
            parsed = self._ocr_parser.parse(doc)
            return apply_ocr_fallback(
                parsed,
                fallback_reason=cast(str, probe.reason_message),
                probe_metadata=probe.metadata(),
            )
        return _parse_native_pdf(doc, probe)
