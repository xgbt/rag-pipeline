"""PDF 轻量探针与 PyMuPDF 原生解析器。"""

from __future__ import annotations

import re
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from io import StringIO
from itertools import pairwise
from typing import cast

import pymupdf
from pydantic import JsonValue

from rag_pipeline.parsers.common import (
    ParseRoute,
    apply_ocr_fallback,
    assemble_page_ranges,
    normalize_line_endings,
    package_version,
    render_markdown_table,
)
from rag_pipeline.parsers.ocr import RapidOCRPDFParser
from rag_pipeline.parsers.pdf_support import extract_pdf_metadata, open_pdf, resolve_pdf_title
from rag_pipeline.schema import Doc, ParsedDocument, ParserInfo, ParseWarning
from rag_pipeline.strategies.base import Parser

# 探针尝试收集的内容页数量与最多向后翻看的页数。
PROBE_CONTENT_PAGE_TARGET = 3
PROBE_MAX_PAGES = 12
# 文本密度按“每 1 万平方点的非空白字符数”计算，低于阈值视为扫描件或文本层不足。
MIN_TEXT_DENSITY = 6.0
# 低文本页在满足图片/矢量图特征时视为封面或插图页，继续向后采样。
COVER_TEXT_CHAR_LIMIT = 150
COVER_IMAGE_RATIO = 0.5
COVER_DRAWING_COUNT = 20
# 复杂表格判定条件；命中后在原生提取结果中记录版式告警。
COMPLEX_TABLE_MIN_ROWS = 12
COMPLEX_TABLE_MIN_COLS = 6
COMPLEX_TABLE_MIN_AREA_RATIO = 0.35
CROSS_PAGE_EDGE_RATIO = 0.12
# 表格还原参数：文本行与表格区域重叠超过该比例即视为表格内容。
TABLE_TEXT_OVERLAP_RATIO = 0.5
# 单行单列的“表格”多为版面误判，不参与结构还原。
TABLE_MIN_ROWS = 2
TABLE_MIN_COLS = 2


@dataclass(frozen=True, slots=True)
class _TableMetrics:
    rows: int
    cols: int
    top_ratio: float
    bottom_ratio: float
    area_ratio: float


@dataclass(frozen=True, slots=True)
class _TableData:
    """表格还原结果：行列文本与版式位置。"""

    rows: tuple[tuple[str, ...], ...]
    top_ratio: float
    bottom_ratio: float
    merged_cells: int


@dataclass(frozen=True, slots=True)
class _TextBlock:
    text: str
    top: float
    left: float


@dataclass(frozen=True, slots=True)
class _TableBlock:
    data: _TableData
    top: float
    left: float


type _PageBlock = _TextBlock | _TableBlock


@dataclass(frozen=True, slots=True)
class _PageMetrics:
    page_no: int
    char_count: int
    text_density: float
    image_ratio: float
    drawing_count: int
    tables: tuple[_TableMetrics, ...]
    table_probe_failed: bool = False


@dataclass(frozen=True, slots=True)
class PDFProbeResult:
    """PDF 轻量探针结果，可直接写入 ParserInfo.metadata。"""

    page_count: int
    route: ParseRoute
    reason_code: str
    reason_message: str | None
    sampled_pages: tuple[int, ...]
    content_pages: tuple[int, ...]
    skipped_pages: tuple[int, ...]
    average_text_density: float
    average_image_ratio: float
    table_flags: tuple[str, ...]

    def metadata(self) -> dict[str, JsonValue]:
        """转换为 JSON 安全的探针摘要。"""
        return {
            "page_count": self.page_count,
            "route": self.route,
            "reason_code": self.reason_code,
            "sampled_pages": list(self.sampled_pages),
            "content_pages": list(self.content_pages),
            "skipped_pages": list(self.skipped_pages),
            "average_text_density": round(self.average_text_density, 2),
            "average_image_ratio": round(self.average_image_ratio, 3),
            "table_flags": list(self.table_flags),
        }

    def parser_warning(self) -> ParseWarning | None:
        """原生解析命中复杂版式时生成告警。"""
        if self.route != "native" or self.reason_message is None:
            return None
        return ParseWarning(
            code=self.reason_code,
            message=self.reason_message,
            metadata={"probe": self.metadata()},
        )


def _unique(items: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def _find_tables(page: pymupdf.Page) -> pymupdf.table.TableFinder | None:
    """调用 find_tables 并屏蔽 PyMuPDF 首次探测写入 stdout 的提示。"""
    with redirect_stdout(StringIO()):
        return cast(pymupdf.table.TableFinder | None, page.find_tables())


def _measure_tables(
    page: pymupdf.Page,
    *,
    page_height: float,
    page_area: float,
) -> tuple[tuple[_TableMetrics, ...], bool]:
    try:
        # find_tables 在部分路径下可能返回 None（1.28 类型标注未体现），统一按无表格处理。
        finder = _find_tables(page)
    except Exception:
        return (), True
    if finder is None:
        return (), False

    tables: list[_TableMetrics] = []
    for table in finder.tables:
        x0, y0, x1, y1 = (float(value) for value in table.bbox)
        top_ratio = max(0.0, min(1.0, y0 / page_height)) if page_height > 0 else 0.0
        bottom_ratio = max(0.0, min(1.0, y1 / page_height)) if page_height > 0 else 0.0
        area_ratio = max(0.0, min(1.0, (x1 - x0) * (y1 - y0) / page_area)) if page_area > 0 else 0.0
        tables.append(
            _TableMetrics(
                rows=int(table.row_count),
                cols=int(table.col_count),
                top_ratio=top_ratio,
                bottom_ratio=bottom_ratio,
                area_ratio=area_ratio,
            )
        )
    return tuple(tables), False


def _measure_page(page: pymupdf.Page, page_no: int) -> _PageMetrics:
    text = page.get_text("text") or ""
    char_count = sum(1 for char in text if not char.isspace())
    page_rect = page.rect
    page_width = float(page_rect.width)
    page_height = float(page_rect.height)
    page_area = page_width * page_height

    image_area = 0.0
    image_info = page.get_image_info() or []
    for info in image_info:
        bbox = info.get("bbox")
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            continue
        x0 = max(float(page_rect.x0), float(bbox[0]))
        y0 = max(float(page_rect.y0), float(bbox[1]))
        x1 = min(float(page_rect.x1), float(bbox[2]))
        y1 = min(float(page_rect.y1), float(bbox[3]))
        if x1 > x0 and y1 > y0:
            image_area += (x1 - x0) * (y1 - y0)

    image_ratio = min(1.0, image_area / page_area) if page_area > 0 else 0.0
    text_density = char_count / page_area * 10_000 if page_area > 0 else 0.0
    drawings = page.get_drawings() or []
    tables, table_probe_failed = _measure_tables(
        page,
        page_height=page_height,
        page_area=page_area,
    )
    return _PageMetrics(
        page_no=page_no,
        char_count=char_count,
        text_density=text_density,
        image_ratio=image_ratio,
        drawing_count=len(drawings),
        tables=tables,
        table_probe_failed=table_probe_failed,
    )


def _is_cover_or_blank(metrics: _PageMetrics) -> bool:
    if metrics.char_count == 0:
        return True
    return metrics.char_count <= COVER_TEXT_CHAR_LIMIT and (
        metrics.image_ratio >= COVER_IMAGE_RATIO or metrics.drawing_count >= COVER_DRAWING_COUNT
    )


def _table_flags(content_pages: list[_PageMetrics]) -> tuple[str, ...]:
    flags: list[str] = []
    for metrics in content_pages:
        for table in metrics.tables:
            if table.rows >= COMPLEX_TABLE_MIN_ROWS:
                flags.append("table_many_rows")
            if table.cols >= COMPLEX_TABLE_MIN_COLS:
                flags.append("table_many_cols")
            if table.area_ratio >= COMPLEX_TABLE_MIN_AREA_RATIO:
                flags.append("table_large_area")

    for previous, current in pairwise(content_pages):
        if current.page_no != previous.page_no + 1:
            continue
        for previous_table in previous.tables:
            for current_table in current.tables:
                if (
                    previous_table.bottom_ratio >= 1.0 - CROSS_PAGE_EDGE_RATIO
                    and current_table.top_ratio <= CROSS_PAGE_EDGE_RATIO
                ):
                    flags.append("table_cross_page")
    return _unique(flags)


def probe_pdf(raw_content: bytes, *, source_uri: str = "<memory>") -> PDFProbeResult:
    """抽样前若干页并决定 PDF 走 PyMuPDF 原生解析还是轻量 OCR。"""
    document = open_pdf(raw_content, source_uri=source_uri)
    try:
        page_count = document.page_count
        sampled: list[_PageMetrics] = []
        content: list[_PageMetrics] = []
        skipped: list[int] = []
        probe_limit = min(page_count, PROBE_MAX_PAGES)
        for page_index in range(probe_limit):
            metrics = _measure_page(document[page_index], page_index + 1)
            sampled.append(metrics)
            if _is_cover_or_blank(metrics):
                skipped.append(metrics.page_no)
                continue
            content.append(metrics)
            if len(content) >= PROBE_CONTENT_PAGE_TARGET:
                break
    finally:
        document.close()

    if content:
        average_density = sum(item.text_density for item in content) / len(content)
        average_image_ratio = sum(item.image_ratio for item in content) / len(content)
    else:
        average_density = 0.0
        average_image_ratio = sum(item.image_ratio for item in sampled) / len(sampled)

    flags = _table_flags(content)
    route: ParseRoute = "native"
    reason_code = "ok"
    reason_message: str | None = None

    if not content:
        route = "ocr"
        reason_code = "scanned_or_blank"
        reason_message = "前若干页未检测到可用文本层，可能为扫描件或空白页，改走轻量 OCR 解析"
    elif average_density < MIN_TEXT_DENSITY:
        route = "ocr"
        reason_code = "low_text_density"
        reason_message = (
            f"抽样页文本密度过低（{average_density:.2f} 字符/万平方点），改走轻量 OCR 解析"
        )
    elif any(item.table_probe_failed for item in content):
        reason_code = "table_probe_failed"
        reason_message = "表格探测失败，已使用 PyMuPDF 原生提取，表格结构可能不完整"
    elif flags:
        reason_code = "complex_table"
        reason_message = (
            "检测到复杂表格或跨页表格，已按表格结构还原为 Markdown 管道表；"
            "列宽、合并单元格与跨页拼接为近似还原"
        )

    return PDFProbeResult(
        page_count=page_count,
        route=route,
        reason_code=reason_code,
        reason_message=reason_message,
        sampled_pages=tuple(item.page_no for item in sampled),
        content_pages=tuple(item.page_no for item in content),
        skipped_pages=tuple(skipped),
        average_text_density=average_density,
        average_image_ratio=average_image_ratio,
        table_flags=flags,
    )


def _normalize_pdf_page_text(text: str) -> str:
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
    """逐行提取非表格文本，保持 PyMuPDF 的原始行序。"""
    blocks: list[_TextBlock] = []
    for block in page.get_text("dict")["blocks"]:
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
            blocks.append(_TextBlock(text=text, top=float(rect.y0), left=float(rect.x0)))
    return blocks


def _page_blocks(page: pymupdf.Page) -> tuple[list[_PageBlock], int, bool]:
    """还原单页的表格与正文块，返回块列表、合并单元格数量与探测失败标记。"""
    page_rect = page.rect
    page_height = float(page_rect.height)

    table_probe_failed = False
    table_blocks: list[_TableBlock] = []
    table_rects: list[pymupdf.Rect] = []
    try:
        finder = _find_tables(page)
    except Exception:
        finder = None
        table_probe_failed = True
    if finder is not None:
        for table in finder.tables:
            data = _extract_table(table, page_height=page_height)
            if data is None:
                continue
            rect = pymupdf.Rect(table.bbox)
            table_blocks.append(_TableBlock(data=data, top=float(rect.y0), left=float(rect.x0)))
            table_rects.append(rect)

    blocks: list[_PageBlock] = [*_page_text_blocks(page, table_rects), *table_blocks]
    blocks.sort(key=lambda block: (block.top, block.left))
    merged_cells = sum(block.data.merged_cells for block in table_blocks)
    return blocks, merged_cells, table_probe_failed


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


def _render_page_blocks(blocks: list[_PageBlock]) -> str:
    """按版面顺序渲染页面块，表格输出管道表并与正文用空行分隔。"""
    parts: list[str] = []
    previous_is_table = False
    for block in blocks:
        if isinstance(block, _TableBlock):
            rendered = render_markdown_table(block.data.rows)
            is_table = True
        else:
            rendered = block.text
            is_table = False
        if not rendered:
            continue
        if parts:
            parts.append("\n\n" if previous_is_table or is_table else "\n")
        parts.append(rendered)
        previous_is_table = is_table
    return _normalize_pdf_page_text("".join(parts))


def _table_warnings(
    probe: PDFProbeResult,
    *,
    merged_cells: int,
    failed_pages: list[int],
) -> list[ParseWarning]:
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
        segments: list[tuple[int, int, str]] = []
        for page_no, blocks in pages:
            page_text = _render_page_blocks(blocks)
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
        probe = probe_pdf(doc.raw_content, source_uri=doc.source_uri)
        if probe.route == "ocr":
            parsed = self._ocr_parser.parse(doc)
            return apply_ocr_fallback(
                parsed,
                fallback_reason=cast(str, probe.reason_message),
                probe_metadata=probe.metadata(),
            )
        return _parse_native_pdf(doc, probe)
