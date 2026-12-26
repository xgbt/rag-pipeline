"""PDF 轻量探针与 PyMuPDF 原生解析器。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise
from typing import cast

import pymupdf
from pydantic import JsonValue

from rag_pipeline.parsers.common import (
    ParseRoute,
    apply_ocr_fallback,
    assemble_page_markdown,
    normalize_line_endings,
    package_version,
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


@dataclass(frozen=True, slots=True)
class _TableMetrics:
    rows: int
    cols: int
    top_ratio: float
    bottom_ratio: float
    area_ratio: float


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


def _measure_tables(
    page: pymupdf.Page,
    *,
    page_height: float,
    page_area: float,
) -> tuple[tuple[_TableMetrics, ...], bool]:
    try:
        # find_tables 在部分路径下可能返回 None（1.28 类型标注未体现），统一按无表格处理。
        finder = page.find_tables()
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
        reason_message = "检测到复杂表格或跨页表格，已使用 PyMuPDF 原生提取，表格结构可能不完整"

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


def _parse_native_pdf(doc: Doc, probe: PDFProbeResult) -> ParsedDocument:
    document = open_pdf(doc.raw_content, source_uri=doc.source_uri)
    try:
        pages: list[tuple[int, str]] = []
        first_page_text = ""
        for page_index in range(probe.page_count):
            page = document[page_index]
            # 与探针统计保持同一读取顺序；sort=True 在部分页面上会漏掉文本。
            # get_text("text") 实际返回 str，但 pymupdf 的标注为联合类型。
            raw_text = cast(str, page.get_text("text") or "")
            page_text = _normalize_pdf_page_text(raw_text)
            if not page_text:
                continue
            if not first_page_text:
                first_page_text = page_text
            pages.append((page_index + 1, page_text))
        normalized_markdown, page_mappings = assemble_page_markdown(pages)
        extracted_metadata = extract_pdf_metadata(document)
    finally:
        document.close()

    metadata = {**doc.metadata, **extracted_metadata, "page_count": probe.page_count}
    title = resolve_pdf_title(
        doc,
        metadata=extracted_metadata,
        fallback_text=first_page_text,
    )
    warnings = [warning] if (warning := probe.parser_warning()) is not None else []

    return ParsedDocument(
        source_uri=doc.source_uri,
        title=title,
        normalized_markdown=normalized_markdown,
        page_mappings=page_mappings,
        parser_info=ParserInfo(
            name="pymupdf",
            version=package_version("pymupdf"),
            route="native",
            metadata={"probe": probe.metadata()},
        ),
        warnings=warnings,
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
