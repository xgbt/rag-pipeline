"""DOCX 轻量结构探针与 python-docx 原生解析器。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from io import BytesIO

from docx import Document as open_docx
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from pydantic import JsonValue

from rag_pipeline.domain import Doc, ParsedDocument, ParserInfo, ParseWarning
from rag_pipeline.errors import ParseFailedError
from rag_pipeline.parsers.common import (
    normalize_line_endings,
    package_version,
    render_markdown_table,
    source_stem,
)

_HEADING_PATTERN = re.compile(r"^(?:heading|标题)\s*([1-6])$", re.IGNORECASE)

_REASON_LABELS = {
    "body_drawing": "正文含图片或浮动图形",
    "text_box": "含文本框",
    "embedded_object": "含嵌入对象",
    "nested_table": "含嵌套表格",
    "merged_cells": "含合并单元格",
    "multi_column": "多栏版式",
}


@dataclass(frozen=True, slots=True)
class DocxProbeResult:
    """DOCX 轻量结构探针结果。"""

    complexity_reasons: tuple[str, ...]
    paragraph_count: int
    table_count: int

    @property
    def layout_warning(self) -> ParseWarning | None:
        """复杂版式仍走原生解析时生成告警。"""
        if not self.complexity_reasons:
            return None
        labels = "、".join(_REASON_LABELS.get(reason, reason) for reason in self.complexity_reasons)
        return ParseWarning(
            code="docx_layout_approximation",
            message=f"DOCX 版式较复杂（{labels}），已使用 python-docx 原生提取，版式可能不完整",
            metadata={"complexity_reasons": list(self.complexity_reasons)},
        )

    def metadata(self) -> dict[str, JsonValue]:
        """转换为写入 ParserInfo 的探针摘要。"""
        return {
            "complexity_reasons": list(self.complexity_reasons),
            "paragraph_count": self.paragraph_count,
            "table_count": self.table_count,
        }


def _open_docx(raw_content: bytes, *, source_uri: str) -> DocxDocument:
    """从内存字节打开 DOCX，损坏或非 DOCX 输入统一转为解析错误。"""
    try:
        return open_docx(BytesIO(raw_content))
    except Exception as exc:
        raise ParseFailedError(
            "无法解析 DOCX 文档",
            details={"source_uri": source_uri, "error": str(exc)},
        ) from exc


def _has_merged_cells(document: DocxDocument) -> bool:
    """检查纵向合并 ``w:vMerge`` 与跨度大于 1 的 ``w:gridSpan``。"""
    body = document.element.body
    if any(True for _ in body.iter(qn("w:vMerge"))):
        return True
    for element in body.iter(qn("w:gridSpan")):
        raw_value = element.get(qn("w:val"))
        if raw_value is None:
            continue
        try:
            if int(raw_value) > 1:
                return True
        except ValueError:
            continue
    return False


def _has_multi_column(document: DocxDocument) -> bool:
    """检查分栏数量大于 1 的 ``w:cols`` 设置。"""
    body = document.element.body
    for element in body.iter(qn("w:cols")):
        raw_value = element.get(qn("w:num"))
        if raw_value is None:
            continue
        try:
            if int(raw_value) > 1:
                return True
        except ValueError:
            continue
    return False


def _assess_docx(document: DocxDocument) -> DocxProbeResult:
    """统计段落/表格数量，并识别文本框、图形、嵌入对象、嵌套表格与分栏。"""
    body = document.element.body
    reasons: list[str] = []
    if any(True for _ in body.iter(qn("w:txbxContent"))):
        reasons.append("text_box")
    if any(True for _ in body.iter(qn("w:drawing"))) or any(True for _ in body.iter(qn("w:pict"))):
        reasons.append("body_drawing")
    if any(True for _ in body.iter(qn("w:object"))) or any(
        True for _ in body.iter(qn("w:altChunk"))
    ):
        reasons.append("embedded_object")

    total_tables = sum(1 for _ in body.iter(qn("w:tbl")))
    if total_tables > len(document.tables):
        reasons.append("nested_table")
    if _has_merged_cells(document):
        reasons.append("merged_cells")
    if _has_multi_column(document):
        reasons.append("multi_column")

    unique_reasons = tuple(dict.fromkeys(reasons))
    return DocxProbeResult(
        complexity_reasons=unique_reasons,
        paragraph_count=len(document.paragraphs),
        table_count=len(document.tables),
    )


def probe_docx(raw_content: bytes, *, source_uri: str = "<memory>") -> DocxProbeResult:
    """检查 DOCX 段落、表格、嵌入对象与版式复杂度。"""
    return _assess_docx(_open_docx(raw_content, source_uri=source_uri))


def _normalize_docx_text(text: str) -> str:
    """统一换行并去除空行与行首尾空白。"""
    normalized = normalize_line_endings(text)
    lines = [line.strip() for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line)


def _heading_level(style_name: str) -> int | None:
    """把 ``Heading 1``/``标题 1``/``Title`` 样式映射为 Markdown 标题级别。"""
    normalized = style_name.strip()
    if normalized.casefold() in {"title", "标题"}:
        return 1
    match = _HEADING_PATTERN.fullmatch(normalized)
    return int(match.group(1)) if match is not None else None


def _render_docx_table(table: Table) -> str:
    """把 DOCX 表格渲染为管道表，合并单元格按锚点保留内容、覆盖位置留空。"""
    # 合并单元格会在多行多列重复返回同一个底层 <w:tc>，仅锚点保留内容，覆盖位置留空。
    seen: set[object] = set()
    rows: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            if cell._tc in seen:
                cells.append("")
            else:
                seen.add(cell._tc)
                cells.append(cell.text)
        rows.append(cells)
    return render_markdown_table(rows)


def _docx_core_metadata(document: DocxDocument) -> dict[str, JsonValue]:
    """提取非空核心属性，日期格式化为 ISO 字符串。"""
    properties = document.core_properties
    candidates: dict[str, object] = {
        "title": properties.title,
        "subject": properties.subject,
        "author": properties.author,
        "keywords": properties.keywords,
        "comments": properties.comments,
        "category": properties.category,
        "last_modified_by": properties.last_modified_by,
        "created": properties.created,
        "modified": properties.modified,
    }
    metadata: dict[str, JsonValue] = {}
    for key, value in candidates.items():
        if isinstance(value, (datetime, date)):
            metadata[key] = value.isoformat()
        elif isinstance(value, str) and value.strip():
            metadata[key] = value.strip()
    return metadata


def _extract_native_docx(
    document: DocxDocument,
    doc: Doc,
    probe: DocxProbeResult,
) -> ParsedDocument:
    """按正文顺序合并段落与表格为 Markdown，并填充标题、元数据与版式告警。"""
    blocks: list[str] = []
    first_heading = ""
    first_paragraph = ""

    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = _normalize_docx_text(item.text)
            if not text:
                continue
            style_name = (item.style.name or "") if item.style is not None else ""
            level = _heading_level(style_name)
            if level is None:
                blocks.append(text)
                if not first_paragraph:
                    first_paragraph = text
            else:
                heading_text = " ".join(line.strip() for line in text.split("\n") if line.strip())
                blocks.append(f"{'#' * level} {heading_text}")
                if not first_heading:
                    first_heading = heading_text
        elif isinstance(item, Table):
            rendered = _render_docx_table(item)
            if rendered:
                blocks.append(rendered)

    normalized_markdown = "\n\n".join(blocks).strip()
    core_metadata = _docx_core_metadata(document)
    metadata = {**doc.metadata, **core_metadata}
    core_title = core_metadata.get("title")
    warnings = [warning] if (warning := probe.layout_warning) is not None else []

    if doc.title.strip():
        title = doc.title.strip()
    elif isinstance(core_title, str) and core_title.strip():
        title = core_title.strip()
    elif first_heading:
        title = first_heading
    elif first_paragraph:
        title = first_paragraph.splitlines()[0][:120]
    else:
        title = source_stem(doc.source_uri)

    return ParsedDocument(
        source_uri=doc.source_uri,
        title=title,
        normalized_markdown=normalized_markdown,
        parser_info=ParserInfo(
            name="python-docx",
            version=package_version("python-docx"),
            route="native",
            metadata={"probe": probe.metadata()},
        ),
        warnings=warnings,
        metadata=metadata,
    )


class DocxParser:
    """使用 python-docx 提取正文，并对复杂版式记录告警。"""

    def parse(self, doc: Doc) -> ParsedDocument:
        """打开 DOCX，先做结构探针，再走 python-docx 原生提取。"""
        document = _open_docx(doc.raw_content, source_uri=doc.source_uri)
        probe = _assess_docx(document)
        return _extract_native_docx(document, doc, probe)
