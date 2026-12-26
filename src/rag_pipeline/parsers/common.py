"""解析器之间共享的文本规范化与来源辅助函数。"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import urlsplit

from pydantic import JsonValue

from rag_pipeline.schema import PageMapping, ParsedDocument, ParseWarning

ParseRoute = Literal["native", "ocr"]

DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def normalize_line_endings(text: str) -> str:
    """统一换行符为 LF，并移除可能存在的 UTF-8 BOM。"""
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_block(text: str) -> str:
    """规范化文本块并去除首尾空白。"""
    return normalize_line_endings(text).strip()


def source_suffix(source_uri: str) -> str:
    """从来源 URI 中提取小写扩展名。"""
    parsed = urlsplit(source_uri)
    raw_path = parsed.path if parsed.scheme else source_uri
    path = PurePosixPath(raw_path.replace("\\", "/"))
    return path.suffix.lower()


def source_stem(source_uri: str) -> str:
    """从来源 URI 中提取用于兜底标题的文件名主干。"""
    parsed = urlsplit(source_uri)
    raw_path = parsed.path if parsed.scheme else source_uri
    path = PurePosixPath(raw_path.replace("\\", "/"))
    return path.stem or path.name or source_uri


def package_version(distribution_name: str) -> str | None:
    """读取已安装依赖的版本号，未安装时返回 None。"""
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def escape_table_cell(text: str) -> str:
    """把单元格文本压缩为单行并转义管道符，保证管道表不被破坏。"""
    lines = [line.strip() for line in normalize_line_endings(text).split("\n") if line.strip()]
    return "<br>".join(line.replace("|", "\\|") for line in lines)


def render_markdown_table(rows: Sequence[Sequence[str]]) -> str:
    """把行列文本渲染成 Markdown 管道表，首行作为表头。

    DOCX、PDF 原生解析与 OCR 共用同一渲染器，保证下游表格格式一致。
    """
    cleaned = [[escape_table_cell(cell) for cell in row] for row in rows]
    width = max((len(row) for row in cleaned), default=0)
    if width == 0:
        return ""
    padded = [row + [""] * (width - len(row)) for row in cleaned]

    def format_row(row: list[str]) -> str:
        return f"| {' | '.join(row)} |"

    lines = [format_row(padded[0]), f"| {' | '.join(['---'] * width)} |"]
    lines.extend(format_row(row) for row in padded[1:])
    return "\n".join(lines)


def assemble_page_ranges(
    segments: Sequence[tuple[int, int, str]],
) -> tuple[str, list[PageMapping]]:
    """把带页码区间的分段文本拼成 Markdown，并生成字符区间映射。

    跨页表格会把续页内容并入起始页，此时用 ``page_start/page_end`` 区间表达页码归属。
    """
    parts: list[str] = []
    page_mappings: list[PageMapping] = []
    offset = 0
    for page_start, page_end, segment_text in segments:
        if not segment_text:
            continue
        if parts:
            parts.append("\n\n")
            offset += 2
        start = offset
        parts.append(segment_text)
        offset += len(segment_text)
        page_mappings.append(
            PageMapping(
                markdown_start=start,
                markdown_end=offset,
                page_start=page_start,
                page_end=page_end,
            )
        )
    return "".join(parts), page_mappings


def assemble_page_markdown(
    pages: Sequence[tuple[int, str]],
) -> tuple[str, list[PageMapping]]:
    """把分页文本拼成 Markdown，并生成逐页字符区间映射。"""
    return assemble_page_ranges([(page_number, page_number, text) for page_number, text in pages])


def apply_ocr_fallback(
    parsed: ParsedDocument,
    *,
    fallback_reason: str,
    probe_metadata: dict[str, JsonValue],
) -> ParsedDocument:
    """把 OCR 解析结果补齐实际路由、探针信息与告警。"""
    parser_info = parsed.parser_info.model_copy(
        update={
            "route": "ocr",
            "fallback_reason": fallback_reason,
            "metadata": {**parsed.parser_info.metadata, "probe": probe_metadata},
        }
    )
    warning = ParseWarning(
        code="parser_fallback",
        message=fallback_reason,
        metadata={"probe": probe_metadata},
    )
    return parsed.model_copy(
        update={
            "parser_info": parser_info,
            "warnings": [*parsed.warnings, warning],
        }
    )
