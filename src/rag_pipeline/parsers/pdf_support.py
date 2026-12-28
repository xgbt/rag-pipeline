"""PDF 打开、元数据提取、标题解析与表格探测的共享辅助函数。"""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from typing import cast

import pymupdf
from pydantic import JsonValue

from rag_pipeline.domain import Doc
from rag_pipeline.errors import ParseFailedError
from rag_pipeline.parsers.common import source_stem


def open_pdf(raw_content: bytes, *, source_uri: str) -> pymupdf.Document:
    """打开并校验 PDF，将底层异常转换为统一解析错误。"""
    try:
        document = pymupdf.open(stream=raw_content, filetype="pdf")
    except Exception as exc:
        raise ParseFailedError(
            "无法解析 PDF 文档",
            details={"source_uri": source_uri, "error": str(exc)},
        ) from exc
    if document.needs_pass:
        document.close()
        raise ParseFailedError("PDF 已加密，无法解析", details={"source_uri": source_uri})
    if document.page_count == 0:
        document.close()
        raise ParseFailedError("PDF 不包含任何页面", details={"source_uri": source_uri})
    return document


def extract_pdf_metadata(document: pymupdf.Document) -> dict[str, JsonValue]:
    """提取非空 PDF 内嵌元数据。"""
    raw_metadata = document.metadata or {}
    metadata: dict[str, JsonValue] = {}
    for key in sorted(raw_metadata):
        value = raw_metadata[key]
        if isinstance(value, str) and value.strip():
            metadata[key] = value.strip()
    return metadata


def resolve_pdf_title(
    doc: Doc,
    *,
    metadata: dict[str, JsonValue],
    fallback_text: str,
) -> str:
    """按调用方标题、PDF 元数据标题、首个文本行、文件名主干依次选标题。"""
    if doc.title.strip():
        return doc.title.strip()
    metadata_title = metadata.get("title")
    if isinstance(metadata_title, str) and metadata_title.strip():
        return metadata_title.strip()
    for line in fallback_text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return source_stem(doc.source_uri)


def find_page_tables(page: pymupdf.Page) -> pymupdf.table.TableFinder | None:
    """调用 find_tables 并屏蔽 PyMuPDF 首次探测写入 stdout 的提示。"""
    with redirect_stdout(StringIO()):
        return cast(pymupdf.table.TableFinder | None, page.find_tables())
