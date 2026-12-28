"""按扩展名与媒体类型分发到对应解析器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rag_pipeline.domain import Doc, ParsedDocument
from rag_pipeline.errors import UnsupportedInputError
from rag_pipeline.parsers.common import DOCX_MEDIA_TYPE, source_suffix
from rag_pipeline.parsers.docx import DocxParser
from rag_pipeline.parsers.markdown import MarkdownParser, PlainTextParser
from rag_pipeline.parsers.pdf import PDFParser
from rag_pipeline.strategies.base import Parser

DocumentKind = Literal["markdown", "plaintext", "pdf", "docx"]

_SUFFIX_KINDS: dict[str, DocumentKind] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "plaintext",
    ".pdf": "pdf",
    ".docx": "docx",
}

_MEDIA_TYPE_KINDS: dict[str, DocumentKind] = {
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/plain": "plaintext",
    "application/pdf": "pdf",
    DOCX_MEDIA_TYPE: "docx",
}


def detect_document_kind(doc: Doc) -> DocumentKind:
    """优先按扩展名判断文档类型，无扩展名时回退媒体类型。"""
    suffix = source_suffix(doc.source_uri)
    if suffix:
        kind = _SUFFIX_KINDS.get(suffix)
        if kind is not None:
            return kind
        raise UnsupportedInputError(
            "不支持的文档扩展名",
            details={"source_uri": doc.source_uri, "extension": suffix},
        )

    media_type = doc.media_type.split(";", maxsplit=1)[0].strip().lower()
    kind = _MEDIA_TYPE_KINDS.get(media_type)
    if kind is not None:
        return kind
    raise UnsupportedInputError(
        "不支持的文件媒体类型",
        details={"source_uri": doc.source_uri, "media_type": doc.media_type},
    )


@dataclass(slots=True)
class FileParser:
    """对外统一的解析入口；可按测试需要注入 OCR 替身。"""

    ocr_parser: Parser | None = None

    def parse(self, doc: Doc) -> ParsedDocument:
        """按检测出的文档类型分发到对应解析器，DOCX 不会被路由到 PDF。"""
        kind = detect_document_kind(doc)
        if kind == "markdown":
            return MarkdownParser().parse(doc)
        if kind == "plaintext":
            return PlainTextParser().parse(doc)
        if kind == "pdf":
            return PDFParser(ocr_parser=self.ocr_parser).parse(doc)
        return DocxParser().parse(doc)
