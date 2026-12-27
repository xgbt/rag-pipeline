"""文档读取、路由与解析实现。"""

from rag_pipeline.parsers.common import DOCX_MEDIA_TYPE
from rag_pipeline.parsers.docx import DocxParser, DocxProbeResult, probe_docx
from rag_pipeline.parsers.loading import load_doc, media_type_for_source
from rag_pipeline.parsers.markdown import MarkdownParser, PlainTextParser
from rag_pipeline.parsers.ocr import RapidOCRPDFParser
from rag_pipeline.parsers.pdf import PDFParser
from rag_pipeline.parsers.pdf_probe import PDFProbeResult, probe_pdf
from rag_pipeline.parsers.routing import FileParser, detect_document_kind

__all__ = [
    "DOCX_MEDIA_TYPE",
    "DocxParser",
    "DocxProbeResult",
    "FileParser",
    "MarkdownParser",
    "PDFParser",
    "PDFProbeResult",
    "PlainTextParser",
    "RapidOCRPDFParser",
    "detect_document_kind",
    "load_doc",
    "media_type_for_source",
    "probe_docx",
    "probe_pdf",
]
