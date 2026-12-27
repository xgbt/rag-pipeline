"""基于 RapidOCR 的轻量扫描 PDF 解析器。

本模块负责引擎懒加载、逐页渲染、告警/元数据汇总与 ``ParsedDocument`` 输出；
文本框几何聚类与表格重建位于 ``ocr_layout``。
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Protocol, cast

import pymupdf
from pydantic import JsonValue

from rag_pipeline.errors import ParseFailedError, RagPipelineError, UnsupportedInputError
from rag_pipeline.parsers.common import assemble_page_markdown, package_version
from rag_pipeline.parsers.ocr_layout import (
    GeometryTableRecognizer as GeometryTableRecognizer,
)
from rag_pipeline.parsers.ocr_layout import (
    OCRResultLike,
    TableRecognizerFactory,
    _layout_ocr_page,
)
from rag_pipeline.parsers.ocr_layout import RapidTableRecognizer as RapidTableRecognizer
from rag_pipeline.parsers.ocr_layout import _OCRItem as _OCRItem
from rag_pipeline.parsers.pdf_support import (
    extract_pdf_metadata,
    open_pdf,
    resolve_pdf_title,
)
from rag_pipeline.schema import Doc, ParsedDocument, ParserInfo, ParseWarning

# 页面渲染放大倍数；2 倍对应 144 DPI，在速度与中文小字识别率之间较均衡。
DEFAULT_RENDER_SCALE = 2.0


class OCREngineLike(Protocol):
    """接受图片字节并返回 OCR 结果的轻量引擎接口。"""

    def __call__(self, image: bytes) -> OCRResultLike: ...


EngineFactory = Callable[[], OCREngineLike]


def _default_engine_factory() -> OCREngineLike:
    """懒加载 RapidOCR，确保未触发 OCR 时不会加载 ONNX 运行时。"""
    try:
        module = importlib.import_module("rapidocr")
        engine_class = getattr(module, "RapidOCR", None)
        if not callable(engine_class):
            raise UnsupportedInputError(
                "RapidOCR 安装不完整：缺少 RapidOCR 类",
                details={"module": "rapidocr"},
            )
        return cast(OCREngineLike, engine_class())
    except ImportError as exc:
        raise UnsupportedInputError(
            "需要安装 RapidOCR 与 onnxruntime 可选依赖才能执行 OCR",
            details={"install": "uv sync --extra ocr"},
        ) from exc


class RapidOCRPDFParser:
    """逐页渲染扫描 PDF 并调用 RapidOCR 输出带页码映射的文本与表格。"""

    def __init__(
        self,
        *,
        engine_factory: EngineFactory | None = None,
        table_recognizer_factory: TableRecognizerFactory | None = None,
        version: str | None = None,
        render_scale: float = DEFAULT_RENDER_SCALE,
    ) -> None:
        if render_scale <= 0:
            raise ValueError("render_scale 必须大于 0")
        self._engine_factory = engine_factory or _default_engine_factory
        self._table_recognizer_factory = table_recognizer_factory or RapidTableRecognizer
        self._version = version if version is not None else package_version("rapidocr")
        self._render_scale = render_scale

    def parse(self, doc: Doc) -> ParsedDocument:
        """逐页渲染 -> OCR -> 版面还原 -> 组装带页码映射的文档。"""
        document = open_pdf(doc.raw_content, source_uri=doc.source_uri)
        warnings: list[ParseWarning] = []
        page_texts: list[tuple[int, str]] = []
        empty_pages: list[int] = []
        line_count = 0
        table_count = 0
        table_modes: list[str] = []
        table_fallback = False
        try:
            engine = self._engine_factory()
            recognizer = self._table_recognizer_factory()
            page_count = document.page_count
            embedded_metadata = extract_pdf_metadata(document)
            matrix = pymupdf.Matrix(self._render_scale, self._render_scale)
            for page_index in range(page_count):
                page = document[page_index]
                image_bytes = page.get_pixmap(matrix=matrix, alpha=False).tobytes("png")
                layout = _layout_ocr_page(
                    engine(image_bytes),
                    image=image_bytes,
                    recognizer=recognizer,
                )
                line_count += layout.line_count
                table_count += layout.table_count
                table_fallback = table_fallback or layout.table_fallback
                table_modes.extend(layout.table_modes)
                page_number = page_index + 1
                if not layout.text:
                    empty_pages.append(page_number)
                    warnings.append(
                        ParseWarning(
                            code="ocr_empty_page",
                            message="OCR 未在该页识别到文本",
                            page=page_number,
                        )
                    )
                    continue
                page_texts.append((page_number, layout.text))
        except RagPipelineError:
            raise
        except Exception as exc:
            raise ParseFailedError(
                "RapidOCR 解析失败",
                details={"source_uri": doc.source_uri, "error": str(exc)},
            ) from exc
        finally:
            document.close()

        if table_count and table_fallback:
            warnings.append(
                ParseWarning(
                    code="ocr_table_geometry_fallback",
                    message=(
                        "表格结构模型不可用，已使用文本框几何重建表格；"
                        "合并单元格与无边框表格为近似还原"
                    ),
                    metadata={"table_count": table_count},
                )
            )

        normalized_markdown, page_mappings = assemble_page_markdown(page_texts)

        metadata = {**doc.metadata, **embedded_metadata, "page_count": page_count}
        title = resolve_pdf_title(
            doc,
            metadata=embedded_metadata,
            fallback_text=normalized_markdown,
        )

        return ParsedDocument(
            source_uri=doc.source_uri,
            title=title,
            normalized_markdown=normalized_markdown,
            page_mappings=page_mappings,
            parser_info=ParserInfo(
                name="rapidocr",
                version=self._version,
                route="ocr",
                metadata={
                    "engine": "onnxruntime",
                    "render_scale": self._render_scale,
                    "line_count": line_count,
                    "table_count": table_count,
                    "table_recognizer": "+".join(dict.fromkeys(table_modes)) or "none",
                    "empty_pages": cast(JsonValue, empty_pages),
                    "page_count": page_count,
                },
            ),
            warnings=warnings,
            metadata=metadata,
        )
