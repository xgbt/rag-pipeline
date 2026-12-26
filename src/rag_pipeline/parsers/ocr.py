"""基于 RapidOCR 的轻量扫描 PDF 解析器。"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

import pymupdf
from pydantic import JsonValue

from rag_pipeline.errors import ParseFailedError, RagPipelineError, UnsupportedInputError
from rag_pipeline.parsers.common import (
    assemble_page_markdown,
    normalize_block,
    package_version,
)
from rag_pipeline.parsers.pdf_support import extract_pdf_metadata, open_pdf, resolve_pdf_title
from rag_pipeline.schema import Doc, ParsedDocument, ParserInfo, ParseWarning

# 页面渲染放大倍数；2 倍对应 144 DPI，在速度与中文小字识别率之间较均衡。
DEFAULT_RENDER_SCALE = 2.0


class OCRResultLike(Protocol):
    """仅描述本解析器消费的 RapidOCR 输出字段。"""

    txts: Sequence[str] | None
    boxes: Sequence[Sequence[Sequence[float]]] | None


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


@dataclass(frozen=True, slots=True)
class _OCRItem:
    """单个 OCR 文本框及其几何边界。"""

    text: str
    left: float
    top: float
    right: float
    bottom: float

    @property
    def height(self) -> float:
        return max(1.0, self.bottom - self.top)

    @property
    def center_y(self) -> float:
        return self.top + (self.bottom - self.top) / 2


@dataclass(slots=True)
class _OCRLine:
    """同一视觉行内的 OCR 文本框集合。"""

    items: list[_OCRItem]
    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def from_item(cls, item: _OCRItem) -> _OCRLine:
        return cls(
            items=[item],
            left=item.left,
            top=item.top,
            right=item.right,
            bottom=item.bottom,
        )

    def absorb(self, item: _OCRItem) -> None:
        self.items.append(item)
        self.left = min(self.left, item.left)
        self.top = min(self.top, item.top)
        self.right = max(self.right, item.right)
        self.bottom = max(self.bottom, item.bottom)

    @property
    def height(self) -> float:
        return max(1.0, self.bottom - self.top)

    @property
    def center_y(self) -> float:
        return self.top + (self.bottom - self.top) / 2


def _box_bounds(box: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """从四边形顶点计算外接矩形。"""
    xs = [float(point[0]) for point in box]
    ys = [float(point[1]) for point in box]
    return min(xs), min(ys), max(xs), max(ys)


def _extract_items(result: OCRResultLike) -> list[_OCRItem]:
    """把 RapidOCR 结果转换为可排序的文本行项目。"""
    texts = result.txts or ()
    boxes = result.boxes
    if boxes is None or not texts:
        return []

    items: list[_OCRItem] = []
    for text, box in zip(texts, boxes, strict=True):
        normalized = normalize_block(text).replace("\n", " ")
        if not normalized:
            continue
        left, top, right, bottom = _box_bounds(box)
        items.append(_OCRItem(text=normalized, left=left, top=top, right=right, bottom=bottom))
    return items


def _is_same_line(item: _OCRItem, line: _OCRLine) -> bool:
    overlap = max(0.0, min(item.bottom, line.bottom) - max(item.top, line.top))
    min_height = max(1.0, min(item.height, line.height))
    center_diff = abs(item.center_y - line.center_y)
    return overlap / min_height > 0.5 or center_diff < min_height * 0.35


def _join_line_items(items: list[_OCRItem]) -> str:
    ordered = sorted(items, key=lambda item: item.left)
    parts = [ordered[0].text]
    previous = ordered[0]
    for current in ordered[1:]:
        gap = current.left - previous.right
        if gap > max(1.0, min(previous.height, current.height) * 0.25):
            parts.append(" ")
        parts.append(current.text)
        previous = current
    return "".join(parts)


def _layout_ocr_text(result: OCRResultLike) -> tuple[str, int]:
    """按视觉行从上到下、从左到右还原 Markdown 纯文本。"""
    items = _extract_items(result)
    if not items:
        return "", 0

    lines: list[_OCRLine] = []
    for item in sorted(items, key=lambda current: (current.center_y, current.left)):
        matched_line = next((line for line in lines if _is_same_line(item, line)), None)
        if matched_line is None:
            lines.append(_OCRLine.from_item(item))
        else:
            matched_line.absorb(item)

    lines.sort(key=lambda line: (line.top, line.left))
    rendered: list[str] = []
    previous: _OCRLine | None = None
    for line in lines:
        if previous is not None:
            gap = line.top - previous.bottom
            if gap > max(previous.height, line.height) * 0.8:
                rendered.append("")
        rendered.append(_join_line_items(line.items))
        previous = line

    return "\n".join(rendered).strip(), len(lines)


class RapidOCRPDFParser:
    """逐页渲染扫描 PDF 并调用 RapidOCR 输出带页码映射的文本。"""

    def __init__(
        self,
        *,
        engine_factory: EngineFactory | None = None,
        version: str | None = None,
        render_scale: float = DEFAULT_RENDER_SCALE,
    ) -> None:
        if render_scale <= 0:
            raise ValueError("render_scale 必须大于 0")
        self._engine_factory = engine_factory or _default_engine_factory
        self._version = version if version is not None else package_version("rapidocr")
        self._render_scale = render_scale

    def parse(self, doc: Doc) -> ParsedDocument:
        document = open_pdf(doc.raw_content, source_uri=doc.source_uri)
        warnings: list[ParseWarning] = []
        page_texts: list[tuple[int, str]] = []
        empty_pages: list[int] = []
        line_count = 0
        try:
            engine = self._engine_factory()
            page_count = document.page_count
            embedded_metadata = extract_pdf_metadata(document)
            matrix = pymupdf.Matrix(self._render_scale, self._render_scale)
            for page_index in range(page_count):
                page = document[page_index]
                image_bytes = page.get_pixmap(matrix=matrix, alpha=False).tobytes("png")
                page_text, page_lines = _layout_ocr_text(engine(image_bytes))
                page_number = page_index + 1
                if not page_text:
                    empty_pages.append(page_number)
                    warnings.append(
                        ParseWarning(
                            code="ocr_empty_page",
                            message="OCR 未在该页识别到文本",
                            page=page_number,
                        )
                    )
                    continue
                page_texts.append((page_number, page_text))
                line_count += page_lines
        except RagPipelineError:
            raise
        except Exception as exc:
            raise ParseFailedError(
                "RapidOCR 解析失败",
                details={"source_uri": doc.source_uri, "error": str(exc)},
            ) from exc
        finally:
            document.close()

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
                    "empty_pages": cast(JsonValue, empty_pages),
                    "page_count": page_count,
                },
            ),
            warnings=warnings,
            metadata=metadata,
        )
