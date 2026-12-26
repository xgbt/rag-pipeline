"""解析器测试使用的轻量替身。"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_pipeline.schema import Doc, ParsedDocument, ParserInfo


@dataclass(slots=True)
class FakeOCRResult:
    """RapidOCR 输出的最小测试替身。"""

    txts: tuple[str, ...] | None
    boxes: tuple[tuple[tuple[float, float], ...], ...] | None


@dataclass(slots=True)
class FakeOCREngine:
    """记录每次渲染图片字节并返回固定结果的 OCR 引擎替身。"""

    result: FakeOCRResult
    calls: list[bytes] = field(default_factory=list)

    def __call__(self, image: bytes) -> FakeOCRResult:
        self.calls.append(image)
        return self.result


@dataclass(slots=True)
class FakeOCRPDFParser:
    """记录调用并返回固定 ParsedDocument 的 OCR 解析器替身。"""

    calls: list[Doc] = field(default_factory=list)
    markdown: str = "附件1\n\n居民体重管理核心知识"

    def parse(self, doc: Doc) -> ParsedDocument:
        self.calls.append(doc)
        return ParsedDocument(
            source_uri=doc.source_uri,
            title="OCR 模拟文档",
            normalized_markdown=self.markdown,
            page_mappings=[],
            parser_info=ParserInfo(name="rapidocr", version="test", route="ocr"),
            metadata={"ocr_mock": True},
        )
