"""解析器测试使用的轻量替身。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from rag_pipeline.parsers.ocr import _OCRItem
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkIdentity,
    Doc,
    ParsedDocument,
    ParserInfo,
    VersionPublication,
)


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
class FakeTableRecognizer:
    """返回固定行列文本的表格重建替身，用于验证模型接入路径。"""

    rows: tuple[tuple[str, ...], ...]
    name: str = "fake_table"
    calls: list[tuple[bytes, tuple[_OCRItem, ...]]] = field(default_factory=list)

    def __call__(
        self,
        image: bytes,
        items: Sequence[_OCRItem],
    ) -> tuple[tuple[str, ...], ...]:
        self.calls.append((image, tuple(items)))
        return self.rows


@dataclass(slots=True)
class FailingTableRecognizer:
    """模拟表格模型不可用的重建替身，用于验证几何退化路径。"""

    name: str = "failing_table"

    def __call__(
        self,
        image: bytes,
        items: Sequence[_OCRItem],
    ) -> tuple[tuple[str, ...], ...] | None:
        raise RuntimeError("表格模型不可用")


@dataclass(slots=True)
class FakeTableEngine:
    """返回固定 HTML 的 RapidTable 引擎替身。"""

    html: str
    calls: list[bytes] = field(default_factory=list)

    def __call__(
        self,
        image: bytes,
        *,
        ocr_results: Sequence[object] | None = None,
    ) -> object:
        self.calls.append(image)
        return type("FakeTableOutput", (), {"pred_htmls": [self.html]})()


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


@dataclass(slots=True)
class InMemoryRepository:
    """用于 CLI/编排测试的最小有状态 Repository 替身。"""

    active_versions: dict[str, ActiveVersion] = field(default_factory=dict)
    publications: list[VersionPublication] = field(default_factory=list)

    def get_active_version(self, source_uri: str) -> ActiveVersion | None:
        return self.active_versions.get(source_uri)

    def publish_version(self, publication: VersionPublication) -> None:
        self.publications.append(publication)
        source_uri = publication.document.source_uri
        base = self.active_versions.get(source_uri)
        identities = {chunk.chunk_id: chunk for chunk in base.chunks} if base is not None else {}
        for ready in publication.ready_chunks:
            identities[ready.draft.chunk_id] = ChunkIdentity(
                chunk_id=ready.draft.chunk_id,
                chunk_hash=ready.draft.chunk_hash,
            )
        for chunk_id in publication.obsolete_ids:
            identities.pop(chunk_id, None)
        self.active_versions[source_uri] = ActiveVersion(
            source_uri=source_uri,
            version_id=publication.version_id,
            doc_hash=publication.doc_hash,
            chunks=list(identities.values()),
        )
