"""RapidOCR 轻量 PDF 解析器测试。"""

from __future__ import annotations

import importlib

import pytest

from rag_pipeline.errors import ParseFailedError, UnsupportedInputError
from rag_pipeline.parsers import PDFParser, RapidOCRPDFParser
from rag_pipeline.schema import Doc
from tests.fakes import FakeOCREngine, FakeOCRResult
from tests.fixture_builders import make_scanned_pdf


def _box(
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> tuple[tuple[float, float], ...]:
    return ((left, top), (right, top), (right, bottom), (left, bottom))


def test_rapidocr_parser_orders_boxes_and_builds_page_mapping() -> None:
    result = FakeOCRResult(
        txts=("第二行", "右侧", "首行"),
        boxes=(
            _box(10, 100, 120, 116),
            _box(150, 101, 200, 118),
            _box(10, 20, 120, 36),
        ),
    )
    engine = FakeOCREngine(result=result)
    parser = RapidOCRPDFParser(
        engine_factory=lambda: engine,
        version="test",
    )

    parsed = parser.parse(
        Doc(
            source_uri="scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert len(engine.calls) == 1
    assert engine.calls[0].startswith(b"\x89PNG")
    assert parsed.title == "首行"
    assert parsed.normalized_markdown == "首行\n\n第二行 右侧"
    assert parsed.parser_info.name == "rapidocr"
    assert parsed.parser_info.version == "test"
    assert parsed.parser_info.route == "ocr"
    assert parsed.parser_info.metadata["line_count"] == 2
    assert parsed.parser_info.metadata["empty_pages"] == []
    assert parsed.metadata["page_count"] == 1
    assert len(parsed.page_mappings) == 1
    mapping = parsed.page_mappings[0]
    assert parsed.normalized_markdown[mapping.markdown_start : mapping.markdown_end] == (
        parsed.normalized_markdown
    )


def test_rapidocr_parser_handles_empty_page_with_warning() -> None:
    engine = FakeOCREngine(result=FakeOCRResult(txts=None, boxes=None))
    parser = RapidOCRPDFParser(
        engine_factory=lambda: engine,
        version="test",
    )

    parsed = parser.parse(
        Doc(
            source_uri="docs/blank-scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert parsed.normalized_markdown == ""
    assert parsed.page_mappings == []
    assert parsed.title == "blank-scan"
    assert len(parsed.warnings) == 1
    assert parsed.warnings[0].code == "ocr_empty_page"
    assert parsed.warnings[0].page == 1
    assert parsed.parser_info.metadata["empty_pages"] == [1]


def test_pdf_parser_combines_ocr_output_with_fallback_metadata() -> None:
    engine = FakeOCREngine(
        result=FakeOCRResult(
            txts=("居民体重管理核心知识",),
            boxes=(_box(20, 20, 400, 60),),
        )
    )
    parser = PDFParser(ocr_parser=RapidOCRPDFParser(engine_factory=lambda: engine, version="test"))

    parsed = parser.parse(
        Doc(
            source_uri="scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert parsed.parser_info.route == "ocr"
    assert parsed.parser_info.fallback_reason is not None
    assert "OCR" in parsed.parser_info.fallback_reason
    assert parsed.parser_info.metadata["probe"]["reason_code"] == "scanned_or_blank"
    assert parsed.warnings[-1].code == "parser_fallback"
    assert parsed.normalized_markdown == "居民体重管理核心知识"


def test_missing_ocr_dependency_raises_explicit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_import_error(name: str, package: str | None = None) -> None:
        raise ImportError(f"missing optional dependency: {name} ({package})")

    monkeypatch.setattr(importlib, "import_module", raise_import_error)
    parser = PDFParser()

    with pytest.raises(UnsupportedInputError) as exc_info:
        parser.parse(
            Doc(
                source_uri="scan.pdf",
                media_type="application/pdf",
                raw_content=make_scanned_pdf(),
            )
        )

    assert exc_info.value.details["install"] == "uv sync --extra ocr"


@pytest.mark.parametrize("raw_content", [b"", b"not a pdf document"])
def test_rapidocr_parser_rejects_corrupt_pdf(raw_content: bytes) -> None:
    parser = RapidOCRPDFParser(engine_factory=lambda: FakeOCREngine(FakeOCRResult(None, None)))

    with pytest.raises(ParseFailedError) as exc_info:
        parser.parse(
            Doc(
                source_uri="broken.pdf",
                media_type="application/pdf",
                raw_content=raw_content,
            )
        )

    assert exc_info.value.details["source_uri"] == "broken.pdf"
