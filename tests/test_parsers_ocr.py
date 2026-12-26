"""RapidOCR 轻量 PDF 解析器测试。"""

from __future__ import annotations

import importlib

import pytest

from rag_pipeline.errors import ParseFailedError, UnsupportedInputError
from rag_pipeline.parsers import PDFParser, RapidOCRPDFParser
from rag_pipeline.parsers.ocr import GeometryTableRecognizer, RapidTableRecognizer
from rag_pipeline.schema import Doc
from tests.fakes import (
    FailingTableRecognizer,
    FakeOCREngine,
    FakeOCRResult,
    FakeTableEngine,
    FakeTableRecognizer,
)
from tests.fixture_builders import make_scanned_pdf


def _box(
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> tuple[tuple[float, float], ...]:
    return ((left, top), (right, top), (right, bottom), (left, bottom))


def _table_grid_result() -> FakeOCRResult:
    """3 行 2 列对齐的 OCR 文本框，用于表格重建。"""
    return FakeOCRResult(
        txts=("Exercise", "Sets", "Squat", "3", "Plank", "2"),
        boxes=(
            _box(10, 20, 90, 36),
            _box(200, 20, 260, 36),
            _box(10, 45, 90, 61),
            _box(200, 45, 260, 61),
            _box(10, 70, 90, 86),
            _box(200, 70, 260, 86),
        ),
    )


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


def test_rapidocr_rebuilds_table_with_geometry_recognizer() -> None:
    engine = FakeOCREngine(result=_table_grid_result())
    parser = RapidOCRPDFParser(
        engine_factory=lambda: engine,
        table_recognizer_factory=GeometryTableRecognizer,
        version="test",
    )

    parsed = parser.parse(
        Doc(
            source_uri="table-scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert parsed.normalized_markdown == (
        "| Exercise | Sets |\n| --- | --- |\n| Squat | 3 |\n| Plank | 2 |"
    )
    assert parsed.parser_info.metadata["table_count"] == 1
    assert parsed.parser_info.metadata["table_recognizer"] == "geometry"
    assert parsed.parser_info.metadata["line_count"] == 0
    # 几何重建是显式选择，不产生模型缺失告警。
    assert parsed.warnings == []


def test_rapidocr_uses_table_recognizer_model_result() -> None:
    engine = FakeOCREngine(result=_table_grid_result())
    recognizer = FakeTableRecognizer(
        rows=(("动作", "组数"), ("深蹲", "3"), ("平板支撑", "2")),
    )
    parser = RapidOCRPDFParser(
        engine_factory=lambda: engine,
        table_recognizer_factory=lambda: recognizer,
        version="test",
    )

    parsed = parser.parse(
        Doc(
            source_uri="table-scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert "| 动作 | 组数 |" in parsed.normalized_markdown
    assert "| 深蹲 | 3 |" in parsed.normalized_markdown
    assert "| 平板支撑 | 2 |" in parsed.normalized_markdown
    assert len(recognizer.calls) == 1
    image, items = recognizer.calls[0]
    assert image.startswith(b"\x89PNG")
    assert len(items) == 6
    assert parsed.parser_info.metadata["table_recognizer"] == "fake_table"


def test_rapidocr_falls_back_to_geometry_when_table_model_fails() -> None:
    engine = FakeOCREngine(result=_table_grid_result())
    parser = RapidOCRPDFParser(
        engine_factory=lambda: engine,
        table_recognizer_factory=FailingTableRecognizer,
        version="test",
    )

    parsed = parser.parse(
        Doc(
            source_uri="table-scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert "| Exercise | Sets |" in parsed.normalized_markdown
    assert parsed.parser_info.metadata["table_recognizer"] == "geometry"
    assert parsed.warnings[-1].code == "ocr_table_geometry_fallback"
    assert parsed.warnings[-1].metadata["table_count"] == 1


def test_rapidocr_default_recognizer_degrades_when_model_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> object:
        if name == "rapid_table":
            raise ImportError("missing optional dependency: rapid_table")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    parser = RapidOCRPDFParser(
        engine_factory=lambda: FakeOCREngine(result=_table_grid_result()),
        version="test",
    )

    parsed = parser.parse(
        Doc(
            source_uri="table-scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert "| Exercise | Sets |" in parsed.normalized_markdown
    assert parsed.parser_info.metadata["table_recognizer"] == "geometry"
    assert any(warning.code == "ocr_table_geometry_fallback" for warning in parsed.warnings)


def test_rapidtable_recognizer_parses_html_output() -> None:
    table_engine = FakeTableEngine(
        html=(
            "<table><tr><td>动作</td><td>组数</td></tr>"
            "<tr><td>深蹲</td><td>3</td></tr>"
            "<tr><td>平板支撑</td><td>2</td></tr></table>"
        )
    )
    parser = RapidOCRPDFParser(
        engine_factory=lambda: FakeOCREngine(result=_table_grid_result()),
        table_recognizer_factory=lambda: RapidTableRecognizer(engine_factory=lambda: table_engine),
        version="test",
    )

    parsed = parser.parse(
        Doc(
            source_uri="table-scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert len(table_engine.calls) == 1
    assert parsed.normalized_markdown == (
        "| 动作 | 组数 |\n| --- | --- |\n| 深蹲 | 3 |\n| 平板支撑 | 2 |"
    )
    assert parsed.parser_info.metadata["table_recognizer"] == "rapid_table"


def test_rapidocr_keeps_plain_text_when_page_has_no_table() -> None:
    engine = FakeOCREngine(
        result=FakeOCRResult(
            txts=("居民体重管理核心知识", "第一段说明文字", "第二段说明文字"),
            boxes=(
                _box(10, 20, 300, 40),
                _box(10, 50, 300, 70),
                _box(10, 80, 300, 100),
            ),
        )
    )
    parser = RapidOCRPDFParser(engine_factory=lambda: engine, version="test")

    parsed = parser.parse(
        Doc(
            source_uri="scan.pdf",
            media_type="application/pdf",
            raw_content=make_scanned_pdf(),
        )
    )

    assert "|" not in parsed.normalized_markdown
    assert parsed.parser_info.metadata["table_count"] == 0
    assert parsed.parser_info.metadata["table_recognizer"] == "none"
    assert parsed.warnings == []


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
