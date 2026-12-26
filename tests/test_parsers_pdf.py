"""PDF 探针、路由与原生解析测试。"""

from __future__ import annotations

import pytest

from rag_pipeline.errors import ErrorCode, ParseFailedError
from rag_pipeline.parsers import PDFParser, probe_pdf
from rag_pipeline.schema import Doc
from tests.fakes import FakeOCRPDFParser
from tests.fixture_builders import (
    make_blank_cover_pdf,
    make_complex_table_pdf,
    make_scanned_pdf,
    make_simple_text_pdf,
)


def test_simple_pdf_routes_native_and_builds_page_mappings() -> None:
    raw_content = make_simple_text_pdf()
    doc = Doc(source_uri="guide.pdf", media_type="application/pdf", raw_content=raw_content)

    probe = probe_pdf(raw_content, source_uri=doc.source_uri)
    parsed = PDFParser().parse(doc)

    assert probe.route == "native"
    assert probe.reason_code == "ok"
    assert probe.content_pages == (1, 2)
    assert parsed.parser_info.name == "pymupdf"
    assert parsed.parser_info.route == "native"
    assert parsed.parser_info.fallback_reason is None
    assert parsed.parser_info.metadata["probe"]["reason_code"] == "ok"
    assert parsed.title == "Training Guide Page 1"
    assert parsed.metadata["page_count"] == 2
    assert len(parsed.page_mappings) == 2

    for mapping, expected_page in zip(parsed.page_mappings, (1, 2), strict=True):
        page_slice = parsed.normalized_markdown[mapping.markdown_start : mapping.markdown_end]
        assert mapping.page_start == expected_page
        assert mapping.page_end == expected_page
        assert f"Training Guide Page {expected_page}" in page_slice


def test_blank_cover_pages_continue_sampling_later_pages() -> None:
    raw_content = make_blank_cover_pdf()

    probe = probe_pdf(raw_content, source_uri="covers.pdf")
    parsed = PDFParser().parse(
        Doc(source_uri="covers.pdf", media_type="application/pdf", raw_content=raw_content)
    )

    assert probe.route == "native"
    assert probe.skipped_pages == (1, 2)
    assert probe.content_pages == (3, 4, 5)
    assert [mapping.page_start for mapping in parsed.page_mappings] == [3, 4, 5]
    assert parsed.normalized_markdown.startswith("Content Page 1")


def test_scanned_pdf_routes_ocr_and_records_fallback() -> None:
    raw_content = make_scanned_pdf()
    doc = Doc(source_uri="scan.pdf", media_type="application/pdf", raw_content=raw_content)
    fake_ocr = FakeOCRPDFParser()

    probe = probe_pdf(raw_content, source_uri=doc.source_uri)
    parsed = PDFParser(ocr_parser=fake_ocr).parse(doc)

    assert probe.route == "ocr"
    assert probe.reason_code == "scanned_or_blank"
    assert probe.content_pages == ()
    assert probe.average_image_ratio >= 0.9
    assert len(fake_ocr.calls) == 1
    assert fake_ocr.calls[0] == doc
    assert parsed.parser_info.route == "ocr"
    assert parsed.parser_info.fallback_reason is not None
    assert "OCR" in parsed.parser_info.fallback_reason
    assert parsed.parser_info.metadata["probe"]["reason_code"] == "scanned_or_blank"
    assert parsed.warnings[-1].code == "parser_fallback"
    assert parsed.normalized_markdown.startswith("附件1")


def test_complex_cross_page_table_pdf_uses_native_with_layout_warning() -> None:
    raw_content = make_complex_table_pdf()
    doc = Doc(source_uri="table.pdf", media_type="application/pdf", raw_content=raw_content)

    probe = probe_pdf(raw_content, source_uri=doc.source_uri)
    parsed = PDFParser().parse(doc)

    assert probe.route == "native"
    assert probe.reason_code == "complex_table"
    assert "table_cross_page" in probe.table_flags
    assert "table_many_cols" in probe.table_flags
    assert parsed.parser_info.route == "native"
    assert parsed.parser_info.fallback_reason is None
    assert parsed.warnings[-1].code == "complex_table"
    assert "原生提取" in parsed.warnings[-1].message


@pytest.mark.parametrize("raw_content", [b"", b"not a pdf document"])
def test_corrupt_pdf_raises_parse_failed(raw_content: bytes) -> None:
    with pytest.raises(ParseFailedError) as exc_info:
        probe_pdf(raw_content, source_uri="broken.pdf")

    payload = exc_info.value.to_dict()
    assert payload["code"] == ErrorCode.PARSE_FAILED.value
    assert payload["details"]["source_uri"] == "broken.pdf"
