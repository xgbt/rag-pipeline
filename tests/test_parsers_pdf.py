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
    make_heading_section_pdf,
    make_merged_cell_table_pdf,
    make_scanned_pdf,
    make_simple_text_pdf,
    make_table_pdf,
    make_two_column_pdf,
    make_two_column_section_pdf,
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


def test_native_pdf_orders_two_columns_before_next_column() -> None:
    raw_content = make_two_column_pdf()
    parsed = PDFParser().parse(
        Doc(source_uri="columns.pdf", media_type="application/pdf", raw_content=raw_content)
    )
    markdown = parsed.normalized_markdown

    ordered_markers = [
        "Two column reading order fixture",
        "LEFT ONE",
        "LEFT TWO",
        "LEFT THREE",
        "LEFT FOUR",
        "LEFT FIVE",
        "RIGHT ONE",
        "RIGHT TWO",
        "RIGHT THREE",
        "RIGHT FOUR",
        "RIGHT FIVE",
        "Footer after both columns.",
    ]
    positions = [markdown.index(marker) for marker in ordered_markers]
    assert positions == sorted(positions)
    assert "LEFT ONE" in markdown
    assert "RIGHT ONE" in markdown


def test_native_pdf_detects_larger_font_section_headings() -> None:
    raw_content = make_heading_section_pdf()
    parsed = PDFParser().parse(
        Doc(source_uri="headings.pdf", media_type="application/pdf", raw_content=raw_content)
    )

    assert parsed.normalized_markdown.startswith("PDF Heading Fixture")
    assert "## Warm Up Section" in parsed.normalized_markdown
    assert "## Strength Section" in parsed.normalized_markdown
    assert "## PDF Heading Fixture" not in parsed.normalized_markdown


def test_native_pdf_keeps_column_sections_together() -> None:
    raw_content = make_two_column_section_pdf()
    parsed = PDFParser().parse(
        Doc(source_uri="column-sections.pdf", media_type="application/pdf", raw_content=raw_content)
    )
    markdown = parsed.normalized_markdown

    ordered_markers = [
        "Two column section fixture",
        "LEFT SECTION",
        "Left body one",
        "Left body five",
        "RIGHT SECTION",
        "Right body one",
        "Right body five",
        "Footer after both columns.",
    ]
    positions = [markdown.index(marker) for marker in ordered_markers]
    assert positions == sorted(positions)


def test_native_pdf_joins_wrapped_lines_into_paragraph() -> None:
    raw_content = make_simple_text_pdf()
    parsed = PDFParser().parse(
        Doc(source_uri="wrapped.pdf", media_type="application/pdf", raw_content=raw_content)
    )

    assert "muscular strength. Aim for at least" in parsed.normalized_markdown
    assert "strength.\nAim for at least" not in parsed.normalized_markdown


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
    assert "表格结构还原" in parsed.warnings[-1].message


def test_native_pdf_restores_table_as_markdown_and_keeps_surrounding_text() -> None:
    raw_content = make_table_pdf()
    doc = Doc(source_uri="plan.pdf", media_type="application/pdf", raw_content=raw_content)

    parsed = PDFParser().parse(doc)
    markdown = parsed.normalized_markdown

    assert parsed.parser_info.route == "native"
    assert "| Exercise | Sets |" in markdown
    assert "| --- | --- |" in markdown
    assert "| Squat | 3 |" in markdown
    assert "| Plank | 2 |" in markdown
    # 表格内容不再被摊平成独立文本行，也不会重复出现。
    assert "Exercise\nSets" not in markdown
    assert markdown.count("Squat") == 1
    assert markdown.count("Plank") == 1
    # 表格前后的正文与标题仍然保留。
    assert markdown.startswith("Table fixture guide")
    assert markdown.endswith("Rest two minutes between sets and keep the technique stable.")
    assert parsed.parser_info.metadata["tables"] == {
        "count": 1,
        "merged_cells": 0,
        "cross_page_stitched": 0,
    }
    assert parsed.warnings == []
    assert [mapping.page_start for mapping in parsed.page_mappings] == [1]


def test_native_pdf_stitches_cross_page_table_into_single_markdown_table() -> None:
    raw_content = make_complex_table_pdf()
    doc = Doc(source_uri="table.pdf", media_type="application/pdf", raw_content=raw_content)

    parsed = PDFParser().parse(doc)
    markdown = parsed.normalized_markdown
    table_lines = [line for line in markdown.splitlines() if line.startswith("|")]

    # 两页表格拼成一张：只保留一条分隔行，续页重复表头只出现一次。
    separator = "| --- | --- | --- | --- | --- | --- | --- | --- |"
    assert table_lines.count(separator) == 1
    assert len(table_lines) == 24
    assert sum(1 for line in table_lines if line != separator) == 23
    assert markdown.count("| R1C1 |") == 1
    assert "| R14C1 |" in markdown
    assert parsed.parser_info.metadata["tables"]["cross_page_stitched"] == 1
    assert parsed.parser_info.metadata["tables"]["count"] == 1
    # 续页没有其他正文，页码区间扩展到起始页。
    assert [(mapping.page_start, mapping.page_end) for mapping in parsed.page_mappings] == [(1, 2)]
    assert markdown.startswith("Complex table fixture")


def test_native_pdf_approximates_merged_cells_without_losing_labels() -> None:
    raw_content = make_merged_cell_table_pdf()
    doc = Doc(source_uri="merged.pdf", media_type="application/pdf", raw_content=raw_content)

    parsed = PDFParser().parse(doc)
    markdown = parsed.normalized_markdown
    table_lines = [line for line in markdown.splitlines() if line.startswith("|")]

    assert "| MERGED HEADER |  | Note |" in markdown
    assert "| ItemA | 10 | SPAN ROWS |" in markdown
    assert "| ItemB | 20 |  |" in markdown
    # 合并单元格按锚点单元格近似：内容各出现一次，且表格保持等宽列。
    assert markdown.count("MERGED HEADER") == 1
    assert markdown.count("SPAN ROWS") == 1
    assert all(line.count("|") == 4 for line in table_lines)
    assert parsed.parser_info.metadata["tables"]["merged_cells"] == 2
    merged_warnings = [
        warning for warning in parsed.warnings if warning.code == "pdf_table_merged_cells"
    ]
    assert len(merged_warnings) == 1
    assert merged_warnings[0].metadata["merged_cells"] == 2
    assert "Closing paragraph after the merged table stays readable." in markdown


def test_native_pdf_without_tables_keeps_plain_text_output() -> None:
    raw_content = make_simple_text_pdf()
    doc = Doc(source_uri="guide.pdf", media_type="application/pdf", raw_content=raw_content)

    parsed = PDFParser().parse(doc)

    assert "|" not in parsed.normalized_markdown
    assert parsed.parser_info.metadata["tables"] == {
        "count": 0,
        "merged_cells": 0,
        "cross_page_stitched": 0,
    }
    assert parsed.warnings == []
    assert parsed.title == "Training Guide Page 1"


@pytest.mark.parametrize("raw_content", [b"", b"not a pdf document"])
def test_corrupt_pdf_raises_parse_failed(raw_content: bytes) -> None:
    with pytest.raises(ParseFailedError) as exc_info:
        probe_pdf(raw_content, source_uri="broken.pdf")

    payload = exc_info.value.to_dict()
    assert payload["code"] == ErrorCode.PARSE_FAILED.value
    assert payload["details"]["source_uri"] == "broken.pdf"
