"""DOCX 结构探针、路由与原生解析测试。"""

from __future__ import annotations

import pytest

from rag_pipeline.errors import ParseFailedError
from rag_pipeline.parsers import DocxParser, FileParser, probe_docx
from rag_pipeline.parsers import pdf as pdf_module
from rag_pipeline.schema import Doc
from tests.fixture_builders import (
    make_complex_merged_docx,
    make_inline_image_docx,
    make_simple_docx,
)


def test_simple_docx_routes_native_and_renders_markdown_table() -> None:
    raw_content = make_simple_docx()
    doc = Doc(source_uri="guide.docx", raw_content=raw_content)

    probe = probe_docx(raw_content, source_uri=doc.source_uri)
    parsed = DocxParser().parse(doc)

    assert probe.complexity_reasons == ()
    assert probe.paragraph_count >= 4
    assert probe.table_count == 1
    assert parsed.title == "训练入门"
    assert "# 训练入门" in parsed.normalized_markdown
    assert "## 深蹲" in parsed.normalized_markdown
    assert "保持膝盖与脚尖方向一致。" in parsed.normalized_markdown
    assert "| 动作 | 组数 |" in parsed.normalized_markdown
    assert "| --- | --- |" in parsed.normalized_markdown
    assert "| 深蹲 | 3 |" in parsed.normalized_markdown
    assert parsed.parser_info.name == "python-docx"
    assert parsed.parser_info.route == "native"
    assert parsed.parser_info.metadata["probe"]["table_count"] == 1
    assert parsed.page_mappings == []


def test_merged_cells_docx_uses_native_with_layout_warning() -> None:
    raw_content = make_complex_merged_docx()
    doc = Doc(source_uri="complex.docx", raw_content=raw_content)

    probe = probe_docx(raw_content, source_uri=doc.source_uri)
    parsed = DocxParser().parse(doc)

    assert "merged_cells" in probe.complexity_reasons
    assert parsed.parser_info.route == "native"
    assert parsed.parser_info.fallback_reason is None
    assert parsed.parser_info.metadata["probe"]["complexity_reasons"] == ["merged_cells"]
    assert parsed.warnings[-1].code == "docx_layout_approximation"
    assert "合并单元格" in parsed.warnings[-1].message
    assert "| 合并表头 |  | 说明 |" in parsed.normalized_markdown
    assert "| 项目 A | 10 | 备注 |" in parsed.normalized_markdown
    assert "| 项目 B | 20 |  |" in parsed.normalized_markdown
    assert parsed.normalized_markdown.count("合并表头") == 1
    assert parsed.normalized_markdown.count("备注") == 1


def test_inline_image_docx_is_detected_as_body_drawing() -> None:
    probe = probe_docx(make_inline_image_docx(), source_uri="image.docx")

    assert "body_drawing" in probe.complexity_reasons


def test_docx_routing_never_calls_pdf_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_pdf_parse(self: object, doc: Doc) -> None:
        raise AssertionError(f"DOCX 不应路由到 PDF 解析器: {doc.source_uri}")

    monkeypatch.setattr(pdf_module.PDFParser, "parse", fail_pdf_parse)
    parser = FileParser()

    simple = parser.parse(Doc(source_uri="simple.docx", raw_content=make_simple_docx()))
    complex_result = parser.parse(
        Doc(source_uri="complex.docx", raw_content=make_complex_merged_docx())
    )

    assert simple.parser_info.name == "python-docx"
    assert simple.parser_info.route == "native"
    assert complex_result.parser_info.route == "native"
    assert complex_result.warnings[-1].code == "docx_layout_approximation"


def test_corrupt_docx_raises_parse_failed() -> None:
    with pytest.raises(ParseFailedError, match="DOCX"):
        probe_docx(b"not a docx archive", source_uri="broken.docx")
