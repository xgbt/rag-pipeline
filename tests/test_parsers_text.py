"""Markdown、纯文本解析与文件加载测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_pipeline.errors import ErrorCode, ParseFailedError, UnsupportedInputError
from rag_pipeline.parsers import (
    FileParser,
    MarkdownParser,
    PlainTextParser,
    detect_document_kind,
    load_doc,
)
from rag_pipeline.schema import Doc

FIXTURES = Path(__file__).parent / "fixtures"


def test_markdown_parses_frontmatter_and_keeps_body_markdown() -> None:
    doc = load_doc(FIXTURES / "frontmatter.md")

    parsed = MarkdownParser().parse(doc)

    assert parsed.title == "训练示例"
    assert parsed.normalized_markdown.startswith("# 基础训练")
    assert "---" not in parsed.normalized_markdown.splitlines()[0]
    assert "### 常见错误" in parsed.normalized_markdown
    assert parsed.metadata["title"] == "训练示例"
    assert parsed.metadata["category"] == "strength"
    assert parsed.parser_info.name == "markdown"
    assert parsed.parser_info.route == "native"
    assert parsed.parser_info.metadata["has_frontmatter"] is True
    assert parsed.sections == []


def test_markdown_normalizes_bom_and_crlf() -> None:
    raw_content = "\ufeff# Title\r\n\r\nBody line\r\n".encode()

    parsed = MarkdownParser().parse(Doc(source_uri="bom.md", raw_content=raw_content))

    assert parsed.normalized_markdown == "# Title\n\nBody line"
    assert parsed.title == "Title"


def test_markdown_explicit_doc_title_takes_priority() -> None:
    raw_content = b"---\ntitle: Frontmatter Title\n---\n\n# Heading Title\n"

    parsed = MarkdownParser().parse(
        Doc(source_uri="title.md", title="调用方标题", raw_content=raw_content)
    )

    assert parsed.title == "调用方标题"


def test_markdown_converts_frontmatter_dates_to_json_values() -> None:
    raw_content = "---\ndate: 2026-12-25\ntags:\n  - strength\n---\n\n正文\n".encode()

    parsed = MarkdownParser().parse(Doc(source_uri="date.md", raw_content=raw_content))

    assert parsed.metadata["date"] == "2026-12-25"
    assert parsed.metadata["tags"] == ["strength"]


@pytest.mark.parametrize(
    ("raw_content", "message"),
    [
        (b"---\ntitle: demo\n\nbody without closing", "结束分隔符"),
        (b"---\ntitle: [unclosed\n---\n\nbody", "YAML"),
        (b"---\n- not\n- mapping\n---\n\nbody", "映射"),
    ],
)
def test_markdown_rejects_invalid_frontmatter(raw_content: bytes, message: str) -> None:
    with pytest.raises(ParseFailedError, match=message):
        MarkdownParser().parse(Doc(source_uri="bad.md", raw_content=raw_content))


def test_markdown_rejects_non_utf8_content() -> None:
    with pytest.raises(ParseFailedError) as exc_info:
        MarkdownParser().parse(Doc(source_uri="bad.md", raw_content=b"\xff\xfe"))

    payload = exc_info.value.to_dict()
    assert payload["code"] == ErrorCode.PARSE_FAILED.value
    assert payload["details"]["source_uri"] == "bad.md"


def test_plaintext_parser_reads_existing_fixture() -> None:
    doc = load_doc(FIXTURES / "plain.txt")

    parsed = PlainTextParser().parse(doc)

    assert parsed.title == "plain"
    assert parsed.normalized_markdown.startswith("第一段：热身和呼吸。")
    assert parsed.normalized_markdown.endswith("第二段：保持动作稳定。")
    assert parsed.parser_info.name == "plaintext"
    assert parsed.parser_info.route == "native"
    assert doc.media_type == "text/plain"


def test_file_parser_routes_markdown_and_plaintext() -> None:
    parser = FileParser()

    markdown_result = parser.parse(load_doc(FIXTURES / "frontmatter.md"))
    plaintext_result = parser.parse(Doc(source_uri="notes.txt", raw_content=b"hello"))

    assert markdown_result.parser_info.name == "markdown"
    assert plaintext_result.parser_info.name == "plaintext"
    assert plaintext_result.title == "notes"


def test_document_kind_prefers_extension_then_media_type() -> None:
    assert detect_document_kind(Doc(source_uri="docs/a.md", raw_content=b"x")) == "markdown"
    assert (
        detect_document_kind(
            Doc(source_uri="docs/a.pdf", media_type="text/plain", raw_content=b"x")
        )
        == "pdf"
    )
    assert (
        detect_document_kind(
            Doc(source_uri="upload/blob", media_type="application/pdf", raw_content=b"x")
        )
        == "pdf"
    )


def test_document_kind_rejects_unsupported_inputs() -> None:
    with pytest.raises(UnsupportedInputError, match="扩展名"):
        detect_document_kind(Doc(source_uri="legacy.rtf", raw_content=b"x"))

    with pytest.raises(UnsupportedInputError, match="媒体类型"):
        detect_document_kind(
            Doc(
                source_uri="upload/blob",
                media_type="application/octet-stream",
                raw_content=b"x",
            )
        )


def test_load_doc_maps_media_types_and_read_failures(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF")

    loaded = load_doc(pdf_path)

    assert loaded.media_type == "application/pdf"
    assert loaded.source_uri == str(pdf_path)
    assert loaded.raw_content == b"%PDF"

    with pytest.raises(ParseFailedError, match="无法读取"):
        load_doc(tmp_path / "missing.pdf")
