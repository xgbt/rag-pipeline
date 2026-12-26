"""M2 章节树构建测试。"""

from __future__ import annotations

from rag_pipeline.chunkers import build_sections
from rag_pipeline.schema import PageMapping, ParsedDocument, ParserInfo


def make_doc(
    markdown: str,
    *,
    title: str = "训练指南",
    page_mappings: list[PageMapping] | None = None,
) -> ParsedDocument:
    return ParsedDocument(
        source_uri="docs/guide.md",
        title=title,
        normalized_markdown=markdown,
        page_mappings=page_mappings or [],
        parser_info=ParserInfo(name="markdown", version="test", route="native"),
    )


def test_build_sections_builds_tree_with_preamble_and_skipped_levels() -> None:
    markdown = (
        "前言段落。\n\n"
        "# 基础训练\n\n"
        "总览。\n\n"
        "### 跳级小节\n\n"
        "跳级内容。\n\n"
        "## 力量训练\n\n"
        "力量内容。\n\n"
        "#### 深层小节\n\n"
        "深层内容。"
    )

    parsed = build_sections(make_doc(markdown))
    nodes = {node.title: node for node in parsed.sections}
    root = parsed.sections[0]

    assert root.level == 0
    assert root.title is None
    assert root.parent_id is None
    assert root.content == "前言段落。"
    assert nodes["基础训练"].parent_id == root.section_id
    assert nodes["基础训练"].content == "总览。"
    assert nodes["跳级小节"].parent_id == nodes["基础训练"].section_id
    assert nodes["力量训练"].parent_id == nodes["基础训练"].section_id
    assert nodes["深层小节"].parent_id == nodes["力量训练"].section_id
    assert [node.order for node in parsed.sections] == list(range(len(parsed.sections)))
    assert len({node.section_id for node in parsed.sections}) == len(parsed.sections)


def test_build_sections_without_headings_returns_single_root() -> None:
    parsed = build_sections(make_doc("只有正文。\n\n第二段。"))

    assert len(parsed.sections) == 1
    section = parsed.sections[0]
    assert section.level == 0
    assert section.parent_id is None
    assert section.content == "只有正文。\n\n第二段。"


def test_build_sections_ignores_headings_inside_code_fences() -> None:
    markdown = "# 标题\n\n```python\n# 注释不是标题\n```\n\n正文。"

    parsed = build_sections(make_doc(markdown))

    assert [node.title for node in parsed.sections] == [None, "标题"]
    assert "# 注释不是标题" in parsed.sections[1].content


def test_build_sections_preserves_trailing_hash_in_title() -> None:
    markdown = "## C#\n\n内容。\n\n## 标题 #\n\n内容。"

    parsed = build_sections(make_doc(markdown))

    assert [node.title for node in parsed.sections] == [None, "C#", "标题"]


def test_build_sections_maps_page_ranges_from_page_mappings() -> None:
    markdown = "前言\n\n# 第一页标题\n\n第一页正文\n\n# 第二页标题\n\n第二页正文"
    first_start = markdown.index("# 第一页标题")
    second_start = markdown.index("# 第二页标题")
    mappings = [
        PageMapping(markdown_start=0, markdown_end=first_start, page_start=1, page_end=1),
        PageMapping(
            markdown_start=first_start, markdown_end=second_start, page_start=2, page_end=2
        ),
        PageMapping(
            markdown_start=second_start,
            markdown_end=len(markdown),
            page_start=3,
            page_end=4,
        ),
    ]

    parsed = build_sections(make_doc(markdown, page_mappings=mappings))
    root, first, second = parsed.sections

    assert (root.page_start, root.page_end) == (1, 1)
    assert (first.page_start, first.page_end) == (2, 2)
    assert (second.page_start, second.page_end) == (3, 4)
