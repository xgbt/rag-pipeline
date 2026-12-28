"""多格式压力评测集的生成、金标一致性与版式覆盖测试。"""

from __future__ import annotations

from pathlib import Path

from eval.diverse.generate import CASE_SPECS, SOURCE_PREFIX, build_corpus, build_golden

from rag_pipeline.eval import load_golden_cases
from rag_pipeline.parsers import FileParser
from rag_pipeline.schema import Doc

ROOT = Path(__file__).parents[1]
DIVERSE_ROOT = ROOT / "eval" / "diverse"


def _parse(filename: str, raw_content: bytes):
    return FileParser().parse(
        Doc(
            source_uri=f"{SOURCE_PREFIX}/{filename}",
            media_type={
                ".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".txt": "text/plain",
                ".md": "text/markdown",
                ".markdown": "text/markdown",
            }[Path(filename).suffix],
            raw_content=raw_content,
        )
    )


def test_diverse_corpus_covers_supported_formats_and_layouts() -> None:
    corpus = build_corpus()

    assert len(corpus) == 11
    assert {Path(filename).suffix for filename in corpus} == {
        ".md",
        ".markdown",
        ".txt",
        ".docx",
        ".pdf",
    }

    two_column_en = _parse("05_pdf_two_column_en.pdf", corpus["05_pdf_two_column_en.pdf"])
    en_markdown = two_column_en.normalized_markdown
    en_markers = ["Aerobic Base", "Tempo Workouts", "Interval Sessions", "Race Taper"]
    assert [en_markdown.index(marker) for marker in en_markers] == sorted(
        en_markdown.index(marker) for marker in en_markers
    )

    two_column_zh = _parse("06_pdf_two_column_zh.pdf", corpus["06_pdf_two_column_zh.pdf"])
    zh_markdown = two_column_zh.normalized_markdown
    zh_markers = ["基础评估", "下肢力量", "平衡进阶", "安全边界"]
    assert [zh_markdown.index(marker) for marker in zh_markers] == sorted(
        zh_markdown.index(marker) for marker in zh_markers
    )

    cross_page = _parse("07_pdf_cross_page_table.pdf", corpus["07_pdf_cross_page_table.pdf"])
    assert cross_page.parser_info.metadata["tables"]["cross_page_stitched"] == 1
    assert "Creatine" in cross_page.normalized_markdown
    assert "Probiotic" in cross_page.normalized_markdown

    long_pdf = _parse("08_pdf_long_sections.pdf", corpus["08_pdf_long_sections.pdf"])
    assert "## Carbohydrate Loading" in long_pdf.normalized_markdown
    assert "## Post-Race Recovery" in long_pdf.normalized_markdown


def test_diverse_golden_matches_generated_corpus_and_current_chunking() -> None:
    committed = load_golden_cases(DIVERSE_ROOT / "golden.jsonl")
    regenerated = build_golden()

    assert len(committed) == len(regenerated) == len(CASE_SPECS) == 41
    assert [case.model_dump() for case in committed] == [case.model_dump() for case in regenerated]
    assert len({case.case_id for case in committed}) == len(committed)
    assert all(case.dataset_version == "fitness-diverse-v1" for case in committed)
