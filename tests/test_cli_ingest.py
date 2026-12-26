"""CLI ingest 命令的解析输出与错误处理测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from rag_pipeline.cli import app
from tests.fixture_builders import make_table_pdf

FIXTURES = Path(__file__).parent / "fixtures"


def test_cli_ingest_prints_parse_summary() -> None:
    result = CliRunner().invoke(app, ["ingest", str(FIXTURES / "frontmatter.md")])

    assert result.exit_code == 0
    assert "标题: 训练示例" in result.output
    assert "解析器: markdown (native)" in result.output
    assert "正文长度:" in result.output
    assert "页码映射: 0 段" in result.output
    assert "M1 仅完成解析" in result.output


def test_cli_ingest_json_output_matches_parsed_document() -> None:
    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["schema_version"] == "0.1.0"
    assert payload["title"] == "训练示例"
    assert payload["normalized_markdown"].startswith("# 基础训练")
    assert payload["parser_info"]["name"] == "markdown"
    assert payload["parser_info"]["route"] == "native"
    assert payload["metadata"]["category"] == "strength"


def test_cli_ingest_pdf_json_output_is_clean(tmp_path: Path) -> None:
    pdf = tmp_path / "table.pdf"
    pdf.write_bytes(make_table_pdf())

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "rag_pipeline.cli", "ingest", str(pdf), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["title"] == "Table fixture guide"
    assert "| Exercise | Sets |" in payload["normalized_markdown"]


def test_cli_ingest_reports_structured_error(tmp_path: Path) -> None:
    unsupported = tmp_path / "legacy.rtf"
    unsupported.write_text("demo", encoding="utf-8")

    result = CliRunner().invoke(app, ["ingest", str(unsupported)])

    assert result.exit_code == 1
    combined_output = result.output + getattr(result, "stderr", "")
    assert "unsupported_input" in combined_output
    assert "不支持的文档扩展名" in combined_output
