"""CLI ingest 命令的解析输出与错误处理测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_pipeline.cli import app
from rag_pipeline.schema import ActiveVersion, ChunkIdentity
from tests.fakes import InMemoryRepository
from tests.fixture_builders import make_table_pdf

FIXTURES = Path(__file__).parent / "fixtures"


def install_repository(
    monkeypatch: pytest.MonkeyPatch,
    repository: InMemoryRepository | None = None,
) -> InMemoryRepository:
    repo = repository or InMemoryRepository()
    monkeypatch.setattr("rag_pipeline.cli._create_repository", lambda settings: repo)
    return repo


def test_cli_ingest_prints_parse_summary() -> None:
    result = CliRunner().invoke(app, ["ingest", str(FIXTURES / "frontmatter.md")])

    assert result.exit_code == 0
    assert "标题: 训练示例" in result.output
    assert "解析器: markdown (native)" in result.output
    assert "正文长度:" in result.output
    assert "页码映射: 0 段" in result.output
    assert "章节数: 4" in result.output
    assert "切片数: 2" in result.output
    assert "可用 --dry-run 查看增量计划" in result.output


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
    assert len(payload["sections"]) == 4
    assert payload["sections"][1]["title"] == "基础训练"


def test_cli_ingest_dry_run_prints_initial_delta_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_repository(monkeypatch)
    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--dry-run"],
    )

    assert result.exit_code == 0
    assert "文档指纹:" in result.output
    assert "基线版本: 无" in result.output
    assert "未变化: 0" in result.output
    assert "待向量化: 2" in result.output
    assert "待淘汰: 0" in result.output
    assert "只读 PostgreSQL 生效版本" in result.output


def test_cli_ingest_dry_run_json_outputs_delta_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_repository(monkeypatch)
    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--dry-run", "--json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["schema_version"] == "0.1.0"
    assert payload["document"]["source_uri"].endswith("frontmatter.md")
    assert payload["document"]["base_version_id"] is None
    assert payload["document"]["target_version_id"] is None
    assert len(payload["document"]["doc_hash"]) == 64
    assert payload["unchanged"] == []
    assert len(payload["pending_embed"]) == 2
    assert payload["obsolete_ids"] == []


def test_cli_ingest_dry_run_uses_active_database_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = install_repository(monkeypatch)
    initial = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--dry-run", "--json"],
    )
    payload = json.loads(initial.output)
    source_uri = payload["document"]["source_uri"]
    repository.active_versions[source_uri] = ActiveVersion(
        source_uri=source_uri,
        version_id="version-1",
        doc_hash=payload["document"]["doc_hash"],
        chunks=[
            ChunkIdentity(chunk_id=chunk["chunk_id"], chunk_hash=chunk["chunk_hash"])
            for chunk in payload["pending_embed"]
        ],
    )

    repeated = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--dry-run", "--json"],
    )

    assert repeated.exit_code == 0
    repeated_payload = json.loads(repeated.output)
    assert repeated_payload["document"]["base_version_id"] == "version-1"
    assert len(repeated_payload["unchanged"]) == 2
    assert repeated_payload["pending_embed"] == []
    assert repeated_payload["obsolete_ids"] == []


def test_cli_ingest_rejects_dry_run_with_chunks_output() -> None:
    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--dry-run", "--chunks"],
    )

    assert result.exit_code == 2
    assert "--chunks 与 --dry-run 不能同时使用" in result.output


def test_cli_ingest_chunks_output_lists_chunk_drafts() -> None:
    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--chunks"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert len(payload) == 2
    first = payload[0]
    assert first["context_prefix"] == "[训练示例 > 基础训练 > 深蹲]"
    assert first["embedding_text"].startswith("[训练示例 > 基础训练 > 深蹲]\n")
    assert first["metadata"]["chunk_index"] == 0
    assert len(first["chunk_hash"]) == 64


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
