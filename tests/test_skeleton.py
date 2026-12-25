from __future__ import annotations

from typer.testing import CliRunner

from rag_pipeline.cli import app
from rag_pipeline.config import Settings
from rag_pipeline.schema import Doc, ParsedDocument, ParserInfo


def test_cli_help_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "eval" in result.output


def test_cli_commands_are_runnable_placeholders() -> None:
    runner = CliRunner()

    ingest_result = runner.invoke(app, ["ingest", "demo.md"])
    eval_result = runner.invoke(app, ["eval"])

    assert ingest_result.exit_code == 0
    assert "[todo] ingest: demo.md" in ingest_result.output
    assert eval_result.exit_code == 0
    assert "[todo] eval: eval/golden.jsonl" in eval_result.output


def test_contracts_and_settings_import_cleanly() -> None:
    doc = Doc(source_uri="demo.md", raw_content=b"hello")
    parsed = ParsedDocument(
        source_uri="demo.md",
        normalized_markdown="hello",
        parser_info=ParserInfo(name="plaintext", route="native"),
    )
    settings = Settings(_env_file=None)

    assert doc.source_uri == "demo.md"
    assert parsed.normalized_markdown == "hello"
    assert settings.database_url.startswith("postgresql://")
