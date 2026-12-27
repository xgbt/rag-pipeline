from __future__ import annotations

import pytest
from typer.testing import CliRunner

from rag_pipeline.cli import app
from rag_pipeline.config import Settings
from rag_pipeline.schema import Doc, ParsedDocument, ParserInfo


def test_cli_help_lists_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "eval" in result.output


def test_cli_eval_help_lists_gate_options() -> None:
    result = CliRunner().invoke(app, ["eval", "--help"])

    assert result.exit_code == 0
    assert "--min-recall" in result.output
    assert "--min-mrr" in result.output
    assert "--baseline" in result.output
    assert "--output" in result.output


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
    assert settings.embedding_api_base_url == "https://api.siliconflow.cn/v1"
    assert settings.embedding_model_name == "BAAI/bge-m3"
    assert settings.embedding_dimension == 1024
    assert settings.embedding_vector_version == "v1"
    assert settings.embedding_batch_size == 32
    assert settings.embedding_max_concurrency == 3
    assert settings.embedding_max_retries == 3
    assert settings.eval_top_k == 5
    assert settings.eval_candidate_limit == 20
    assert settings.eval_rrf_k == 60
    assert settings.eval_report_path == "eval/report.json"
    assert settings.eval_min_recall is None
    assert settings.eval_min_mrr is None


@pytest.mark.parametrize(
    "env_name",
    ["SILICONFLOW_API_KEY", "RAG_EMBEDDING_API_KEY"],
)
def test_settings_loads_embedding_key_from_supported_env(
    env_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.delenv("RAG_EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv(env_name, "secret-value")

    settings = Settings(_env_file=None)

    assert settings.embedding_api_key is not None
    assert settings.embedding_api_key.get_secret_value() == "secret-value"
    assert "secret-value" not in repr(settings)
