"""CLI `ingest --embed` 的 Mock Transport 端到端测试。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from rag_pipeline.cli import app
from rag_pipeline.clients.http import HttpResponse

FIXTURES = Path(__file__).parent / "fixtures"


class FakeEmbeddingTransport:
    def __init__(self, *, status_code: int = 200, model: str = "test-model") -> None:
        self.status_code = status_code
        self.model = model
        self.calls: list[dict[str, object]] = []

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, JsonValue],
        timeout: float,
    ) -> HttpResponse:
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": dict(payload),
                "timeout": timeout,
            }
        )
        if self.status_code != 200:
            payload_body = {"message": "failure"}
        else:
            inputs = payload["input"]
            assert isinstance(inputs, list)
            payload_body = {
                "model": self.model,
                "data": [
                    {"index": index, "embedding": [float(index + 1), 0.5]}
                    for index, _ in enumerate(inputs)
                ],
            }
        return HttpResponse(
            status_code=self.status_code,
            body=json.dumps(payload_body).encode("utf-8"),
        )


def embedding_env(
    base_url: str,
    dead_letter_path: Path,
    *,
    max_retries: int = 0,
) -> dict[str, str]:
    return {
        "SILICONFLOW_API_KEY": "test-key",
        "RAG_EMBEDDING_API_BASE_URL": base_url,
        "RAG_EMBEDDING_MODEL_NAME": "test-model",
        "RAG_EMBEDDING_DIMENSION": "2",
        "RAG_EMBEDDING_BATCH_SIZE": "32",
        "RAG_EMBEDDING_MAX_CONCURRENCY": "2",
        "RAG_EMBEDDING_MAX_RETRIES": str(max_retries),
        "RAG_EMBEDDING_DEAD_LETTER_PATH": str(dead_letter_path),
    }


def install_fake_transport(
    monkeypatch: pytest.MonkeyPatch,
    transport: FakeEmbeddingTransport,
) -> None:
    monkeypatch.setattr(
        "rag_pipeline.clients.siliconflow.UrllibHttpTransport",
        lambda: transport,
    )


def test_cli_embed_calls_siliconflow_compatible_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeEmbeddingTransport()
    install_fake_transport(monkeypatch, transport)
    dead_letter = tmp_path / "dead_letter.jsonl"

    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--embed"],
        env=embedding_env("http://fake.local/v1", dead_letter),
    )

    assert result.exit_code == 0
    assert "模型: test-model" in result.output
    assert "向量维度: 2" in result.output
    assert "待向量化: 2" in result.output
    assert "已完成: 2" in result.output
    assert "失败: 0" in result.output
    assert "test-key" not in result.output
    assert not dead_letter.exists()

    assert len(transport.calls) == 1
    request = transport.calls[0]
    assert request["url"] == "http://fake.local/v1/embeddings"
    assert request["headers"] == {
        "Authorization": "Bearer test-key",
        "Content-Type": "application/json",
    }
    payload = request["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == "test-model"
    assert len(payload["input"]) == 2


def test_cli_embed_json_outputs_ready_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeEmbeddingTransport()
    install_fake_transport(monkeypatch, transport)
    dead_letter = tmp_path / "dead_letter.jsonl"

    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--embed", "--json"],
        env=embedding_env("http://fake.local/v1", dead_letter),
    )

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["schema_version"] == "0.1.0"
    assert payload["model_name"] == "test-model"
    assert payload["dimension"] == 2
    assert len(payload["ready_chunks"]) == 2
    assert payload["failures"] == []
    assert payload["ready_chunks"][0]["embedding"]["vector"] == [1.0, 0.5]


def test_cli_embed_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.delenv("RAG_EMBEDDING_API_KEY", raising=False)

    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--embed"],
        env={
            "RAG_EMBEDDING_API_BASE_URL": "http://fake.local/v1",
            "RAG_EMBEDDING_MODEL_NAME": "test-model",
            "RAG_EMBEDDING_DIMENSION": "2",
        },
    )

    assert result.exit_code == 1
    assert "validation_failed" in result.output
    assert "缺少硅基流动 Embedding API Key" in result.output


def test_cli_embed_failure_writes_dead_letters_and_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeEmbeddingTransport(status_code=401)
    install_fake_transport(monkeypatch, transport)
    dead_letter = tmp_path / "dead_letter.jsonl"

    result = CliRunner().invoke(
        app,
        ["ingest", str(FIXTURES / "frontmatter.md"), "--embed"],
        env=embedding_env("http://fake.local/v1", dead_letter),
    )

    assert result.exit_code == 1
    assert "失败: 2" in result.output
    assert str(dead_letter) in result.output
    entries = [json.loads(line) for line in dead_letter.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2
    assert {entry["error_type"] for entry in entries} == {"api_rejected"}
    assert "test-key" not in dead_letter.read_text(encoding="utf-8")


def test_cli_embed_rejects_conflicting_output_modes() -> None:
    for option in ("--dry-run", "--chunks"):
        result = CliRunner().invoke(
            app,
            ["ingest", str(FIXTURES / "frontmatter.md"), "--embed", option],
        )
        assert result.exit_code == 2
        assert "--embed 不能与 --dry-run 或 --chunks 同时使用" in result.output
