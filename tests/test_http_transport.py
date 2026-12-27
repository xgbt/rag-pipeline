"""urllib HTTP Transport 的最小行为测试。"""

from __future__ import annotations

import io
import json
from email.message import Message
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from rag_pipeline.clients.http import HttpTransportError, UrllibHttpTransport


class FakeResponse:
    def __init__(self, *, status: int = 200, body: bytes = b"{}") -> None:
        self.status = status
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_urllib_transport_posts_json_and_returns_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[Request, float]] = []

    def fake_urlopen(request: Request, *, timeout: float) -> FakeResponse:
        captured.append((request, timeout))
        return FakeResponse(status=200, body=b'{"ok":true}')

    monkeypatch.setattr("rag_pipeline.clients.http.urlopen", fake_urlopen)

    response = UrllibHttpTransport().post_json(
        "https://example.test/v1/embeddings",
        headers={"Authorization": "Bearer secret", "Content-Type": "application/json"},
        payload={"model": "test", "input": ["文本"]},
        timeout=3.5,
    )

    assert response.status_code == 200
    assert response.body == b'{"ok":true}'
    request, timeout = captured[0]
    assert timeout == 3.5
    assert request.full_url == "https://example.test/v1/embeddings"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer secret"
    assert json.loads(request.data.decode("utf-8")) == {"model": "test", "input": ["文本"]}


def test_urllib_transport_returns_http_error_status_and_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = HTTPError(
        url="https://example.test/v1/embeddings",
        code=503,
        msg="unavailable",
        hdrs=Message(),
        fp=io.BytesIO(b"busy"),
    )

    def fail_urlopen(request: Request, *, timeout: float) -> FakeResponse:
        raise error

    monkeypatch.setattr("rag_pipeline.clients.http.urlopen", fail_urlopen)

    response = UrllibHttpTransport().post_json(
        "https://example.test/v1/embeddings",
        headers={},
        payload={},
        timeout=1.0,
    )

    assert response.status_code == 503
    assert response.body == b"busy"


def test_urllib_transport_maps_url_error_to_retryable_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_urlopen(request: Request, *, timeout: float) -> FakeResponse:
        raise URLError("down")

    monkeypatch.setattr("rag_pipeline.clients.http.urlopen", fail_urlopen)

    with pytest.raises(HttpTransportError, match="HTTP 请求失败"):
        UrllibHttpTransport().post_json(
            "https://example.test/v1/embeddings",
            headers={},
            payload={},
            timeout=1.0,
        )
