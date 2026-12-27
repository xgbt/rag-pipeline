"""硅基流动 Embedding 客户端请求格式、响应校验与错误分类测试。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest
from pydantic import JsonValue

from rag_pipeline.clients.errors import EmbeddingClientError
from rag_pipeline.clients.http import HttpResponse, HttpTransportError
from rag_pipeline.clients.siliconflow import SiliconFlowEmbeddingClient


@dataclass
class FakeTransport:
    """记录请求并返回预置响应的 HTTP Transport 替身。"""

    responses: list[HttpResponse | Exception]
    calls: list[dict[str, object]] = field(default_factory=list)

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
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def make_response(
    payload: object,
    *,
    status_code: int = 200,
    model: str = "BAAI/bge-m3",
    vectors: list[list[object]] | None = None,
) -> HttpResponse:
    if payload is None:
        assert vectors is not None
        payload = {
            "model": model,
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(vectors)
            ],
        }
    return HttpResponse(status_code=status_code, body=json.dumps(payload).encode("utf-8"))


def make_client(transport: FakeTransport) -> SiliconFlowEmbeddingClient:
    return SiliconFlowEmbeddingClient(
        base_url="https://api.siliconflow.cn/v1",
        api_key="test-secret",
        model_name="BAAI/bge-m3",
        timeout_seconds=12.5,
        transport=transport,
    )


def test_client_posts_text_batch_and_orders_normalized_vectors() -> None:
    transport = FakeTransport(
        responses=[
            make_response(
                None,
                vectors=[[0.1, 0.2], [3.0, 4.0]],
            )
        ]
    )
    # 调换 index 顺序，确认客户端按 index 恢复请求顺序。
    original = json.loads(transport.responses[0].body.decode("utf-8"))
    original["data"].reverse()
    transport.responses[0] = HttpResponse(
        status_code=200,
        body=json.dumps(original).encode("utf-8"),
    )

    vectors = make_client(transport).embed(["深蹲动作", "卧推动作"])

    assert transport.calls == [
        {
            "url": "https://api.siliconflow.cn/v1/embeddings",
            "headers": {
                "Authorization": "Bearer test-secret",
                "Content-Type": "application/json",
            },
            "payload": {
                "model": "BAAI/bge-m3",
                "input": ["深蹲动作", "卧推动作"],
            },
            "timeout": 12.5,
        }
    ]
    assert vectors[0] == [0.1, 0.2]
    assert vectors[1] == [3.0, 4.0]


def test_client_empty_input_does_not_call_transport() -> None:
    transport = FakeTransport(responses=[])

    assert make_client(transport).embed([]) == []
    assert transport.calls == []


@pytest.mark.parametrize(
    ("payload", "expected_error_type"),
    [
        (
            {
                "model": "other-model",
                "data": [{"index": 0, "embedding": [0.1, 0.2]}],
            },
            "contract_error",
        ),
        (
            {
                "model": "BAAI/bge-m3",
                "data": [],
            },
            "contract_error",
        ),
        (
            {
                "model": "BAAI/bge-m3",
                "data": [{"index": 0, "embedding": "not-a-vector"}],
            },
            "contract_error",
        ),
        (
            {
                "model": "BAAI/bge-m3",
                "data": [{"index": 0}],
            },
            "contract_error",
        ),
        (
            {
                "model": "BAAI/bge-m3",
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 0, "embedding": [0.3, 0.4]},
                ],
            },
            "contract_error",
        ),
    ],
)
def test_client_rejects_invalid_response_contract(
    payload: object,
    expected_error_type: str,
) -> None:
    transport = FakeTransport(responses=[make_response(payload)])

    with pytest.raises(EmbeddingClientError) as exc_info:
        make_client(transport).embed(["a", "b"])

    assert exc_info.value.retryable is False
    assert exc_info.value.error_type == expected_error_type


def test_client_rejects_non_json_response() -> None:
    transport = FakeTransport(responses=[HttpResponse(status_code=200, body=b"not-json")])

    with pytest.raises(EmbeddingClientError) as exc_info:
        make_client(transport).embed(["a"])

    assert exc_info.value.retryable is False
    assert exc_info.value.error_type == "contract_error"


@pytest.mark.parametrize(
    ("status_code", "retryable", "error_type"),
    [
        (429, True, "rate_limited"),
        (500, True, "server_error"),
        (503, True, "server_error"),
        (400, False, "api_rejected"),
        (401, False, "api_rejected"),
        (302, False, "unexpected_status"),
    ],
)
def test_client_classifies_http_status_for_retry_policy(
    status_code: int,
    retryable: bool,
    error_type: str,
) -> None:
    transport = FakeTransport(responses=[make_response({}, status_code=status_code)])

    with pytest.raises(EmbeddingClientError) as exc_info:
        make_client(transport).embed(["a"])

    assert exc_info.value.retryable is retryable
    assert exc_info.value.error_type == error_type
    assert exc_info.value.details["status_code"] == status_code


def test_client_maps_transport_failure_to_retryable_error() -> None:
    transport = FakeTransport(responses=[HttpTransportError("timeout")])

    with pytest.raises(EmbeddingClientError) as exc_info:
        make_client(transport).embed(["a"])

    assert exc_info.value.retryable is True
    assert exc_info.value.error_type == "transport_error"
