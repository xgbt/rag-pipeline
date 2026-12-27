"""硅基流动 OpenAI 兼容文本 Embedding 客户端。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import cast

from pydantic import JsonValue

from rag_pipeline.clients.errors import EmbeddingClientError
from rag_pipeline.clients.http import HttpTransport, HttpTransportError, UrllibHttpTransport


class SiliconFlowEmbeddingClient:
    """向硅基流动 ``/v1/embeddings`` 发送文本批次并解析响应信封。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout_seconds: float = 30.0,
        transport: HttpTransport | None = None,
    ) -> None:
        """校验连接参数；transport 未注入时使用标准库 urllib 实现。"""
        base_url = base_url.strip()
        api_key = api_key.strip()
        model_name = model_name.strip()
        if not base_url or not api_key or not model_name:
            raise ValueError("base_url, api_key and model_name must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        self._base_url = base_url
        self._api_key = api_key
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds
        self._transport = transport if transport is not None else UrllibHttpTransport()

    @property
    def endpoint(self) -> str:
        """兼容传入基础地址或完整 ``/embeddings`` 地址。"""
        base = self._base_url.rstrip("/")
        return base if base.endswith("/embeddings") else f"{base}/embeddings"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """发送文本批次并按响应 ``index`` 恢复请求顺序。"""
        text_list = list(texts)
        if not text_list:
            return []

        payload: dict[str, JsonValue] = {
            "model": self._model_name,
            "input": cast(JsonValue, text_list),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = self._transport.post_json(
                self.endpoint,
                headers=headers,
                payload=payload,
                timeout=self._timeout_seconds,
            )
        except HttpTransportError as exc:
            raise EmbeddingClientError(
                "硅基流动 Embedding API 网络请求失败",
                error_type="transport_error",
                retryable=True,
            ) from exc

        self._raise_for_status(response.status_code)
        try:
            decoded = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EmbeddingClientError("硅基流动 Embedding API 返回了非 JSON 响应") from exc
        if not isinstance(decoded, dict):
            raise EmbeddingClientError("Embedding API 响应顶层必须是对象")
        return self._parse_embeddings(
            cast(dict[str, object], decoded),
            expected_count=len(text_list),
        )

    def _raise_for_status(self, status_code: int) -> None:
        """按状态码区分可重试（429/5xx）与不可重试（其他 4xx）错误。"""
        if 200 <= status_code < 300:
            return
        if status_code == 429:
            raise EmbeddingClientError(
                "硅基流动 Embedding API 触发限流",
                error_type="rate_limited",
                retryable=True,
                details={"status_code": status_code},
            )
        if status_code >= 500:
            raise EmbeddingClientError(
                "硅基流动 Embedding API 服务端错误",
                error_type="server_error",
                retryable=True,
                details={"status_code": status_code},
            )
        if 400 <= status_code < 500:
            raise EmbeddingClientError(
                "硅基流动 Embedding API 拒绝请求",
                error_type="api_rejected",
                details={"status_code": status_code},
            )
        raise EmbeddingClientError(
            "硅基流动 Embedding API 返回非预期状态码",
            error_type="unexpected_status",
            details={"status_code": status_code},
        )

    def _parse_embeddings(
        self,
        payload: dict[str, object],
        *,
        expected_count: int,
    ) -> list[list[float]]:
        """校验响应信封的模型名、数量与 index，再按 index 还原顺序。"""
        response_model = payload.get("model")
        if not isinstance(response_model, str) or response_model != self._model_name:
            raise EmbeddingClientError(
                "Embedding 响应模型名与配置不一致",
                details={
                    "expected_model": self._model_name,
                    "actual_model": response_model if isinstance(response_model, str) else None,
                },
            )

        items = payload.get("data")
        if not isinstance(items, list):
            raise EmbeddingClientError("Embedding 响应缺少 data 数组")
        if len(items) != expected_count:
            raise EmbeddingClientError(
                "Embedding 响应数量与请求数量不一致",
                details={"expected": expected_count, "actual": len(items)},
            )

        ordered: list[list[float] | None] = [None] * expected_count
        for item in items:
            if not isinstance(item, dict):
                raise EmbeddingClientError("Embedding data 元素必须是对象")
            item_dict = cast(dict[str, object], item)
            index = item_dict.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise EmbeddingClientError("Embedding data 缺少有效 index")
            if index < 0 or index >= expected_count or ordered[index] is not None:
                raise EmbeddingClientError(
                    "Embedding 响应 index 越界或重复",
                    details={"index": index},
                )
            embedding = item_dict.get("embedding")
            if not isinstance(embedding, list):
                raise EmbeddingClientError("Embedding data 缺少向量数组")
            ordered[index] = cast(list[float], embedding)

        return cast(list[list[float]], ordered)
