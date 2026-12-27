"""Embedding 客户端的结构化异常。"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import JsonValue


class EmbeddingClientError(Exception):
    """保留稳定错误类型、重试语义与 JSON 安全上下文的客户端异常。"""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "contract_error",
        retryable: bool = False,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.retryable = retryable
        self.details: dict[str, JsonValue] = dict(details or {})
