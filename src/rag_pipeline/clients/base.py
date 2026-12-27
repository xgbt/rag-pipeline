"""外部服务边界契约。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class EmbeddingClient(Protocol):
    """传输边界；批处理与向量校验由流水线负责。

    可预期的传输、服务或响应信封错误应抛出 ``EmbeddingClientError``；
    编程错误应直接暴露。
    """

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class RerankClient(Protocol):
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...
