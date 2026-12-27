"""外部服务边界契约（嵌入与重排客户端 Protocol）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class EmbeddingClient(Protocol):
    """Embedding 传输边界；批处理与向量校验由流水线负责。

    可预期的传输、服务或响应信封错误应抛出 ``EmbeddingClientError``；
    编程错误应直接暴露。
    """

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """按输入顺序返回对应文本的原始向量列表。"""
        ...


class RerankClient(Protocol):
    """重排客户端契约保留；M6 首版评测暂不启用重排。"""

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """返回与候选文档顺序一致的相关度分数。"""
        ...
