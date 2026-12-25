"""External service contracts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class EmbeddingClient(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class RerankClient(Protocol):
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...
