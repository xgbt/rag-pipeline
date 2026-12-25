"""Persistence boundary; the PostgreSQL implementation is intentionally deferred."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rag_pipeline.schema import Chunk, Doc


class Repository(Protocol):
    def save(self, doc: Doc, chunks: Sequence[Chunk]) -> None: ...
