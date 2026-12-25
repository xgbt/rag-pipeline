"""Strategy interfaces. Implementations will be added incrementally."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from rag_pipeline.schema import Chunk, Doc, Section


class Parser(Protocol):
    def parse(self, doc: Doc) -> list[Section]: ...


class Chunker(Protocol):
    def chunk(self, sections: Sequence[Section]) -> list[Chunk]: ...


class MetadataExtractor(Protocol):
    def extract(self, doc: Doc, chunk: Chunk) -> dict[str, Any]: ...
