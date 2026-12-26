"""解析、切片与元数据提取共享的策略接口。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from rag_pipeline.schema import ChunkDraft, Doc, ParsedDocument


@runtime_checkable
class Parser(Protocol):
    def parse(self, doc: Doc) -> ParsedDocument: ...


@runtime_checkable
class Chunker(Protocol):
    def chunk(self, document: ParsedDocument) -> Sequence[ChunkDraft]: ...


@runtime_checkable
class MetadataExtractor(Protocol):
    def extract(self, document: ParsedDocument, chunk: ChunkDraft) -> dict[str, JsonValue]: ...


@runtime_checkable
class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...
