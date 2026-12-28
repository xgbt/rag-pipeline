"""解析、切片与元数据提取共享的策略接口（结构化 Protocol 边界）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from rag_pipeline.schema import ChunkDraft, ChunkOutcome, Doc, ParsedDocument


@runtime_checkable
class Parser(Protocol):
    """把原始 ``Doc`` 解析为统一 ``ParsedDocument`` 的解析器边界。"""

    def parse(self, doc: Doc) -> ParsedDocument:
        """解析单个输入文档；失败时抛出结构化解析错误。"""
        ...


@runtime_checkable
class Chunker(Protocol):
    """把已解析文档切分为确定性切片草稿的切分器边界。"""

    def chunk(self, document: ParsedDocument) -> Sequence[ChunkDraft]:
        """返回切片草稿序列；不依赖全局状态以保证可复现。"""
        ...


@runtime_checkable
class DocumentChunker(Protocol):
    """生成完整章节树与切片结果的领域服务边界。"""

    def chunk_document(self, document: ParsedDocument) -> ChunkOutcome:
        """返回补充章节后的文档与切片草稿。"""
        ...


@runtime_checkable
class MetadataExtractor(Protocol):
    """从文档与切片提取领域标签等 metadata 的提取器边界。"""

    def extract(self, document: ParsedDocument, chunk: ChunkDraft) -> dict[str, JsonValue]:
        """返回待合并进 ``chunk.metadata`` 的 JSON 安全字段。"""
        ...


@runtime_checkable
class TokenCounter(Protocol):
    """Token 计数边界，用于切片预算与 token_count 元数据。"""

    def count(self, text: str) -> int:
        """返回文本的确定性 Token 数。"""
        ...
