"""持久化与只读检索边界；PostgreSQL 实现位于 ``repository.postgres``。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from rag_pipeline.schema import ActiveVersion, ParserInfo, SearchHit, VersionPublication


@runtime_checkable
class Repository(Protocol):
    """增量发布所需的持久化边界：只读当前生效版本 + 原子发布新版本。"""

    def get_active_version(self, source_uri: str) -> ActiveVersion | None:
        """若存在生效版本，返回该逻辑文档的生效版本。"""
        ...

    def publish_version(self, publication: VersionPublication) -> None:
        """原子持久化文档版本并切换生效指针。

        发布过程中任一步失败时，实现必须回滚全部写入。
        """
        ...


@runtime_checkable
class SearchRepository(Protocol):
    """M6 检索评测依赖的只读查询边界，数据来源为 ``active_chunks`` 视图。"""

    def vector_search(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        metadata_filters: Mapping[str, JsonValue] | None = None,
    ) -> list[SearchHit]:
        """按 pgvector 余弦相似度返回候选切片。"""
        ...

    def keyword_search(
        self,
        query_text: str,
        *,
        limit: int,
        metadata_filters: Mapping[str, JsonValue] | None = None,
    ) -> list[SearchHit]:
        """按 tsvector 关键词相关度返回候选切片。"""
        ...

    def list_active_parser_infos(self) -> list[ParserInfo]:
        """返回当前生效文档版本去重后的解析器身份。"""
        ...
