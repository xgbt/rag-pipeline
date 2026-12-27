"""持久化边界；PostgreSQL 实现位于 repository.postgres。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rag_pipeline.schema import ActiveVersion, VersionPublication


@runtime_checkable
class Repository(Protocol):
    def get_active_version(self, source_uri: str) -> ActiveVersion | None:
        """若存在生效版本，返回该逻辑文档的生效版本。"""
        ...

    def publish_version(self, publication: VersionPublication) -> None:
        """原子持久化文档版本并切换生效指针。

        发布过程中任一步失败时，实现必须回滚全部写入。
        """
        ...
