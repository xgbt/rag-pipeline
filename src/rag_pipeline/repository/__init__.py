"""持久化接口与 PostgreSQL 适配器。"""

from rag_pipeline.repository.base import Repository, SearchRepository
from rag_pipeline.repository.postgres import PostgresRepository

__all__ = ["PostgresRepository", "Repository", "SearchRepository"]
