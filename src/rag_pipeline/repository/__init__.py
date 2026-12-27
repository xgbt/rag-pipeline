"""持久化接口。"""

from rag_pipeline.repository.base import Repository
from rag_pipeline.repository.postgres import PostgresRepository

__all__ = ["PostgresRepository", "Repository"]
