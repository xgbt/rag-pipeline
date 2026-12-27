"""最小应用配置。"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag"
    embedding_api_base_url: str = "http://localhost:8080/v1"
    embedding_model_name: str = Field(default="bge-m3", min_length=1)
    embedding_dimension: int = Field(default=1024, gt=0)
    embedding_vector_version: str = Field(default="v1", min_length=1)
    chunk_max_tokens: int = 500
    chunk_overlap_ratio: float = 0.15
    tokenizer_path: str | None = None
