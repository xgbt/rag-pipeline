"""最小应用配置。"""

from __future__ import annotations

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag"
    embedding_api_base_url: str = Field(
        default="https://api.siliconflow.cn/v1",
        min_length=1,
    )
    embedding_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "SILICONFLOW_API_KEY",
            "RAG_EMBEDDING_API_KEY",
        ),
    )
    embedding_model_name: str = Field(default="BAAI/bge-m3", min_length=1)
    embedding_dimension: int = Field(default=1024, gt=0)
    embedding_vector_version: str = Field(default="v1", min_length=1)
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_max_concurrency: int = Field(default=3, ge=1)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)
    embedding_max_retries: int = Field(default=3, ge=0)
    embedding_retry_base_delay_seconds: float = Field(default=1.0, ge=0)
    embedding_dead_letter_path: str = Field(default="dead_letter.jsonl", min_length=1)
    chunk_max_tokens: int = 500
    chunk_overlap_ratio: float = 0.15
    tokenizer_path: str | None = None
    eval_top_k: int = Field(default=5, gt=0)
    eval_candidate_limit: int = Field(default=20, gt=0)
    eval_rrf_k: int = Field(default=60, gt=0)
    eval_report_path: str = Field(default="eval/report.json", min_length=1)
    eval_min_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    eval_min_mrr: float | None = Field(default=None, ge=0.0, le=1.0)
