"""应用配置：统一读取 RAG_ 前缀的环境变量与本地 .env。

配置只描述参数本身，不包含密钥默认值；真实 Embedding 密钥从
``SILICONFLOW_API_KEY`` 或 ``RAG_EMBEDDING_API_KEY`` 环境变量读取。
"""

from __future__ import annotations

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """流水线的全部可配置项，默认值对应本地单机与 bge-m3 基线。"""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # M5 持久化：PostgreSQL/pgvector 连接串。
    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag"
    # M4 Embedding：端点为 OpenAI 兼容的 /v1/embeddings。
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
    # M2 切片：Token 上限与同章节相邻块的块内重叠比例。
    chunk_max_tokens: int = Field(default=500, gt=0)
    chunk_overlap_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    tokenizer_path: str | None = None
    # M6 评测：Top-K、单路候选数、RRF 平滑参数、报告路径与门禁阈值。
    eval_top_k: int = Field(default=5, gt=0)
    eval_candidate_limit: int = Field(default=20, gt=0)
    eval_rrf_k: int = Field(default=60, gt=0)
    eval_report_path: str = Field(default="eval/report.json", min_length=1)
    eval_min_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    eval_min_mrr: float | None = Field(default=None, ge=0.0, le=1.0)
