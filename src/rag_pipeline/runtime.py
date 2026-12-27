"""运行时装配：把 Settings 转换为各阶段共享的身份与外部客户端。

摄取与评测必须使用同一套切片参数、Token 计数器和 Embedding 配置，
本模块是唯一从配置派生这些值的地方，避免 CLI 与评测各自拼装导致漂移。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rag_pipeline.chunkers import ChunkConfig, build_token_counter, token_counter_signature
from rag_pipeline.clients import SiliconFlowEmbeddingClient
from rag_pipeline.config import Settings
from rag_pipeline.errors import ContractValidationError
from rag_pipeline.fingerprints import ChunkingSignature, EmbeddingSignature
from rag_pipeline.pipeline.embedding import EmbeddingBatcher
from rag_pipeline.strategies import TokenCounter


@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    """由 Settings 推导出的切片与向量身份，贯穿指纹计算与各执行阶段。"""

    token_counter: TokenCounter
    chunk_config: ChunkConfig
    chunking_signature: ChunkingSignature
    embedding_signature: EmbeddingSignature


def build_runtime_identity(settings: Settings) -> RuntimeIdentity:
    """构造切片配置、Token 计数器与 Embedding 身份，供摄取和评测复用。"""
    token_counter = build_token_counter(settings.tokenizer_path)
    chunk_config = ChunkConfig(
        max_tokens=settings.chunk_max_tokens,
        overlap_ratio=settings.chunk_overlap_ratio,
    )
    return RuntimeIdentity(
        token_counter=token_counter,
        chunk_config=chunk_config,
        chunking_signature=chunk_config.fingerprint(token_counter_signature(token_counter)),
        embedding_signature=EmbeddingSignature(
            model_name=settings.embedding_model_name,
            dimension=settings.embedding_dimension,
            vector_version=settings.embedding_vector_version,
        ),
    )


def require_embedding_api_key(settings: Settings) -> str:
    """读取 Embedding API Key；缺失时抛出可读的契约错误，不泄露密钥内容。"""
    api_key = (
        settings.embedding_api_key.get_secret_value()
        if settings.embedding_api_key is not None
        else ""
    )
    if not api_key.strip():
        raise ContractValidationError(
            "缺少硅基流动 Embedding API Key",
            details={
                "env": "SILICONFLOW_API_KEY",
                "alternative_env": "RAG_EMBEDDING_API_KEY",
            },
        )
    return api_key


def build_embedding_client(settings: Settings) -> SiliconFlowEmbeddingClient:
    """使用当前 Settings 构造硅基流动 Embedding 客户端。"""
    return SiliconFlowEmbeddingClient(
        base_url=settings.embedding_api_base_url,
        api_key=require_embedding_api_key(settings),
        model_name=settings.embedding_model_name,
        timeout_seconds=settings.embedding_timeout_seconds,
    )


def build_embedding_batcher(settings: Settings) -> EmbeddingBatcher:
    """构造批量向量化执行器；批大小、并发、重试与死信路径均来自 Settings。"""
    return EmbeddingBatcher(
        client=build_embedding_client(settings),
        model_name=settings.embedding_model_name,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        max_concurrency=settings.embedding_max_concurrency,
        max_retries=settings.embedding_max_retries,
        retry_base_delay_seconds=settings.embedding_retry_base_delay_seconds,
        dead_letter_path=settings.embedding_dead_letter_path,
    )


def embed_texts_in_batches(settings: Settings, texts: Sequence[str]) -> list[list[float]]:
    """按批向量化评测问题文本；顺序与输入一致，不写入死信。"""
    text_list = list(texts)
    if not text_list:
        return []
    client = build_embedding_client(settings)
    vectors: list[list[float]] = []
    for start in range(0, len(text_list), settings.embedding_batch_size):
        vectors.extend(client.embed(text_list[start : start + settings.embedding_batch_size]))
    return vectors
