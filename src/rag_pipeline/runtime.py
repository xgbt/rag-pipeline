"""组合根：把 Settings、适配器与用例装配为可执行对象。

摄取与评测必须使用同一套切片参数、Token 计数器和 Embedding 配置，
本模块集中管理从配置到具体实现的装配，避免 CLI 与评测各自拼装导致漂移。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_pipeline.application.evaluation import EvalRunner
from rag_pipeline.application.ingestion import (
    DeltaPlanner,
    DocumentPreparer,
    EmbeddingBatcher,
    IngestPipeline,
    IngestWorkflow,
)
from rag_pipeline.chunkers import (
    FitnessTagExtractor,
    HierarchicalChunker,
    build_token_counter,
    token_counter_signature,
)
from rag_pipeline.clients import SiliconFlowEmbeddingClient
from rag_pipeline.config import Settings
from rag_pipeline.domain import (
    ChunkConfig,
    ChunkingSignature,
    DeltaPlan,
    EmbeddingBatchResult,
    EmbeddingFailure,
    EmbeddingSignature,
)
from rag_pipeline.errors import ContractValidationError
from rag_pipeline.parsers import FileParser
from rag_pipeline.repository.base import Repository, SearchRepository
from rag_pipeline.strategies import TokenCounter


class JsonlDeadLetterSink:
    """把 Embedding 最终失败记录追加写入 JSONL 文件的基础适配器。"""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def write(self, failures: Sequence[EmbeddingFailure]) -> None:
        """追加写入失败记录；不包含切片正文或密钥。"""
        if not failures:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            for failure in failures:
                handle.write(
                    json.dumps(failure.to_dict(), ensure_ascii=False, allow_nan=False) + "\n"
                )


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
        dead_letter_sink=JsonlDeadLetterSink(settings.embedding_dead_letter_path),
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


def build_document_preparer(identity: RuntimeIdentity) -> DocumentPreparer:
    """装配阶段 1-2：文件解析器与层级切片器。"""
    return DocumentPreparer(
        parser=FileParser(),
        chunker=HierarchicalChunker(
            token_counter=identity.token_counter,
            config=identity.chunk_config,
            metadata_extractor=FitnessTagExtractor(),
            embedding_signature=identity.embedding_signature,
        ),
    )


def build_ingest_workflow(
    settings: Settings,
    identity: RuntimeIdentity,
    repository: Repository,
) -> IngestWorkflow:
    """装配阶段 3-5：增量规划、批量向量化与版本发布。"""
    pipeline = IngestPipeline(
        repository=repository,
        planner=DeltaPlanner(
            chunking_signature=identity.chunking_signature,
            embedding_signature=identity.embedding_signature,
        ),
    )

    def embed_plan(plan: DeltaPlan) -> EmbeddingBatchResult:
        # 仅在确实存在 pending_embed 时才会调用，此时才要求 API Key 并创建客户端。
        batcher = build_embedding_batcher(settings)
        return batcher.embed_chunks(plan.document.source_uri, plan.pending_embed)

    return IngestWorkflow(pipeline=pipeline, embed_plan=embed_plan)


def build_eval_runner(
    settings: Settings,
    identity: RuntimeIdentity,
    repository: SearchRepository,
    *,
    code_version: str,
    parser_versions: Sequence[str],
) -> EvalRunner:
    """装配评测用例：共享运行时身份、检索端口与问题向量化回调。"""
    return EvalRunner(
        repository=repository,
        embed_questions=lambda questions: embed_texts_in_batches(settings, questions),
        embedding_signature=identity.embedding_signature,
        chunking_signature=identity.chunking_signature,
        code_version=code_version,
        parser_versions=parser_versions,
        top_k=settings.eval_top_k,
        candidate_limit=settings.eval_candidate_limit,
        rrf_k=settings.eval_rrf_k,
    )
