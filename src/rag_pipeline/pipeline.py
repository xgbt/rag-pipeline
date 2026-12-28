"""兼容入口：旧 ``pipeline`` 路径统一转发到 ``application.ingestion``。

新代码应直接从 ``rag_pipeline.application.ingestion`` 导入；本模块保留旧
构造参数（如 ``dead_letter_path``）以支持既有调用方。
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from pathlib import Path

from rag_pipeline.application.ingestion import (
    DeltaPlanner,
    DocumentPreparer,
    EmbeddingBatchResult,
    EmbeddingFailure,
    IngestPipeline,
    IngestWorkflow,
    PlannedDocument,
    PreparedDocument,
    PublishOutcome,
    PublishRun,
    build_version_id,
    build_version_publication,
    is_current_document,
)
from rag_pipeline.application.ingestion import EmbeddingBatcher as _EmbeddingBatcher
from rag_pipeline.clients.base import EmbeddingClient
from rag_pipeline.domain import DeadLetterSink
from rag_pipeline.runtime import JsonlDeadLetterSink


class EmbeddingBatcher(_EmbeddingBatcher):
    """兼容旧 ``dead_letter_path`` 构造参数的 EmbeddingBatcher 子类。"""

    def __init__(
        self,
        *,
        client: EmbeddingClient,
        model_name: str,
        dimension: int,
        batch_size: int = 32,
        max_concurrency: int = 3,
        max_retries: int = 3,
        retry_base_delay_seconds: float = 1.0,
        jitter_ratio: float = 0.2,
        dead_letter_path: str | Path | None = "dead_letter.jsonl",
        dead_letter_sink: DeadLetterSink | None = None,
        sleep: Callable[[float], None] = time.sleep,
        uniform: Callable[[], float] = random.random,
    ) -> None:
        if dead_letter_sink is None and dead_letter_path is not None:
            dead_letter_sink = JsonlDeadLetterSink(dead_letter_path)
        super().__init__(
            client=client,
            model_name=model_name,
            dimension=dimension,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            max_retries=max_retries,
            retry_base_delay_seconds=retry_base_delay_seconds,
            jitter_ratio=jitter_ratio,
            dead_letter_sink=dead_letter_sink,
            sleep=sleep,
            uniform=uniform,
        )


__all__ = [
    "DeltaPlanner",
    "DocumentPreparer",
    "EmbeddingBatchResult",
    "EmbeddingBatcher",
    "EmbeddingFailure",
    "IngestPipeline",
    "IngestWorkflow",
    "PlannedDocument",
    "PreparedDocument",
    "PublishOutcome",
    "PublishRun",
    "build_version_id",
    "build_version_publication",
    "is_current_document",
]
