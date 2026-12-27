"""M4 批量 Embedding：并发、重试、死信与响应契约护栏。"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import JsonValue

from rag_pipeline.clients.base import EmbeddingClient
from rag_pipeline.clients.errors import EmbeddingClientError
from rag_pipeline.clients.vectors import normalize_embedding_vector
from rag_pipeline.schema import ChunkDraft, EmbeddingRecord, ReadyChunk


@dataclass(frozen=True, slots=True)
class EmbeddingFailure:
    """单个切片最终失败后的死信记录，不包含原文或密钥。"""

    source_uri: str
    chunk_id: str
    chunk_hash: str
    attempts: int
    error_type: str
    message: str
    retryable: bool
    details: dict[str, JsonValue] = field(default_factory=dict)

    def to_dict(self) -> dict[str, JsonValue]:
        """转换为死信 JSONL 字段；不包含切片正文或密钥。"""
        return {
            "source_uri": self.source_uri,
            "chunk_id": self.chunk_id,
            "chunk_hash": self.chunk_hash,
            "attempts": self.attempts,
            "error_type": self.error_type,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    """一次批量向量化的成功与失败结果。"""

    ready_chunks: tuple[ReadyChunk, ...]
    failures: tuple[EmbeddingFailure, ...]

    @property
    def complete(self) -> bool:
        """只有零失败时，文档才具备进入发布阶段的条件。"""
        return not self.failures


class EmbeddingBatcher:
    """按批并发调用 EmbeddingClient，并对单批失败执行有限重试与死信记录。"""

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
        sleep: Callable[[float], None] = time.sleep,
        uniform: Callable[[], float] = random.random,
    ) -> None:
        """校验批量与重试参数；sleep/uniform 注入用于离线确定性测试。"""
        model_name = model_name.strip()
        if not model_name or dimension <= 0 or batch_size <= 0 or max_concurrency <= 0:
            raise ValueError(
                "model_name, dimension, batch_size and max_concurrency must be positive"
            )
        if max_retries < 0 or retry_base_delay_seconds < 0 or jitter_ratio < 0:
            raise ValueError("retry settings must not be negative")

        self._client = client
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._max_concurrency = max_concurrency
        self._max_retries = max_retries
        self._retry_base_delay_seconds = retry_base_delay_seconds
        self._jitter_ratio = jitter_ratio
        self._dead_letter_path = Path(dead_letter_path) if dead_letter_path is not None else None
        self._sleep = sleep
        self._uniform = uniform

    def embed_chunks(
        self,
        source_uri: str,
        chunks: Sequence[ChunkDraft],
    ) -> EmbeddingBatchResult:
        """只对传入切片调用 Embedding；任一失败记录后继续处理其他批次。"""
        chunk_list = tuple(chunks)
        if not chunk_list:
            return EmbeddingBatchResult(ready_chunks=(), failures=())

        batches = [
            chunk_list[index : index + self._batch_size]
            for index in range(0, len(chunk_list), self._batch_size)
        ]
        with ThreadPoolExecutor(max_workers=min(self._max_concurrency, len(batches))) as executor:
            futures = [executor.submit(self._process_batch, source_uri, batch) for batch in batches]
            results = [future.result() for future in futures]

        ready_chunks = tuple(
            ready_chunk for batch_ready, _ in results for ready_chunk in batch_ready
        )
        failures = tuple(failure for _, batch_failures in results for failure in batch_failures)
        if failures:
            self._append_dead_letters(failures)
        return EmbeddingBatchResult(ready_chunks=ready_chunks, failures=failures)

    def _process_batch(
        self,
        source_uri: str,
        batch: tuple[ChunkDraft, ...],
    ) -> tuple[tuple[ReadyChunk, ...], tuple[EmbeddingFailure, ...]]:
        """处理单批：仅对客户端标记为可重试的错误执行指数退避重试。"""
        attempts = 0
        while True:
            attempts += 1
            try:
                vectors = self._validate_vectors(
                    self._client.embed([chunk.embedding_text for chunk in batch]),
                    expected_count=len(batch),
                )
            except EmbeddingClientError as exc:
                if exc.retryable and attempts <= self._max_retries:
                    self._sleep(self._backoff_delay(attempts))
                    continue
                return (), self._failures(source_uri, batch, attempts, exc)

            ready_chunks = tuple(
                ReadyChunk(
                    draft=chunk,
                    embedding=EmbeddingRecord(
                        chunk_id=chunk.chunk_id,
                        chunk_hash=chunk.chunk_hash,
                        model_name=self._model_name,
                        dimension=self._dimension,
                        vector=vector,
                    ),
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            )
            return ready_chunks, ()

    def _validate_vectors(
        self,
        raw_vectors: list[list[float]],
        *,
        expected_count: int,
    ) -> list[list[float]]:
        """校验返回数量并对每个向量执行维度、有限数值与归一化校验。"""
        if len(raw_vectors) != expected_count:
            raise EmbeddingClientError(
                "Embedding 客户端返回的向量数量不符合请求",
                details={"expected": expected_count, "actual": len(raw_vectors)},
            )
        return [
            normalize_embedding_vector(vector, dimension=self._dimension) for vector in raw_vectors
        ]

    def _failures(
        self,
        source_uri: str,
        batch: tuple[ChunkDraft, ...],
        attempts: int,
        error: EmbeddingClientError,
    ) -> tuple[EmbeddingFailure, ...]:
        """整批失败时为批内每个切片生成一条死信记录。"""
        return tuple(
            EmbeddingFailure(
                source_uri=source_uri,
                chunk_id=chunk.chunk_id,
                chunk_hash=chunk.chunk_hash,
                attempts=attempts,
                error_type=error.error_type,
                message=error.message,
                retryable=error.retryable,
                details=error.details,
            )
            for chunk in batch
        )

    def _backoff_delay(self, attempts: int) -> float:
        """指数退避 + 抖动：base * 2^(attempts-1) * (1 + jitter)。"""
        base_delay = self._retry_base_delay_seconds * (2 ** (attempts - 1))
        return float(base_delay * (1.0 + self._jitter_ratio * self._uniform()))

    def _append_dead_letters(self, failures: Sequence[EmbeddingFailure]) -> None:
        """把最终失败追加写入 JSONL 死信文件。"""
        if self._dead_letter_path is None:
            return
        path = self._dead_letter_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            for failure in failures:
                handle.write(
                    json.dumps(failure.to_dict(), ensure_ascii=False, allow_nan=False) + "\n"
                )
