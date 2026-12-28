"""摄取应用服务：文档准备、增量规划、批量向量化与版本发布编排。"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

from rag_pipeline.clients.base import EmbeddingClient
from rag_pipeline.domain import (
    DEFAULT_CHUNKING_SIGNATURE,
    DEFAULT_EMBEDDING_SIGNATURE,
    ActiveVersion,
    ChunkDraft,
    ChunkingSignature,
    ChunkOutcome,
    DeadLetterSink,
    DeltaPlan,
    Doc,
    EmbeddingBatchResult,
    EmbeddingClientError,
    EmbeddingFailure,
    EmbeddingRecord,
    EmbeddingSignature,
    ParsedDocument,
    ReadyChunk,
    VersionPublication,
    build_version_id,
    build_version_publication,
    is_current_document,
    normalize_embedding_vector,
    plan_delta,
)
from rag_pipeline.repository.base import Repository
from rag_pipeline.strategies import DocumentChunker, Parser

EmbedPlan = Callable[[DeltaPlan], EmbeddingBatchResult]


@dataclass(frozen=True, slots=True)
class PreparedDocument:
    """阶段 1-2 产物：已填章节树的文档与确定性切片草稿。"""

    document: ParsedDocument
    chunks: tuple[ChunkDraft, ...]


@dataclass(frozen=True, slots=True)
class PlannedDocument:
    """阶段 3 产物：读取到的真实生效版本与只读增量计划。"""

    active_version: ActiveVersion | None
    plan: DeltaPlan


@dataclass(frozen=True, slots=True)
class PublishOutcome:
    """阶段 5 产物：发布结果状态与对应版本 ID。

    - ``unchanged``：生效版本已与当前文档完全一致，未调用 Embedding 与写库；
    - ``embedding_failed``：存在失败切片，整篇文档不发布；
    - ``published``：新版本已原子切换为生效版本。
    """

    status: Literal["unchanged", "published", "embedding_failed"]
    publication: VersionPublication | None
    current_version_id: str | None


@dataclass(frozen=True, slots=True)
class PublishRun:
    """发布模式的完整结果：Embedding 批量结果与发布状态。"""

    embedding: EmbeddingBatchResult
    outcome: PublishOutcome


class DocumentPreparer:
    """阶段 1-2：把原始文档解析为章节树并切成带标签的确定性切片。"""

    def __init__(self, *, parser: Parser, chunker: DocumentChunker) -> None:
        self._parser = parser
        self._chunker = chunker

    def prepare(self, doc: Doc) -> PreparedDocument:
        """执行 M1 解析与 M2 切片，返回附带表格拆分告警的文档与切片。"""
        parsed = self._parser.parse(doc)
        outcome: ChunkOutcome = self._chunker.chunk_document(parsed)
        return PreparedDocument(document=outcome.document, chunks=outcome.chunks)


class DeltaPlanner:
    """基于领域策略的增量规划器；保留可选仓储以便单步调用 ``plan()``。"""

    def __init__(
        self,
        *,
        repository: Repository | None = None,
        chunking_signature: ChunkingSignature | None = None,
        embedding_signature: EmbeddingSignature | None = None,
    ) -> None:
        self._repository = repository
        self._chunking_signature = chunking_signature or DEFAULT_CHUNKING_SIGNATURE
        self._embedding_signature = embedding_signature or DEFAULT_EMBEDDING_SIGNATURE

    def plan(self, document: ParsedDocument, chunks: Sequence[ChunkDraft]) -> DeltaPlan:
        """读取当前文档的生效版本并生成计划；不调用任何写接口。"""
        active_version = (
            self._repository.get_active_version(document.source_uri)
            if self._repository is not None
            else None
        )
        return self.plan_against(document, chunks, active_version)

    def plan_against(
        self,
        document: ParsedDocument,
        chunks: Sequence[ChunkDraft],
        active_version: ActiveVersion | None,
    ) -> DeltaPlan:
        """调用领域策略执行确定性 Diff，供执行链路和离线测试复用。"""
        return plan_delta(
            document,
            chunks,
            active_version,
            chunking_signature=self._chunking_signature,
            embedding_signature=self._embedding_signature,
        )


@dataclass(slots=True)
class IngestPipeline:
    """M3 增量规划与 M5 仓储发布的最小编排边界。"""

    repository: Repository
    planner: DeltaPlanner

    def plan(
        self,
        document: ParsedDocument,
        chunks: Sequence[ChunkDraft],
    ) -> tuple[ActiveVersion | None, DeltaPlan]:
        """只读当前生效版本并生成 DeltaPlan。"""
        active_version = self.repository.get_active_version(document.source_uri)
        return (
            active_version,
            self.planner.plan_against(document, chunks, active_version),
        )

    def publish(
        self,
        document: ParsedDocument,
        plan: DeltaPlan,
        embedding_result: EmbeddingBatchResult,
    ) -> VersionPublication:
        """通过领域策略组装发布契约，再交给仓储原子发布。"""
        publication = build_version_publication(document, plan, embedding_result)
        self.repository.publish_version(publication)
        return publication


class IngestWorkflow:
    """阶段 3-5：在已准备的文档上执行增量规划、向量化与原子发布。"""

    def __init__(
        self,
        *,
        pipeline: IngestPipeline,
        embed_plan: EmbedPlan,
    ) -> None:
        self._pipeline = pipeline
        self._embed_plan = embed_plan

    def plan(self, prepared: PreparedDocument) -> PlannedDocument:
        """M3：读取当前文档生效版本并生成只读增量计划。"""
        active_version, plan = self._pipeline.plan(prepared.document, prepared.chunks)
        return PlannedDocument(active_version=active_version, plan=plan)

    def embed(self, planned: PlannedDocument) -> EmbeddingBatchResult:
        """M4：只向量化 ``pending_embed``；无待处理切片时不触发外部调用。"""
        if not planned.plan.pending_embed:
            return EmbeddingBatchResult(ready_chunks=(), failures=())
        return self._embed_plan(planned.plan)

    def publish_document(
        self,
        prepared: PreparedDocument,
        planned: PlannedDocument,
    ) -> PublishRun:
        """组合 M4+M5：未变化跳过、失败不写库、全成功才切换版本。"""
        current_version_id = (
            planned.active_version.version_id if planned.active_version is not None else None
        )
        if is_current_document(planned.active_version, planned.plan):
            return PublishRun(
                embedding=EmbeddingBatchResult(ready_chunks=(), failures=()),
                outcome=PublishOutcome(
                    status="unchanged",
                    publication=None,
                    current_version_id=current_version_id,
                ),
            )

        embedding_result = self.embed(planned)
        if not embedding_result.complete:
            return PublishRun(
                embedding=embedding_result,
                outcome=PublishOutcome(
                    status="embedding_failed",
                    publication=None,
                    current_version_id=current_version_id,
                ),
            )

        publication = self._pipeline.publish(
            prepared.document,
            planned.plan,
            embedding_result,
        )
        return PublishRun(
            embedding=embedding_result,
            outcome=PublishOutcome(
                status="published",
                publication=publication,
                current_version_id=None,
            ),
        )


class EmbeddingBatcher:
    """按批并发调用 EmbeddingClient，并对单批失败执行有限重试。

    死信持久化通过 ``DeadLetterSink`` 端口注入，本服务不直接接触文件系统。
    """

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
        dead_letter_sink: DeadLetterSink | None = None,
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
        self._dead_letter_sink = dead_letter_sink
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
        if failures and self._dead_letter_sink is not None:
            self._dead_letter_sink.write(failures)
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


__all__ = [
    "DeltaPlanner",
    "DocumentPreparer",
    "EmbedPlan",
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
