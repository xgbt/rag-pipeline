"""端到端摄取编排：按阶段串联解析、切片、规划、向量化与发布。

阶段边界：
- ``DocumentPreparer``    M1 解析 + M2 切片与打标；
- ``IngestWorkflow.plan`` M3 读取生效版本并生成只读 ``DeltaPlan``；
- ``IngestWorkflow.embed`` M4 仅对 ``pending_embed`` 调 Embedding；
- ``IngestWorkflow.publish_document`` M4+M5 的发布门禁与原子发布。

本模块只推进状态并返回阶段产物，不负责文本/JSON 输出格式。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from rag_pipeline.chunkers import HierarchicalChunker
from rag_pipeline.pipeline.embedding import EmbeddingBatchResult
from rag_pipeline.pipeline.ingest import IngestPipeline, is_current_document
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkDraft,
    DeltaPlan,
    Doc,
    ParsedDocument,
    VersionPublication,
)
from rag_pipeline.strategies import Parser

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

    def __init__(self, *, parser: Parser, chunker: HierarchicalChunker) -> None:
        self._parser = parser
        self._chunker = chunker

    def prepare(self, doc: Doc) -> PreparedDocument:
        """执行 M1 解析与 M2 切片，返回附带表格拆分告警的文档与切片。"""
        parsed = self._parser.parse(doc)
        outcome = self._chunker.chunk_document(parsed)
        return PreparedDocument(document=outcome.document, chunks=outcome.chunks)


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
        """M4：只向量化 ``pending_embed``；无待处理切片时不触发密钥检查。"""
        if not planned.plan.pending_embed:
            return EmbeddingBatchResult(ready_chunks=(), failures=())
        return self._embed_plan(planned.plan)

    def publish_document(
        self,
        prepared: PreparedDocument,
        planned: PlannedDocument,
    ) -> PublishRun:
        """组合 M4+M5 的发布门禁：未变化跳过、失败不写库、全成功才切换版本。"""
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
