"""命令行入口骨架。"""

from __future__ import annotations

import json
from typing import Annotated, Literal

import typer

from rag_pipeline import __version__
from rag_pipeline.chunkers import (
    ChunkConfig,
    FitnessTagExtractor,
    HierarchicalChunker,
    build_token_counter,
    token_counter_signature,
)
from rag_pipeline.clients import SiliconFlowEmbeddingClient
from rag_pipeline.config import Settings
from rag_pipeline.errors import ContractValidationError, RagPipelineError
from rag_pipeline.fingerprints import EmbeddingSignature
from rag_pipeline.parsers import FileParser, load_doc
from rag_pipeline.pipeline import (
    DeltaPlanner,
    EmbeddingBatcher,
    EmbeddingBatchResult,
    IngestPipeline,
    is_current_document,
)
from rag_pipeline.repository import PostgresRepository
from rag_pipeline.schema import SCHEMA_VERSION, DeltaPlan, VersionPublication

app = typer.Typer(no_args_is_help=True, help="离线 RAG 流水线命令行骨架。")


def _create_repository(settings: Settings) -> PostgresRepository:
    """创建 PostgreSQL Repository；测试可替换为内存替身。"""
    return PostgresRepository(settings.database_url)


def _run_embedding(settings: Settings, delta_plan: DeltaPlan) -> EmbeddingBatchResult:
    if not delta_plan.pending_embed:
        return EmbeddingBatchResult(ready_chunks=(), failures=())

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

    client = SiliconFlowEmbeddingClient(
        base_url=settings.embedding_api_base_url,
        api_key=api_key,
        model_name=settings.embedding_model_name,
        timeout_seconds=settings.embedding_timeout_seconds,
    )
    batcher = EmbeddingBatcher(
        client=client,
        model_name=settings.embedding_model_name,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        max_concurrency=settings.embedding_max_concurrency,
        max_retries=settings.embedding_max_retries,
        retry_base_delay_seconds=settings.embedding_retry_base_delay_seconds,
        dead_letter_path=settings.embedding_dead_letter_path,
    )
    return batcher.embed_chunks(
        delta_plan.document.source_uri,
        delta_plan.pending_embed,
    )


def _write_embedding_result(
    settings: Settings,
    delta_plan: DeltaPlan,
    result: EmbeddingBatchResult,
    *,
    as_json: bool,
) -> None:
    if as_json:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "source_uri": delta_plan.document.source_uri,
            "model_name": settings.embedding_model_name,
            "dimension": settings.embedding_dimension,
            "ready_chunks": [
                ready_chunk.model_dump(mode="json") for ready_chunk in result.ready_chunks
            ],
            "failures": [failure.to_dict() for failure in result.failures],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    typer.echo(f"来源: {delta_plan.document.source_uri}")
    typer.echo(f"模型: {settings.embedding_model_name}")
    typer.echo(f"向量维度: {settings.embedding_dimension}")
    typer.echo(f"待向量化: {len(delta_plan.pending_embed)}")
    typer.echo(f"已完成: {len(result.ready_chunks)}")
    typer.echo(f"失败: {len(result.failures)}")
    if result.failures:
        typer.echo(f"死信文件: {settings.embedding_dead_letter_path}")


def _write_delta_plan(delta_plan: DeltaPlan, *, as_json: bool) -> None:
    if as_json:
        typer.echo(delta_plan.model_dump_json(indent=2))
        return

    typer.echo(f"来源: {delta_plan.document.source_uri}")
    typer.echo(f"文档指纹: {delta_plan.document.doc_hash}")
    typer.echo(f"基线版本: {delta_plan.document.base_version_id or '无'}")
    typer.echo(f"未变化: {len(delta_plan.unchanged)}")
    typer.echo(f"待向量化: {len(delta_plan.pending_embed)}")
    typer.echo(f"待淘汰: {len(delta_plan.obsolete_ids)}")
    typer.echo("模式: dry-run（只读 PostgreSQL 生效版本，不向量化或写仓库）")


def _write_publish_result(
    settings: Settings,
    delta_plan: DeltaPlan,
    result: EmbeddingBatchResult,
    *,
    status: Literal["unchanged", "published", "embedding_failed"],
    publication: VersionPublication | None,
    current_version_id: str | None,
    as_json: bool,
) -> None:
    version_id = publication.version_id if publication is not None else current_version_id
    if as_json:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "source_uri": delta_plan.document.source_uri,
            "status": status,
            "model_name": settings.embedding_model_name,
            "dimension": settings.embedding_dimension,
            "base_version_id": delta_plan.document.base_version_id,
            "version_id": version_id,
            "unchanged": len(delta_plan.unchanged),
            "embedded": len(result.ready_chunks),
            "obsolete": len(delta_plan.obsolete_ids),
            "ready_chunks": [
                ready_chunk.model_dump(mode="json") for ready_chunk in result.ready_chunks
            ],
            "failures": [failure.to_dict() for failure in result.failures],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if status == "unchanged":
        typer.echo(f"来源: {delta_plan.document.source_uri}")
        typer.echo("状态: 未变化（无需发布）")
        typer.echo(f"生效版本: {version_id or '无'}")
        typer.echo(f"未变化: {len(delta_plan.unchanged)}")
        return

    if status == "embedding_failed":
        typer.echo(f"来源: {delta_plan.document.source_uri}")
        typer.echo("状态: Embedding 失败（未发布）")
        typer.echo(f"当前生效版本: {current_version_id or '无'}")
        typer.echo(f"待向量化: {len(delta_plan.pending_embed)}")
        typer.echo(f"失败: {len(result.failures)}")
        typer.echo(f"死信文件: {settings.embedding_dead_letter_path}")
        return

    typer.echo(f"来源: {delta_plan.document.source_uri}")
    typer.echo("状态: 已发布")
    typer.echo(f"新版本: {version_id}")
    typer.echo(f"基线版本: {delta_plan.document.base_version_id or '无'}")
    typer.echo(f"未变化: {len(delta_plan.unchanged)}")
    typer.echo(f"新向量化: {len(result.ready_chunks)}")
    typer.echo(f"已淘汰: {len(delta_plan.obsolete_ids)}")


@app.command()
def ingest(
    source: Annotated[str, typer.Argument(help="待解析的单个文档路径。")],
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help=(
                "输出 ParsedDocument（普通模式）、DeltaPlan（--dry-run）"
                "或 Embedding/发布结果（--embed/--publish）JSON。"
            ),
        ),
    ] = False,
    chunks_output: Annotated[
        bool,
        typer.Option("--chunks", help="输出 ChunkDraft JSON 列表。"),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="只解析、切片并生成 DeltaPlan，不向量化或写仓库。"),
    ] = False,
    embed: Annotated[
        bool,
        typer.Option("--embed", help="读取数据库基线并向量化待处理切片，但不写数据库。"),
    ] = False,
    publish: Annotated[
        bool,
        typer.Option(
            "--publish",
            help="读取数据库基线、向量化待处理切片并在 PostgreSQL 中原子发布新版本。",
        ),
    ] = False,
) -> None:
    """解析单个文档、切片，并按需读取基线、向量化或发布新版本。"""
    if dry_run and chunks_output:
        raise typer.BadParameter("--chunks 与 --dry-run 不能同时使用")
    if embed and (dry_run or chunks_output):
        raise typer.BadParameter("--embed 不能与 --dry-run 或 --chunks 同时使用")
    if publish and (dry_run or chunks_output):
        raise typer.BadParameter("--publish 不能与 --dry-run 或 --chunks 同时使用")
    if publish and embed:
        raise typer.BadParameter("--publish 已包含向量化，不能与 --embed 同时使用")

    try:
        settings = Settings()
        parsed = FileParser().parse(load_doc(source))
        token_counter = build_token_counter(settings.tokenizer_path)
        chunk_config = ChunkConfig(
            max_tokens=settings.chunk_max_tokens,
            overlap_ratio=settings.chunk_overlap_ratio,
        )
        embedding_signature = EmbeddingSignature(
            model_name=settings.embedding_model_name,
            dimension=settings.embedding_dimension,
            vector_version=settings.embedding_vector_version,
        )
        outcome = HierarchicalChunker(
            token_counter=token_counter,
            config=chunk_config,
            metadata_extractor=FitnessTagExtractor(),
            embedding_signature=embedding_signature,
        ).chunk_document(parsed)
        chunking_signature = chunk_config.fingerprint(token_counter_signature(token_counter))

        if dry_run or embed or publish:
            repository = _create_repository(settings)
            pipeline = IngestPipeline(
                repository=repository,
                planner=DeltaPlanner(
                    chunking_signature=chunking_signature,
                    embedding_signature=embedding_signature,
                ),
            )
            active_version, delta_plan = pipeline.plan(outcome.document, outcome.chunks)

            if dry_run:
                _write_delta_plan(delta_plan, as_json=json_output)
                return

            if embed:
                result = _run_embedding(settings, delta_plan)
                _write_embedding_result(settings, delta_plan, result, as_json=json_output)
                if not result.complete:
                    raise typer.Exit(code=1)
                return

            current_version_id = active_version.version_id if active_version is not None else None
            if is_current_document(active_version, delta_plan):
                _write_publish_result(
                    settings,
                    delta_plan,
                    EmbeddingBatchResult(ready_chunks=(), failures=()),
                    status="unchanged",
                    publication=None,
                    current_version_id=current_version_id,
                    as_json=json_output,
                )
                return

            result = _run_embedding(settings, delta_plan)
            if not result.complete:
                _write_publish_result(
                    settings,
                    delta_plan,
                    result,
                    status="embedding_failed",
                    publication=None,
                    current_version_id=current_version_id,
                    as_json=json_output,
                )
                raise typer.Exit(code=1)

            publication = pipeline.publish(outcome.document, delta_plan, result)
            _write_publish_result(
                settings,
                delta_plan,
                result,
                status="published",
                publication=publication,
                current_version_id=None,
                as_json=json_output,
            )
            return
    except RagPipelineError as exc:
        typer.echo(json.dumps(exc.to_dict(), ensure_ascii=False), err=True)
        raise typer.Exit(code=1) from exc

    if chunks_output:
        payload = [chunk.model_dump(mode="json") for chunk in outcome.chunks]
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    parsed = outcome.document
    if json_output:
        typer.echo(parsed.model_dump_json(indent=2))
        return

    route = parsed.parser_info.route
    if parsed.parser_info.fallback_reason:
        route = f"{route}（{parsed.parser_info.fallback_reason}）"
    typer.echo(f"来源: {parsed.source_uri}")
    typer.echo(f"标题: {parsed.title}")
    typer.echo(f"解析器: {parsed.parser_info.name} ({route})")
    typer.echo(f"正文长度: {len(parsed.normalized_markdown)} 字符")
    typer.echo(f"页码映射: {len(parsed.page_mappings)} 段")
    typer.echo(f"章节数: {len(parsed.sections)}")
    typer.echo(f"切片数: {len(outcome.chunks)}")
    typer.echo(f"告警: {len(parsed.warnings)} 条")
    typer.echo(
        "说明: 解析与切片已完成；可用 --dry-run 查看增量计划、--embed 仅向量化，"
        "或 --publish 向量化并原子发布到 PostgreSQL。"
    )


@app.command("eval")
def eval_command(
    dataset: Annotated[str, typer.Argument(help="评测数据集路径。")] = "eval/golden.jsonl",
) -> None:
    """评测命令占位实现。"""
    typer.echo(f"[todo] eval: {dataset}")


@app.command()
def version() -> None:
    """输出版本号。"""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
