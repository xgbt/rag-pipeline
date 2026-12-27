"""命令行入口骨架。"""

from __future__ import annotations

import json
from typing import Annotated

import typer

from rag_pipeline import __version__
from rag_pipeline.chunkers import (
    ChunkConfig,
    FitnessTagExtractor,
    HierarchicalChunker,
    build_token_counter,
    token_counter_signature,
)
from rag_pipeline.config import Settings
from rag_pipeline.errors import RagPipelineError
from rag_pipeline.fingerprints import EmbeddingSignature
from rag_pipeline.parsers import FileParser, load_doc
from rag_pipeline.pipeline import DeltaPlanner

app = typer.Typer(no_args_is_help=True, help="离线 RAG 流水线命令行骨架。")


@app.command()
def ingest(
    source: Annotated[str, typer.Argument(help="待解析的单个文档路径。")],
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="普通模式输出 ParsedDocument JSON；--dry-run 时输出 DeltaPlan JSON。",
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
) -> None:
    """解析单个文档、生成章节树与切片，可按需输出只读 DeltaPlan。"""
    if dry_run and chunks_output:
        raise typer.BadParameter("--chunks 与 --dry-run 不能同时使用")

    try:
        settings = Settings()
        parsed = FileParser().parse(load_doc(source))
        token_counter = build_token_counter(settings.tokenizer_path)
        tokenizer_signature = token_counter_signature(token_counter)
        chunk_config = ChunkConfig(
            max_tokens=settings.chunk_max_tokens,
            overlap_ratio=settings.chunk_overlap_ratio,
        )
        embedding_signature = EmbeddingSignature(
            model_name=settings.embedding_model_name,
            dimension=settings.embedding_dimension,
            vector_version=settings.embedding_vector_version,
        )
        chunker = HierarchicalChunker(
            token_counter=token_counter,
            config=chunk_config,
            metadata_extractor=FitnessTagExtractor(),
            embedding_signature=embedding_signature,
        )
        outcome = chunker.chunk_document(parsed)
        delta_plan = None
        if dry_run:
            planner = DeltaPlanner(
                chunking_signature=chunk_config.fingerprint(tokenizer_signature),
                embedding_signature=embedding_signature,
            )
            delta_plan = planner.plan(outcome.document, outcome.chunks)
    except RagPipelineError as exc:
        typer.echo(json.dumps(exc.to_dict(), ensure_ascii=False), err=True)
        raise typer.Exit(code=1) from exc

    if dry_run:
        if delta_plan is None:
            raise RuntimeError("dry-run 未生成 DeltaPlan")
        if json_output:
            typer.echo(delta_plan.model_dump_json(indent=2))
            return
        typer.echo(f"来源: {delta_plan.document.source_uri}")
        typer.echo(f"文档指纹: {delta_plan.document.doc_hash}")
        typer.echo(f"基线版本: {delta_plan.document.base_version_id or '无'}")
        typer.echo(f"未变化: {len(delta_plan.unchanged)}")
        typer.echo(f"待向量化: {len(delta_plan.pending_embed)}")
        typer.echo(f"待淘汰: {len(delta_plan.obsolete_ids)}")
        typer.echo("模式: dry-run（只读；PostgreSQL 基线随 M5 接入）")
        return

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
    typer.echo("说明: 解析与切片已完成；使用 --dry-run 查看增量计划，向量化与入库尚未接入。")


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
