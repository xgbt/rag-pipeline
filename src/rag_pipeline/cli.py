"""命令行入口：只负责参数校验、阶段调用与输出渲染。

流水线阶段编排位于 ``pipeline.workflow``，配置身份装配位于 ``runtime``，
评测报告读写与门禁位于 ``eval.report``，本模块保持为薄展示层。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from rag_pipeline import __version__
from rag_pipeline.chunkers import FitnessTagExtractor, HierarchicalChunker
from rag_pipeline.config import Settings
from rag_pipeline.errors import RagPipelineError
from rag_pipeline.eval import (
    EvalRunner,
    evaluate_gates,
    load_eval_report,
    load_golden_cases,
    write_eval_report,
)
from rag_pipeline.parsers import FileParser, load_doc
from rag_pipeline.pipeline import (
    DeltaPlanner,
    DocumentPreparer,
    EmbeddingBatchResult,
    IngestPipeline,
    IngestWorkflow,
    PreparedDocument,
    PublishOutcome,
)
from rag_pipeline.repository import PostgresRepository
from rag_pipeline.runtime import (
    RuntimeIdentity,
    build_embedding_batcher,
    build_runtime_identity,
    embed_texts_in_batches,
)
from rag_pipeline.schema import (
    SCHEMA_VERSION,
    DeltaPlan,
    EvalReport,
    ParserInfo,
)

app = typer.Typer(no_args_is_help=True, help="离线 RAG 流水线命令行。")


def _create_repository(settings: Settings) -> PostgresRepository:
    """创建 PostgreSQL Repository；测试通过替换该函数注入内存替身。"""
    return PostgresRepository(settings.database_url)


def _build_preparer(identity: RuntimeIdentity) -> DocumentPreparer:
    """组装阶段 1-2：文件解析器与层级切片器。"""
    return DocumentPreparer(
        parser=FileParser(),
        chunker=HierarchicalChunker(
            token_counter=identity.token_counter,
            config=identity.chunk_config,
            metadata_extractor=FitnessTagExtractor(),
            embedding_signature=identity.embedding_signature,
        ),
    )


def _build_workflow(settings: Settings, identity: RuntimeIdentity) -> IngestWorkflow:
    """组装阶段 3-5：增量计划、批量向量化与版本发布。"""
    repository = _create_repository(settings)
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


def _validate_ingest_modes(
    *,
    dry_run: bool,
    chunks_output: bool,
    embed: bool,
    publish: bool,
) -> None:
    """校验 ingest 的模式选项互斥关系，冲突时由 Typer 返回退出码 2。"""
    if dry_run and chunks_output:
        raise typer.BadParameter("--chunks 与 --dry-run 不能同时使用")
    if embed and (dry_run or chunks_output):
        raise typer.BadParameter("--embed 不能与 --dry-run 或 --chunks 同时使用")
    if publish and (dry_run or chunks_output):
        raise typer.BadParameter("--publish 不能与 --dry-run 或 --chunks 同时使用")
    if publish and embed:
        raise typer.BadParameter("--publish 已包含向量化，不能与 --embed 同时使用")


def _write_prepared(
    prepared: PreparedDocument,
    *,
    json_output: bool,
    chunks_output: bool,
) -> None:
    """渲染阶段 1-2 的输出：切片 JSON、ParsedDocument JSON 或摘要。"""
    if chunks_output:
        payload = [chunk.model_dump(mode="json") for chunk in prepared.chunks]
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    parsed = prepared.document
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
    typer.echo(f"切片数: {len(prepared.chunks)}")
    typer.echo(f"告警: {len(parsed.warnings)} 条")
    typer.echo(
        "说明: 解析与切片已完成；可用 --dry-run 查看增量计划、--embed 仅向量化，"
        "或 --publish 向量化并原子发布到 PostgreSQL。"
    )


def _write_delta_plan(delta_plan: DeltaPlan, *, as_json: bool) -> None:
    """渲染阶段 3 的只读增量计划。"""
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


def _embedding_payload(settings: Settings, result: EmbeddingBatchResult) -> dict[str, object]:
    """构造 Embedding 结果的公共 JSON 字段，避免 --embed 与 --publish 重复拼装。"""
    return {
        "model_name": settings.embedding_model_name,
        "dimension": settings.embedding_dimension,
        "ready_chunks": [
            ready_chunk.model_dump(mode="json") for ready_chunk in result.ready_chunks
        ],
        "failures": [failure.to_dict() for failure in result.failures],
    }


def _write_embedding_result(
    settings: Settings,
    delta_plan: DeltaPlan,
    result: EmbeddingBatchResult,
    *,
    as_json: bool,
) -> None:
    """渲染阶段 4 的输出（不写数据库）。"""
    if as_json:
        payload: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "source_uri": delta_plan.document.source_uri,
            **_embedding_payload(settings, result),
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


def _write_publish_result(
    settings: Settings,
    delta_plan: DeltaPlan,
    result: EmbeddingBatchResult,
    outcome: PublishOutcome,
    *,
    as_json: bool,
) -> None:
    """渲染阶段 5 的发布结果：unchanged、embedding_failed 或 published。"""
    version_id = (
        outcome.publication.version_id
        if outcome.publication is not None
        else outcome.current_version_id
    )
    if as_json:
        payload: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "source_uri": delta_plan.document.source_uri,
            "status": outcome.status,
            "base_version_id": delta_plan.document.base_version_id,
            "version_id": version_id,
            "unchanged": len(delta_plan.unchanged),
            "embedded": len(result.ready_chunks),
            "obsolete": len(delta_plan.obsolete_ids),
            **_embedding_payload(settings, result),
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if outcome.status == "unchanged":
        typer.echo(f"来源: {delta_plan.document.source_uri}")
        typer.echo("状态: 未变化（无需发布）")
        typer.echo(f"生效版本: {version_id or '无'}")
        typer.echo(f"未变化: {len(delta_plan.unchanged)}")
        return

    if outcome.status == "embedding_failed":
        typer.echo(f"来源: {delta_plan.document.source_uri}")
        typer.echo("状态: Embedding 失败（未发布）")
        typer.echo(f"当前生效版本: {outcome.current_version_id or '无'}")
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
    _validate_ingest_modes(
        dry_run=dry_run,
        chunks_output=chunks_output,
        embed=embed,
        publish=publish,
    )

    try:
        settings = Settings()
        identity = build_runtime_identity(settings)
        prepared = _build_preparer(identity).prepare(load_doc(source))

        if not (dry_run or embed or publish):
            _write_prepared(
                prepared,
                json_output=json_output,
                chunks_output=chunks_output,
            )
            return

        workflow = _build_workflow(settings, identity)
        planned = workflow.plan(prepared)

        if dry_run:
            _write_delta_plan(planned.plan, as_json=json_output)
            return

        if embed:
            result = workflow.embed(planned)
            _write_embedding_result(settings, planned.plan, result, as_json=json_output)
            if not result.complete:
                raise typer.Exit(code=1)
            return

        run = workflow.publish_document(prepared, planned)
        _write_publish_result(
            settings,
            planned.plan,
            run.embedding,
            run.outcome,
            as_json=json_output,
        )
        if run.outcome.status == "embedding_failed":
            raise typer.Exit(code=1)
    except RagPipelineError as exc:
        typer.echo(json.dumps(exc.to_dict(), ensure_ascii=False), err=True)
        raise typer.Exit(code=1) from exc


@app.command("eval")
def eval_command(
    dataset_argument: Annotated[
        str | None,
        typer.Argument(
            help="评测数据集路径（也可用 --dataset 指定）。",
            show_default=False,
        ),
    ] = None,
    dataset_option: Annotated[
        str | None,
        typer.Option("--dataset", help="评测数据集路径，默认 eval/golden.jsonl。"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出完整 EvalReport JSON。"),
    ] = False,
    output: Annotated[
        str | None,
        typer.Option("--output", help="结构化报告输出路径，默认读取 RAG_EVAL_REPORT_PATH。"),
    ] = None,
    min_recall: Annotated[
        float | None,
        typer.Option("--min-recall", help="Recall@K 最低阈值（0-1），低于阈值返回非零退出码。"),
    ] = None,
    min_mrr: Annotated[
        float | None,
        typer.Option("--min-mrr", help="MRR 最低阈值（0-1），低于阈值返回非零退出码。"),
    ] = None,
    baseline: Annotated[
        str | None,
        typer.Option("--baseline", help="基线 EvalReport JSON，核心指标下降时返回非零退出码。"),
    ] = None,
) -> None:
    """用 Golden Dataset 执行混合检索离线评测并输出结构化报告与摘要。"""
    if (
        dataset_argument is not None
        and dataset_option is not None
        and dataset_argument != dataset_option
    ):
        raise typer.BadParameter("位置参数与 --dataset 不能同时指定不同路径")
    dataset = dataset_option or dataset_argument or "eval/golden.jsonl"

    try:
        settings = Settings()
        identity = build_runtime_identity(settings)
        cases = load_golden_cases(dataset)
        repository = _create_repository(settings)
        parser_versions = [
            _parser_version_label(info) for info in repository.list_active_parser_infos()
        ]
        baseline_report = load_eval_report(baseline) if baseline is not None else None
        runner = EvalRunner(
            repository=repository,
            embed_questions=lambda questions: embed_texts_in_batches(settings, questions),
            embedding_signature=identity.embedding_signature,
            chunking_signature=identity.chunking_signature,
            code_version=__version__,
            parser_versions=parser_versions,
            top_k=settings.eval_top_k,
            candidate_limit=settings.eval_candidate_limit,
            rrf_k=settings.eval_rrf_k,
        )
        report = runner.run(cases)
        threshold_recall = min_recall if min_recall is not None else settings.eval_min_recall
        threshold_mrr = min_mrr if min_mrr is not None else settings.eval_min_mrr
        gate_failures = evaluate_gates(
            report,
            min_recall=threshold_recall,
            min_mrr=threshold_mrr,
            baseline=baseline_report,
        )
        report_path = write_eval_report(report, output or settings.eval_report_path)
        if json_output:
            typer.echo(report.model_dump_json(indent=2))
        else:
            _write_eval_summary(report, dataset_path=dataset, report_path=report_path)
        if gate_failures:
            for failure in gate_failures:
                typer.echo(f"评测门禁失败: {failure}", err=True)
            raise typer.Exit(code=1)
    except RagPipelineError as exc:
        typer.echo(json.dumps(exc.to_dict(), ensure_ascii=False), err=True)
        raise typer.Exit(code=1) from exc


def _parser_version_label(parser_info: ParserInfo) -> str:
    """把解析器身份格式化为报告中的稳定标签。"""
    version = parser_info.version or "unversioned"
    label = f"{parser_info.name}@{version}/{parser_info.route}"
    if parser_info.fallback_reason:
        label = f"{label}({parser_info.fallback_reason})"
    return label


def _write_eval_summary(report: EvalReport, *, dataset_path: str, report_path: Path) -> None:
    """渲染评测报告的终端摘要（与 --json 互斥）。"""
    typer.echo(f"数据集: {dataset_path}（{report.case_count} 条）")
    typer.echo(f"数据集版本: {', '.join(report.dataset_versions)}")
    typer.echo(f"代码版本: {report.code_version}")
    typer.echo(
        f"模型: {report.embedding_model_name}（{report.embedding_dimension} 维，"
        f"{report.embedding_vector_version}）"
    )
    parser_versions = ", ".join(report.parser_versions) if report.parser_versions else "无"
    typer.echo(f"解析器: {parser_versions}")
    typer.echo(
        f"切片参数: max_tokens={report.chunk_max_tokens}, "
        f"overlap_ratio={report.chunk_overlap_ratio}, tokenizer={report.tokenizer_signature}"
    )
    typer.echo(f"检索: Top-{report.top_k}, 候选 {report.candidate_limit}, RRF k={report.rrf_k}")
    typer.echo(f"Recall@{report.top_k}: {report.recall_at_k:.4f}")
    typer.echo(f"MRR: {report.mrr:.4f}")
    typer.echo(f"耗时: 平均 {report.avg_latency_ms:.2f}ms, p95 {report.p95_latency_ms:.2f}ms")
    if report.groups:
        typer.echo("分组指标:")
        for key, metrics in report.groups.items():
            typer.echo(
                f"  {key}: n={metrics.case_count}, "
                f"Recall@{report.top_k}={metrics.recall_at_k:.4f}, MRR={metrics.mrr:.4f}"
            )
    typer.echo(f"Bad Case: {len(report.bad_cases)} 条")
    for case in report.bad_cases:
        typer.echo(
            f"  [{case.case_id}] {case.question} "
            f"(Recall@{report.top_k}={case.recall_at_k:.4f}, RR={case.reciprocal_rank:.4f})"
        )
        typer.echo(
            "    期望: "
            f"chunks={case.expected_chunk_ids} sections={case.expected_section_ids} "
            f"filters={json.dumps(case.metadata_filters, ensure_ascii=False)}"
        )
        for hit in case.hits:
            typer.echo(
                f"    #{hit.rank} {hit.chunk_id} "
                f"vector_rank={hit.vector_rank} keyword_rank={hit.keyword_rank} "
                f"fused={hit.fused_score:.4f} relevant={hit.relevant}"
            )
    typer.echo(f"报告: {report_path}")


@app.command()
def version() -> None:
    """输出版本号。"""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
