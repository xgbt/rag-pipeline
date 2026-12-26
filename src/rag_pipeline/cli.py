"""命令行入口骨架。"""

from __future__ import annotations

import json
from typing import Annotated

import typer

from rag_pipeline import __version__
from rag_pipeline.errors import RagPipelineError
from rag_pipeline.parsers import FileParser, load_doc

app = typer.Typer(no_args_is_help=True, help="离线 RAG 流水线命令行骨架。")


@app.command()
def ingest(
    source: Annotated[str, typer.Argument(help="待解析的单个文档路径（M1 阶段）。")],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="输出完整 ParsedDocument JSON。"),
    ] = False,
) -> None:
    """解析单个文档；完整摄取流程将在后续里程碑接入。"""
    try:
        parsed = FileParser().parse(load_doc(source))
    except RagPipelineError as exc:
        typer.echo(json.dumps(exc.to_dict(), ensure_ascii=False), err=True)
        raise typer.Exit(code=1) from exc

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
    typer.echo(f"告警: {len(parsed.warnings)} 条")
    typer.echo("说明: M1 仅完成解析；切片、向量化与入库尚未接入。")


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
