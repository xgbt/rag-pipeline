"""Command-line skeleton."""

from __future__ import annotations

from typing import Annotated

import typer

from rag_pipeline import __version__

app = typer.Typer(no_args_is_help=True, help="Offline RAG pipeline skeleton.")


@app.command()
def ingest(
    source: Annotated[str, typer.Argument(help="Document file, directory, or task source.")],
) -> None:
    """Placeholder for the ingestion command."""
    typer.echo(f"[todo] ingest: {source}")


@app.command("eval")
def eval_command(
    dataset: Annotated[str, typer.Argument(help="Evaluation dataset path.")] = "eval/golden.jsonl",
) -> None:
    """Placeholder for the evaluation command."""
    typer.echo(f"[todo] eval: {dataset}")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
