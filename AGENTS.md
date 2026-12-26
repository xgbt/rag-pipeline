# Repository Guidelines

## Project Structure & Module Organization

- `src/rag_pipeline/` is the installable package: `cli.py` defines Typer commands, `config.py` holds settings, and `schema.py` defines the `Doc`, `Section`, and `Chunk` contracts.
- `parsers/` implements M1 file loading, format routing, PDF/DOCX probes, native parsers, and lazy RapidOCR; `strategies/`, `clients/`, and `repository/` contain `Protocol` boundaries. `pipeline/` contains orchestration.
- `tests/` holds the pytest suite; `tests/fixture_builders.py` generates binary fixtures deterministically. `eval/` is reserved for evaluation data and documentation.
- `docs/ARCHITECTURE.md` is the living architecture document; update it whenever modules, contracts, or milestone status changes.

M0 contracts and M1 parsing are implemented. CLI `ingest` parses a single file and prints a summary or JSON; `eval` still prints a `[todo]` placeholder, and later pipeline stages (chunking, embedding, persistence, evaluation) are not implemented yet.

## Build, Test, and Development Commands

- `uv sync` installs dependencies from `uv.lock`.
- `uv run rag-pipeline --help` lists CLI commands; `uv run rag-pipeline ingest tests/fixtures/frontmatter.md [--json]` runs single-file parsing, and `uv run rag-pipeline eval` exercises the eval placeholder.
- `uv run pytest` runs the test suite.
- `uv run ruff check .` lints; `uv run ruff format .` formats; `uv run ruff format --check .` verifies formatting.
- `uv run mypy` type-checks the package with the repository configuration.
- `uv build` builds distributions with Hatchling.

## Coding Style & Naming Conventions

- Target Python 3.12, use 4-space indentation, double quotes, and a 100-character line limit.
- Follow Ruff rules configured in `pyproject.toml`, including import sorting and `from __future__ import annotations`.
- Use `snake_case` for modules, functions, and variables; `PascalCase` for classes; `UPPER_SNAKE_CASE` for constants.
- Write code comments and docstrings in Chinese; keep identifiers, error codes, and contract fields in English.
- Keep type hints complete: mypy runs in strict mode. Express dependency boundaries as `Protocol` interfaces and schemas as Pydantic `BaseModel` classes.

## Testing Guidelines

- Write pytest tests under `tests/test_<area>.py` with `test_<behavior>` functions.
- Use Typer's `CliRunner` for CLI assertions and `Settings(_env_file=None)` to isolate tests from local `.env` files.
- Generate binary PDF/DOCX fixtures with `tests/fixture_builders.py`; inject `FakeOCRPDFParser` or `FakeOCREngine` instead of requiring real OCR models or network access.
- Add or update tests with each behavior change. No coverage threshold is configured yet.

## Commit & Pull Request Guidelines

- Git history uses Conventional Commit prefixes, currently `chore: initialize rag pipeline skeleton`. Use imperative, scoped subjects such as `feat(ingest): add text parser`.
- PRs should explain the change, list validation commands, link a related issue when available, and include tests and documentation updates. No screenshot is required unless CLI output changes visibly.

## Configuration & Security

Copy `.env.example` to `.env` for local development. Settings use the `RAG_` prefix and read `.env`; never commit `.env`, credentials, tokens, or caches, and keep `.env.example` limited to non-secret defaults.
