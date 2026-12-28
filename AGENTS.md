# Repository Guidelines

## Project Structure & Module Organization

- `src/rag_pipeline/` is the installable package and follows DDD-lite layering:
  - domain core: `schema.py` (versioned contracts), `fingerprints.py` (identity/hashing), `domain.py` (pure policies), plus `errors.py`, `config.py`;
  - M1 parsing: `parsers/` (`loading`, `routing`, `markdown`, `docx`, `pdf` + `pdf_probe`/`pdf_support`, `ocr` + `ocr_layout`, `common`);
  - M2 chunking/tagging: `chunkers/` (`sections`, `splitting`, `chunker`, `tags`, `tokens`, `data/fitness-tags.json`);
  - M3–M5 orchestration: `application/` (`ingestion`, `evaluation`); `pipeline.py` is a compatibility entry;
  - M4 client boundary: `clients/`; M5 persistence: `repository/`; M6 evaluation: `domain.py`, `application/evaluation.py`, and `eval/__init__.py` file I/O;
  - wiring/presentation: `runtime.py` (Settings → shared identity/clients) and `cli.py` (thin Typer layer for options, stage calls, rendering).
- `tests/` holds the pytest suite; `tests/fixture_builders.py` deterministically generates binary fixtures. `eval/` holds the golden dataset, local corpus, and evaluation documentation; `migrations/` holds PostgreSQL/pgvector SQL.
- `docs/ARCHITECTURE.md` is the living architecture document; update it whenever modules, contracts, warning codes, or milestone status changes.

M0–M6 are implemented. `DocumentPreparer` (M1+M2) → `IngestWorkflow` (M3–M5) → `PostgresRepository` drives ingestion; `cli.py` only validates options and renders stage outputs. CLI `ingest` supports parse/chunks, `--dry-run`, `--embed`, and `--publish`; CLI `eval` runs hybrid retrieval (pgvector cosine + `tsvector` keyword + RRF), writes an `EvalReport`, and enforces threshold/baseline gates with non-zero exit codes.

## Build, Test, and Development Commands

- `uv sync` installs dependencies from `uv.lock`; optional extras: `postgres`, `ocr`, `ocr-table`, `tokenizer`.
- `uv run rag-pipeline --help` lists commands; `uv run rag-pipeline ingest tests/fixtures/frontmatter.md [--json] [--chunks] [--dry-run] [--embed] [--publish]` exercises stages 1–5; `uv run rag-pipeline eval [--dataset eval/golden.jsonl] [--json] [--output PATH] [--min-recall 0.8] [--min-mrr 0.7] [--baseline REPORT]` runs evaluation.
- `uv run pytest` runs the offline suite; `RAG_TEST_DATABASE_URL=... uv run pytest tests/test_postgres_integration.py` runs optional real PostgreSQL/pgvector tests.
- `uv run ruff check .` lints; `uv run ruff format .` formats; `uv run ruff format --check .` verifies formatting.
- `uv run mypy` type-checks the package with strict configuration; `uv build` builds distributions with Hatchling.

## Coding Style & Naming Conventions

- Target Python 3.12, 4-space indentation, double quotes, 100-character line limit, `from __future__ import annotations`, Ruff import sorting.
- Use `snake_case` for modules/functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.
- Write code comments and docstrings in Chinese; keep identifiers, error codes, and contract fields in English. Complex algorithms and transaction steps must document invariants and fallback behavior.
- Keep type hints complete (mypy strict). Express dependency boundaries as `Protocol` interfaces and schemas as immutable Pydantic `ContractModel` subclasses. Keep CLI thin: business flow belongs in `application/` and `eval/`, wiring in `runtime.py`. Domain core (`schema.py`, `fingerprints.py`, `domain.py`) and `application/` must not import adapters; `tests/test_architecture.py` enforces this.

## Testing Guidelines

- Write pytest tests under `tests/test_<area>.py` with `test_<behavior>` functions.
- Use Typer's `CliRunner` for CLI assertions and `Settings(_env_file=None)` to isolate tests from local `.env` files. Repository injection point is `rag_pipeline.cli._create_repository`.
- Generate binary PDF/DOCX fixtures with `tests/fixture_builders.py`; inject `FakeOCRPDFParser`/`FakeOCREngine`/table recognizers instead of requiring real OCR models or network access.
- Eval tests use `FakeSearchRepository` / fake HTTP transports to hand-verify Recall@K, MRR, RRF fusion, bad cases, and exit-code gates offline; `eval/golden.jsonl` IDs are verified against chunking `eval/corpus/` in the unit suite.
- Add or update tests with each behavior change. No coverage threshold is configured yet.

## Commit & Pull Request Guidelines

- Use Conventional Commit prefixes with imperative, scoped subjects, e.g. `feat(ingest): add text parser` or `refactor(domain): extract publishing policy`.
- PRs should explain the change, list validation commands, link a related issue when available, and include tests and documentation updates. No screenshot is required unless CLI output changes visibly.

## Configuration & Security

Copy `.env.example` to `.env` for local development. Settings use the `RAG_` prefix and read `.env`; Embedding keys come from `SILICONFLOW_API_KEY` or `RAG_EMBEDDING_API_KEY` as `SecretStr`. Never commit `.env`, credentials, tokens, or caches; keep `.env.example` limited to non-secret defaults.
