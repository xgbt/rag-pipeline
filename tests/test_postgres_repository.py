"""M5 PostgreSQL Repository 的事务编排、幂等与回滚测试。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType

import pytest

from rag_pipeline.errors import (
    ContractValidationError,
    ErrorCode,
    RepositoryError,
    VersionConflictError,
)
from rag_pipeline.repository import PostgresRepository, Repository
from rag_pipeline.repository.postgres import VECTOR_DIMENSION
from rag_pipeline.schema import (
    ActiveVersion,
    EmbeddingRecord,
    ReadyChunk,
    VersionPublication,
)
from tests.factories import CHUNK_HASH, DOC_HASH, make_chunk_draft, make_parsed_document


@dataclass(slots=True)
class QueryResult:
    rows: list[tuple[object, ...]] = field(default_factory=list)
    rowcount: int = 0


Handler = Callable[[str, object], QueryResult]


class FakeCursor:
    def __init__(self, connection: FakeConnection) -> None:
        self._connection = connection
        self._rows: list[tuple[object, ...]] = []
        self.rowcount = 0

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def execute(self, query: str, params: object = None) -> None:
        compact = _compact(query)
        self._connection.calls.append(("execute", compact, params))
        self._apply(compact, params)

    def executemany(self, query: str, params_seq: object) -> None:
        compact = _compact(query)
        self._connection.calls.append(("executemany", compact, params_seq))
        self._apply(compact, params_seq)

    def fetchone(self) -> tuple[object, ...] | None:
        if not self._rows:
            return None
        return self._rows.pop(0)

    def fetchall(self) -> list[tuple[object, ...]]:
        rows = list(self._rows)
        self._rows.clear()
        return rows

    def _apply(self, compact: str, params: object) -> None:
        if self._connection.fail_on is not None and self._connection.fail_on in compact:
            raise self._connection.fail_exc
        result = self._connection.handler(compact, params)
        self._rows = list(result.rows)
        self.rowcount = result.rowcount


class FakeConnection:
    def __init__(
        self,
        handler: Handler,
        *,
        fail_on: str | None = None,
        fail_exc: Exception | None = None,
        autocommit: bool = False,
    ) -> None:
        self.handler = handler
        self.fail_on = fail_on
        self.fail_exc = fail_exc or RuntimeError("db failure")
        self.autocommit = autocommit
        self.calls: list[tuple[str, str, object]] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


def _compact(query: str) -> str:
    return " ".join(query.split())


def _ready_chunk(*, dimension: int = VECTOR_DIMENSION) -> ReadyChunk:
    draft = make_chunk_draft()
    return ReadyChunk(
        draft=draft,
        embedding=EmbeddingRecord(
            chunk_id=draft.chunk_id,
            chunk_hash=draft.chunk_hash,
            model_name="BAAI/bge-m3",
            dimension=dimension,
            vector=[0.25] * dimension,
        ),
    )


def _publication(
    *,
    version_id: str = "version-1",
    base_version_id: str | None = None,
    ready_chunks: list[ReadyChunk] | None = None,
    unchanged_ids: list[str] | None = None,
    obsolete_ids: list[str] | None = None,
) -> VersionPublication:
    return VersionPublication(
        document=make_parsed_document(),
        version_id=version_id,
        base_version_id=base_version_id,
        doc_hash=DOC_HASH,
        ready_chunks=ready_chunks if ready_chunks is not None else [_ready_chunk()],
        unchanged_ids=unchanged_ids or [],
        obsolete_ids=obsolete_ids or [],
    )


def _routes(routes: list[tuple[str, QueryResult]]) -> Handler:
    def handler(query: str, params: object) -> QueryResult:
        del params
        for marker, result in routes:
            if marker in query:
                return result
        raise AssertionError(f"unexpected SQL: {query}")

    return handler


def _repository(
    handler: Handler,
    *,
    fail_on: str | None = None,
    autocommit: bool = False,
) -> tuple[PostgresRepository, FakeConnection]:
    connection = FakeConnection(handler, fail_on=fail_on, autocommit=autocommit)
    return PostgresRepository(
        "postgresql://test/rag", connection_factory=lambda _: connection
    ), connection


def test_postgres_repository_satisfies_protocol() -> None:
    repository = PostgresRepository(
        "postgresql://test/rag",
        connection_factory=lambda _: FakeConnection(_routes([])),
    )

    assert isinstance(repository, Repository)


def test_get_active_version_reconstructs_chunk_identities() -> None:
    repository, connection = _repository(
        _routes(
            [
                (
                    "SELECT d.active_version_id, v.doc_hash",
                    QueryResult(rows=[("version-1", DOC_HASH)]),
                ),
                (
                    "SELECT chunk_id, chunk_hash FROM chunks",
                    QueryResult(rows=[("chunk-1", CHUNK_HASH)]),
                ),
            ]
        )
    )

    active = repository.get_active_version("docs/example.md")

    assert active == ActiveVersion(
        source_uri="docs/example.md",
        version_id="version-1",
        doc_hash=DOC_HASH,
        chunks=[{"chunk_id": "chunk-1", "chunk_hash": CHUNK_HASH}],
    )
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert connection.closed


def test_get_active_version_returns_none_before_first_publish() -> None:
    repository, connection = _repository(
        _routes([("SELECT d.active_version_id, v.doc_hash", QueryResult())])
    )

    assert repository.get_active_version("docs/example.md") is None
    assert connection.rollbacks == 1
    assert connection.closed


def test_publish_rejects_non_1024_dimension_before_database_access() -> None:
    called = False

    def connection_factory(_: str) -> FakeConnection:
        nonlocal called
        called = True
        raise AssertionError("database must not be called")

    repository = PostgresRepository(
        "postgresql://test/rag",
        connection_factory=connection_factory,
    )

    with pytest.raises(ContractValidationError, match="1024"):
        repository.publish_version(_publication(ready_chunks=[_ready_chunk(dimension=2)]))

    assert not called


def test_publish_initial_version_commits_all_rows() -> None:
    publication = _publication()
    repository, connection = _repository(
        _routes(
            [
                ("SELECT pg_advisory_xact_lock", QueryResult()),
                ("FROM docs WHERE source_uri = %s FOR UPDATE", QueryResult()),
                ("INSERT INTO docs", QueryResult(rowcount=1)),
                ("INSERT INTO doc_versions", QueryResult(rowcount=1)),
                ("INSERT INTO sections", QueryResult(rowcount=0)),
                ("VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector", QueryResult()),
                ("UPDATE docs", QueryResult(rowcount=1)),
            ]
        )
    )

    repository.publish_version(publication)

    assert connection.commits == 1
    assert connection.rollbacks == 0
    assert connection.closed
    assert any("INSERT INTO doc_versions" in query for _, query, _ in connection.calls)
    assert any(
        kind == "executemany" and "INSERT INTO sections" in query
        for kind, query, _ in connection.calls
    )
    assert any(
        kind == "executemany" and "INSERT INTO chunks" in query
        for kind, query, _ in connection.calls
    )


def test_publish_with_base_copies_unchanged_and_deactivates_old_version() -> None:
    publication = _publication(
        version_id="version-2",
        base_version_id="version-1",
        unchanged_ids=["chunk-0"],
        obsolete_ids=["chunk-old"],
    )
    repository, connection = _repository(
        _routes(
            [
                ("SELECT pg_advisory_xact_lock", QueryResult()),
                (
                    "FROM docs WHERE source_uri = %s FOR UPDATE",
                    QueryResult(rows=[("version-1", DOC_HASH)]),
                ),
                ("SELECT 1 FROM doc_versions", QueryResult()),
                (
                    "SELECT chunk_id, chunk_hash, section_id FROM chunks",
                    QueryResult(
                        rows=[
                            ("chunk-0", CHUNK_HASH, "section-2"),
                            ("chunk-1", CHUNK_HASH, "section-2"),
                            ("chunk-old", CHUNK_HASH, "section-1"),
                        ]
                    ),
                ),
                ("UPDATE doc_versions", QueryResult(rowcount=1)),
                ("UPDATE chunks SET is_active = FALSE", QueryResult(rowcount=3)),
                ("INSERT INTO doc_versions", QueryResult(rowcount=1)),
                ("INSERT INTO sections", QueryResult(rowcount=0)),
                ("VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector", QueryResult()),
                ("chunk_id = ANY(%s::text[])", QueryResult(rowcount=1)),
                ("UPDATE docs", QueryResult(rowcount=1)),
            ]
        )
    )

    repository.publish_version(publication)

    assert connection.commits == 1
    copy_call = next(
        params for _, query, params in connection.calls if "chunk_id = ANY(%s::text[])" in query
    )
    assert isinstance(copy_call, tuple)
    assert copy_call[3] == ["chunk-0"]
    queries = [query for _, query, _ in connection.calls]
    copy_index = next(
        index for index, query in enumerate(queries) if "chunk_id = ANY(%s::text[])" in query
    )
    deactivate_index = next(
        index
        for index, query in enumerate(queries)
        if "UPDATE chunks SET is_active = FALSE" in query
    )
    assert copy_index < deactivate_index


def test_publish_is_idempotent_for_same_active_version_and_content() -> None:
    publication = _publication()
    repository, connection = _repository(
        _routes(
            [
                ("SELECT pg_advisory_xact_lock", QueryResult()),
                (
                    "FROM docs WHERE source_uri = %s FOR UPDATE",
                    QueryResult(rows=[("version-1", DOC_HASH)]),
                ),
                (
                    "SELECT chunk_id, chunk_hash FROM chunks",
                    QueryResult(rows=[("chunk-1", CHUNK_HASH)]),
                ),
            ]
        )
    )

    repository.publish_version(publication)

    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert not any("INSERT INTO" in query for _, query, _ in connection.calls)


def test_publish_rejects_stale_base_without_any_write() -> None:
    publication = _publication(
        version_id="version-3",
        base_version_id="version-2",
    )
    repository, connection = _repository(
        _routes(
            [
                ("SELECT pg_advisory_xact_lock", QueryResult()),
                (
                    "FROM docs WHERE source_uri = %s FOR UPDATE",
                    QueryResult(rows=[("version-live", DOC_HASH)]),
                ),
            ]
        )
    )

    with pytest.raises(VersionConflictError) as caught:
        repository.publish_version(publication)

    assert caught.value.code == ErrorCode.VERSION_CONFLICT
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert not any("INSERT INTO" in query for _, query, _ in connection.calls)


def test_publish_rejects_unaccounted_base_chunks() -> None:
    publication = _publication(
        version_id="version-2",
        base_version_id="version-1",
        unchanged_ids=["chunk-0"],
        obsolete_ids=[],
    )
    repository, connection = _repository(
        _routes(
            [
                ("SELECT pg_advisory_xact_lock", QueryResult()),
                (
                    "FROM docs WHERE source_uri = %s FOR UPDATE",
                    QueryResult(rows=[("version-1", DOC_HASH)]),
                ),
                ("SELECT 1 FROM doc_versions", QueryResult()),
                (
                    "SELECT chunk_id, chunk_hash, section_id FROM chunks",
                    QueryResult(
                        rows=[
                            ("chunk-0", CHUNK_HASH, "section-2"),
                            ("chunk-1", CHUNK_HASH, "section-2"),
                            ("chunk-old", CHUNK_HASH, "section-1"),
                        ]
                    ),
                ),
            ]
        )
    )

    with pytest.raises(ContractValidationError, match="遗漏"):
        repository.publish_version(publication)

    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert not any("INSERT INTO" in query for _, query, _ in connection.calls)


def test_publish_rolls_back_when_database_write_fails() -> None:
    repository, connection = _repository(
        _routes(
            [
                ("SELECT pg_advisory_xact_lock", QueryResult()),
                ("FROM docs WHERE source_uri = %s FOR UPDATE", QueryResult()),
                ("INSERT INTO docs", QueryResult(rowcount=1)),
                ("UPDATE docs", QueryResult(rowcount=1)),
            ]
        ),
        fail_on="INSERT INTO doc_versions",
    )

    with pytest.raises(RepositoryError) as caught:
        repository.publish_version(_publication())

    assert caught.value.code == ErrorCode.REPOSITORY_FAILURE
    assert caught.value.to_dict()["details"] == {"error_type": "RuntimeError"}
    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert connection.closed


def test_publish_rejects_autocommit_connections() -> None:
    repository, connection = _repository(
        _routes([("SELECT pg_advisory_xact_lock", QueryResult())]),
        autocommit=True,
    )

    with pytest.raises(RepositoryError, match="autocommit"):
        repository.publish_version(_publication())

    assert connection.commits == 0
    assert connection.rollbacks == 1
    assert connection.closed


def test_migration_contains_versioned_schema_and_indexes() -> None:
    sql = (Path(__file__).parents[1] / "migrations" / "0001_m5_repository.sql").read_text(
        encoding="utf-8"
    )

    for fragment in (
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CREATE TABLE docs",
        "CREATE TABLE doc_versions",
        "CREATE TABLE sections",
        "CREATE TABLE chunks",
        "embedding vector(1024)",
        "search_vector TSVECTOR",
        "USING GIN (search_vector)",
        "USING hnsw (embedding vector_cosine_ops)",
        "PRIMARY KEY (source_uri, version_id, chunk_id)",
        "doc_versions_one_active_idx",
    ):
        assert fragment in sql


def test_active_chunks_view_migration_exposes_read_contract() -> None:
    sql = (Path(__file__).parents[1] / "migrations" / "0002_active_chunks_view.sql").read_text(
        encoding="utf-8"
    )

    for fragment in (
        "CREATE OR REPLACE VIEW active_chunks",
        "d.active_version_id AS version_id",
        "c.raw_content",
        "c.metadata",
        "c.embedding",
        "c.search_vector",
        "s.metadata AS section_metadata",
        "c.is_active",
    ):
        assert fragment in sql
