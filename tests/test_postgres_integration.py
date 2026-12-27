"""真实 PostgreSQL/pgvector 集成测试；仅在设置 RAG_TEST_DATABASE_URL 时启用。"""

from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from typer.testing import CliRunner

try:
    import psycopg
except ModuleNotFoundError:  # pragma: no cover - 可选依赖未安装时整模块跳过
    psycopg = None

from rag_pipeline.cli import app
from rag_pipeline.clients.http import HttpResponse
from rag_pipeline.errors import RepositoryError, VersionConflictError
from rag_pipeline.repository import PostgresRepository
from rag_pipeline.schema import (
    SCHEMA_VERSION,
    ChunkDraft,
    EmbeddingRecord,
    ReadyChunk,
    VersionPublication,
)
from tests.factories import DOC_HASH, make_chunk_draft, make_parsed_document

TEST_DATABASE_URL = os.getenv("RAG_TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.skipif(psycopg is None, reason="未安装 psycopg 可选依赖"),
    pytest.mark.skipif(
        not TEST_DATABASE_URL,
        reason="需要设置 RAG_TEST_DATABASE_URL 才能运行真实 PostgreSQL/pgvector 集成测试",
    ),
]

MIGRATIONS_DIR = Path(__file__).parents[1] / "migrations"


def _apply_migrations(connection: object, schema: str) -> None:
    with connection.cursor() as cursor:  # type: ignore[attr-defined]
        cursor.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        cursor.execute(f"CREATE SCHEMA {schema}")
        cursor.execute(f"SET search_path TO {schema}, public")
        for migration_path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            statements = [
                statement.strip()
                for statement in migration_path.read_text(encoding="utf-8").split(";")
                if statement.strip()
            ]
            for statement in statements:
                if statement.upper() in {"BEGIN", "COMMIT"}:
                    continue
                cursor.execute(statement)


def _connection_factory(schema: str):
    def factory(dsn: str):
        return psycopg.connect(
            dsn,
            autocommit=False,
            options=f"-c search_path={schema},public",
        )

    return factory


def _ready_chunk(*, section_id: str | None = None) -> ReadyChunk:
    draft = make_chunk_draft()
    if section_id is not None:
        draft = draft.model_copy(update={"section_id": section_id})
    return ReadyChunk(
        draft=draft,
        embedding=EmbeddingRecord(
            chunk_id=draft.chunk_id,
            chunk_hash=draft.chunk_hash,
            model_name="BAAI/bge-m3",
            dimension=1024,
            vector=[0.25] * 1024,
        ),
    )


def test_migration_and_atomic_publish_lifecycle() -> None:
    assert psycopg is not None
    assert TEST_DATABASE_URL is not None
    schema = f"rag_it_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(TEST_DATABASE_URL, autocommit=True)
    try:
        _apply_migrations(admin, schema)
        document = make_parsed_document()
        ready = _ready_chunk()
        repository = PostgresRepository(
            TEST_DATABASE_URL,
            connection_factory=_connection_factory(schema),
        )

        with admin.cursor() as cursor:
            cursor.execute(
                """
                SELECT format_type(atttypid, atttypmod)
                FROM pg_attribute
                WHERE attrelid = %s::regclass AND attname = 'embedding'
                """,
                (f"{schema}.chunks",),
            )
            assert cursor.fetchone()[0] == "vector(1024)"
            cursor.execute(
                """
                SELECT indexdef
                FROM pg_indexes
                WHERE schemaname = %s AND indexname = 'chunks_embedding_hnsw_idx'
                """,
                (schema,),
            )
            assert "USING hnsw" in cursor.fetchone()[0]

        version_1 = VersionPublication(
            document=document,
            version_id="version-1",
            doc_hash=DOC_HASH,
            ready_chunks=[ready],
        )
        repository.publish_version(version_1)
        active = repository.get_active_version(document.source_uri)
        assert active is not None
        assert active.version_id == "version-1"
        assert [chunk.chunk_id for chunk in active.chunks] == [ready.draft.chunk_id]

        version_2 = VersionPublication(
            document=document,
            version_id="version-2",
            base_version_id="version-1",
            doc_hash=DOC_HASH,
            unchanged_ids=[ready.draft.chunk_id],
        )
        repository.publish_version(version_2)
        repository.publish_version(version_2)
        active = repository.get_active_version(document.source_uri)
        assert active is not None
        assert active.version_id == "version-2"
        assert [chunk.chunk_id for chunk in active.chunks] == [ready.draft.chunk_id]

        with admin.cursor() as cursor:
            cursor.execute(f"SET search_path TO {schema}, public")
            query_vector = "[" + ",".join(["0.25"] * 1024) + "]"
            cursor.execute(
                """
                SELECT
                    version_id,
                    chunk_id,
                    raw_content,
                    metadata,
                    embedding::text,
                    search_vector::text
                FROM active_chunks
                WHERE source_uri = %s
                ORDER BY embedding <=> %s::vector
                LIMIT 1
                """,
                (document.source_uri, query_vector),
            )
            row = cursor.fetchone()
            assert row[0] == "version-2"
            assert row[1] == ready.draft.chunk_id
            assert row[2] == ready.draft.raw_content
            assert row[3]["tags"] == ["squat"]
            assert row[4] is not None
            assert "squat" in row[5]

        version_3 = VersionPublication(
            document=document,
            version_id="version-3",
            base_version_id="version-2",
            doc_hash=DOC_HASH,
            obsolete_ids=[ready.draft.chunk_id],
        )
        repository.publish_version(version_3)
        active = repository.get_active_version(document.source_uri)
        assert active is not None
        assert active.version_id == "version-3"
        assert active.chunks == []

        stale = VersionPublication(
            document=document,
            version_id="version-4",
            base_version_id="version-2",
            doc_hash=DOC_HASH,
        )
        with pytest.raises(VersionConflictError):
            repository.publish_version(stale)

        invalid_ready = _ready_chunk(section_id="missing-section")
        invalid = VersionPublication.model_construct(
            schema_version=SCHEMA_VERSION,
            document=document,
            version_id="version-5",
            base_version_id="version-3",
            doc_hash=DOC_HASH,
            ready_chunks=[invalid_ready],
            unchanged_ids=[],
            obsolete_ids=[],
        )
        with pytest.raises(RepositoryError) as caught:
            repository.publish_version(invalid)
        assert caught.value.details["sqlstate"] == "23503"

        active = repository.get_active_version(document.source_uri)
        assert active is not None
        assert active.version_id == "version-3"

        with admin.cursor() as cursor:
            cursor.execute(f"SET search_path TO {schema}, public")
            cursor.execute("SELECT version_id, status FROM doc_versions ORDER BY version_id")
            assert cursor.fetchall() == [
                ("version-1", "superseded"),
                ("version-2", "superseded"),
                ("version-3", "active"),
            ]
            cursor.execute(
                """
                SELECT version_id, chunk_id, is_active
                FROM chunks
                ORDER BY version_id, chunk_id
                """
            )
            assert cursor.fetchall() == [
                ("version-1", ready.draft.chunk_id, False),
                ("version-2", ready.draft.chunk_id, False),
            ]
    finally:
        with admin.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        admin.close()


def test_cli_publish_end_to_end_against_real_postgres(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert psycopg is not None
    assert TEST_DATABASE_URL is not None
    schema = f"rag_cli_it_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(TEST_DATABASE_URL, autocommit=True)
    try:
        _apply_migrations(admin, schema)
        repository = PostgresRepository(
            TEST_DATABASE_URL,
            connection_factory=_connection_factory(schema),
        )
        monkeypatch.setattr(
            "rag_pipeline.cli._create_repository",
            lambda settings: repository,
        )

        class FakeTransport:
            def __init__(self) -> None:
                self.calls = 0

            def post_json(
                self,
                url: str,
                *,
                headers: object,
                payload: object,
                timeout: float,
            ) -> HttpResponse:
                del url, headers, timeout
                self.calls += 1
                assert isinstance(payload, dict)
                inputs = payload["input"]
                assert isinstance(inputs, list)
                body = {
                    "model": "test-model",
                    "data": [
                        {"index": index, "embedding": [0.25] * 1024}
                        for index, _ in enumerate(inputs)
                    ],
                }
                return HttpResponse(
                    status_code=200,
                    body=json.dumps(body).encode("utf-8"),
                )

        transport = FakeTransport()
        monkeypatch.setattr(
            "rag_pipeline.clients.siliconflow.UrllibHttpTransport",
            lambda: transport,
        )
        env = {
            "SILICONFLOW_API_KEY": "test-key",
            "RAG_EMBEDDING_API_BASE_URL": "http://fake.local/v1",
            "RAG_EMBEDDING_MODEL_NAME": "test-model",
            "RAG_EMBEDDING_DIMENSION": "1024",
            "RAG_EMBEDDING_DEAD_LETTER_PATH": str(tmp_path / "dead_letter.jsonl"),
        }
        fixture = Path(__file__).parent / "fixtures" / "frontmatter.md"

        first = CliRunner().invoke(
            app,
            ["ingest", str(fixture), "--publish", "--json"],
            env=env,
        )

        assert first.exit_code == 0, first.output
        first_payload = json.loads(first.output)
        assert first_payload["status"] == "published"
        assert first_payload["embedded"] == 2
        assert transport.calls == 1

        active = repository.get_active_version(first_payload["source_uri"])
        assert active is not None
        assert active.version_id == first_payload["version_id"]
        assert len(active.chunks) == 2

        keyword_hits = repository.keyword_search(
            "深蹲时膝盖应该怎么放",
            limit=2,
            metadata_filters=None,
        )
        assert keyword_hits
        assert any(
            "深蹲" in hit.context_prefix or "膝盖" in hit.raw_content for hit in keyword_hits
        )

        repeated = CliRunner().invoke(
            app,
            ["ingest", str(fixture), "--publish", "--json"],
            env=env,
        )

        assert repeated.exit_code == 0, repeated.output
        repeated_payload = json.loads(repeated.output)
        assert repeated_payload["status"] == "unchanged"
        assert repeated_payload["version_id"] == first_payload["version_id"]
        assert repeated_payload["embedded"] == 0
        assert transport.calls == 1
    finally:
        with admin.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        admin.close()


def test_cli_eval_end_to_end_against_real_postgres(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert psycopg is not None
    assert TEST_DATABASE_URL is not None
    schema = f"rag_eval_it_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(TEST_DATABASE_URL, autocommit=True)
    try:
        _apply_migrations(admin, schema)
        repository = PostgresRepository(
            TEST_DATABASE_URL,
            connection_factory=_connection_factory(schema),
        )
        document = make_parsed_document()
        squat_vector = [1.0] + [0.0] * 1023
        bench_vector = [0.0, 1.0] + [0.0] * 1022
        squat_draft = make_chunk_draft().model_copy(
            update={
                "chunk_id": "chunk-squat",
                "section_id": "section-2",
                "raw_content": "Squat knee alignment keep knees over toes.",
                "embedding_text": (
                    "[Example > Training > Squat] Squat knee alignment keep knees over toes."
                ),
                "metadata": {"tags": {"training_types": ["力量训练"]}},
                "chunk_hash": "c" * 64,
            }
        )
        bench_draft = make_chunk_draft().model_copy(
            update={
                "chunk_id": "chunk-bench",
                "section_id": "section-1",
                "raw_content": "Bench press shoulder blades stable.",
                "embedding_text": "[Example > Training] Bench press shoulder blades stable.",
                "metadata": {"tags": {"training_types": []}},
                "chunk_hash": "d" * 64,
            }
        )

        def ready_chunk(draft: ChunkDraft, vector: list[float]) -> ReadyChunk:
            return ReadyChunk(
                draft=draft,
                embedding=EmbeddingRecord(
                    chunk_id=draft.chunk_id,
                    chunk_hash=draft.chunk_hash,
                    model_name="test-model",
                    dimension=1024,
                    vector=vector,
                ),
            )

        repository.publish_version(
            VersionPublication(
                document=document,
                version_id="version-1",
                doc_hash=DOC_HASH,
                ready_chunks=[
                    ready_chunk(squat_draft, squat_vector),
                    ready_chunk(bench_draft, bench_vector),
                ],
            )
        )
        monkeypatch.setattr("rag_pipeline.cli._create_repository", lambda settings: repository)

        class FakeTransport:
            def __init__(self) -> None:
                self.calls = 0

            def post_json(
                self,
                url: str,
                *,
                headers: object,
                payload: object,
                timeout: float,
            ) -> HttpResponse:
                del url, headers, timeout
                self.calls += 1
                assert isinstance(payload, dict)
                inputs = payload["input"]
                assert isinstance(inputs, list)
                data = []
                for index, text in enumerate(inputs):
                    assert isinstance(text, str)
                    vector = squat_vector if "squat" in text.lower() else bench_vector
                    data.append({"index": index, "embedding": vector})
                body = {"model": "test-model", "data": data}
                return HttpResponse(
                    status_code=200,
                    body=json.dumps(body).encode("utf-8"),
                )

        transport = FakeTransport()
        monkeypatch.setattr(
            "rag_pipeline.clients.siliconflow.UrllibHttpTransport",
            lambda: transport,
        )
        env = {
            "SILICONFLOW_API_KEY": "test-key",
            "RAG_EMBEDDING_API_BASE_URL": "http://fake.local/v1",
            "RAG_EMBEDDING_MODEL_NAME": "test-model",
            "RAG_EMBEDDING_DIMENSION": "1024",
        }
        dataset = tmp_path / "golden.jsonl"
        cases = [
            {
                "schema_version": "0.1.0",
                "case_id": "eval-squat",
                "question": "squat knee alignment",
                "expected_chunk_ids": ["chunk-squat"],
                "expected_section_ids": ["section-2"],
                "metadata_filters": {"tags": {"training_types": ["力量训练"]}},
                "dataset_version": "it-v1",
                "tags": ["strength"],
                "question_type": "fact",
            },
            {
                "schema_version": "0.1.0",
                "case_id": "eval-bench",
                "question": "bench press shoulder blades",
                "expected_chunk_ids": ["chunk-bench"],
                "expected_section_ids": ["section-1"],
                "metadata_filters": {},
                "dataset_version": "it-v1",
                "tags": ["strength"],
                "question_type": "fact",
            },
        ]
        dataset.write_text(
            "\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n",
            encoding="utf-8",
        )
        report_path = tmp_path / "report.json"

        result = CliRunner().invoke(
            app,
            ["eval", str(dataset), "--json", "--output", str(report_path)],
            env=env,
        )

        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["recall_at_k"] == 1.0
        assert payload["mrr"] == 1.0
        assert payload["parser_versions"] == ["markdown@1/native"]
        assert payload["bad_cases"] == []
        assert payload["cases"][0]["hits"][0]["chunk_id"] == "chunk-squat"
        assert payload["cases"][0]["hits"][0]["vector_rank"] == 1
        assert payload["cases"][0]["hits"][0]["keyword_rank"] == 1
        assert payload["cases"][1]["hits"][0]["chunk_id"] == "chunk-bench"
        assert transport.calls == 1
        assert json.loads(report_path.read_text(encoding="utf-8")) == payload
    finally:
        with admin.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        admin.close()


def test_concurrent_publish_serializes_and_rejects_stale_writer() -> None:
    assert psycopg is not None
    assert TEST_DATABASE_URL is not None
    schema = f"rag_concurrency_it_{uuid.uuid4().hex[:12]}"
    admin = psycopg.connect(TEST_DATABASE_URL, autocommit=True)
    try:
        _apply_migrations(admin, schema)
        document = make_parsed_document()
        ready = _ready_chunk()
        repository = PostgresRepository(
            TEST_DATABASE_URL,
            connection_factory=_connection_factory(schema),
        )
        repository.publish_version(
            VersionPublication(
                document=document,
                version_id="version-1",
                doc_hash=DOC_HASH,
                ready_chunks=[ready],
            )
        )

        same_publication = VersionPublication(
            document=document,
            version_id="version-2",
            base_version_id="version-1",
            doc_hash=DOC_HASH,
            unchanged_ids=[ready.draft.chunk_id],
        )
        same_barrier = threading.Barrier(2)

        def publish_same() -> None:
            same_barrier.wait()
            repository.publish_version(same_publication)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(publish_same) for _ in range(2)]
            for future in futures:
                future.result()

        with admin.cursor() as cursor:
            cursor.execute(f"SET search_path TO {schema}, public")
            cursor.execute("SELECT count(*) FROM doc_versions")
            assert cursor.fetchone()[0] == 2

        conflict_barrier = threading.Barrier(2)

        def publish_conflicting(version_id: str) -> str:
            conflict_barrier.wait()
            try:
                repository.publish_version(
                    VersionPublication(
                        document=document,
                        version_id=version_id,
                        base_version_id="version-2",
                        doc_hash=DOC_HASH,
                        obsolete_ids=[ready.draft.chunk_id],
                    )
                )
            except VersionConflictError:
                return "conflict"
            return "published"

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(publish_conflicting, ["version-3a", "version-3b"]))

        assert sorted(results) == ["conflict", "published"]
        active = repository.get_active_version(document.source_uri)
        assert active is not None
        assert active.version_id in {"version-3a", "version-3b"}
    finally:
        with admin.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        admin.close()
