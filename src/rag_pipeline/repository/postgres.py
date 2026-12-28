"""M5 PostgreSQL/pgvector Repository：单事务版本发布与 active_chunks 只读检索。

写入约定：
- 向量化在事务外完成，本模块只在单个事务内写 ``docs/doc_versions/sections/chunks``；
- 以 ``source_uri`` 的 advisory lock 与 ``docs`` 行锁串行化并发发布；
- 任一步失败由事务上下文统一回滚，旧版本在提交前始终可读。

读取约定：
- 增量计划只通过 ``get_active_version`` 读取当前文档生效切片身份；
- 评测只通过 ``active_chunks`` 视图执行向量/关键词检索与解析器身份查询。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import import_module
from types import TracebackType
from typing import Protocol, cast

from pydantic import JsonValue, ValidationError

from rag_pipeline.errors import (
    ContractValidationError,
    RagPipelineError,
    RepositoryError,
    VersionConflictError,
)
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkIdentity,
    ParserInfo,
    SearchHit,
    VersionPublication,
)

# 当前迁移固定 vector(1024)；配置的 Embedding 维度必须与此一致才能发布。
VECTOR_DIMENSION = 1024


class _Cursor(Protocol):
    """psycopg 游标的最小协议，便于离线测试注入替身。"""

    rowcount: int

    def __enter__(self) -> _Cursor: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...

    def execute(self, query: str, params: Sequence[object] | None = None) -> object: ...

    def executemany(
        self,
        query: str,
        params_seq: Sequence[Sequence[object]],
    ) -> object: ...

    def fetchone(self) -> tuple[object, ...] | None: ...

    def fetchall(self) -> list[tuple[object, ...]]: ...


class _Connection(Protocol):
    """psycopg 连接的最小协议；autocommit 必须关闭以支持原子发布。"""

    autocommit: bool

    def cursor(self) -> _Cursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


ConnectionFactory = Callable[[str], _Connection]


# ---------------------------------------------------------------------------
# 写入与并发控制 SQL
# ---------------------------------------------------------------------------

# 按逻辑文档串行化并发发布；事务结束自动释放。
_LOCK_DOCUMENT = """
SELECT pg_advisory_xact_lock(hashtext('rag_document'), hashtext(%s::text))
"""

# 锁定文档行并读取当前生效版本与 doc_hash，作为基线比对依据。
_LOCK_DOC = """
SELECT active_version_id, doc_hash
FROM docs
WHERE source_uri = %s
FOR UPDATE
"""

# 判断目标 version_id 是否已被历史版本占用（版本内容不可变）。
_VERSION_EXISTS = """
SELECT 1
FROM doc_versions
WHERE source_uri = %s AND version_id = %s
"""

# ---------------------------------------------------------------------------
# 读取当前生效版本 SQL
# ---------------------------------------------------------------------------

_SELECT_ACTIVE_VERSION = """
SELECT d.active_version_id, v.doc_hash
FROM docs AS d
JOIN doc_versions AS v
  ON v.source_uri = d.source_uri AND v.version_id = d.active_version_id
WHERE d.source_uri = %s
"""

_SELECT_VERSION_CHUNKS = """
SELECT chunk_id, chunk_hash
FROM chunks
WHERE source_uri = %s AND version_id = %s AND is_active
ORDER BY section_id, chunk_id
"""

# 发布前加载基线版本的切片身份与所属 Section，用于校验分区完整性。
_SELECT_BASE_CHUNKS = """
SELECT chunk_id, chunk_hash, section_id
FROM chunks
WHERE source_uri = %s AND version_id = %s AND is_active
ORDER BY section_id, chunk_id
"""

# ---------------------------------------------------------------------------
# 版本发布写 SQL
# ---------------------------------------------------------------------------

_INSERT_DOC = """
INSERT INTO docs (source_uri, active_version_id, doc_hash, updated_at)
VALUES (%s, NULL, %s, now())
"""

_SUPERSEDE_VERSION = """
UPDATE doc_versions
SET status = 'superseded', superseded_at = now()
WHERE source_uri = %s AND version_id = %s AND status = 'active'
"""

_DEACTIVATE_BASE_CHUNKS = """
UPDATE chunks
SET is_active = FALSE
WHERE source_uri = %s AND version_id = %s AND is_active
"""

_INSERT_DOC_VERSION = """
INSERT INTO doc_versions (
    source_uri,
    version_id,
    base_version_id,
    status,
    doc_hash,
    schema_version,
    title,
    normalized_markdown,
    parser_info,
    page_mappings,
    metadata,
    created_at,
    superseded_at
)
VALUES (%s, %s, %s, 'active', %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, now(), NULL)
"""

_INSERT_SECTION = """
INSERT INTO sections (
    source_uri,
    version_id,
    section_id,
    parent_section_id,
    level,
    order_index,
    title,
    content,
    page_start,
    page_end,
    metadata
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
"""

_INSERT_CHUNK = """
INSERT INTO chunks (
    source_uri,
    version_id,
    chunk_id,
    section_id,
    chunk_hash,
    raw_content,
    context_prefix,
    embedding_text,
    metadata,
    embedding,
    embedding_model,
    embedding_dimension,
    is_active
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector, %s, %s, TRUE)
"""

# 未变化切片直接复制旧版本行，保留原向量与 metadata，避免重复 Embedding。
_COPY_UNCHANGED_CHUNKS = """
INSERT INTO chunks (
    source_uri,
    version_id,
    chunk_id,
    section_id,
    chunk_hash,
    raw_content,
    context_prefix,
    embedding_text,
    metadata,
    embedding,
    embedding_model,
    embedding_dimension,
    is_active
)
SELECT
    source_uri,
    %s,
    chunk_id,
    section_id,
    chunk_hash,
    raw_content,
    context_prefix,
    embedding_text,
    metadata,
    embedding,
    embedding_model,
    embedding_dimension,
    TRUE
FROM chunks
WHERE source_uri = %s
  AND version_id = %s
  AND is_active
  AND chunk_id = ANY(%s::text[])
"""

# 切换文档生效版本指针；在线服务通过 active_chunks 视图读取该指针。
_UPDATE_DOC_ACTIVE = """
UPDATE docs
SET active_version_id = %s, doc_hash = %s, updated_at = now()
WHERE source_uri = %s
"""

# ---------------------------------------------------------------------------
# active_chunks 只读检索 SQL（供 M6 评测与在线 Go 服务同构使用）
# ---------------------------------------------------------------------------

_VECTOR_SEARCH = """
SELECT
    chunk_id,
    section_id,
    source_uri,
    version_id,
    raw_content,
    context_prefix,
    metadata,
    1 - (embedding <=> %s::vector) AS score
FROM active_chunks
WHERE metadata @> %s::jsonb
ORDER BY embedding <=> %s::vector, source_uri, chunk_id
LIMIT %s
"""

# 关键词检索：先用 rag_search_tokens 做 CJK 二元/ASCII 切分，再构造 OR tsquery。
_KEYWORD_SEARCH = """
WITH query AS (
    SELECT CASE
        WHEN token_text IS NULL THEN NULL::tsquery
        ELSE to_tsquery('simple', token_text)
    END AS tsquery
    FROM (
        SELECT string_agg(DISTINCT token, ' | ') AS token_text
        FROM regexp_split_to_table(rag_search_tokens(%s), ' ') AS token
        WHERE token <> ''
    ) AS tokens
)
SELECT
    c.chunk_id,
    c.section_id,
    c.source_uri,
    c.version_id,
    c.raw_content,
    c.context_prefix,
    c.metadata,
    ts_rank(c.search_vector, query.tsquery) AS score
FROM active_chunks AS c, query
WHERE query.tsquery IS NOT NULL
  AND c.search_vector @@ query.tsquery
  AND c.metadata @> %s::jsonb
ORDER BY score DESC, c.source_uri, c.chunk_id
LIMIT %s
"""

_SELECT_ACTIVE_PARSER_INFOS = """
SELECT parser_info
FROM (
    SELECT DISTINCT v.parser_info
    FROM docs AS d
    JOIN doc_versions AS v
      ON v.source_uri = d.source_uri
     AND v.version_id = d.active_version_id
    WHERE d.active_version_id IS NOT NULL
) AS active_parser
ORDER BY parser_info::text
"""


class PostgresRepository:
    """通过单事务发布文档版本，并以文档级 advisory lock 串行化并发发布。"""

    def __init__(
        self,
        dsn: str,
        *,
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        if not dsn.strip():
            raise ValueError("dsn must not be empty")
        self._dsn = dsn
        self._connection_factory = connection_factory

    # ------------------------------------------------------------------
    # 只读：增量基线与 active_chunks 检索
    # ------------------------------------------------------------------

    def get_active_version(self, source_uri: str) -> ActiveVersion | None:
        """读取当前生效版本的切片身份；旧版本内容保持不可变。"""
        with self._transaction("读取 PostgreSQL 生效版本失败") as (connection, cursor):
            cursor.execute(_SELECT_ACTIVE_VERSION, (source_uri,))
            version_row = cursor.fetchone()
            if version_row is None or version_row[0] is None:
                connection.rollback()
                return None

            version_id = _require_text(version_row[0], "active_version_id")
            doc_hash = _require_text(version_row[1], "doc_hash")
            cursor.execute(_SELECT_VERSION_CHUNKS, (source_uri, version_id))
            chunks = [
                ChunkIdentity(
                    chunk_id=_require_text(row[0], "chunk_id"),
                    chunk_hash=_require_text(row[1], "chunk_hash"),
                )
                for row in cursor.fetchall()
            ]
            active_version = ActiveVersion(
                source_uri=source_uri,
                version_id=version_id,
                doc_hash=doc_hash,
                chunks=chunks,
            )
            connection.rollback()
            return active_version

    def vector_search(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        metadata_filters: Mapping[str, JsonValue] | None = None,
    ) -> list[SearchHit]:
        """通过 pgvector 余弦相似度查询 active_chunks。"""
        vector_literal = _vector_literal(query_vector)
        filters_literal = _json_text(dict(metadata_filters or {}))
        rows = self._fetch_rows(
            _VECTOR_SEARCH,
            (vector_literal, filters_literal, vector_literal, _require_limit(limit)),
            failure_message="PostgreSQL 向量检索失败",
        )
        return [_search_hit_from_row(row) for row in rows]

    def keyword_search(
        self,
        query_text: str,
        *,
        limit: int,
        metadata_filters: Mapping[str, JsonValue] | None = None,
    ) -> list[SearchHit]:
        """通过 CJK 二元分词与 tsvector 全文检索 active_chunks。"""
        normalized_query = query_text.strip()
        if not normalized_query:
            return []
        filters_literal = _json_text(dict(metadata_filters or {}))
        try:
            rows = self._fetch_rows(
                _KEYWORD_SEARCH,
                (normalized_query, filters_literal, _require_limit(limit)),
                failure_message="PostgreSQL 关键词检索失败",
            )
        except RepositoryError as exc:
            if exc.details.get("sqlstate") == "42883":
                raise RepositoryError(
                    "PostgreSQL 关键词检索失败：缺少 rag_search_tokens，请先应用迁移",
                    details={
                        **exc.details,
                        "migration": "migrations/0003_cjk_keyword_search.sql",
                    },
                ) from exc
            raise
        return [_search_hit_from_row(row) for row in rows]

    def list_active_parser_infos(self) -> list[ParserInfo]:
        """返回生效文档版本的解析器身份，供评测报告记录解析器版本。"""
        rows = self._fetch_rows(
            _SELECT_ACTIVE_PARSER_INFOS,
            None,
            failure_message="读取 PostgreSQL 解析器信息失败",
        )
        infos: list[ParserInfo] = []
        for row in rows:
            if len(row) != 1:
                raise RepositoryError(
                    "PostgreSQL 解析器信息结果列数不符合预期",
                    details={"expected_columns": 1, "actual_columns": len(row)},
                )
            try:
                infos.append(ParserInfo.model_validate(row[0]))
            except ValidationError as exc:
                raise RepositoryError(
                    "PostgreSQL 解析器信息不符合 ParserInfo 契约",
                    details={"error": str(exc)},
                ) from exc
        return infos

    # ------------------------------------------------------------------
    # 写入：单事务原子发布
    # ------------------------------------------------------------------

    def publish_version(self, publication: VersionPublication) -> None:
        """在单一事务内写入完整版本、复制复用切片并切换生效指针。"""
        self._validate_publication(publication)
        with self._transaction("发布 PostgreSQL 文档版本失败") as (connection, cursor):
            committed = self._publish_in_transaction(cursor, publication)
            if committed:
                connection.commit()
            else:
                # 幂等重放：版本已生效且内容一致，不写入任何行，回滚空事务即可。
                connection.rollback()

    def _publish_in_transaction(
        self,
        cursor: _Cursor,
        publication: VersionPublication,
    ) -> bool:
        """执行发布事务步骤；返回 True 表示已写入新版本，False 表示幂等重放。"""
        source_uri = publication.document.source_uri

        # 1. 文档级 advisory lock + docs 行锁，串行化同一文档的并发发布。
        cursor.execute(_LOCK_DOCUMENT, (source_uri,))
        cursor.execute(_LOCK_DOC, (source_uri,))
        head = cursor.fetchone()
        doc_exists = head is not None
        active_version_id = _optional_text(head[0]) if head is not None else None
        current_doc_hash = _optional_text(head[1]) if head is not None else None

        # 2. 目标版本已是生效版本：仅接受完全一致的内容重放。
        if active_version_id == publication.version_id:
            self._validate_idempotent_replay(
                cursor,
                publication,
                current_doc_hash=current_doc_hash,
            )
            return False

        # 3. 基线必须与当前生效版本一致，拒绝覆盖其他并发发布的结果。
        if active_version_id != publication.base_version_id:
            raise VersionConflictError(
                "发布基线已变化，拒绝覆盖其他并发写入的生效版本",
                details={
                    "source_uri": source_uri,
                    "expected_base_version_id": publication.base_version_id,
                    "actual_active_version_id": active_version_id,
                },
            )

        # 4. 已存在的 version_id 不可复用，保证历史版本内容不可变。
        if doc_exists:
            cursor.execute(_VERSION_EXISTS, (source_uri, publication.version_id))
            if cursor.fetchone() is not None:
                raise VersionConflictError(
                    "version_id 已被历史版本占用，禁止覆盖不可变版本",
                    details={
                        "source_uri": source_uri,
                        "version_id": publication.version_id,
                    },
                )

        # 5. 校验基线的每个切片都被 unchanged / ready / obsolete 显式覆盖。
        base_chunks = self._load_base_chunks(cursor, publication)
        self._validate_base_partition(publication, base_chunks)

        # 6. 首版文档插入 docs 行；旧版本标记 superseded，新版本以 active 写入。
        if not doc_exists:
            cursor.execute(_INSERT_DOC, (source_uri, publication.doc_hash))
        if publication.base_version_id is not None:
            cursor.execute(
                _SUPERSEDE_VERSION,
                (source_uri, publication.base_version_id),
            )
            _require_rowcount(cursor, 1, "切换旧版本状态")

        cursor.execute(_INSERT_DOC_VERSION, self._doc_version_params(publication))
        section_params = self._section_params(publication)
        if section_params:
            cursor.executemany(_INSERT_SECTION, section_params)
        ready_chunk_params = self._ready_chunk_params(publication)
        if ready_chunk_params:
            cursor.executemany(_INSERT_CHUNK, ready_chunk_params)

        # 7. 复制未变化切片到新版本，再停用旧版本切片，保证在线视图只看新版本。
        if publication.unchanged_ids:
            cursor.execute(
                _COPY_UNCHANGED_CHUNKS,
                (
                    publication.version_id,
                    source_uri,
                    publication.base_version_id,
                    list(publication.unchanged_ids),
                ),
            )
            _require_rowcount(cursor, len(publication.unchanged_ids), "复制未变化切片")
        if publication.base_version_id is not None:
            cursor.execute(
                _DEACTIVATE_BASE_CHUNKS,
                (source_uri, publication.base_version_id),
            )
            _require_rowcount(cursor, len(base_chunks), "停用旧版本切片")

        # 8. 切换生效版本指针（与所有写入处于同一事务）。
        cursor.execute(
            _UPDATE_DOC_ACTIVE,
            (publication.version_id, publication.doc_hash, source_uri),
        )
        _require_rowcount(cursor, 1, "切换文档生效版本指针")
        return True

    def _validate_idempotent_replay(
        self,
        cursor: _Cursor,
        publication: VersionPublication,
        *,
        current_doc_hash: str | None,
    ) -> None:
        """校验同 version_id 重放的 doc_hash 与切片身份是否完全一致。"""
        if current_doc_hash != publication.doc_hash:
            raise VersionConflictError(
                "相同 version_id 已生效但 doc_hash 不一致",
                details={
                    "source_uri": publication.document.source_uri,
                    "version_id": publication.version_id,
                },
            )

        cursor.execute(
            _SELECT_VERSION_CHUNKS,
            (publication.document.source_uri, publication.version_id),
        )
        active_hashes = {
            _require_text(row[0], "chunk_id"): _require_text(row[1], "chunk_hash")
            for row in cursor.fetchall()
        }
        ready_hashes = {
            chunk.draft.chunk_id: chunk.draft.chunk_hash for chunk in publication.ready_chunks
        }
        expected_ids = set(ready_hashes) | set(publication.unchanged_ids)
        if set(active_hashes) != expected_ids or any(
            active_hashes[chunk_id] != chunk_hash for chunk_id, chunk_hash in ready_hashes.items()
        ):
            raise VersionConflictError(
                "相同 version_id 已生效但切片身份不一致",
                details={
                    "source_uri": publication.document.source_uri,
                    "version_id": publication.version_id,
                },
            )

    def _load_base_chunks(
        self,
        cursor: _Cursor,
        publication: VersionPublication,
    ) -> dict[str, tuple[str, str]]:
        """加载基线版本生效切片，返回 ``chunk_id -> (chunk_hash, section_id)``。"""
        base_version_id = publication.base_version_id
        if base_version_id is None:
            return {}

        cursor.execute(
            _SELECT_BASE_CHUNKS,
            (publication.document.source_uri, base_version_id),
        )
        return {
            _require_text(row[0], "chunk_id"): (
                _require_text(row[1], "chunk_hash"),
                _require_text(row[2], "section_id"),
            )
            for row in cursor.fetchall()
        }

    @staticmethod
    def _validate_base_partition(
        publication: VersionPublication,
        base_chunks: Mapping[str, tuple[str, str]],
    ) -> None:
        """校验发布请求对基线切片的覆盖是完整且互不重叠的分区。"""
        base_ids = set(base_chunks)
        unchanged_ids = set(publication.unchanged_ids)
        obsolete_ids = set(publication.obsolete_ids)
        ready_ids = {chunk.draft.chunk_id for chunk in publication.ready_chunks}

        unknown_base_ids = (unchanged_ids | obsolete_ids) - base_ids
        if unknown_base_ids:
            raise ContractValidationError(
                "发布请求包含基线版本中不存在的切片 ID",
                details={"chunk_ids": cast(JsonValue, sorted(unknown_base_ids))},
            )

        dropped_ids = base_ids - unchanged_ids - obsolete_ids - ready_ids
        if dropped_ids:
            raise ContractValidationError(
                "发布请求遗漏基线版本切片，必须以 unchanged、ready 或 obsolete 显式覆盖",
                details={"chunk_ids": cast(JsonValue, sorted(dropped_ids))},
            )

        section_ids = {section.section_id for section in publication.document.sections}
        unknown_unchanged_sections = {
            base_chunks[chunk_id][1]
            for chunk_id in unchanged_ids
            if base_chunks[chunk_id][1] not in section_ids
        }
        if unknown_unchanged_sections:
            raise ContractValidationError(
                "复用切片引用的 Section 不在新版本文档中",
                details={"section_ids": cast(JsonValue, sorted(unknown_unchanged_sections))},
            )

    @staticmethod
    def _validate_publication(publication: VersionPublication) -> None:
        """写库前校验模型唯一性与 pgvector 固定维度，避免进入事务后失败。"""
        models = {chunk.embedding.model_name for chunk in publication.ready_chunks}
        if len(models) > 1:
            raise ContractValidationError(
                "单个文档版本只能使用一种 Embedding 模型",
                details={"model_names": cast(JsonValue, sorted(models))},
            )
        for chunk in publication.ready_chunks:
            if chunk.embedding.dimension != VECTOR_DIMENSION:
                raise ContractValidationError(
                    f"当前 PostgreSQL/pgvector 迁移只支持 {VECTOR_DIMENSION} 维向量",
                    details={
                        "chunk_id": chunk.draft.chunk_id,
                        "dimension": chunk.embedding.dimension,
                    },
                )

    # ------------------------------------------------------------------
    # 参数组装与事务/连接基础设施
    # ------------------------------------------------------------------

    @staticmethod
    def _doc_version_params(publication: VersionPublication) -> tuple[object, ...]:
        """组装 doc_versions 插入参数，复杂字段序列化为 JSON 文本。"""
        document = publication.document
        return (
            document.source_uri,
            publication.version_id,
            publication.base_version_id,
            publication.doc_hash,
            document.schema_version,
            document.title,
            document.normalized_markdown,
            _json_text(cast(JsonValue, document.parser_info.model_dump(mode="json"))),
            _json_text(
                cast(JsonValue, [item.model_dump(mode="json") for item in document.page_mappings])
            ),
            _json_text(document.metadata),
        )

    @staticmethod
    def _section_params(publication: VersionPublication) -> list[tuple[object, ...]]:
        """组装 sections 批量插入参数。"""
        document = publication.document
        return [
            (
                document.source_uri,
                publication.version_id,
                section.section_id,
                section.parent_id,
                section.level,
                section.order,
                section.title,
                section.content,
                section.page_start,
                section.page_end,
                _json_text(section.metadata),
            )
            for section in document.sections
        ]

    @staticmethod
    def _ready_chunk_params(publication: VersionPublication) -> list[tuple[object, ...]]:
        """组装新向量化切片的批量插入参数，向量序列化为 pgvector 文本。"""
        source_uri = publication.document.source_uri
        return [
            (
                source_uri,
                publication.version_id,
                ready.draft.chunk_id,
                ready.draft.section_id,
                ready.draft.chunk_hash,
                ready.draft.raw_content,
                ready.draft.context_prefix,
                ready.draft.embedding_text,
                _json_text(ready.draft.metadata),
                json.dumps(
                    ready.embedding.vector,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                ready.embedding.model_name,
                ready.embedding.dimension,
            )
            for ready in publication.ready_chunks
        ]

    @contextmanager
    def _transaction(self, failure_message: str) -> Iterator[tuple[_Connection, _Cursor]]:
        """打开非 autocommit 连接并管理游标与异常回滚。

        正常路径由调用方显式 ``commit``（发布写入）或 ``rollback``（只读查询、
        幂等重放）；任何异常都会安全回滚并关闭连接，驱动错误统一映射为
        ``RepositoryError``，同时保留已经分类的 ``RagPipelineError``。
        """
        connection = self._connect()
        try:
            self._require_transactional_connection(connection)
            with connection.cursor() as cursor:
                yield connection, cursor
        except RagPipelineError:
            _safe_rollback(connection)
            raise
        except Exception as exc:
            _safe_rollback(connection)
            raise _repository_failure(failure_message, exc) from exc
        finally:
            _safe_close(connection)

    def _fetch_rows(
        self,
        query: str,
        params: Sequence[object] | None,
        *,
        failure_message: str,
    ) -> list[tuple[object, ...]]:
        """执行只读查询并在读取后回滚，避免留下未结束事务。"""
        with self._transaction(failure_message) as (connection, cursor):
            cursor.execute(query, params)
            rows = cursor.fetchall()
            connection.rollback()
            return rows

    def _connect(self) -> _Connection:
        """建立连接；未注入工厂时延迟导入 psycopg 并要求关闭 autocommit。"""
        factory = self._connection_factory
        if factory is None:
            factory = _load_psycopg_connection_factory()
        try:
            return factory(self._dsn)
        except RagPipelineError:
            raise
        except Exception as exc:
            raise _repository_failure("连接 PostgreSQL 失败", exc) from exc

    @staticmethod
    def _require_transactional_connection(connection: _Connection) -> None:
        """拒绝 autocommit 连接，保证多条写入处于同一事务。"""
        if connection.autocommit:
            raise RepositoryError("PostgreSQL 连接必须关闭 autocommit 以保证版本发布原子性")


def _vector_literal(query_vector: Sequence[float]) -> str:
    """把查询向量序列化为 pgvector 可解析的 JSON 数组文本。"""
    values = [float(value) for value in query_vector]
    if not values:
        raise ContractValidationError("查询向量不能为空")
    try:
        return json.dumps(values, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError("查询向量必须是有限数值数组") from exc


def _require_limit(limit: int) -> int:
    """校验检索候选上限为正整数。"""
    if limit <= 0:
        raise ContractValidationError("检索 limit 必须为正整数", details={"limit": limit})
    return limit


def _search_hit_from_row(row: tuple[object, ...]) -> SearchHit:
    """把 8 列检索结果行映射为 ``SearchHit`` 契约。"""
    if len(row) != 8:
        raise RepositoryError(
            "PostgreSQL 检索结果列数不符合预期",
            details={"expected_columns": 8, "actual_columns": len(row)},
        )
    try:
        return SearchHit.model_validate(
            {
                "chunk_id": row[0],
                "section_id": row[1],
                "source_uri": row[2],
                "version_id": row[3],
                "raw_content": row[4],
                "context_prefix": row[5],
                "metadata": row[6],
                "score": row[7],
            }
        )
    except ValidationError as exc:
        raise RepositoryError(
            "PostgreSQL 检索结果不符合 SearchHit 契约",
            details={"error": str(exc)},
        ) from exc


def _load_psycopg_connection_factory() -> ConnectionFactory:
    """延迟导入可选依赖 psycopg，返回关闭 autocommit 的连接工厂。"""
    try:
        module = import_module("psycopg")
    except ModuleNotFoundError as exc:
        raise RepositoryError(
            "未安装 PostgreSQL 驱动；请执行 uv sync --extra postgres",
            details={"dependency": "psycopg"},
        ) from exc

    connect = getattr(module, "connect", None)
    if not callable(connect):
        raise RepositoryError(
            "psycopg 模块缺少 connect 工厂",
            details={"dependency": "psycopg"},
        )

    typed_connect = cast(Callable[..., _Connection], connect)

    def connection_factory(dsn: str) -> _Connection:
        return typed_connect(dsn, autocommit=False)

    return connection_factory


def _json_text(value: JsonValue) -> str:
    """把 JSON 值序列化为排序键稳定的紧凑文本，便于写入 JSONB 参数。"""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _require_text(value: object, field: str) -> str:
    """校验非空文本列；驱动异常值统一映射为 RepositoryError。"""
    if not isinstance(value, str) or not value:
        raise RepositoryError(
            "PostgreSQL 返回了非法文本字段",
            details={"field": field, "value_type": type(value).__name__},
        )
    return value


def _optional_text(value: object) -> str | None:
    """允许 NULL 的非空文本列读取辅助。"""
    if value is None:
        return None
    return _require_text(value, "nullable_text")


def _require_rowcount(cursor: _Cursor, expected: int, operation: str) -> None:
    """断言写操作影响行数，防止静默漏写或重复写。"""
    if cursor.rowcount != expected:
        raise RepositoryError(
            f"PostgreSQL 写入影响行数不符合预期：{operation}",
            details={
                "operation": operation,
                "expected_rows": expected,
                "actual_rows": cursor.rowcount,
            },
        )


def _repository_failure(message: str, exc: Exception) -> RepositoryError:
    """把驱动异常转换为带错误类型与 SQLSTATE 的 RepositoryError。"""
    details: dict[str, JsonValue] = {"error_type": type(exc).__name__}
    sqlstate = getattr(exc, "sqlstate", None)
    if isinstance(sqlstate, str):
        details["sqlstate"] = sqlstate
    return RepositoryError(message, details=details)


def _safe_rollback(connection: _Connection) -> None:
    """在异常路径尽力回滚，回滚失败不覆盖原始异常。"""
    try:
        connection.rollback()
    except Exception:
        return


def _safe_close(connection: _Connection) -> None:
    """在异常路径尽力关闭连接，关闭失败不覆盖原始异常。"""
    try:
        connection.close()
    except Exception:
        return
