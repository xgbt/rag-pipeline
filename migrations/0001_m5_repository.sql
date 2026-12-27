BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE docs (
    source_uri TEXT PRIMARY KEY CHECK (length(source_uri) > 0),
    active_version_id TEXT,
    doc_hash CHAR(64) NOT NULL CHECK (doc_hash ~ '^[0-9a-f]{64}$'),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE doc_versions (
    source_uri TEXT NOT NULL,
    version_id TEXT NOT NULL CHECK (length(version_id) > 0),
    base_version_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded')),
    doc_hash CHAR(64) NOT NULL CHECK (doc_hash ~ '^[0-9a-f]{64}$'),
    schema_version TEXT NOT NULL CHECK (length(schema_version) > 0),
    title TEXT NOT NULL,
    normalized_markdown TEXT NOT NULL,
    parser_info JSONB NOT NULL,
    page_mappings JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    superseded_at TIMESTAMPTZ,
    PRIMARY KEY (source_uri, version_id),
    FOREIGN KEY (source_uri) REFERENCES docs (source_uri) ON DELETE CASCADE,
    FOREIGN KEY (source_uri, base_version_id)
        REFERENCES doc_versions (source_uri, version_id),
    CHECK ((status = 'superseded') = (superseded_at IS NOT NULL))
);

ALTER TABLE docs
    ADD CONSTRAINT docs_active_version_fkey
    FOREIGN KEY (source_uri, active_version_id)
    REFERENCES doc_versions (source_uri, version_id)
    DEFERRABLE INITIALLY DEFERRED;

CREATE UNIQUE INDEX doc_versions_one_active_idx
    ON doc_versions (source_uri)
    WHERE status = 'active';

CREATE TABLE sections (
    source_uri TEXT NOT NULL,
    version_id TEXT NOT NULL,
    section_id TEXT NOT NULL CHECK (length(section_id) > 0),
    parent_section_id TEXT,
    level INTEGER NOT NULL CHECK (level >= 0),
    order_index INTEGER NOT NULL CHECK (order_index >= 0),
    title TEXT,
    content TEXT NOT NULL,
    page_start INTEGER CHECK (page_start >= 1),
    page_end INTEGER CHECK (page_end >= 1),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (source_uri, version_id, section_id),
    FOREIGN KEY (source_uri, version_id)
        REFERENCES doc_versions (source_uri, version_id) ON DELETE CASCADE,
    FOREIGN KEY (source_uri, version_id, parent_section_id)
        REFERENCES sections (source_uri, version_id, section_id)
        DEFERRABLE INITIALLY DEFERRED,
    CHECK ((page_start IS NULL) = (page_end IS NULL)),
    CHECK (page_end IS NULL OR page_end >= page_start)
);

CREATE INDEX sections_version_order_idx
    ON sections (source_uri, version_id, order_index);

CREATE TABLE chunks (
    source_uri TEXT NOT NULL,
    version_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL CHECK (length(chunk_id) > 0),
    section_id TEXT NOT NULL,
    chunk_hash CHAR(64) NOT NULL CHECK (chunk_hash ~ '^[0-9a-f]{64}$'),
    raw_content TEXT NOT NULL CHECK (length(raw_content) > 0),
    context_prefix TEXT NOT NULL DEFAULT '',
    embedding_text TEXT NOT NULL CHECK (length(embedding_text) > 0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(1024) NOT NULL,
    embedding_model TEXT NOT NULL CHECK (length(embedding_model) > 0),
    embedding_dimension INTEGER NOT NULL CHECK (embedding_dimension = 1024),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(context_prefix, '') || ' ' || raw_content)
    ) STORED,
    PRIMARY KEY (source_uri, version_id, chunk_id),
    FOREIGN KEY (source_uri, version_id)
        REFERENCES doc_versions (source_uri, version_id) ON DELETE CASCADE,
    FOREIGN KEY (source_uri, version_id, section_id)
        REFERENCES sections (source_uri, version_id, section_id)
);

CREATE INDEX chunks_version_idx
    ON chunks (source_uri, version_id);

CREATE INDEX chunks_active_search_idx
    ON chunks USING GIN (search_vector)
    WHERE is_active;

CREATE INDEX chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

COMMIT;
