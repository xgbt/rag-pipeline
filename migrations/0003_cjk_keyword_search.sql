BEGIN;

CREATE OR REPLACE FUNCTION rag_search_tokens(input_text TEXT)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
STRICT
PARALLEL SAFE
AS $$
    SELECT coalesce(string_agg(token, ' '), '')
    FROM (
        SELECT CASE
                   WHEN match[1] ~ '^[A-Za-z0-9_]+$' THEN lower(match[1])
                   ELSE substr(match[1], i, 2)
               END AS token
        FROM regexp_matches(
            coalesce(input_text, ''),
            '[A-Za-z0-9_]+|[一-龥]+',
            'g'
        ) AS match
        CROSS JOIN LATERAL generate_series(
            1,
            CASE
                WHEN match[1] ~ '^[A-Za-z0-9_]+$' THEN 1
                ELSE greatest(char_length(match[1]) - 1, 1)
            END
        ) AS i
    ) AS tokens
$$;

DROP VIEW active_chunks;

ALTER TABLE chunks DROP COLUMN search_vector;

ALTER TABLE chunks ADD COLUMN search_vector TSVECTOR GENERATED ALWAYS AS (
    to_tsvector(
        'simple',
        rag_search_tokens(coalesce(context_prefix, '') || ' ' || raw_content)
    )
) STORED;

CREATE INDEX chunks_active_search_idx
    ON chunks USING GIN (search_vector)
    WHERE is_active;

CREATE VIEW active_chunks AS
SELECT
    d.source_uri,
    d.active_version_id AS version_id,
    v.doc_hash,
    v.title AS document_title,
    v.created_at AS version_created_at,
    c.chunk_id,
    c.chunk_hash,
    c.section_id,
    c.raw_content,
    c.context_prefix,
    c.embedding_text,
    c.metadata,
    c.embedding,
    c.embedding_model,
    c.embedding_dimension,
    c.search_vector,
    s.parent_section_id,
    s.level AS section_level,
    s.order_index AS section_order,
    s.title AS section_title,
    s.page_start,
    s.page_end,
    s.metadata AS section_metadata
FROM docs AS d
JOIN doc_versions AS v
  ON v.source_uri = d.source_uri
 AND v.version_id = d.active_version_id
JOIN chunks AS c
  ON c.source_uri = d.source_uri
 AND c.version_id = d.active_version_id
 AND c.is_active
JOIN sections AS s
  ON s.source_uri = c.source_uri
 AND s.version_id = c.version_id
 AND s.section_id = c.section_id;

COMMIT;
