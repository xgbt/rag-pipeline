BEGIN;

CREATE OR REPLACE VIEW active_chunks AS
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
