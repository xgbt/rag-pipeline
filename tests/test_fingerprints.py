"""M3 文档指纹、切片指纹与 Embedding 身份测试。"""

from __future__ import annotations

import pytest

from rag_pipeline.chunkers import ChunkConfig, HeuristicTokenCounter, token_counter_signature
from rag_pipeline.fingerprints import (
    ChunkingSignature,
    EmbeddingSignature,
    canonical_json,
    compute_chunk_hash,
    compute_doc_hash,
)
from rag_pipeline.schema import ParsedDocument, ParserInfo


def make_document(
    markdown: str = "# 训练\n\n深蹲。",
    *,
    parser_name: str = "markdown",
    parser_version: str = "test",
    parser_route: str = "native",
) -> ParsedDocument:
    return ParsedDocument(
        source_uri="docs/guide.md",
        normalized_markdown=markdown,
        parser_info=ParserInfo(
            name=parser_name,
            version=parser_version,
            route=parser_route,
            metadata={"probe": {"paragraph_count": 1}},
        ),
    )


def test_canonical_json_is_stable_and_rejects_non_finite_numbers() -> None:
    assert canonical_json({"b": 1, "a": ["中文", True, None]}) == ('{"a":["中文",true,null],"b":1}')
    with pytest.raises(ValueError):
        canonical_json({"value": float("nan")})


def test_embedding_signature_validates_and_normalizes_identity() -> None:
    signature = EmbeddingSignature(
        model_name=" bge-m3 ",
        dimension=1024,
        vector_version=" v1 ",
    )

    assert signature.model_name == "bge-m3"
    assert signature.vector_version == "v1"
    assert signature.to_json_value() == {
        "model_name": "bge-m3",
        "dimension": 1024,
        "vector_version": "v1",
    }

    with pytest.raises(ValueError, match="model_name"):
        EmbeddingSignature(model_name=" ")
    with pytest.raises(ValueError, match="dimension"):
        EmbeddingSignature(dimension=0)
    with pytest.raises(ValueError, match="vector_version"):
        EmbeddingSignature(vector_version=" ")


def test_chunk_config_fingerprint_includes_tokenizer_identity() -> None:
    config = ChunkConfig(max_tokens=300, overlap_ratio=0.1)

    fingerprint = config.fingerprint("heuristic-v1")

    assert fingerprint == ChunkingSignature(
        max_tokens=300,
        overlap_ratio=0.1,
        tokenizer_signature="heuristic-v1",
    )
    assert token_counter_signature(HeuristicTokenCounter()) == "heuristic-v1"


def test_custom_token_counter_signature_is_stable() -> None:
    class CustomCounter:
        def count(self, text: str) -> int:
            return len(text)

    assert token_counter_signature(CustomCounter()).startswith("custom:")


def test_doc_hash_changes_with_markdown_parser_and_chunk_parameters() -> None:
    chunking = ChunkConfig().fingerprint("heuristic-v1")
    base_doc = make_document()
    base_hash = compute_doc_hash(base_doc, chunking)

    assert len(base_hash) == 64
    assert compute_doc_hash(make_document(), chunking) == base_hash
    assert compute_doc_hash(make_document("# 训练\n\n卧推。"), chunking) != base_hash
    assert compute_doc_hash(make_document(parser_version="next"), chunking) != base_hash
    assert compute_doc_hash(make_document(parser_route="ocr"), chunking) != base_hash
    assert (
        compute_doc_hash(
            base_doc,
            ChunkConfig(max_tokens=300).fingerprint("heuristic-v1"),
        )
        != base_hash
    )
    assert (
        compute_doc_hash(
            base_doc,
            ChunkConfig().fingerprint("tokenizer-sha256:changed"),
        )
        != base_hash
    )


def test_chunk_hash_changes_with_text_metadata_and_embedding_signature() -> None:
    metadata = {"tags": {"equipment": ["哑铃"]}, "chunk_index": 0}
    signature = EmbeddingSignature()
    base_hash = compute_chunk_hash("深蹲", metadata, signature)

    assert len(base_hash) == 64
    assert (
        compute_chunk_hash("深蹲", {"chunk_index": 0, "tags": {"equipment": ["哑铃"]}}, signature)
        == base_hash
    )
    assert compute_chunk_hash("卧推", metadata, signature) != base_hash
    assert compute_chunk_hash("深蹲", {**metadata, "chunk_index": 1}, signature) != base_hash
    assert compute_chunk_hash("深蹲", metadata, EmbeddingSignature(model_name="other")) != base_hash
    assert compute_chunk_hash("深蹲", metadata, EmbeddingSignature(dimension=768)) != base_hash
    assert (
        compute_chunk_hash("深蹲", metadata, EmbeddingSignature(vector_version="v2")) != base_hash
    )
