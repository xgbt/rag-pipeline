from __future__ import annotations

from collections.abc import Sequence

from pydantic import JsonValue

from rag_pipeline.clients.base import EmbeddingClient, RerankClient
from rag_pipeline.repository.base import Repository
from rag_pipeline.schema import (
    ActiveVersion,
    ChunkDraft,
    Doc,
    ParsedDocument,
    VersionPublication,
)
from rag_pipeline.strategies.base import Chunker, MetadataExtractor, Parser
from tests.factories import CHUNK_HASH, make_parsed_document


class FakeParser:
    def parse(self, doc: Doc) -> ParsedDocument:
        return make_parsed_document()


class FakeChunker:
    def chunk(self, document: ParsedDocument) -> Sequence[ChunkDraft]:
        return []


class FakeMetadataExtractor:
    def extract(self, document: ParsedDocument, chunk: ChunkDraft) -> dict[str, JsonValue]:
        return {"source": document.source_uri}


class FakeEmbeddingClient:
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0, 1.0] for _ in texts]


class FakeRerankClient:
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        return [0.0 for _ in documents]


class FakeRepository:
    def get_active_version(self, source_uri: str) -> ActiveVersion | None:
        return None

    def publish_version(self, publication: VersionPublication) -> None:
        return None


def test_strategy_boundaries_are_structural_protocols() -> None:
    parser: Parser = FakeParser()
    chunker: Chunker = FakeChunker()
    extractor: MetadataExtractor = FakeMetadataExtractor()

    parsed = parser.parse(Doc(source_uri="demo.md", raw_content=b"hello"))

    assert parsed.source_uri == "docs/example.md"
    assert isinstance(chunker, Chunker)
    assert isinstance(extractor, MetadataExtractor)


def test_client_and_repository_boundaries_accept_fakes() -> None:
    embedding_client: EmbeddingClient = FakeEmbeddingClient()
    rerank_client: RerankClient = FakeRerankClient()
    repository: Repository = FakeRepository()

    assert embedding_client.embed(["hello"]) == [[0.0, 1.0]]
    assert rerank_client.rerank("query", ["doc"]) == [0.0]
    assert isinstance(repository, Repository)
    assert repository.get_active_version("demo.md") is None


def test_chunk_hash_contract_accepts_canonical_sha256() -> None:
    assert len(CHUNK_HASH) == 64
