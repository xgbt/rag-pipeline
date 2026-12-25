"""Ingestion pipeline placeholder.

The orchestration flow will be implemented after the contracts are agreed on.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_pipeline.clients.base import EmbeddingClient
from rag_pipeline.repository.base import Repository
from rag_pipeline.schema import Doc
from rag_pipeline.strategies.base import Chunker, MetadataExtractor, Parser


@dataclass(slots=True)
class IngestPipeline:
    parser: Parser
    chunker: Chunker
    metadata_extractor: MetadataExtractor
    embedding_client: EmbeddingClient
    repository: Repository

    def ingest(self, doc: Doc) -> None:
        raise NotImplementedError("Ingestion flow is not implemented yet")
