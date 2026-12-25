"""Persistence boundary; the PostgreSQL implementation is intentionally deferred."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rag_pipeline.schema import ActiveVersion, VersionPublication


@runtime_checkable
class Repository(Protocol):
    def get_active_version(self, source_uri: str) -> ActiveVersion | None:
        """Return the active version for a logical document, if one exists."""
        ...

    def publish_version(self, publication: VersionPublication) -> None:
        """Atomically persist a document version and switch the active pointer.

        Implementations must roll back every write if any part of the publication fails.
        """
        ...
