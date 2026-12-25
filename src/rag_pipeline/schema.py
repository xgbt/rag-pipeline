"""Core contracts for documents, sections, and chunks."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Doc(BaseModel):
    source_uri: str
    title: str = ""
    media_type: str = "text/plain"
    raw_content: bytes
    metadata: dict[str, Any] = Field(default_factory=dict)


class Section(BaseModel):
    index: int
    title: str | None = None
    content: str


class Chunk(BaseModel):
    index: int
    section_index: int | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
