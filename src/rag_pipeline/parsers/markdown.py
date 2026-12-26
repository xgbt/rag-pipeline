"""Markdown 与纯文本原生解析器。"""

from __future__ import annotations

import math
from datetime import date, datetime

import yaml
from pydantic import JsonValue

from rag_pipeline import __version__
from rag_pipeline.errors import ParseFailedError
from rag_pipeline.parsers.common import normalize_block, normalize_line_endings, source_stem
from rag_pipeline.schema import Doc, ParsedDocument, ParserInfo


def _decode_utf8(raw_content: bytes, *, source_uri: str) -> str:
    try:
        return raw_content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ParseFailedError(
            "文本不是合法的 UTF-8 编码",
            details={"source_uri": source_uri, "position": exc.start},
        ) from exc


def _to_json_value(value: object, *, field: str, source_uri: str) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ParseFailedError(
                "Frontmatter 包含非有限浮点数",
                details={"source_uri": source_uri, "field": field},
            )
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [
            _to_json_value(item, field=f"{field}[{index}]", source_uri=source_uri)
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        return {
            str(key): _to_json_value(item, field=f"{field}.{key}", source_uri=source_uri)
            for key, item in value.items()
        }
    raise ParseFailedError(
        "Frontmatter 包含不支持的值类型",
        details={"source_uri": source_uri, "field": field, "type": type(value).__name__},
    )


def _split_frontmatter(
    text: str,
    *,
    source_uri: str,
) -> tuple[str, dict[str, JsonValue]]:
    first_line, separator, remainder = text.partition("\n")
    if not separator or first_line.strip() != "---":
        return text, {}

    lines = remainder.split("\n")
    closing_index: int | None = None
    for index, line in enumerate(lines):
        if line.strip() in {"---", "..."}:
            closing_index = index
            break
    if closing_index is None:
        raise ParseFailedError(
            "Markdown Frontmatter 缺少结束分隔符",
            details={"source_uri": source_uri},
        )

    yaml_text = "\n".join(lines[:closing_index])
    try:
        loaded = yaml.safe_load(yaml_text) if yaml_text.strip() else {}
    except yaml.YAMLError as exc:
        raise ParseFailedError(
            "Markdown Frontmatter YAML 解析失败",
            details={"source_uri": source_uri, "error": str(exc)},
        ) from exc

    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ParseFailedError(
            "Markdown Frontmatter 必须是 YAML 映射",
            details={"source_uri": source_uri},
        )

    metadata = {
        str(key): _to_json_value(value, field=str(key), source_uri=source_uri)
        for key, value in loaded.items()
    }
    body = "\n".join(lines[closing_index + 1 :])
    return body, metadata


def _first_h1(body: str) -> str | None:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and len(stripped) > 2:
            return stripped[2:].strip()
    return None


class MarkdownParser:
    """解析 Markdown 正文并提取 YAML Frontmatter 元数据。"""

    def parse(self, doc: Doc) -> ParsedDocument:
        decoded = normalize_line_endings(_decode_utf8(doc.raw_content, source_uri=doc.source_uri))
        body, frontmatter = _split_frontmatter(decoded, source_uri=doc.source_uri)
        normalized_markdown = normalize_block(body)
        metadata = {**doc.metadata, **frontmatter}

        frontmatter_title = frontmatter.get("title")
        if doc.title.strip():
            title = doc.title.strip()
        elif isinstance(frontmatter_title, str) and frontmatter_title.strip():
            title = frontmatter_title.strip()
        elif (h1_title := _first_h1(normalized_markdown)) is not None:
            title = h1_title
        else:
            title = source_stem(doc.source_uri)

        return ParsedDocument(
            source_uri=doc.source_uri,
            title=title,
            normalized_markdown=normalized_markdown,
            parser_info=ParserInfo(
                name="markdown",
                version=__version__,
                route="native",
                metadata={"has_frontmatter": bool(frontmatter)},
            ),
            metadata=metadata,
        )


class PlainTextParser:
    """解析 UTF-8 纯文本并统一换行。"""

    def parse(self, doc: Doc) -> ParsedDocument:
        decoded = _decode_utf8(doc.raw_content, source_uri=doc.source_uri)
        normalized_text = normalize_block(decoded)
        title = doc.title.strip() or source_stem(doc.source_uri)
        return ParsedDocument(
            source_uri=doc.source_uri,
            title=title,
            normalized_markdown=normalized_text,
            parser_info=ParserInfo(
                name="plaintext",
                version=__version__,
                route="native",
            ),
            metadata=dict(doc.metadata),
        )
