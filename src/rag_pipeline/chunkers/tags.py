"""健身领域标签提取器：从版本化 JSON 词典加载规则并标注健身标签。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final

from pydantic import JsonValue

from rag_pipeline.domain import ChunkDraft, ParsedDocument

DEFAULT_DICTIONARY_PATH: Final = Path(__file__).with_name("data") / "fitness-tags.json"
DICTIONARY_VERSION: Final = json.loads(DEFAULT_DICTIONARY_PATH.read_text(encoding="utf-8"))[
    "version"
]

_PatternEntry = tuple[str, list[re.Pattern[str]]]


def _compile_alias(alias: str) -> re.Pattern[str]:
    """中文按子串匹配，英文按词边界忽略大小写并兼容复数。"""
    escaped = re.escape(alias)
    if not alias.isascii():
        return re.compile(escaped)
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?:s|es)?(?![A-Za-z0-9])", re.IGNORECASE)


def _compile_categories(
    categories: dict[str, dict[str, list[str]]],
) -> dict[str, list[_PatternEntry]]:
    """预编译 ``类别 -> [(规范标签, 别名正则列表)]``，避免逐切片重复编译。"""
    return {
        category: [
            (label, [_compile_alias(alias) for alias in aliases])
            for label, aliases in labels.items()
        ]
        for category, labels in categories.items()
    }


class FitnessTagExtractor:
    """按 JSON 词典提取标签，默认词典位于 ``chunkers/data/fitness-tags.json``。"""

    def __init__(self, dictionary_path: str | Path | None = None) -> None:
        """加载并校验词典；自定义词典需提供 ``version`` 与 ``categories``。"""
        path = Path(dictionary_path) if dictionary_path is not None else DEFAULT_DICTIONARY_PATH
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("version"), str):
            raise ValueError(f"无效的标签词典: {path}")
        self.dictionary_version: str = payload["version"]
        self._patterns: dict[str, list[_PatternEntry]] = _compile_categories(payload["categories"])

    def extract(self, document: ParsedDocument, chunk: ChunkDraft) -> dict[str, JsonValue]:
        """从上下文前缀与正文中匹配各类标签，返回待合并的 ``{"tags": ...}``。"""
        text = f"{chunk.context_prefix}\n{chunk.raw_content}"
        tags: dict[str, JsonValue] = {
            category: [
                label
                for label, patterns in entries
                if any(pattern.search(text) for pattern in patterns)
            ]
            for category, entries in self._patterns.items()
        }
        tags["dictionary_version"] = self.dictionary_version
        return {"tags": tags}
