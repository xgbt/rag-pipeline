"""Token 计数实现：默认启发式估算，可切换为本地 tokenizer 精确计数。"""

from __future__ import annotations

import math
import re

from rag_pipeline.errors import UnsupportedInputError
from rag_pipeline.strategies.base import TokenCounter

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SYMBOL_RE = re.compile(r"[^\w\s]")


class HeuristicTokenCounter:
    """无模型依赖的确定性估算：CJK 字符 1 Token、英文词每 3 字符 1 Token、符号 1 Token。"""

    def count(self, text: str) -> int:
        cjk = len(_CJK_RE.findall(text))
        rest = _CJK_RE.sub(" ", text)
        words = sum(math.ceil(len(word) / 3) for word in _WORD_RE.findall(rest))
        return cjk + words + len(_SYMBOL_RE.findall(rest))


class TokenizerCounter:
    """基于本地 ``tokenizer.json``（如 bge-m3 的 XLM-RoBERTa）的精确计数。"""

    def __init__(self, tokenizer_path: str) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise UnsupportedInputError(
                "Token 计数需要可选依赖 tokenizers",
                details={"install": "uv sync --extra tokenizer"},
            ) from exc
        self._tokenizer = Tokenizer.from_file(tokenizer_path)

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


def build_token_counter(tokenizer_path: str | None) -> TokenCounter:
    """按配置选择计数实现；未配置本地 tokenizer 时退回启发式估算。"""
    if tokenizer_path:
        return TokenizerCounter(tokenizer_path)
    return HeuristicTokenCounter()
