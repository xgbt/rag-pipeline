"""Token 计数实现：默认启发式估算，可切换为本地 tokenizer 精确计数。"""

from __future__ import annotations

import hashlib
import importlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

from rag_pipeline.errors import UnsupportedInputError
from rag_pipeline.strategies.base import TokenCounter

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SYMBOL_RE = re.compile(r"[^\w\s]")


class _EncodingLike(Protocol):
    """仅描述 Token 计数消费的编码结果字段。"""

    ids: Sequence[int]


class _TokenizerLike(Protocol):
    """仅描述 Token 计数消费的 tokenizer 接口。"""

    def encode(self, text: str, *, add_special_tokens: bool) -> _EncodingLike: ...


class HeuristicTokenCounter:
    """无模型依赖的确定性估算：CJK 字符 1 Token、英文词每 3 字符 1 Token、符号 1 Token。"""

    signature = "heuristic-v1"

    def count(self, text: str) -> int:
        """返回估算 Token 数；空文本为 0。"""
        cjk = len(_CJK_RE.findall(text))
        rest = _CJK_RE.sub(" ", text)
        words = sum(math.ceil(len(word) / 3) for word in _WORD_RE.findall(rest))
        return cjk + words + len(_SYMBOL_RE.findall(rest))


class TokenizerCounter:
    """基于本地 ``tokenizer.json``（如 bge-m3 的 XLM-RoBERTa）的精确计数。"""

    def __init__(self, tokenizer_path: str) -> None:
        """懒加载可选依赖 tokenizers，并用文件内容哈希作为身份签名。"""
        try:
            module = importlib.import_module("tokenizers")
        except ImportError as exc:
            raise UnsupportedInputError(
                "Token 计数需要可选依赖 tokenizers",
                details={"install": "uv sync --extra tokenizer"},
            ) from exc
        tokenizer_class = getattr(module, "Tokenizer", None)
        from_file = getattr(tokenizer_class, "from_file", None)
        if not callable(from_file):
            raise UnsupportedInputError(
                "tokenizers 安装不完整：缺少 Tokenizer.from_file",
                details={"module": "tokenizers"},
            )
        self._tokenizer = cast(_TokenizerLike, from_file(tokenizer_path))
        self.signature = f"tokenizer-sha256:{_file_sha256(tokenizer_path)}"

    def count(self, text: str) -> int:
        """返回 tokenizer 编码后的 Token 数（不含特殊符号）。"""
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


def _file_sha256(path: str) -> str:
    """流式计算本地文件 SHA-256，用于 tokenizer 身份签名。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_counter_signature(counter: TokenCounter) -> str:
    """返回 TokenCounter 的稳定身份，供文档指纹判定是否失效。"""
    signature = getattr(counter, "signature", None)
    if isinstance(signature, str) and signature.strip():
        return signature
    counter_type = type(counter)
    return f"custom:{counter_type.__module__}.{counter_type.__qualname__}"


def build_token_counter(tokenizer_path: str | None) -> TokenCounter:
    """按配置选择计数实现；未配置本地 tokenizer 时退回启发式估算。"""
    if tokenizer_path:
        return TokenizerCounter(tokenizer_path)
    return HeuristicTokenCounter()
