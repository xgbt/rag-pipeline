"""文档与切片的确定性指纹计算及切片配置值对象。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pydantic import JsonValue

from rag_pipeline.schema import ParsedDocument, ParserInfo


def canonical_json(payload: JsonValue) -> str:
    """把 JSON 兼容值序列化为稳定、无歧义的规范文本。"""
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_fingerprint(payload: JsonValue) -> str:
    """计算规范化 JSON 载荷的 SHA-256 指纹。"""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddingSignature:
    """影响向量语义与维度的 Embedding 配置身份。"""

    model_name: str = "BAAI/bge-m3"
    dimension: int = 1024
    vector_version: str = "v1"

    def __post_init__(self) -> None:
        """校验并规范化身份字段，避免空白模型名或非正维度进入指纹。"""
        model_name = self.model_name.strip()
        vector_version = self.vector_version.strip()
        if not model_name:
            raise ValueError("model_name must not be empty")
        if self.dimension <= 0:
            raise ValueError("dimension must be positive")
        if not vector_version:
            raise ValueError("vector_version must not be empty")
        object.__setattr__(self, "model_name", model_name)
        object.__setattr__(self, "vector_version", vector_version)

    def to_json_value(self) -> dict[str, JsonValue]:
        """转换为参与 ``chunk_hash`` 的规范 JSON 值。"""
        return {
            "model_name": self.model_name,
            "dimension": self.dimension,
            "vector_version": self.vector_version,
        }


@dataclass(frozen=True, slots=True)
class ChunkingSignature:
    """影响文档切片边界与上下文的参数身份。"""

    max_tokens: int
    overlap_ratio: float
    tokenizer_signature: str

    def __post_init__(self) -> None:
        """校验切片参数范围，防止非法预算进入 doc_hash。"""
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0.0 <= self.overlap_ratio < 1.0:
            raise ValueError("overlap_ratio must be within [0, 1)")
        if not self.tokenizer_signature.strip():
            raise ValueError("tokenizer_signature must not be empty")

    def to_json_value(self) -> dict[str, JsonValue]:
        """转换为参与 ``doc_hash`` 的规范 JSON 值。"""
        return {
            "max_tokens": self.max_tokens,
            "overlap_ratio": self.overlap_ratio,
            "tokenizer_signature": self.tokenizer_signature,
        }


DEFAULT_EMBEDDING_SIGNATURE = EmbeddingSignature()
DEFAULT_CHUNKING_SIGNATURE = ChunkingSignature(
    max_tokens=500,
    overlap_ratio=0.15,
    tokenizer_signature="heuristic-v1",
)


def parser_signature(parser_info: ParserInfo) -> dict[str, JsonValue]:
    """提取会影响解析语义的稳定解析器身份，不纳入逐文档探针统计。"""
    return {
        "name": parser_info.name,
        "version": parser_info.version,
        "route": parser_info.route,
        "fallback_reason": parser_info.fallback_reason,
    }


def compute_doc_hash(document: ParsedDocument, chunking: ChunkingSignature) -> str:
    """计算文档级指纹，包含正文、解析器身份、切片参数和契约版本。"""
    return sha256_fingerprint(
        {
            "normalized_markdown": document.normalized_markdown,
            "parser_signature": parser_signature(document.parser_info),
            "chunk_params": chunking.to_json_value(),
            "schema_version": document.schema_version,
        }
    )


def compute_chunk_hash(
    embedding_text: str,
    metadata: dict[str, JsonValue],
    embedding_signature: EmbeddingSignature,
) -> str:
    """计算切片级指纹，包含嵌入文本、规范元数据和 Embedding 配置身份。"""
    return sha256_fingerprint(
        {
            "embedding_text": embedding_text,
            "metadata": metadata,
            "embedding_signature": embedding_signature.to_json_value(),
        }
    )


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    """切片参数；默认值对应 M2 基线（500 Token 上限、15% 块内重叠）。"""

    max_tokens: int = 500
    overlap_ratio: float = 0.15

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0.0 <= self.overlap_ratio < 1.0:
            raise ValueError("overlap_ratio must be within [0, 1)")

    def fingerprint(self, tokenizer_signature: str) -> ChunkingSignature:
        """生成用于 doc_hash 的不可变切片参数身份。"""
        return ChunkingSignature(
            max_tokens=self.max_tokens,
            overlap_ratio=self.overlap_ratio,
            tokenizer_signature=tokenizer_signature,
        )
