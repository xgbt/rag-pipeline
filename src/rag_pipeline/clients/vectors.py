"""Embedding 向量的数值契约校验与 float32 归一化。"""

from __future__ import annotations

import math
import struct

from rag_pipeline.clients.errors import EmbeddingClientError


def normalize_embedding_vector(values: object, *, dimension: int) -> list[float]:
    """校验单条向量并统一为 float32 可表示值。"""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if not isinstance(values, list):
        raise EmbeddingClientError("Embedding 向量必须是数组")
    if len(values) != dimension:
        raise EmbeddingClientError(
            "Embedding 向量维度不符合配置",
            details={"expected": dimension, "actual": len(values)},
        )
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise EmbeddingClientError("Embedding 向量只能包含数值")

    try:
        packed = struct.pack(f"<{dimension}f", *(float(value) for value in values))
        normalized = list(struct.unpack(f"<{dimension}f", packed))
    except (OverflowError, struct.error) as exc:
        raise EmbeddingClientError("Embedding 向量无法表示为 float32") from exc
    if not all(math.isfinite(value) for value in normalized):
        raise EmbeddingClientError("Embedding 向量包含非有限数值")
    return normalized
