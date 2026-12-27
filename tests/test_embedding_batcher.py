"""M4 批量 Embedding 的批大小、并发、重试、死信与契约测试。"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from rag_pipeline.clients.base import EmbeddingClient
from rag_pipeline.clients.errors import EmbeddingClientError
from rag_pipeline.fingerprints import EmbeddingSignature, compute_chunk_hash
from rag_pipeline.pipeline import EmbeddingBatcher
from rag_pipeline.schema import ChunkDraft, ReadyChunk

MODEL_NAME = "BAAI/bge-m3"
DIMENSION = 2
SIGNATURE = EmbeddingSignature(
    model_name=MODEL_NAME,
    dimension=DIMENSION,
    vector_version="v1",
)


def make_chunk(index: int, *, text: str | None = None) -> ChunkDraft:
    embedding_text = text or f"text-{index}"
    metadata = {"chunk_index": index}
    return ChunkDraft(
        chunk_id=f"chunk-{index}",
        section_id=f"section-{index}",
        raw_content=f"原文-{index}",
        embedding_text=embedding_text,
        metadata=metadata,
        chunk_hash=compute_chunk_hash(embedding_text, metadata, SIGNATURE),
    )


class ConcurrentClient:
    """记录最大并发数，并按文本末尾索引返回确定向量。"""

    def __init__(self, *, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        with self._lock:
            self.calls.append(list(texts))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            vectors: list[list[float]] = []
            for text in texts:
                index = int(text.removeprefix("text-"))
                vectors.append([float(index), float(index + 1)])
            return vectors
        finally:
            with self._lock:
                self.active -= 1


class FailThenSuccessClient:
    def __init__(self, *, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls <= self.failures:
            raise EmbeddingClientError(
                "rate limited",
                error_type="rate_limited",
                retryable=True,
                details={"status_code": 429},
            )
        return [[0.1, 0.2] for _ in texts]


class SelectiveFailureClient:
    """包含 fail 标记的批次持续失败，其余批次成功。"""

    def __init__(self, *, retryable: bool = True) -> None:
        self.retryable = retryable
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        if batch[0].startswith("fail"):
            raise EmbeddingClientError(
                "request failed",
                error_type="rate_limited" if self.retryable else "api_rejected",
                retryable=self.retryable,
                details={"status_code": 429 if self.retryable else 401},
            )
        return [[0.25, 0.75] for _ in batch]


class InvalidVectorClient:
    def __init__(self, vectors: list[list[object]]) -> None:
        self.vectors = vectors
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return cast(list[list[float]], self.vectors)


def make_batcher(
    client: EmbeddingClient,
    *,
    batch_size: int = 2,
    max_concurrency: int = 2,
    max_retries: int = 3,
    dead_letter_path: Path | None = None,
    sleeps: list[float] | None = None,
    uniform: float = 0.0,
) -> EmbeddingBatcher:
    sleep_calls = sleeps if sleeps is not None else []
    return EmbeddingBatcher(
        client=client,
        model_name=MODEL_NAME,
        dimension=DIMENSION,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        max_retries=max_retries,
        retry_base_delay_seconds=1.0,
        jitter_ratio=0.2,
        dead_letter_path=dead_letter_path,
        sleep=sleep_calls.append,
        uniform=lambda: uniform,
    )


def test_batcher_respects_batch_size_concurrency_and_input_order() -> None:
    client = ConcurrentClient(delay=0.03)
    chunks = [make_chunk(index) for index in range(7)]

    result = make_batcher(
        client,
        batch_size=2,
        max_concurrency=3,
    ).embed_chunks("docs/guide.md", chunks)

    assert sorted(len(call) for call in client.calls) == [1, 2, 2, 2]
    assert client.max_active == 3
    assert result.complete is True
    assert result.failures == ()
    assert [ready.draft.chunk_id for ready in result.ready_chunks] == [
        chunk.chunk_id for chunk in chunks
    ]
    assert [ready.embedding.vector for ready in result.ready_chunks] == [
        [float(index), float(index + 1)] for index in range(7)
    ]


def test_batcher_retries_with_exponential_backoff_and_jitter() -> None:
    client = FailThenSuccessClient(failures=2)
    sleeps: list[float] = []

    result = make_batcher(
        client,
        batch_size=1,
        max_concurrency=1,
        max_retries=3,
        sleeps=sleeps,
        uniform=0.5,
    ).embed_chunks("docs/guide.md", [make_chunk(0)])

    assert client.calls == 3
    assert sleeps == [1.1, 2.2]
    assert result.complete is True
    assert len(result.ready_chunks) == 1


def test_exhausted_batch_does_not_block_other_batches_and_writes_dead_letter(
    tmp_path: Path,
) -> None:
    client = SelectiveFailureClient(retryable=True)
    dead_letter = tmp_path / "dead_letter.jsonl"
    sleeps: list[float] = []
    chunks = [make_chunk(0, text="fail-0"), make_chunk(1, text="ok-1")]

    result = make_batcher(
        client,
        batch_size=1,
        max_concurrency=1,
        max_retries=2,
        dead_letter_path=dead_letter,
        sleeps=sleeps,
    ).embed_chunks("docs/guide.md", chunks)

    assert sleeps == [1.0, 2.0]
    assert result.complete is False
    assert [ready.draft.chunk_id for ready in result.ready_chunks] == ["chunk-1"]
    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.chunk_id == "chunk-0"
    assert failure.source_uri == "docs/guide.md"
    assert failure.attempts == 3
    assert failure.error_type == "rate_limited"
    assert failure.retryable is True

    entries = [json.loads(line) for line in dead_letter.read_text(encoding="utf-8").splitlines()]
    assert entries == [failure.to_dict()]
    assert "embedding_text" not in entries[0]
    assert "raw_content" not in entries[0]
    assert "api_key" not in entries[0]


def test_non_retryable_error_is_not_retried() -> None:
    client = SelectiveFailureClient(retryable=False)
    sleeps: list[float] = []

    result = make_batcher(
        client,
        batch_size=1,
        max_concurrency=1,
        max_retries=3,
        sleeps=sleeps,
    ).embed_chunks("docs/guide.md", [make_chunk(0, text="fail-0")])

    assert len(client.calls) == 1
    assert sleeps == []
    assert result.failures[0].attempts == 1
    assert result.failures[0].error_type == "api_rejected"


@pytest.mark.parametrize(
    "vectors",
    [
        [],
        [[0.1]],
        [[float("nan"), 0.1]],
        [[10**400, 0.1]],
        [["bad", 0.1]],
    ],
)
def test_invalid_client_vector_fails_contract_without_retry(
    tmp_path: Path,
    vectors: list[list[object]],
) -> None:
    client = InvalidVectorClient(vectors)
    dead_letter = tmp_path / "dead_letter.jsonl"

    result = make_batcher(
        client,
        batch_size=1,
        max_concurrency=1,
        max_retries=3,
        dead_letter_path=dead_letter,
    ).embed_chunks("docs/guide.md", [make_chunk(0)])

    assert client.calls == 1
    assert result.ready_chunks == ()
    assert result.failures[0].attempts == 1
    assert result.failures[0].error_type == "contract_error"
    assert dead_letter.exists()


def test_unexpected_client_bug_is_not_hidden_as_dead_letter(tmp_path: Path) -> None:
    class BrokenClient:
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            raise RuntimeError("client bug")

    dead_letter = tmp_path / "dead_letter.jsonl"

    with pytest.raises(RuntimeError, match="client bug"):
        make_batcher(
            BrokenClient(),
            batch_size=1,
            max_concurrency=1,
            dead_letter_path=dead_letter,
        ).embed_chunks("docs/guide.md", [make_chunk(0)])

    assert not dead_letter.exists()


def test_batcher_normalizes_vector_to_float32() -> None:
    class DecimalVectorClient:
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

    result = make_batcher(DecimalVectorClient()).embed_chunks(
        "docs/guide.md",
        [make_chunk(0)],
    )

    vector: list[float] = result.ready_chunks[0].embedding.vector
    assert vector[0] == float.fromhex("0x1.99999a0000000p-4")
    assert vector[1] == float.fromhex("0x1.99999a0000000p-3")


def test_empty_chunk_list_makes_no_request_or_dead_letter(tmp_path: Path) -> None:
    client = ConcurrentClient()
    dead_letter = tmp_path / "dead_letter.jsonl"

    result = make_batcher(client, dead_letter_path=dead_letter).embed_chunks(
        "docs/guide.md",
        [],
    )

    assert result.complete is True
    assert client.calls == []
    assert not dead_letter.exists()


def test_result_contains_ready_chunk_contracts() -> None:
    result = make_batcher(ConcurrentClient()).embed_chunks(
        "docs/guide.md",
        [make_chunk(0)],
    )

    assert all(isinstance(ready, ReadyChunk) for ready in result.ready_chunks)
    ready = result.ready_chunks[0]
    assert ready.embedding.model_name == MODEL_NAME
    assert ready.embedding.dimension == DIMENSION
