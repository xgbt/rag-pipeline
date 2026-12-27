"""M6 金标数据集加载与仓库内数据集一致性测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import JsonValue

from rag_pipeline.chunkers import (
    ChunkConfig,
    FitnessTagExtractor,
    HeuristicTokenCounter,
    HierarchicalChunker,
)
from rag_pipeline.errors import ContractValidationError, ParseFailedError
from rag_pipeline.eval import load_golden_cases
from rag_pipeline.fingerprints import EmbeddingSignature
from rag_pipeline.parsers import FileParser
from rag_pipeline.schema import Doc

ROOT = Path(__file__).parents[1]


def _line(case_id: str, question: str = "深蹲怎么做？") -> str:
    return (
        '{"schema_version":"0.1.0","case_id":"'
        + case_id
        + '","question":"'
        + question
        + '","expected_chunk_ids":["chunk-1"],'
        '"dataset_version":"v1"}'
    )


def test_load_golden_cases_reads_jsonl_and_skips_blank_lines(tmp_path: Path) -> None:
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(f"{_line('case-1')}\n\n{_line('case-2')}\n", encoding="utf-8")

    cases = load_golden_cases(dataset)

    assert [case.case_id for case in cases] == ["case-1", "case-2"]
    assert cases[0].expected_chunk_ids == ["chunk-1"]
    assert cases[0].dataset_version == "v1"


def test_load_golden_cases_reports_invalid_line_and_duplicate_ids(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text(f'{_line("case-1")}\n{{"case_id":"broken"}}\n', encoding="utf-8")
    with pytest.raises(ContractValidationError, match="GoldenCase") as caught:
        load_golden_cases(invalid)
    assert isinstance(caught.value.details["line"], int)
    assert caught.value.details["line"] == 2

    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        f"{_line('case-1')}\n{_line('case-1', '另一问题')}\n",
        encoding="utf-8",
    )
    with pytest.raises(ContractValidationError, match="重复 case_id"):
        load_golden_cases(duplicate)


def test_load_golden_cases_rejects_empty_and_missing_dataset(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ContractValidationError, match="不能为空"):
        load_golden_cases(empty)

    with pytest.raises(ParseFailedError, match="无法读取评测数据集"):
        load_golden_cases(tmp_path / "missing.jsonl")


def _jsonb_contains(container: JsonValue, expected: JsonValue) -> bool:
    if isinstance(expected, dict):
        return isinstance(container, dict) and all(
            key in container and _jsonb_contains(container[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(container, list) and all(
            any(_jsonb_contains(item, expected_item) for item in container)
            for expected_item in expected
        )
    return container == expected


def test_bundled_golden_dataset_matches_corpus_chunk_and_section_ids() -> None:
    cases = load_golden_cases(ROOT / "eval" / "golden.jsonl")
    assert 30 <= len(cases) <= 50
    assert len({case.case_id for case in cases}) == len(cases)

    chunks = {}
    section_ids: set[str] = set()
    chunker = HierarchicalChunker(
        token_counter=HeuristicTokenCounter(),
        config=ChunkConfig(),
        metadata_extractor=FitnessTagExtractor(),
        embedding_signature=EmbeddingSignature(),
    )
    for corpus_path in sorted((ROOT / "eval" / "corpus").glob("*.md")):
        relative_source = corpus_path.relative_to(ROOT).as_posix()
        document = FileParser().parse(
            Doc(
                source_uri=relative_source,
                media_type="text/markdown",
                raw_content=corpus_path.read_bytes(),
            )
        )
        outcome = chunker.chunk_document(document)
        for chunk in outcome.chunks:
            chunks[chunk.chunk_id] = chunk
        section_ids.update(section.section_id for section in outcome.document.sections)

    assert len(chunks) == 36
    for case in cases:
        assert case.expected_chunk_ids or case.expected_section_ids
        for chunk_id in case.expected_chunk_ids:
            assert chunk_id in chunks, case.case_id
        for section_id in case.expected_section_ids:
            assert section_id in section_ids, case.case_id
        for chunk_id in case.expected_chunk_ids:
            chunk = chunks[chunk_id]
            for section_id in case.expected_section_ids:
                assert chunk.section_id == section_id, case.case_id
            if case.metadata_filters:
                assert _jsonb_contains(chunk.metadata, case.metadata_filters), case.case_id
