"""M2 递归切片、重叠、表格保护与上下文前缀测试。"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from rag_pipeline.chunkers import (
    DICTIONARY_VERSION,
    ChunkConfig,
    FitnessTagExtractor,
    HeuristicTokenCounter,
    HierarchicalChunker,
    TokenizerCounter,
    build_token_counter,
)
from rag_pipeline.chunkers.splitting import tail_for_overlap
from rag_pipeline.errors import UnsupportedInputError
from rag_pipeline.fingerprints import EmbeddingSignature
from rag_pipeline.schema import ChunkDraft, ParsedDocument, ParserInfo
from rag_pipeline.strategies import Chunker


class CharCounter:
    """按字符数计数，便于精确控制切片预算。"""

    def count(self, text: str) -> int:
        return len(text)


def make_doc(markdown: str, *, title: str = "训练指南") -> ParsedDocument:
    return ParsedDocument(
        source_uri="docs/guide.md",
        title=title,
        normalized_markdown=markdown,
        parser_info=ParserInfo(name="markdown", version="test", route="native"),
    )


def make_chunker(
    *,
    max_tokens: int = 500,
    overlap_ratio: float = 0.15,
    metadata_extractor: FitnessTagExtractor | None = None,
    embedding_signature: EmbeddingSignature | None = None,
) -> HierarchicalChunker:
    return HierarchicalChunker(
        token_counter=CharCounter(),
        config=ChunkConfig(max_tokens=max_tokens, overlap_ratio=overlap_ratio),
        metadata_extractor=metadata_extractor,
        embedding_signature=embedding_signature,
    )


def test_chunker_builds_context_prefix_and_embedding_text() -> None:
    markdown = "# 训练示例\n\n## 深蹲\n\n保持膝盖与脚尖方向一致。"
    outcome = make_chunker().chunk_document(make_doc(markdown, title="训练示例"))

    assert len(outcome.chunks) == 1
    chunk = outcome.chunks[0]
    assert chunk.raw_content == "保持膝盖与脚尖方向一致。"
    assert chunk.context_prefix == "[训练示例 > 深蹲]"
    assert chunk.embedding_text == "[训练示例 > 深蹲]\n保持膝盖与脚尖方向一致。"
    assert chunk.metadata["chunk_index"] == 0
    assert chunk.metadata["is_standalone"] is False
    assert chunk.metadata["token_count"] == len(chunk.embedding_text)
    assert len(chunk.chunk_hash) == 64


def test_chunker_hash_changes_with_embedding_signature_but_id_stays_stable() -> None:
    document = make_doc("# 训练示例\n\n深蹲动作。")

    default_chunk = make_chunker().chunk(document)[0]
    changed_chunk = make_chunker(
        embedding_signature=EmbeddingSignature(model_name="other-model", dimension=768)
    ).chunk(document)[0]

    assert changed_chunk.chunk_id == default_chunk.chunk_id
    assert changed_chunk.chunk_hash != default_chunk.chunk_hash


def test_chunker_handles_document_without_headings() -> None:
    outcome = make_chunker().chunk_document(make_doc("没有标题的正文。", title="纯文本"))

    assert len(outcome.document.sections) == 1
    chunk = outcome.chunks[0]
    assert chunk.context_prefix == "[纯文本]"
    assert chunk.raw_content == "没有标题的正文。"


def test_chunker_is_deterministic_and_matches_protocol() -> None:
    chunker = make_chunker(max_tokens=30)
    document = make_doc("# 标题\n\n第一段。\n\n第二段。")

    assert isinstance(chunker, Chunker)
    first = chunker.chunk_document(document)
    second = chunker.chunk_document(document)

    assert first.document.model_dump() == second.document.model_dump()
    assert [chunk.model_dump() for chunk in first.chunks] == [
        chunk.model_dump() for chunk in second.chunks
    ]


def test_long_section_splits_with_overlap_within_token_budget() -> None:
    markdown = (
        "# 指南\n\n"
        "第一段内容比较长需要切分。\n\n"
        "第二段内容同样也比较长。\n\n"
        "第三段内容继续补充说明。"
    )
    outcome = make_chunker(max_tokens=40, overlap_ratio=0.15).chunk_document(
        make_doc(markdown, title="指南")
    )
    chunks = outcome.chunks

    assert len(chunks) == 2
    for chunk in chunks:
        assert len(chunk.embedding_text) <= 40
        assert chunk.metadata["token_count"] == len(chunk.embedding_text)
    overlap_tail = chunks[0].raw_content[-5:]
    assert chunks[1].raw_content.startswith(overlap_tail)
    assert chunks[1].raw_content.endswith("第三段内容继续补充说明。")


def test_overlap_prefers_sentence_boundary_instead_of_mid_sentence_cut() -> None:
    text = "前文内容。第二句完整。第三句继续。"

    overlap = tail_for_overlap(text, CharCounter(), 10)

    assert text.endswith(overlap)
    assert overlap == "第三句继续。"


def test_overlap_does_not_cross_section_boundaries() -> None:
    markdown = (
        "# 甲\n\n"
        "甲章节第一段内容。\n\n"
        "甲章节第二段内容。\n\n"
        "甲章节第三段内容。\n\n"
        "# 乙\n\n"
        "乙章节正文。"
    )
    outcome = make_chunker(max_tokens=36).chunk_document(make_doc(markdown, title="指南"))

    section_titles = {section.section_id: section.title for section in outcome.document.sections}
    second_section_chunks = [
        chunk for chunk in outcome.chunks if section_titles[chunk.section_id] == "乙"
    ]
    assert len(second_section_chunks) == 1
    assert second_section_chunks[0].raw_content == "乙章节正文。"
    assert not second_section_chunks[0].raw_content.startswith("甲章节")


def test_single_long_sentence_is_hard_split() -> None:
    markdown = "# 长句\n\n" + "啊" * 100
    outcome = make_chunker(max_tokens=30).chunk_document(make_doc(markdown, title="指南"))

    assert len(outcome.chunks) == 5
    for chunk in outcome.chunks:
        assert len(chunk.embedding_text) <= 30
        assert len(chunk.raw_content) == 20


def test_table_is_kept_standalone_without_overlap() -> None:
    markdown = (
        "# 动作\n\n"
        "表格前说明。\n\n"
        "| 动作 | 组数 |\n"
        "| --- | --- |\n"
        "| 深蹲 | 3 |\n"
        "| 卧推 | 4 |\n\n"
        "表格后说明。"
    )
    outcome = make_chunker(max_tokens=120).chunk_document(make_doc(markdown, title="指南"))
    table_chunks = [chunk for chunk in outcome.chunks if chunk.metadata["is_standalone"]]

    assert len(table_chunks) == 1
    table_chunk = table_chunks[0]
    assert table_chunk.raw_content == "| 动作 | 组数 |\n| --- | --- |\n| 深蹲 | 3 |\n| 卧推 | 4 |"
    assert "table_split" not in table_chunk.metadata
    assert all(warning.code != "chunk_table_split" for warning in outcome.document.warnings)


def test_long_table_splits_by_rows_with_repeated_header_and_warning() -> None:
    rows = [f"| 动作{i} | {i} |" for i in range(1, 6)]
    markdown = "# 数据\n\n| 动作 | 组数 |\n| --- | --- |\n" + "\n".join(rows)
    outcome = make_chunker(max_tokens=60).chunk_document(make_doc(markdown, title="指南"))
    table_chunks = [chunk for chunk in outcome.chunks if chunk.metadata["is_standalone"]]

    assert len(table_chunks) >= 2
    for chunk in table_chunks:
        assert len(chunk.embedding_text) <= 60
        assert chunk.raw_content.startswith("| 动作 | 组数 |\n| --- | --- |\n")
        assert chunk.metadata["table_split"] is True
    split_rows = [line for chunk in table_chunks for line in chunk.raw_content.split("\n")[2:]]
    assert split_rows == rows
    warnings = [w for w in outcome.document.warnings if w.code == "chunk_table_split"]
    assert len(warnings) == 1
    assert warnings[0].metadata["chunks"] == len(table_chunks)


def test_table_like_text_inside_code_fence_stays_text() -> None:
    markdown = "# 代码\n\n```\n| 不是 | 表格 |\n| --- | --- |\n```\n\n正文。"
    outcome = make_chunker(max_tokens=200).chunk_document(make_doc(markdown, title="指南"))

    assert all(not chunk.metadata["is_standalone"] for chunk in outcome.chunks)
    assert "| 不是 | 表格 |" in outcome.chunks[0].raw_content


def test_chunk_ids_are_content_addressed_and_disambiguated() -> None:
    duplicate_markdown = "# 重复\n\n重复内容段落。\n\n重复内容段落。"
    outcome = make_chunker(max_tokens=22, overlap_ratio=0.0).chunk_document(
        make_doc(duplicate_markdown, title="指南")
    )

    assert len(outcome.chunks) == 2
    assert outcome.chunks[0].raw_content == outcome.chunks[1].raw_content == "重复内容段落。"
    assert outcome.chunks[0].chunk_id != outcome.chunks[1].chunk_id

    inserted = make_doc(
        "# 甲\n\n内容甲。\n\n# 乙\n\n内容乙。",
        title="指南",
    )
    inserted_doc = make_doc(
        "# 甲\n\n内容甲。\n\n# 丙\n\n内容丙。\n\n# 乙\n\n内容乙。",
        title="指南",
    )
    before = {chunk.raw_content: chunk.chunk_id for chunk in make_chunker().chunk(inserted)}
    after = {chunk.raw_content: chunk.chunk_id for chunk in make_chunker().chunk(inserted_doc)}
    assert before["内容乙。"] == after["内容乙。"]


def test_chunker_merges_fitness_tags_into_metadata() -> None:
    markdown = "# 卧推\n\n用哑铃进行卧推，主要锻炼胸大肌，肩袖受伤者需谨慎。"
    outcome = make_chunker(metadata_extractor=FitnessTagExtractor()).chunk_document(
        make_doc(markdown, title="指南")
    )
    metadata = outcome.chunks[0].metadata
    tags = metadata["tags"]

    assert isinstance(tags, dict)
    assert metadata["chunk_index"] == 0
    assert tags["equipment"] == ["哑铃"]
    assert tags["muscle_groups"] == ["胸大肌"]
    assert tags["contraindications"] == ["肩关节"]
    assert tags["dictionary_version"] == DICTIONARY_VERSION


def test_fitness_tag_extractor_matches_english_on_word_boundary() -> None:
    markdown = "Use a dumbbell, not a benchmark."
    outcome = make_chunker(metadata_extractor=FitnessTagExtractor()).chunk_document(
        make_doc(markdown, title="指南")
    )
    tags = outcome.chunks[0].metadata["tags"]

    assert isinstance(tags, dict)
    assert tags["equipment"] == ["哑铃"]
    assert tags["muscle_groups"] == []
    assert tags["contraindications"] == []


def test_fitness_tag_extractor_handles_english_plurals_and_chinese_shorthand() -> None:
    markdown = (
        "# 训练提示\n\n"
        "Use dumbbells, barbells and battle ropes for chest and shoulders; "
        "avoid deep knee pain and wrist issues. "
        "肩痛、膝痛、网球肘和腰肌劳损人群应降低负重。"
    )
    outcome = make_chunker(metadata_extractor=FitnessTagExtractor()).chunk_document(
        make_doc(markdown, title="指南")
    )
    tags = outcome.chunks[0].metadata["tags"]

    assert isinstance(tags, dict)
    assert tags["equipment"] == ["杠铃", "哑铃", "战绳"]
    assert tags["muscle_groups"] == ["胸大肌", "三角肌"]
    assert tags["contraindications"] == ["膝关节", "腰椎", "肩关节", "腕关节", "肘关节"]


def test_fitness_tag_extractor_labels_movements_training_types_and_populations() -> None:
    markdown = (
        "# 入门计划\n\n"
        "初学者可以先做箱式深蹲、臀桥和哑铃卧推，每周三次力量训练，"
        "配合快走等有氧运动；老年人应增加平衡训练，孕产妇需避免仰卧位训练。"
    )
    outcome = make_chunker(metadata_extractor=FitnessTagExtractor()).chunk_document(
        make_doc(markdown, title="指南")
    )
    tags = outcome.chunks[0].metadata["tags"]

    assert isinstance(tags, dict)
    assert tags["movements"] == ["深蹲", "卧推", "臀桥"]
    assert tags["training_types"] == ["力量训练", "有氧训练", "平衡训练"]
    assert tags["populations"] == ["老年人", "孕产妇", "初学者"]
    assert tags["dictionary_version"] == DICTIONARY_VERSION


def test_fitness_tag_extractor_loads_external_dictionary(tmp_path: Path) -> None:
    dictionary = {
        "version": "custom-v1",
        "categories": {
            "equipment": {"测试器械": ["测试杆", "test bar"]},
            "muscle_groups": {},
            "contraindications": {},
        },
    }
    path = tmp_path / "tags.json"
    path.write_text(json.dumps(dictionary, ensure_ascii=False), encoding="utf-8")
    extractor = FitnessTagExtractor(path)
    chunk = ChunkDraft(
        chunk_id="chunk-1",
        section_id="section-1",
        raw_content="使用测试杆完成动作。",
        embedding_text="使用测试杆完成动作。",
        chunk_hash="a" * 64,
    )

    assert extractor.dictionary_version == "custom-v1"
    assert extractor.extract(make_doc(""), chunk) == {
        "tags": {
            "equipment": ["测试器械"],
            "muscle_groups": [],
            "contraindications": [],
            "dictionary_version": "custom-v1",
        }
    }


def test_chunk_config_validates_limits() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        ChunkConfig(max_tokens=0)
    with pytest.raises(ValueError, match="overlap_ratio"):
        ChunkConfig(overlap_ratio=1.0)


def test_heuristic_token_counter_counts_cjk_and_words() -> None:
    counter = HeuristicTokenCounter()

    assert counter.count("") == 0
    assert counter.count("深蹲") == 2
    assert counter.count("barbell") == 3
    assert isinstance(build_token_counter(None), HeuristicTokenCounter)


def test_tokenizer_counter_lazy_import_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_import(name: str, package: str | None = None) -> object:
        raise ModuleNotFoundError(f"No module named '{name}'", name=name)

    monkeypatch.setattr(importlib, "import_module", fail_import)
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer_file.write_text("{}", encoding="utf-8")

    with pytest.raises(UnsupportedInputError) as exc_info:
        TokenizerCounter(str(tokenizer_file))

    assert exc_info.value.details["install"] == "uv sync --extra tokenizer"
