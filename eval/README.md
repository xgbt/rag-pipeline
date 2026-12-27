# Eval

`eval/` 保存 M6 离线检索评测的金标数据集、本地语料与使用说明。
`eval/golden.jsonl` 每行是一个 `rag_pipeline.schema.GoldenCase`，不把整个数据集包成数组。

## 行格式 v0.1.0

必填字段：

- `case_id`：数据集内唯一的用例 ID。
- `question`：用户会实际提出的口语化问题。
- `expected_chunk_ids` / `expected_section_ids`：人工确认的相关证据 ID，至少填写一组。
- `dataset_version`：本行所属的数据集版本。

可选字段：

- `metadata_filters`：检索时必须匹配的切片 metadata JSONB 包含条件（如 `{"tags":{"training_types":["力量训练"]}}`）。
- `tags`：用于报告分组指标的主题标签。
- `question_type`：题型，用于报告按题型分组。
- `notes`：标注说明或版本变更原因。
- `schema_version`：默认为 `0.1.0`。

示例（`eval/golden.example.jsonl`）：

```json
{"schema_version":"0.1.0","case_id":"squat-knee-001","question":"深蹲时膝盖应该朝哪里？","expected_chunk_ids":["chunk-1"],"expected_section_ids":["section-2"],"metadata_filters":{"category":"strength"},"dataset_version":"2026-12-25","notes":""}
```

## 当前数据集

- `eval/golden.jsonl`：36 条问题，`dataset_version=fitness-eval-v1`，覆盖力量、有氧、营养恢复和特殊人群四个主题。
- `eval/corpus/`：与金标问题配套的 4 份 Markdown 语料。金标中的 `chunk_id` / `section_id` 由当前解析器与默认切片参数（500 Token、15% 重叠、`fitness-tags-v2`）确定性生成；修改解析器、切片参数或标签词典后需重新发布语料并核对数据集。
- 用仓库根目录相对路径导入语料，`source_uri` 与 `chunk_id` 保持一致：

```bash
for file in eval/corpus/*.md; do
  uv run rag-pipeline ingest "$file" --publish
done
```

## 评测口径

- 问题向量化使用与摄取一致的 Embedding 模型/维度/向量版本。
- 检索读取 `active_chunks` 视图：pgvector 余弦相似度候选与经 `rag_search_tokens` 中文二元分词/ASCII 词元化并构造 OR `tsquery` 的 `tsvector` 关键词候选各取 `RAG_EVAL_CANDIDATE_LIMIT`（默认 20）条，使用 RRF（`score = Σ 1/(k + rank)`，默认 `k=60`）融合后截取 `RAG_EVAL_TOP_K`（默认 5）。
- 切片命中 `expected_chunk_ids` 中的 chunk ID 或 `expected_section_ids` 中的 section ID 即覆盖对应期望证据；`Recall@K` 为该用例被覆盖的期望证据占比，`MRR` 为首个相关命中排名倒数，聚合指标为用例均值。
- `bad_cases` 是 `Recall@K < 1.0` 的用例，包含问题、期望、过滤条件、实际 Top-K、`vector_rank`/`keyword_rank`、两路原始分数与 RRF 融合分数，可定位到具体切片与检索阶段。

## 运行与门禁

```bash
uv run rag-pipeline eval --dataset eval/golden.jsonl
uv run rag-pipeline eval --dataset eval/golden.jsonl --json --output /tmp/report.json
uv run rag-pipeline eval --dataset eval/golden.jsonl --min-recall 0.8 --min-mrr 0.7
uv run rag-pipeline eval --dataset eval/golden.jsonl --baseline eval/report.json
```

- 默认输出可读摘要，并把结构化 `EvalReport` 写入 `RAG_EVAL_REPORT_PATH`（默认 `eval/report.json`）；`--json` 在 stdout 输出完整 JSON。
- 报告记录代码版本、数据集版本、解析器版本、切片参数、Embedding 模型/维度/向量版本、Top-K/RRF 参数、Recall@K、MRR、平均与 p95 检索耗时、分组指标、全部用例与 Bad Case。
- 未设置阈值/基线时只输出报告；`--min-recall`、`--min-mrr` 或 `--baseline`（也支持 `RAG_EVAL_MIN_RECALL`、`RAG_EVAL_MIN_MRR`）不满足时仍会写报告，但返回非零退出码。
- 默认单测不依赖网络或数据库；真实 PostgreSQL 集成测试见 `tests/test_postgres_integration.py`，设置 `RAG_TEST_DATABASE_URL` 后启用。
- `RerankClient` 契约保留，首版评测不启用重排。
