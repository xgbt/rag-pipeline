# Eval

`eval/` 保存 M6 离线检索评测的金标数据集、本地语料与评测口径说明。
`eval/golden.jsonl` 每行是一个 `rag_pipeline.schema.GoldenCase`，不是数组。

## 行格式（schema `0.1.0`）

必填字段：

- `case_id`：数据集内唯一用例 ID。
- `question`：用户会实际提出的口语化问题。
- `expected_chunk_ids` / `expected_section_ids`：人工确认的相关证据 ID，至少填写一组。
- `dataset_version`：本行所属数据集版本。

可选字段：

- `metadata_filters`：检索时必须匹配的切片 metadata JSONB 包含条件，例如
  `{"tags":{"training_types":["力量训练"]}}`。
- `tags`：报告分组指标的主题标签。
- `question_type`：题型，用于按题型分组。
- `notes`：标注说明或版本变更原因。
- `schema_version`：默认 `0.1.0`。

示例见 `eval/golden.example.jsonl`：

```json
{"schema_version":"0.1.0","case_id":"squat-knee-001","question":"深蹲时膝盖应该朝哪里？","expected_chunk_ids":["chunk-1"],"expected_section_ids":["section-2"],"metadata_filters":{"category":"strength"},"dataset_version":"2026-12-25","notes":""}
```

## 当前数据集

- `eval/golden.jsonl`：36 条问题，`dataset_version=fitness-eval-v1`，覆盖力量、有氧、
  营养恢复与特殊人群四个主题。
- `eval/corpus/`：配套 4 份 Markdown 语料。`chunk_id`/`section_id` 由当前解析器、
  默认切片参数（500 Token、15% 重叠）与标签词典 `fitness-tags-v2` 确定性生成；修改
  解析器、切片参数或词典后需重新发布语料并更新金标。
- 用仓库根目录相对路径导入，保证 `source_uri` 与 `chunk_id` 一致：

```bash
for file in eval/corpus/*.md; do
  uv run rag-pipeline ingest "$file" --publish
done
```

- `eval/golden.rag_sources.jsonl`：36 条真实指南问题，`dataset_version=fitness-real-v1`，
  依赖 `rag_sources/{cn,us,intl}/` 下的本地 PDF/DOCX。受限全文不入库，因此干净检出
  无法直接复跑；`eval/report.rag_sources.json` 是历史真实语料快照，仅用于问题定位。
- 仓库自带 Markdown 语料基线较容易（当前 36 题 Recall@5=1.0000、MRR=0.9861）；
  `eval/diverse/` 提供 11 份多格式语料与 41 条问题，覆盖双栏 PDF、跨页表格、DOCX
  合并单元格、长章节与 metadata filter，详见 [`diverse/README.md`](diverse/README.md)。

## 评测口径

1. 用与摄取一致的 Embedding 配置向量化问题。
2. 从 `active_chunks` 视图执行两路检索：
   - 向量路：pgvector 余弦相似度，取 `RAG_EVAL_CANDIDATE_LIMIT`（默认 20）；
   - 关键词路：`rag_search_tokens` 做 CJK 二元/ASCII 词元切分并构造 OR `tsquery`，
     按 `ts_rank` 取同样数量候选。
3. RRF 融合：`score = Σ 1/(k + rank)`，默认 `k=60`，截取 `RAG_EVAL_TOP_K`（默认 5）。
4. 证据规则：命中 `expected_chunk_ids` 或 `expected_section_ids` 即覆盖对应期望键；
   `Recall@K = 覆盖键数 / 期望键总数`；`MRR` 为首个相关命中排名倒数（无命中为 0）；
   聚合指标为用例均值。
5. `bad_cases` 是 `Recall@K < 1.0` 的用例，包含期望、过滤条件、实际 Top-K、
   `vector_rank`/`keyword_rank`、两路原始分数与 RRF 分数，可定位到具体切片与检索阶段。

## 运行与门禁

```bash
uv run rag-pipeline eval --dataset eval/golden.jsonl
uv run rag-pipeline eval --dataset eval/golden.jsonl --json --output /tmp/report.json
uv run rag-pipeline eval --dataset eval/golden.jsonl --min-recall 0.8 --min-mrr 0.7
uv run rag-pipeline eval --dataset eval/golden.jsonl --baseline eval/report.json
```

- 默认输出可读摘要，并把结构化 `EvalReport` 写入 `RAG_EVAL_REPORT_PATH`
  （默认 `eval/report.json`）；`--json` 在 stdout 输出完整 JSON。
- 报告字段：代码版本、数据集版本、解析器版本、切片参数、Embedding 模型/维度/向量版本、
  Top-K/候选/RRF 参数、Recall@K、MRR、平均与 p95 耗时、分组指标、全部用例与 Bad Case。
- 未设置阈值/基线时只输出报告；`--min-recall`、`--min-mrr`、`--baseline`（也支持
  `RAG_EVAL_MIN_RECALL`、`RAG_EVAL_MIN_MRR`）不满足时仍写报告，但向 stderr 输出失败
  原因并返回非零退出码。
- 门禁策略位于 `rag_pipeline.domain.evaluate_gates`，报告读写位于 `rag_pipeline.eval`；
  默认单测不依赖网络或数据库，
  真实 PostgreSQL 集成测试见 `tests/test_postgres_integration.py`（设置
  `RAG_TEST_DATABASE_URL` 后启用）。
- `RerankClient` 契约保留，首版评测不启用重排。
