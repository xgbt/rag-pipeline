# Eval

评估脚本仍处于占位阶段，但 `eval/golden.jsonl` 的行格式已经固定为
`rag_pipeline.schema.GoldenCase`。每行是一个 JSON 对象，不把整个数据集包成数组。

## 行格式 v0.1.0

必填字段：

- `case_id`：数据集内唯一的用例 ID。
- `question`：用户会实际提出的口语化问题。
- `expected_chunk_ids` / `expected_section_ids`：人工确认的相关证据 ID，至少填写一组。
- `dataset_version`：本行所属的数据集版本。

可选字段：

- `metadata_filters`：检索时必须匹配的元数据过滤条件。
- `notes`：标注说明或版本变更原因。
- `schema_version`：默认为 `0.1.0`。

示例（`eval/golden.example.jsonl`）：

```json
{"schema_version":"0.1.0","case_id":"squat-knee-001","question":"深蹲时膝盖应该朝哪里？","expected_chunk_ids":["chunk-1"],"expected_section_ids":["section-2"],"metadata_filters":{"category":"strength"},"dataset_version":"2026-12-25","notes":""}
```

数据集内容、指标实现和阈值门禁将在 M6 补齐。
