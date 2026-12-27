# RAG Pipeline

面向健身知识库的离线 RAG 数据摄取与评测流水线。当前已完成 M0 版本化契约、M1
分层解析、M2 层级切片与打标，以及 M3 核心增量 Diff（文档/切片指纹与只读
`DeltaPlanner`）。CLI 的 `ingest` 支持单文件解析、切片和 `--dry-run` 计划输出；
Embedding API、PostgreSQL 入库与评测命令将按 `ROADMAP.md` 继续推进，`eval` 仍是占位实现。

完整架构说明见 `docs/ARCHITECTURE.md`。

## 当前结构

```text
rag-pipeline/
├── pyproject.toml
├── src/rag_pipeline/
│   ├── cli.py             # ingest 解析+切片+dry-run / eval 命令占位
│   ├── config.py          # RAG_ 设置（Embedding 身份、切片参数与 tokenizer）
│   ├── errors.py          # 稳定的错误分类与序列化
│   ├── fingerprints.py    # doc_hash / chunk_hash 与 Embedding/Chunking 身份
│   ├── schema.py          # 版本化摄取与评测契约
│   ├── parsers/           # M1：文件读取、探针路由与分层解析
│   ├── chunkers/          # M2：章节树、递归切片、表格保护与健身标签
│   ├── pipeline/          # M3：DeltaPlanner；完整 IngestPipeline 仍为占位
│   ├── strategies/        # Parser / Chunker / MetadataExtractor / TokenCounter 接口
│   ├── clients/           # Embedding / Rerank 接口
│   └── repository/        # Repository 接口
├── eval/                  # 评估数据格式说明
├── docs/ARCHITECTURE.md   # 项目架构文件（随开发持续更新）
├── tests/fixtures/        # 离线解析样例说明与轻量文本样例
├── tests/fixture_builders.py # 确定性生成 PDF/DOCX 测例
└── tests/                 # 骨架测试
```

## 先跑起来

```bash
uv sync
uv run rag-pipeline --help
uv run rag-pipeline ingest tests/fixtures/frontmatter.md
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --json
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --chunks
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --dry-run
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --dry-run --json
uv run rag-pipeline eval
uv run pytest
```

解析库已可用：

```bash
uv run python -c 'from rag_pipeline.parsers import FileParser, load_doc; print(FileParser().parse(load_doc("tests/fixtures/frontmatter.md")).title)'
```

扫描或低文本密度 PDF 走 RapidOCR 轻量 OCR；OCR 是可选依赖，默认安装不会加载。按需启用：

```bash
uv sync --extra ocr
# 可选：扫描件表格结构还原（RapidTable）
uv sync --extra ocr-table
```

复杂表格 PDF 会在原生解析中还原为 Markdown 管道表（跨页表格拼接、重复表头去重、
合并单元格近似并记录版式告警）；复杂版式 DOCX 使用原生解析并记录版式告警，合并单元格
按锚点保留内容、覆盖位置留空。RapidOCR 安装后使用包内 ONNX 模型，无需下载大模型文件；
扫描件表格在 RapidTable 不可用时自动退化为文本框几何重建并记录告警。

`ingest` 完成单文件解析、章节树与切片并打印摘要（`--json` 输出含 `sections` 的完整
`ParsedDocument`，`--chunks` 输出 `ChunkDraft` 列表），不会向量化或写入数据库；
`--dry-run` 额外输出只读 `DeltaPlan`（`--json` 时输出完整计划 JSON），当前与
`--chunks` 互斥。`doc_hash` 覆盖正文、解析器身份、切片参数与 schema 版本；
`chunk_hash` 覆盖 `embedding_text`、`metadata` 与 Embedding 模型/维度/向量版本，
相关配置为 `RAG_EMBEDDING_MODEL_NAME`、`RAG_EMBEDDING_DIMENSION`、
`RAG_EMBEDDING_VECTOR_VERSION`。在 M5 接入 PostgreSQL 前，CLI dry-run 使用空基线，
因此首次全部显示为 `pending_embed`；复用和淘汰语义已由 DeltaPlanner 离线测试覆盖。
`eval` 仍只打印占位信息。切片默认 Token 上限 500、块内重叠 15%，可用
`RAG_CHUNK_MAX_TOKENS`、`RAG_CHUNK_OVERLAP_RATIO` 调整；精确 Token 计数可按需安装
`uv sync --extra tokenizer` 并用 `RAG_TOKENIZER_PATH` 指向本地 `tokenizer.json`。

## 下一步

当前契约版本为 `0.1.0`，M0/M1/M2 与 M3 核心已落地。下一步：

1. 进入 M4：批量向量化、并发/重试、死信与响应契约校验，复用现有 Embedding 身份配置。
2. 在 M5 接入 PostgreSQL 后，将 `DeltaPlanner` 的 Repository 替换为真实只读生效版本查询，
   使重复导入与 `obsolete_ids` 在 CLI 端到端生效。
3. 继续用真实本地 `rag_sources/` 做人工 smoke test，默认测试保持离线且不依赖本机绝对路径。
