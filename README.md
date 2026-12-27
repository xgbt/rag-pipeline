# RAG Pipeline

面向健身知识库的离线 RAG 数据摄取与评测流水线。当前已完成 M0 版本化契约、M1
分层解析、M2 层级切片与打标、M3 核心增量 Diff（文档/切片指纹与只读 `DeltaPlanner`）
以及 M4 批量 Embedding（硅基流动客户端、并发重试、死信和响应契约校验）。CLI 的
`ingest` 支持单文件解析、切片、`--dry-run` 计划输出和 `--embed` 真实向量化；
PostgreSQL 入库与评测命令将按 `ROADMAP.md` 继续推进，`eval` 仍是占位实现。

完整架构说明见 `docs/ARCHITECTURE.md`。

## 当前结构

```text
rag-pipeline/
├── pyproject.toml
├── src/rag_pipeline/
│   ├── cli.py             # ingest 解析+切片+dry-run/--embed / eval 占位
│   ├── config.py          # RAG_ 设置（硅基流动密钥/批处理、切片参数与 tokenizer）
│   ├── errors.py          # 稳定的错误分类与序列化
│   ├── fingerprints.py    # doc_hash / chunk_hash 与 Embedding/Chunking 身份
│   ├── schema.py          # 版本化摄取与评测契约
│   ├── parsers/           # M1：文件读取、探针路由与分层解析
│   ├── chunkers/          # M2：章节树、递归切片、表格保护与健身标签
│   ├── pipeline/          # M3 DeltaPlanner + M4 EmbeddingBatcher；完整摄取编排仍为占位
│   ├── strategies/        # Parser / Chunker / MetadataExtractor / TokenCounter 接口
│   ├── clients/           # M4：硅基流动客户端、HTTP Transport 与向量校验
│   └── repository/        # Repository 接口（PostgreSQL 延后到 M5）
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
export SILICONFLOW_API_KEY="你的密钥"
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --embed
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --embed --json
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
`ParsedDocument`，`--chunks` 输出 `ChunkDraft` 列表）；`--dry-run` 额外输出只读
`DeltaPlan`（`--json` 时输出计划 JSON）。`doc_hash` 覆盖正文、解析器身份、切片参数与
schema 版本；`chunk_hash` 覆盖 `embedding_text`、`metadata` 与 Embedding 模型/维度/向量
版本。

M4 默认调用硅基流动 `https://api.siliconflow.cn/v1/embeddings` 的文本模型
`BAAI/bge-m3`（1024 维）。`--embed` 只处理 `DeltaPlan.pending_embed`，默认批大小 32、
并发 3、最多重试 3 次，仅对 429/5xx/网络错误按 1s→2s→4s 加抖动退避；失败写入
`dead_letter.jsonl`，不包含原文或密钥。返回值会校验模型名、数量、index、维度和有限
float，再统一成 float32，任一失败时 CLI 返回非零。密钥优先读 `SILICONFLOW_API_KEY`，
也兼容 `RAG_EMBEDDING_API_KEY`，不会输出到日志。

示例中的 `Qwen/Qwen3-VL-Embedding-8B` 与 `{"image": ...}` 是图片多模态调用；当前流水线
处理文本切片，因此发送 `input: [text, ...]`。如要尝试其他文本模型，设置
`RAG_EMBEDDING_MODEL_NAME` 与对应 `RAG_EMBEDDING_DIMENSION` 即可。在 M5 接入 PostgreSQL
前，CLI dry-run 使用空基线，首次全部显示为 `pending_embed`；复用与淘汰语义已由
DeltaPlanner 离线测试覆盖。`--embed` 不写数据库，`--dry-run`、`--embed`、`--chunks` 输出
模式互斥规则见 CLI help。

`eval` 仍只打印占位信息。切片默认 Token 上限 500、块内重叠 15%，可用
`RAG_CHUNK_MAX_TOKENS`、`RAG_CHUNK_OVERLAP_RATIO` 调整；精确 Token 计数可按需安装
`uv sync --extra tokenizer` 并用 `RAG_TOKENIZER_PATH` 指向本地 `tokenizer.json`。

## 下一步

当前契约版本为 `0.1.0`，M0–M4 的核心能力已落地。下一步：

1. 进入 M5：设计 PostgreSQL/pgvector 迁移与 Repository 实现，将 `ReadyChunk` 写入并原子
   切换文档版本。
2. 在 M5 中接入真实生效版本读取与事务发布后，让 `DeltaPlanner` 的 `unchanged`、
   `pending_embed`、`obsolete_ids` 在 CLI 端到端生效。
3. 继续用真实本地 `rag_sources/` 做人工 smoke test，默认测试保持离线且不依赖本机绝对路径。
