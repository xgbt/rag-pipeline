# RAG Pipeline

面向健身知识库的离线 RAG 数据摄取与评测流水线。当前已完成 M0–M6：版本化契约、
分层解析、层级切片与打标、增量 Diff、批量 Embedding、PostgreSQL/pgvector 原子发布，
以及 M6 离线检索评测（Golden Dataset、混合检索 RRF 融合、Recall@K/MRR 报告、Bad Case
与阈值/基线退出码门禁）。CLI 的 `ingest` 支持单文件解析、切片、`--dry-run` 计划输出、
`--embed` 仅向量化以及 `--publish` 向量化并原子发布；`eval` 运行金标评测并输出报告。

完整架构说明见 `docs/ARCHITECTURE.md`。

## 当前结构

```text
rag-pipeline/
├── pyproject.toml
├── src/rag_pipeline/
│   ├── cli.py             # ingest 解析+切片+dry-run/--embed/--publish / eval 评测入口
│   ├── config.py          # RAG_ 设置（Embedding、切片、tokenizer 与评测参数）
│   ├── errors.py          # 稳定的错误分类与序列化
│   ├── fingerprints.py    # doc_hash / chunk_hash 与 Embedding/Chunking 身份
│   ├── schema.py          # 版本化摄取与评测契约
│   ├── parsers/           # M1：文件读取、探针路由与分层解析
│   ├── chunkers/          # M2：章节树、递归切片、表格保护与健身标签
│   ├── pipeline/          # M3 DeltaPlanner + M4 EmbeddingBatcher + M5 IngestPipeline
│   ├── strategies/        # Parser / Chunker / MetadataExtractor / TokenCounter 接口
│   ├── clients/           # M4：硅基流动客户端、HTTP Transport 与向量校验
│   ├── eval/              # M6：金标加载、RRF 融合与 EvalRunner 指标报告
│   └── repository/        # Repository/SearchRepository 接口与 PostgreSQL 实现
├── migrations/            # M5 PostgreSQL/pgvector 迁移与 active_chunks 只读视图
├── eval/                  # M6 金标数据集、语料、格式说明与报告输出目录
├── docs/ARCHITECTURE.md   # 项目架构文件（随开发持续更新）
├── tests/fixtures/        # 离线解析样例说明与轻量文本样例
├── tests/fixture_builders.py # 确定性生成 PDF/DOCX 测例
└── tests/                 # 骨架测试
```

## 先跑起来

```bash
uv sync
# M5 可选：安装 PostgreSQL 驱动
uv sync --extra postgres
uv run rag-pipeline --help
uv run rag-pipeline ingest tests/fixtures/frontmatter.md
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --json
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --chunks
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --dry-run
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --dry-run --json
export SILICONFLOW_API_KEY="你的密钥"
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --embed
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --embed --json
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --publish
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --publish --json
uv run rag-pipeline eval
uv run rag-pipeline eval --dataset eval/golden.jsonl --json --output /tmp/report.json
uv run rag-pipeline eval --dataset eval/golden.jsonl --min-recall 0.8 --min-mrr 0.7
uv run rag-pipeline eval --dataset eval/golden.jsonl --baseline eval/report.json
uv run pytest
# 需先安装 pgvector 并执行迁移
for migration in migrations/*.sql; do
  psql "$RAG_DATABASE_URL" -v ON_ERROR_STOP=1 -f "$migration"
done
# 真实 PostgreSQL/pgvector 集成测试（临时 schema，结束自动清理）
RAG_TEST_DATABASE_URL="$RAG_DATABASE_URL" uv run pytest tests/test_postgres_integration.py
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
`RAG_EMBEDDING_MODEL_NAME` 与对应 `RAG_EMBEDDING_DIMENSION` 即可。`--dry-run` 与
`--embed` 现在读取 `docs.active_version_id` 对应的真实生效版本；重复导入未变化文档时
不会发起 Embedding 请求。`--embed` 不写数据库，`--publish` 才执行向量化、发布与版本
切换；`--publish` 重跑同一内容为幂等 no-op。`--dry-run`、`--embed`、`--publish`、
`--chunks` 的互斥规则见 CLI help。

切片默认 Token 上限 500、块内重叠 15%，可用 `RAG_CHUNK_MAX_TOKENS`、
`RAG_CHUNK_OVERLAP_RATIO` 调整；精确 Token 计数可按需安装 `uv sync --extra tokenizer`
并用 `RAG_TOKENIZER_PATH` 指向本地 `tokenizer.json`。

M5 的 `PostgresRepository` 通过 `postgres` 可选依赖加载 `psycopg`，默认安装不引入
数据库驱动。发布以单文档版本为单位：Embedding 在事务外完成，事务内加文档级
advisory lock、校验 `base_version_id`、写入新版本并复制未变化切片，再切换
`docs.active_version_id`；失败整体回滚，旧版本仍可读。`0002_active_chunks_view.sql`
提供 `active_chunks` 只读视图，`0003_cjk_keyword_search.sql` 为 `search_vector` 增加
中文二元分词并重建 GIN 索引，在线服务可据此读取当前生效版本的内容、向量、全文索引
列和标签 metadata。迁移要求 PostgreSQL 16 已安装 `pgvector` 扩展。

`eval` 用同一 Embedding 模型向量化问题，基于 `active_chunks` 执行 pgvector 余弦检索与
`tsvector` 关键词检索，按 RRF（`k=60`）融合取 Top-5（可配置），输出 Recall@K、MRR、
平均/p95 耗时、分组指标与 Bad Case。`eval/golden.jsonl` 当前包含 36 条金标问题，
配套语料在 `eval/corpus/`；报告默认写入 `eval/report.json`，`--json` 输出完整
`EvalReport`。`--min-recall`、`--min-mrr` 或 `--baseline` 门禁不满足时仍写报告并返回
非零退出码。详细口径见 `eval/README.md`。

## 后续

当前契约版本为 `0.1.0`，M0–M6 已完成。后续继续用真实本地 `rag_sources/` 做增量发布与
检索回归 smoke test，并按基线结果调整金标数据集与回归阈值；默认测试保持离线且不依赖
本机绝对路径。
