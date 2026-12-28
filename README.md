# RAG Pipeline

面向健身知识库的离线 RAG 数据摄取与评测流水线：从 Markdown/TXT/PDF/DOCX 中解析正文、
构建章节树与确定性切片、按指纹做增量判重、批量向量化后以单事务发布到
PostgreSQL/pgvector，并通过金标数据集对混合检索效果做回归门禁。

当前契约版本 `0.1.0`，M0–M6 均已实现，完整设计见
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，里程碑与决策见
[`ROADMAP.md`](ROADMAP.md)。

## 阶段总览

| 阶段 | 模块 | 核心职责 | 主要产物 |
| --- | --- | --- | --- |
| M0 领域契约 | `schema.py`、`fingerprints.py`、`domain.py`、`errors.py`、`config.py` | 版本化契约、值对象、领域策略、端口与错误 | `Doc`、`ParsedDocument`、`ChunkDraft`、`DeltaPlan`、`EvalReport` 等 |
| M1 解析 | `parsers/` | 格式路由、PDF/DOCX 探针、原生解析、懒加载 RapidOCR、表格还原 | `ParsedDocument`（正文 + 页码映射 + 解析器信息 + 告警） |
| M2 切片 | `chunkers/` | 章节树、递归下切、块内重叠、表格保护、上下文前缀、健身标签 | `ParsedDocument.sections` + `ChunkDraft[]` |
| M3 增量 | `domain.py`、`application/ingestion.py` | `doc_hash`/`chunk_hash` 与当前文档生效版本比对 | 只读 `DeltaPlan`（unchanged / pending_embed / obsolete_ids） |
| M4 向量化 | `application/ingestion.py`、`clients/`、`runtime.py` | 硅基流动 `/v1/embeddings`、并发、重试、死信、向量契约 | `ReadyChunk[]` + 死信 JSONL |
| M5 发布 | `domain.py`、`application/ingestion.py`、`repository/` | 单事务版本发布、未变化切片复制、幂等重放、并发保护 | `docs/doc_versions/sections/chunks` 与 `active_chunks` 视图 |
| M6 评测 | `domain.py`、`application/evaluation.py`、`eval/` | 金标数据集、pgvector + tsvector 混合检索、RRF、指标与门禁 | `EvalReport` JSON + 可读摘要 |

## 目录结构

```text
rag-pipeline/
├── src/rag_pipeline/
│   ├── schema.py           # 领域契约与纯数据值对象
│   ├── fingerprints.py     # doc_hash / chunk_hash / 身份值对象 / ChunkConfig
│   ├── domain.py           # 纯领域策略：增量、发布、向量校验、RRF、门禁
│   ├── application/        # 用例编排：ingestion / evaluation
│   ├── pipeline.py         # 旧 pipeline import 的兼容入口
│   ├── parsers/            # M1：loading / routing / markdown / docx / pdf / ocr
│   ├── chunkers/           # M2：sections / splitting / chunker / tags / tokens
│   ├── strategies/         # Parser / Chunker / MetadataExtractor / TokenCounter 端口
│   ├── clients/            # M4：HTTP Transport、硅基流动客户端与端口
│   ├── repository/         # M5：Repository 端口与 PostgreSQL/pgvector 实现
│   ├── eval/               # M6：数据集/报告 I/O 与评测入口
│   ├── runtime.py          # 组合根：Settings -> 运行时身份与用例装配
│   ├── config.py           # RAG_ 配置（Embedding、切片、评测）
│   ├── errors.py           # 错误分类与 JSON 安全上下文
│   └── cli.py              # Typer 入口：参数校验 + 用例调用 + 输出渲染
├── migrations/             # PostgreSQL/pgvector 表、active_chunks 视图与中文分词
├── eval/                   # 金标数据集、语料与评测口径说明
├── docs/ARCHITECTURE.md    # 架构事实来源
├── tests/                  # 离线单测、架构约束测试与可选集成测试
├── ROADMAP.md              # 里程碑、决策与风险
└── .env.example            # 非敏感默认配置
```

## 快速开始

```bash
uv sync                                  # 基础依赖（含 PyMuPDF、python-docx）
uv sync --extra postgres                 # 可选：psycopg 驱动
uv sync --extra ocr                      # 可选：RapidOCR + onnxruntime 轻量 OCR
uv sync --extra ocr-table                # 可选：RapidTable 扫描件表格结构还原
uv sync --extra tokenizer                # 可选：本地 tokenizer.json 精确计数

uv run rag-pipeline --help
# 阶段 1-2：解析 + 章节树 + 切片
uv run rag-pipeline ingest tests/fixtures/frontmatter.md
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --json     # ParsedDocument
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --chunks   # ChunkDraft 列表

# 阶段 3：只读增量计划
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --dry-run [--json]

# 阶段 4：仅向量化，不写数据库（需要 Embedding API Key）
export SILICONFLOW_API_KEY="你的密钥"
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --embed [--json]

# 阶段 5：向量化并原子发布到 PostgreSQL/pgvector
uv run rag-pipeline ingest tests/fixtures/frontmatter.md --publish [--json]

# 阶段 6：离线检索评测与门禁
uv run rag-pipeline eval --dataset eval/golden.jsonl
uv run rag-pipeline eval --min-recall 0.8 --min-mrr 0.7
uv run rag-pipeline eval --baseline eval/report.json
```

`ingest` 选项互斥规则：`--chunks` 与 `--dry-run` 互斥；`--embed` 不能与
`--dry-run`/`--chunks` 同用；`--publish` 不能与 `--dry-run`/`--chunks`/`--embed`
同用。`--dry-run`、`--embed`、`--publish` 均读取 PostgreSQL 中当前生效版本作为基线。

初始化数据库（PostgreSQL 16 + `pgvector` 扩展）：

```bash
for migration in migrations/*.sql; do
  psql "$RAG_DATABASE_URL" -v ON_ERROR_STOP=1 -f "$migration"
done
# 可选真实集成测试（临时 schema，结束自动清理）
RAG_TEST_DATABASE_URL="$RAG_DATABASE_URL" uv run pytest tests/test_postgres_integration.py
```

## 关键行为

- **解析路由**：`.md/.markdown/.txt/.docx/.pdf` 按扩展名路由（无扩展名才回退
  `media_type`）。PDF 先做前 12 页采样探针：扫描件/低文本密度走 RapidOCR，复杂表格
  或探针失败仍走 PyMuPDF 原生提取并还原 Markdown 管道表；原生 PDF 按版面投影恢复
  双栏阅读顺序、合并折行段落并按字号识别章节标题，所有近似行为写入 `warnings`。
- **切片与标签**：默认 500 Token 上限、块内 15% 重叠，重叠优先对齐句末/分句边界，
  表格整表保护，超长表按行拆分并重复表头（`chunk_table_split` 告警）；切片带
  `[文档 > H1 > H2]` 上下文前缀与
  `chunk_index`/`token_count`/`is_standalone`/`tags` metadata。标签词典位于
  `chunkers/data/fitness-tags.json`，版本变化会通过 `chunk_hash` 触发重新向量化。
- **Embedding**：默认 `https://api.siliconflow.cn/v1/embeddings` + `BAAI/bge-m3`（1024 维），
  批大小 32、并发 3、最多重试 3 次（仅 429/5xx/网络错误），失败写
  `dead_letter.jsonl`（不含原文与密钥）。密钥优先读 `SILICONFLOW_API_KEY`，兼容
  `RAG_EMBEDDING_API_KEY`。没有 `pending_embed` 时不检查密钥、不发起请求。
- **发布**：`--publish` 仅在 Embedding 全成功后进入 PostgreSQL 单事务（文档级 advisory
  lock + docs 行锁）；校验基线、写入新版本、复制未变化切片、停用旧版本并切换
  `docs.active_version_id`，失败整体回滚。重复发布同一内容为幂等 no-op。
- **评测**：`eval` 用同一 Embedding 配置向量化问题，通过 `active_chunks` 执行余弦向量
  检索 + 中文二元分词 `tsvector` 检索，按 RRF（`k=60`）融合取 Top-5，输出 Recall@K、
  MRR、平均/p95 耗时、分组指标与 Bad Case；门禁不满足时仍写报告并返回非零退出码。

完整字段、SQL、告警码与边界说明见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)；
配置项见 [`.env.example`](.env.example)，评测口径见 [`eval/README.md`](eval/README.md)，
迁移说明见 [`migrations/README.md`](migrations/README.md)。

## 质量门

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

默认测试完全离线，不依赖外网、OCR 模型或真实数据库；真实 OCR 与 PostgreSQL/pgvector
验证作为可选 smoke/integration 测试。
