# RAG Pipeline 架构

> 状态：随开发持续演进。当前已完成 M0 契约基线与 M1 分层解析（含 RapidOCR 轻量 OCR）；M2–M6 尚未实现。
> 本文档是仓库内的架构事实来源，每次新增模块、契约或里程碑进展时同步更新。

## 1. 系统目标与边界

本仓库是离线 RAG 数据处理与评测流水线，服务于健身知识库：

- 负责读取原始资料、分层解析、切片、增量判重、向量化、PostgreSQL/pgvector 入库与离线评测。
- Python 写入端拥有 `docs/sections/chunks` 等数据契约；后续在线 Go 检索服务只读同一套 PostgreSQL 数据。
- 不在本仓库范围内：在线问答生成、Web UI、权限/多租户、分布式任务队列、非 PostgreSQL 存储。
- `rag_sources/`（仓库外本地目录）只用于人工 smoke test；公开仓库不提交受限全文或大体积二进制文件。

## 2. 模块分层与目录

```text
src/rag_pipeline/
├── schema.py            # 版本化数据契约（唯一事实来源）
├── errors.py            # 稳定错误分类与 JSON 安全上下文
├── config.py            # RAG_ 前缀设置
├── cli.py               # Typer 命令入口（ingest 单文件解析，eval 占位）
├── parsers/             # M1：读取文件、探针路由与分层解析
│   ├── common.py        # 文本规范化、来源解析、分页组装与 OCR 回退包装
│   ├── loading.py       # 本地文件 -> Doc
│   ├── markdown.py      # Markdown（含 Frontmatter）/纯文本原生解析
│   ├── pdf.py           # PDF 轻量探针 + PyMuPDF 原生解析
│   ├── pdf_support.py   # PDF 打开、元数据与标题共享辅助
│   ├── ocr.py           # RapidOCR 扫描 PDF 轻量解析
│   ├── docx.py          # DOCX 轻量探针 + python-docx 原生解析
│   └── routing.py       # 扩展名/媒体类型路由入口 FileParser
├── strategies/          # Parser/Chunker/MetadataExtractor Protocol
├── pipeline/            # 编排层（后续里程碑接入真实流程）
├── clients/             # EmbeddingClient/RerankClient Protocol
└── repository/          # Repository Protocol（PostgreSQL 实现延后）

tests/
├── fixture_builders.py  # 确定性生成 PDF/DOCX 测试夹具
├── fakes.py             # 解析器测试替身
└── fixtures/            # 轻量文本夹具

docs/
└── ARCHITECTURE.md      # 本文档
```

依赖方向：`parsers -> schema/errors/common`；`pipeline -> strategies/clients/repository/schema`；
`repository` 实现后续只依赖 `schema/biz 契约`，不得反向依赖 CLI 或外部驱动细节。

## 3. 数据流

```text
load_doc(path) ──► Doc(source_uri, media_type, raw_content, metadata)
                        │
                        ▼
                  FileParser.parse
     ┌──────────────┬──────────────┬──────────────────┬──────────────┐
     ▼              ▼              ▼                  ▼
 MarkdownParser  PlainTextParser  PDFParser         DocxParser
 (前端元数据)     (UTF-8 归一化)   │ 探针路由          │ 结构探针
                                  ├─ native         └─ native
                                  │  PyMuPDF           python-docx
                                  └─ ocr
                                     RapidOCR
                        │
                        ▼
                 ParsedDocument
   normalized_markdown + page_mappings + parser_info + warnings + metadata
```

后续里程碑在此之上串联 `Chunker -> DeltaPlanner -> EmbeddingBatcher -> Repository`，
并由 `EvalRunner` 复用同一套检索与评测契约。

## 4. M1 分层解析设计

### 4.1 格式路由

- `FileParser` 先按 `source_uri` 扩展名判断（`.md/.markdown/.txt/.pdf/.docx`）。
- 无扩展名时才回退 `media_type`；已知扩展名与 `media_type` 冲突时以扩展名为准。
- 不支持的扩展名或媒体类型显式抛出 `UnsupportedInputError`，不做静默降级。
- DOCX 只进入 DOCX 解析分支，禁止误走 PDF 解析。
- CLI `rag-pipeline ingest <单个文件> [--json]` 直接走 `load_doc -> FileParser`，
  输出解析摘要或完整 `ParsedDocument` JSON；完整摄取流程与 `eval` 尚未接入。

### 4.2 Markdown 与纯文本

- 统一按 UTF-8 严格解码、去除 BOM，并把 `\r\n`/`\r` 归一化为 `\n`；非法编码抛出
  `ParseFailedError`。
- Markdown 提取文件开头的 YAML Frontmatter（`---` 或 `...` 结束），转换为 JSON 安全
  值后写入 `ParsedDocument.metadata`；正文保留规范化 Markdown 内容，不包含 Frontmatter。
- 标题优先级：调用方 `Doc.title` > Frontmatter `title` > 首个 H1 > 文件名主干。
- 纯文本只做编码/换行规范化，标题使用 `Doc.title` 或文件名主干。

### 4.3 PDF 轻量探针（`probe_pdf`）

- 使用 PyMuPDF 从第一页顺序采样，最多向后翻看 `PROBE_MAX_PAGES=12` 页，收集
  `PROBE_CONTENT_PAGE_TARGET=3` 个内容页。空白页、纯图页与低文本封面/插图页会被跳过，
  继续向后采样，避免封面导致误判。
- 页面指标包括非空白字符数、文本密度（每 1 万平方点字符数）、图片覆盖率、矢量绘制
  数量与 `page.find_tables()` 表格指标。
- 路由规则：
  - 未找到内容页或文本密度低于 `MIN_TEXT_DENSITY=6.0` → RapidOCR（扫描件/文本层不足）。
  - 检测到复杂表格（行数 ≥12、列数 ≥6、面积占比 ≥35%，或相邻页边缘延续的跨页表格）
    或表格探测失败 → 仍走 PyMuPDF 原生提取，并记录 `complex_table` 或
    `table_probe_failed` 版式告警。
  - 否则走 PyMuPDF 原生提取。
- 探针结果写入 `parser_info.metadata["probe"]`；走 RapidOCR 时会写入
  `parser_info.fallback_reason` 并追加 `parser_fallback` 告警，最终
  `parser_info.route` 为实际使用的 `ocr`。
- 原生解析按页拼接规范化文本，为每个非空页生成 `PageMapping`（`[markdown_start,
  markdown_end)` 半开区间），并保留 PDF 元数据与 `page_count`。

### 4.4 DOCX 轻量探针（`probe_docx`）

- 轻量检查正文 XML 结构：文本框、正文图片/浮动图形、嵌入对象/altChunk、嵌套表格、
  合并单元格、多栏版式。
- 命中任一复杂特征即记录 `complexity_reasons`，仍使用 python-docx 原生提取，并追加
  `docx_layout_approximation` 告警；页眉/页脚中的图片不算正文复杂版式。
- 简单 DOCX 原生提取保留标题层级（`Heading N`/`标题 N` 转为 `#` 前缀）、段落与
  Markdown 表格；保留核心属性元数据（作者、主题、关键词、时间等）。

### 4.5 RapidOCR 轻量 OCR

- RapidOCR 通过 `pyproject.toml` 的可选 extra `ocr` 声明（`rapidocr` +
  `onnxruntime`）；仅在 PDF 路由命中 `ocr` 时懒加载。未安装时抛出
  `UnsupportedInputError`，并在 `details.install` 给出 `uv sync --extra ocr`。
- 使用 PyMuPDF 将每页按 2 倍缩放（144 DPI）渲染为 PNG，再交给 RapidOCR；
  安装包自带轻量 ONNX 模型，安装完成后 OCR 运行时不依赖外网。
- OCR 结果按视觉行从上到下、同行从左到右排序，并根据行间空白恢复段落；
  每页生成 `PageMapping`，保留 `ocr_empty_page` 告警，最终输出仍为
  `ParsedDocument`，与原生路径共享同一契约。

## 5. 契约与输出约定

- 所有解析器返回同一 `ParsedDocument` 契约；`schema_version` 由 `ContractModel` 固定。
- 解析层只负责填充 `normalized_markdown`、`page_mappings`、`parser_info`、`warnings`
  与 `metadata`；`sections` 章节树与更细粒度结构在 M2 统一构建，M1 不伪造空壳节点。
- 解析错误统一使用 `ParseFailedError`（损坏/不可读/格式错误）或
  `UnsupportedInputError`（不支持格式或缺少可选依赖），不吞掉错误或静默截断内容。
- 所有 `metadata` 必须是 JSON 安全值；禁止把驱动对象、Path 或二进制内容写入契约。

## 6. 测试与真实数据

- 离线单测不依赖外网、OCR 模型或真实数据库；PDF/DOCX 夹具由
  `tests/fixture_builders.py` 确定性生成，覆盖简单 PDF、空白封面、扫描 PDF、跨页复杂
  表格 PDF、简单 DOCX、合并单元格 DOCX、内嵌图片 DOCX。
- OCR 路径通过注入 `engine_factory`、`FakeOCREngine` 与 `FakeOCRPDFParser` 验证排序、
  空页告警、页码映射和缺失依赖；真实 OCR 仅作为可选 smoke test。
- 本地真实资料位于仓库外 `rag_sources/`，用 `probe_pdf`/`probe_docx` 和
  `FileParser` 做人工 smoke，不将其路径写入默认测试。
- 质量门：`uv run pytest`、`uv run ruff check .`、`uv run ruff format --check .`、
  `uv run mypy`。

## 7. 里程碑演进

| 里程碑 | 状态 | 主要落点 | 对架构文档的更新点 |
| --- | --- | --- | --- |
| M0 契约与测试基线 | 已完成 | `schema.py`、`errors.py`、`strategies/` | 契约模型与错误分类 |
| M1 分层解析 | 已完成 | `parsers/`（原生 + RapidOCR）、`tests/fixture_builders.py` | 本文档第 4 节 |
| M2 层级切片与打标 | 待开始 | 新增 chunker/metadata 实现，填充 `sections` | 切片参数、标签词典、Token 统计 |
| M3 幂等与增量 Diff | 待开始 | `pipeline/` 中 DeltaPlanner 与指纹 | 哈希组成、`--dry-run` 语义 |
| M4 批量向量化 | 待开始 | `clients/` 真实客户端、批处理与死信 | 重试/并发/契约校验 |
| M5 事务入库与版本切换 | 待开始 | `repository/` PostgreSQL 实现与迁移 | 表结构、事务边界、索引 |
| M6 自动化检索评测 | 待开始 | `eval/`、`EvalRunner` | 指标、报告格式、回归门禁 |

## 8. 维护规则

1. 新增模块、跨层依赖或公共契约时，同步更新本文档的目录树、数据流与职责说明。
2. 每次里程碑推进时更新第 7 节状态，并记录新的配置项、错误分支与测试策略。
3. 代码注释与 docstring 统一使用中文；标识符、错误码、契约字段名保持英文。
4. 新增外部依赖需说明必选/可选归属；可选重依赖必须懒加载，不阻塞离线测试。
5. 不为测试提交大型或受版权限制的原始资料；优先使用确定性生成器或轻量替身。
