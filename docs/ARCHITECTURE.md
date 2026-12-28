# RAG Pipeline 架构

> 状态：M0–M6 已完成。本文档是仓库架构的唯一事实来源；新增模块、契约、告警码或
> 里程碑进展时同步更新。里程碑决策与风险见 [`ROADMAP.md`](../ROADMAP.md)。

## 1. 目标与边界

本仓库是面向健身知识库的离线 RAG 数据处理与评测流水线：

- 输入原始资料（Markdown/TXT/PDF/DOCX），输出统一的 `ParsedDocument`、层级切片、
  增量计划、向量化结果与 PostgreSQL/pgvector 中的生效版本；
- Python 写入端拥有 `docs/doc_versions/sections/chunks` 数据模型；在线 Go 检索服务
  只读同一套 PostgreSQL 数据，通过 `active_chunks` 视图读取当前生效切片；
- 不在范围内：在线问答生成、Web UI、权限/多租户、分布式任务队列、非 PostgreSQL
  存储与模型训练；
- `rag_sources/`（仓库外本地目录）只用于人工 smoke 验证，不将受限全文或大体积二进制
  提交到仓库。

## 2. 架构分层、模块与依赖

本仓库采用 DDD-lite 分层：`schema.py` / `fingerprints.py` / `domain.py` 持有领域模型、
值对象、纯领域策略与端口；`application/` 编排用例；`parsers/`、`chunkers/`、`clients/`、
`repository/` 与 `runtime.py` 提供适配器；`cli.py` 只负责展示。为避免“为分层而拆文件”，
领域模型与策略集中为少量内聚模块，而不是每个模型一个文件。

### 2.1 阶段映射

| 阶段 | 目录/模块 | 输入 → 输出 |
| --- | --- | --- |
| M0 领域契约 | `schema.py`、`fingerprints.py`、`domain.py`、`errors.py`、`config.py` | 版本化契约、值对象、领域策略、端口与错误 |
| M1 解析 | `parsers/` | `Doc` → `ParsedDocument` |
| M2 切片 | `chunkers/`、`fingerprints.py`、`schema.py` | `ParsedDocument` → `ParsedDocument(sections)` + `ChunkDraft[]` |
| M3 增量 | `domain.py`、`application/ingestion.py` | 文档 + 切片 + `ActiveVersion` → `DeltaPlan` |
| M4 向量化 | `application/ingestion.py`、`clients/`、`runtime.py` | `DeltaPlan.pending_embed` → `ReadyChunk[]` + 死信 |
| M5 发布 | `domain.py`、`application/ingestion.py`、`repository/` | `VersionPublication` → PostgreSQL 原子版本切换 |
| M6 评测 | `domain.py`、`application/evaluation.py`、`eval/__init__.py`、`repository/postgres.py` | `GoldenCase[]` → `EvalReport` + 门禁结果 |

`runtime.py` 是组合根：从 `Settings` 派生 `RuntimeIdentity`（切片配置、Token 计数器、
Embedding 身份），并装配 `DocumentPreparer`、`IngestWorkflow`、`EvalRunner` 与外部客户端。
摄取与评测共用同一套运行时身份。

### 2.2 目录结构

```text
src/rag_pipeline/
├── schema.py                  # 版本化领域契约与纯数据值对象（唯一模型事实来源）
├── fingerprints.py            # doc_hash / chunk_hash / 身份值对象 / ChunkConfig
├── domain.py                  # 纯领域策略：增量、发布、向量校验、RRF、门禁；重导出常用模型
├── application/               # 应用层：只依赖领域核心与端口协议
│   ├── __init__.py
│   ├── ingestion.py           # DocumentPreparer / DeltaPlanner / IngestPipeline / EmbeddingBatcher / IngestWorkflow
│   └── evaluation.py          # EvalRunner：问题向量化、混合检索、指标与 Bad Case
├── pipeline.py                # 兼容入口：旧 pipeline import → application.ingestion
├── strategies/                # Parser / Chunker / DocumentChunker / MetadataExtractor / TokenCounter 端口
├── parsers/                   # M1 解析适配器（PyMuPDF / python-docx / RapidOCR）
├── chunkers/                  # M2 切片实现、标签词典与 Token 计数器
├── clients/                   # M4 HTTP/Embedding 适配器 + EmbeddingClient/RerankClient 端口
├── repository/                # M5 Repository/SearchRepository 端口 + PostgreSQL 实现
├── eval/__init__.py            # M6 数据集/报告 I/O 与评测入口
├── runtime.py                 # 组合根 + JsonlDeadLetterSink 文件适配器
├── config.py                  # RAG_ 前缀配置
├── errors.py                  # 共享错误分类与 JSON 安全 details
└── cli.py                     # 展示层：参数校验、用例调用、文本/JSON 输出
```

`schema.py`、`fingerprints.py`、`strategies/`、`clients/base.py`、`repository/base.py`
都是上游既有 import 路径，继续作为正式模块使用；`pipeline.py` 是旧 `pipeline` 包的
兼容入口。领域策略集中放在 `domain.py`，不再为每个值对象/策略拆分独立文件。

### 2.3 依赖方向与治理规则

- 领域核心（`schema.py`、`fingerprints.py`、`domain.py`）不依赖解析器、HTTP、数据库、
  文件系统、CLI 或运行时；领域对象不感知 PyMuPDF、RapidOCR、psycopg 等技术细节。
- `application/` 只依赖领域核心、共享 `errors` 与纯端口模块（`strategies/`、
  `clients/base.py`、`repository/base.py`），不导入具体适配器或运行时。
- `parsers/`、`chunkers/`、`clients/http.py`、`clients/siliconflow.py`、
  `repository/postgres.py`、`eval/` 文件 I/O、`runtime.py` 属于外层实现，只能向内依赖。
- `runtime.py` 是组合根；`cli.py` 只做参数校验、调用用例和渲染输出。
- `tests/test_architecture.py` 自动检查领域核心与 `application/` 的 import 方向，
  违反分层会在 CI 直接失败。

## 3. 端到端数据流

### 3.1 摄取链路（M1→M5）

```text
load_doc(source) ──► Doc
                       │
                       ▼  DocumentPreparer.prepare (M1+M2)
             FileParser.parse -> HierarchicalChunker.chunk_document
                       │
                       ▼
        PreparedDocument(document, chunks)   # document.sections 已填充
                       │
                       ├─ 仅解析/--chunks：直接输出
                       ▼  IngestWorkflow.plan (M3)
       repository.get_active_version + domain.publishing.plan_delta
                       │
                       ▼
      PlannedDocument(active_version, DeltaPlan)
                       │
                       ├─ --dry-run：输出只读计划
                       ▼  IngestWorkflow.embed (M4，仅 pending_embed)
              EmbeddingBatcher -> ReadyChunk[] / failures -> dead_letter.jsonl
                       │
                       ├─ --embed：输出结果，失败退出码 1
                       ▼  IngestWorkflow.publish_document (M4+M5)
              未变化 -> unchanged；有失败 -> embedding_failed（不写库）
              全成功 -> IngestPipeline.publish -> VersionPublication
                       │
                       ▼
       PostgresRepository.publish_version（单事务切换 active_version_id）
```

CLI 对应关系：`ingest` 无模式选项只执行 `DocumentPreparer.prepare`；`--dry-run` 追加
`IngestWorkflow.plan`；`--embed` 追加 `embed`；`--publish` 调用 `publish_document`。
输出格式与退出码由 `cli.py` 渲染，阶段状态与门禁由 `application/ingestion.py` 决定。

### 3.2 评测链路（M6）

```text
load_golden_cases(dataset) ──► GoldenCase[]
                                  │
                 EvalRunner.run（embed_questions 复用同一 Embedding 配置）
                                  │
                     ┌────────────┴────────────┐
                     ▼                         ▼
           vector_search            keyword_search
        (active_chunks 余弦)      (active_chunks tsvector)
                     └────────────┬────────────┘
                                  ▼
                     reciprocal_rank_fusion Top-K
                                  │
                                  ▼
          Recall@K / MRR / 分组指标 / 延迟 / Bad Case -> EvalReport
                                  │
          eval.report: write_eval_report + domain.evaluate_gates -> CLI 退出码
```

## 4. M0：契约、指纹与错误

### 4.1 版本化契约（`schema.py`）

- `ContractModel` 固定 `schema_version = "0.1.0"`，采用 `extra=forbid`、`frozen=True`、
  `strict=True`、字符串去空白与默认值校验；所有契约 JSON 安全且不可变。
- 当前契约：`Doc`、`PageMapping`、`ParserInfo`、`ParseWarning`、`SectionNode`、
  `ParsedDocument`、`ChunkDraft`、`ChunkIdentity`、`DocumentVersionScope`、`DeltaPlan`、
  `EmbeddingRecord`、`ReadyChunk`、`ActiveVersion`、`VersionPublication`、`GoldenCase`、
  `SearchHit`、`EvalHit`、`EvalCaseResult`、`EvalGroupMetrics`、`EvalReport`。
- 关键不变量：
  - `Doc.raw_content` 在 Python 中为 `bytes`，JSON 序列化/反序列化为 base64 文本；
  - `ParsedDocument` 校验 `section_id` 唯一、父节点存在且层级无环；
  - `PageMapping`/`SectionNode` 校验起止区间单调不减；
  - `DeltaPlan` 与 `VersionPublication` 复用 `_validate_chunk_groups` 校验各组切片 ID
    唯一且互不相交；复用/淘汰切片时要求 `base_version_id` 非空；
  - `ReadyChunk` 校验 `embedding.chunk_id/chunk_hash` 与草稿一致，向量长度等于维度且
    分量为有限数值；
  - `GoldenCase` 至少期望一个 chunk 或 section，期望列表与标签不得重复。
- 解析器只填充 `normalized_markdown`、`page_mappings`、`parser_info`、`warnings`、
  `metadata`；`sections` 由 M2 统一构建。

### 4.2 指纹与切片配置（`fingerprints.py`）

- Canonical JSON：key 排序、紧凑分隔符、禁止 `NaN/Infinity`，再计算 SHA-256。
- `doc_hash` 覆盖 `normalized_markdown`、解析器身份（`name/version/route/fallback_reason`，
  不含 probe 统计）、切片参数（`max_tokens`、`overlap_ratio`、tokenizer 身份）与
  `schema_version`。
- `chunk_hash` 覆盖 `embedding_text`、规范化 `metadata` 与 `embedding_signature`
  （模型名、维度、向量版本）。`chunk_id` 不随 Embedding 配置变化，因此模型变化时
  ID 稳定而 hash 变化，会进入 `pending_embed`。
- Tokenizer 身份：启发式固定 `heuristic-v1`；本地 tokenizer 使用 `tokenizer.json`
  内容 SHA-256；自定义计数器使用类身份。

### 4.3 错误与告警

- 解析：`ParseFailedError`（损坏/编码/格式错误）、`UnsupportedInputError`（不支持格式
  或缺少可选依赖，`details.install` 提供安装命令）。
- 契约/校验：`ContractValidationError`（重复 ID、hash 不匹配、跨文档基线等）。
- 持久化：`RepositoryError`；基线被并发改写：`VersionConflictError`；可重试依赖失败：
  `RetryableFailureError`。所有错误通过 `to_dict()` 输出稳定的
  `{"error_type", "message", "details", "retryable"}`，不回显密钥或原文。
- 解析告警码：
  - PDF 探针：`complex_table`、`table_probe_failed`；OCR 回退：`parser_fallback`；
  - PDF 原生：`pdf_table_probe_failed`、`pdf_table_merged_cells`；
  - OCR：`ocr_empty_page`、`ocr_table_geometry_fallback`；
  - DOCX：`docx_layout_approximation`；
  - 切片：`chunk_table_split`。

## 5. M1：分层解析（`parsers/`）

### 5.1 路由（`FileParser` / `routing.py`）

- 按 `source_uri` 扩展名路由（`.md/.markdown/.txt/.pdf/.docx`）；无扩展名时才使用
  `media_type`，扩展名与媒体类型冲突时以扩展名为准。
- 不支持的输入抛 `UnsupportedInputError`，不静默降级；DOCX 只进入 DOCX 分支，禁止误走
  PDF 解析。
- `FileParser(ocr_parser=...)` 允许注入 OCR 替身。

### 5.2 Markdown 与纯文本（`markdown.py`）

- 严格 UTF-8 解码、去 BOM、统一换行；非法编码抛 `ParseFailedError`。
- Markdown 提取开头 YAML Frontmatter（`---`/`...` 结束），转换为 JSON 安全值写入
  `ParsedDocument.metadata`，正文不含 Frontmatter；`parser_info.metadata.has_frontmatter`
  记录是否存在 Frontmatter。
- 标题优先级：`Doc.title` > Frontmatter `title` > 首个 H1 > 文件名主干。纯文本标题
  取 `Doc.title` 或文件名主干。

### 5.3 PDF 探针与原生解析（`pdf_probe.py` / `pdf.py` / `pdf_support.py`）

- 探针 `probe_pdf` 顺序采样前 `PROBE_MAX_PAGES=12` 页，收集 `PROBE_CONTENT_PAGE_TARGET=3`
  个内容页；空白页与“少文本 + 大图片/多矢量图形”的封面/插图页会跳过继续采样。
- 页面指标：非空白字符数、文本密度（每 1 万平方点字符数）、图片覆盖率、矢量图形数、
  `find_tables()` 表格指标；`find_tables` 封装在 `pdf_support.find_page_tables` 中，
  重定向 stdout 屏蔽 PyMuPDF 首次提示，保证 `--json` stdout 纯净。
- 路由规则：
  - 无内容页或平均文本密度 `< MIN_TEXT_DENSITY=6.0` → `ocr`；
  - 表格探测失败 → `native`，reason `table_probe_failed`；
  - 复杂表格迹象（行数 ≥12、列数 ≥6、面积占比 ≥35%、相邻页边缘延续的跨页表格）→
    `native`，reason `complex_table`；
  - 其余 → `native`，reason `ok`。
- 原生提取（`_parse_native_pdf`）：
  - 每页调用 `find_page_tables()`，逐格提取行列文本交给 `render_markdown_table`；单行/
    单列误判表不还原；合并单元格覆盖位置为 `None`，按锚点保留内容、其余列留空并记录
    `pdf_table_merged_cells`；
  - 文本行 bbox 与表格区域重叠比例 ≥ `TABLE_TEXT_OVERLAP_RATIO=0.5` 时从纯文本移除；
    正文行与表格块按 XY-cut 版面投影恢复阅读顺序：优先识别栏间垂直空白并划分左右栏，
    跨栏块作为分隔带；无法可靠分栏时再按全页宽水平空白带切分标题/正文/页脚，最后
    回退 `(top, left)` 稳定排序；还原失败的区域保留原始文本；
  - 同一 PyMuPDF 文本块或相邻同字号/同左边界且行距紧凑的折行合并为段落，中文直接
    拼接、英文补空格；正文中字号 ≥ 全文中位数 1.15 倍且长度 ≤80 的短行保守提升为
    `##` 章节标题（首个文本块保留为文档标题，不提升），让 PDF 也能进入 M2 章节树；
  - 相邻页满足“页尾/页首边缘阈值 `CROSS_PAGE_EDGE_RATIO=0.12` + 列数一致”的表格拼接
    为一张，续页重复表头只保留一份；续页无其他内容时扩展起始页 `page_end` 区间；
  - 按页段调用 `assemble_page_ranges` 生成 `normalized_markdown` 与半开区间
    `PageMapping`；保留 PDF 元数据与 `page_count`。
- 探针结果写入 `parser_info.metadata["probe"]`（含 `route/reason_code/sampled_pages/
  content_pages/skipped_pages/average_text_density/average_image_ratio/table_flags`），
  表格统计写入 `metadata["tables"]`（`count/merged_cells/cross_page_stitched`）。
- OCR 回退时 `PDFParser` 调 `apply_ocr_fallback`：把 `route` 改为 `ocr`、写入
  `fallback_reason`、合并探针 metadata 并追加 `parser_fallback` 告警。
- 标题优先级：`Doc.title` > PDF 元数据 `title` > 首个非空文本行（≤120 字符）> 文件名主干。

### 5.4 DOCX（`docx.py`）

- `probe_docx` 检查文本框、正文图形、嵌入对象/altChunk、嵌套表格、合并单元格与多栏；
  命中即写入 `complexity_reasons` 并追加 `docx_layout_approximation` 告警，仍走
  python-docx 原生提取。
- 标题样式 `Title`/`标题` → `#`，`Heading N`/`标题 N` → 对应级别；段落与表格按正文顺序
  合并为 Markdown；表格合并单元格按底层 `<w:tc>` 去重（锚点保留、覆盖留空）。
- 提取核心属性元数据（作者、主题、关键词、时间等）；标题优先级：`Doc.title` >
  核心属性 `title` > 首个标题 > 首个段落首行（≤120 字符）> 文件名主干。

### 5.5 OCR 与版面还原（`ocr.py` / `ocr_layout.py`）

- RapidOCR 通过可选 extra `ocr`（`rapidocr` + `onnxruntime`）声明，仅在 PDF 路由到 `ocr`
  时懒加载；缺失时抛 `UnsupportedInputError`（`details.install="uv sync --extra ocr"`）。
- 逐页按 `DEFAULT_RENDER_SCALE=2.0`（144 DPI）渲染 PNG 后识别；空页记录
  `ocr_empty_page` 并跳过，不中断其他页。
- `ocr_layout` 与具体引擎解耦（输入 `txts`/`boxes`）：
  - 文本框按垂直重叠/中心线聚为视觉行，行内按 x 排序、按间隙决定是否补空格；
  - 连续多列行且满足行数 ≥3、列数 2–20、列被至少两行复用、行间空隙不超过行高 1.5 倍
    时视为表格候选；
  - 优先 `RapidTableRecognizer`（可选 extra `ocr-table`，首次命中才懒加载并解码 PNG；
    HTML 用标准库 `html.parser` 解析）；模型不可用/失败/不足 3 行时退化为
    `GeometryTableRecognizer` 几何重建并标记 `table_fallback`；表格无法重建时保留原始
    文本行，不静默丢内容；
  - 表格与正文共用 `render_markdown_table`；记录 `table_count`、`table_recognizer`
    （多页去重后 `+` 连接，无表格为 `none`）、`table_modes`，退化时追加
    `ocr_table_geometry_fallback` 告警。
- `parser_info.metadata` 记录 `engine/render_scale/line_count/table_count/
  table_recognizer/empty_pages/page_count`，经 `PDFParser` 回退时附带 `probe`；标题解析
  复用 PDF 共享规则。

### 5.6 共享表格渲染（`common.py`）

- `render_markdown_table(rows)` 为 DOCX、PDF 原生、OCR 三端共用：首行为表头、分隔行
  `| --- |`、单元格内换行转 `<br>`、管道符转义、不足列补齐。
- `assemble_page_ranges` 生成 Markdown 与半开式 `PageMapping`；`assemble_page_markdown`
  是逐页文本的便捷包装。

## 6. M2：层级切片与打标（`chunkers/`）

### 6.1 章节树（`sections.py`）

- 按 ATX 标题（`#`–`######`）构建 `SectionNode` 树，跳过围栏代码块中的伪标题；始终有
  level 0 根节点承载标题前正文；跳级标题挂到最近更浅层级节点。
- `SectionNode.content` 只含本节点直属正文（不含子章节），标题路径由父链推导；
  `section_id` 由 `source_uri/父节点/标题/同名兄弟序号` 哈希生成，插入其他标题不改变已
  有节点 ID；页码区间由 `PageMapping` 与节点字符区间求交得到。

### 6.2 纯切分原语（`splitting.py`）

- `split_blocks`：把章节正文拆为普通文本块与 Markdown 管道表块，围栏代码块内不识别
  表格，表头下一行必须是分隔行才认定为表格。
- `split_units`：段落 → 句子 → 按 Token 二分硬切，保证每个最小单元不超预算；
  `pack_units`：贪心打包并携带上一块尾部重叠，预算被重叠占满时去重重试；重叠尾部
  优先从句末/分句或空白边界开始，找不到自然边界时才保留预算内最长字符后缀；
  `split_table`：整表超限时按行拆分并在每块重复表头，返回是否拆分。

### 6.3 切片编排（`chunker.py`）

- `chunk_document` 在 `sections` 为空时先构建章节树，返回 `ChunkOutcome(document, chunks)`
  并把表格拆分告警追加到 `document.warnings`；`chunk` 满足 `Chunker` Protocol。
- 每个 Section：先扣减上下文前缀占用，再计算正文预算与重叠预算；普通文本块合并成单元
  后打包，表格单独成块且不与相邻文本重叠。
- `context_prefix = "[文档标题 > H1 > H2]"`，相邻重复标题去重；
  `embedding_text = f"{prefix}\n{raw_content}"`（无前缀时为正文）。
- `chunk_id = chk-<sha256(source_uri, section_id, raw_content, occurrence)[:16]>`；
  `chunk_hash = compute_chunk_hash(embedding_text, metadata, embedding_signature)`；
  metadata 合并标签后重新计算 hash，因此标签词典版本变化会触发重新向量化。
- metadata 顶层：`chunk_index`（Section 内序号）、`token_count`（含前缀 Token 数）、
  `is_standalone`（表格块 true）、拆分表格的 `table_split=true`、以及 `tags`。
- Token 计数注入：默认 `HeuristicTokenCounter`（CJK 1 Token、英文每 3 字符 1 Token、
  符号 1 Token）；配置 `RAG_TOKENIZER_PATH` 时使用 `TokenizerCounter`
  （可选 extra `tokenizer`，未安装抛 `UnsupportedInputError`）。

### 6.4 领域标签（`tags.py`）

- 词典位于 `chunkers/data/fitness-tags.json`（`version` + `categories`），当前
  `fitness-tags-v2`，覆盖 `equipment`、`muscle_groups`、`contraindications`、
  `movements`、`training_types`、`populations` 六类。
- 中文按子串、英文按词边界忽略大小写并兼容复数；命中写入 `metadata.tags`
  （各分类规范标签列表 + `dictionary_version`）。支持自定义词典路径；修改词典必须升级
  `version`，让 `chunk_hash` 变化触发重算。

## 7. M3：幂等与增量 Diff（`domain.py` / `application/ingestion.py`）

- 纯领域策略 `domain.publishing.plan_delta()` 接受显式 `ActiveVersion | None`；
  `DeltaPlanner` 只是应用层薄包装，`plan()` 通过 `Repository.get_active_version(source_uri)`
  读取基线且不调用任何写接口。
- 校验：本次切片 `chunk_id` 唯一；每个 `chunk_hash` 与当前 `embedding_signature` 匹配；
  生效版本必须属于同一 `source_uri`，防止跨文档错误淘汰。
- 分类：ID 与 hash 均命中 → `unchanged`；新增或同 ID hash 变化 → `pending_embed`；
  仅在旧生效版本中存在 → `obsolete_ids`。
- 计划只记录 `base_version_id` 与 `doc_hash`，`target_version_id` 由发布阶段生成；
  `obsolete_ids` 仅作计划，真正失效切换等新向量成功后在 M5 事务内完成。

## 8. M4：批量 Embedding（`application/ingestion.py` / `clients/`）

### 8.1 客户端

- 默认端点 `https://api.siliconflow.cn/v1/embeddings`、模型 `BAAI/bge-m3`、维度 1024，
  均可通过 `RAG_EMBEDDING_*` 覆盖；发送 `input: [text, ...]` 文本切片，不使用图片多模态
  结构。
- API Key 优先 `SILICONFLOW_API_KEY`，兼容 `RAG_EMBEDDING_API_KEY`；Settings 使用
  `SecretStr`，错误、死信与输出均不泄露密钥。请求使用 `Authorization: Bearer ...`，
  `UrllibHttpTransport` 通过可注入 `HttpTransport` Protocol 隔离网络。
- 客户端只校验响应信封：`model` 一致、数量一致、`index` 唯一且在范围内、`embedding`
  为数组，并按 `index` 恢复顺序；错误分类为 `contract_error`（不可重试）、
  `transport_error`/`rate_limited`/`server_error`（可重试）、`unexpected_status` 等。
- 向量维度、有限数值与 float32 归一化由领域层 `domain.embedding.normalize_embedding_vector`
  统一完成，位于 `domain.py`。

### 8.2 批处理与死信

- `EmbeddingBatcher.embed_chunks` 只接收 `pending_embed`；按 `RAG_EMBEDDING_BATCH_SIZE`
  （默认 32）切批，`ThreadPoolExecutor` 并发上限 `RAG_EMBEDDING_MAX_CONCURRENCY`（默认 3），
  输出顺序与输入一致。
- 仅对可重试错误重试：默认最多 3 次，退避 `base * 2^(attempts-1) * (1 + 20% 抖动)`；
  4xx 鉴权/参数错误与响应契约错误不重试。
- 重试耗尽或不可重试失败时，批内每个切片通过 `DeadLetterSink` 端口写出；默认适配器
  `JsonlDeadLetterSink` 追加写入 `dead_letter.jsonl`（`RAG_EMBEDDING_DEAD_LETTER_PATH`），
  字段含 `source_uri/chunk_id/chunk_hash/attempts/error_type/message/retryable/details`，
  不含 `embedding_text`、`raw_content` 或密钥。
- 其他批次继续处理；`EmbeddingBatchResult.complete == failures 为空` 是文档整体发布门禁。
- 成功切片产出 `ReadyChunk`（`draft` + `EmbeddingRecord`）。

### 8.3 装配（`runtime.py`）

- `build_runtime_identity(settings)` 统一生成 `chunk_config`、`token_counter`、
  `chunking_signature` 与 `embedding_signature`，摄取和评测共用。
- `build_embedding_batcher(settings)` 构造批量执行器并注入 `JsonlDeadLetterSink`；
  `build_document_preparer` / `build_ingest_workflow` / `build_eval_runner` 负责组合用例与适配器；
  `embed_texts_in_batches(settings, texts)` 按批向量化评测问题；`require_embedding_api_key`
  在缺密钥时抛 `ContractValidationError`。没有待向量化切片时不会触发密钥检查。

## 9. M5：原子发布与 PostgreSQL（`domain.py` / `application/ingestion.py` / `repository/`）

### 9.1 存储模型与迁移

- `migrations/0001_m5_repository.sql`：`docs`（逻辑文档与 `active_version_id`）、
  `doc_versions`（版本快照、解析器信息、状态与 `doc_hash`）、`sections`（层级/顺序/
  内容/页码/metadata）、`chunks`（`chunk_hash`、`embedding_text`、metadata、
  `vector(1024)`、模型/维度、生成式 `search_vector`）；约束含外键、
  `doc_versions_one_active_idx`、版本内主键；索引含 HNSW 余弦索引与 GIN 全文索引。
- `migrations/0002_active_chunks_view.sql`：`active_chunks` 只读视图，返回
  `docs.active_version_id` 对应的生效切片，供在线检索与 M6 评测使用。
- `migrations/0003_cjk_keyword_search.sql`：增加 `rag_search_tokens`（CJK 二元切分 +
  ASCII 词元），重建 `search_vector` 与 GIN 索引及 `active_chunks` 视图。
- 旧版本物理保留：发布时旧版本标记 `superseded`、旧切片 `is_active=false`；
  `obsolete_ids` 不复制到新版本，自然退出在线读取集合。
- 要求 PostgreSQL 16 已安装 `pgvector`；`vector(1024)` 与配置维度必须一致。

### 9.2 版本组装（`domain.py`）

- `build_version_id` 基于来源、`doc_hash`、基线版本与切片集合生成确定性
  `ver-<sha256>`；`build_version_publication` 校验 `ready_chunks` 与 `pending_embed` 一一
  对应后组装 `VersionPublication`；`is_current_document` 判定 `active_version` 是否与当前
  文档/切片完全一致。
- `IngestPipeline.plan` 读取真实生效版本并生成 `DeltaPlan`；`publish` 调用版本组装策略后
  再委派仓库发布。领域策略负责版本 ID、发布契约与基线分区校验，仓库不重复实现这些规则。

### 9.3 事务发布（`repository/postgres.py`）

- `publish_version` 在 `autocommit=False` 单连接事务中执行；事务上下文 `_transaction`
  统一处理游标、异常回滚（保留 `RagPipelineError`，其他映射为 `RepositoryError`）与关闭；
  正常路径由调用方显式 `commit`（写入）或 `rollback`（只读/幂等重放）。
- 事务步骤（编号与代码注释一致）：
  1. 取 `source_uri` 哈希的 `pg_advisory_xact_lock`，锁 `docs` 行读取生效版本；
  2. 若目标 `version_id` 已生效：校验 `doc_hash` 与切片身份一致后返回幂等 no-op，
     否则 `VersionConflictError`；
  3. 基线与当前生效版本不一致 → `VersionConflictError`；
  4. 历史已占用 `version_id` → `VersionConflictError`（版本不可变）；
  5. 加载基线切片，校验 `ready ∪ unchanged ∪ obsolete` 完整覆盖基线且 Section 归属
     有效；
  6. 首版插入 `docs`，旧版本置 `superseded`，插入新 `doc_versions`/`sections`/`chunks`；
  7. 复制 `unchanged_ids` 到新版本并停用旧版本切片；任一影响行数不符即报错回滚；
  8. 更新 `docs.active_version_id/doc_hash/updated_at`。
- 写前校验：领域策略 `validate_publication_models` 校验单一 Embedding 模型，
  `validate_base_partition` 校验基线分区，`validate_idempotent_replay` 校验幂等重放；
  `PostgresRepository` 只保留 1024 维 pgvector 约束、SQL、锁与事务。只读
  `get_active_version`、`vector_search`、`keyword_search`、`list_active_parser_infos`
  均在读取后回滚，不产生写入。

### 9.4 编排与 CLI

- `DocumentPreparer` 负责 M1+M2；`IngestWorkflow.plan` 负责 M3；`embed` 只处理
  `pending_embed` 且无待处理项时不构建客户端；`publish_document` 组合门禁：
  未变化 → `unchanged`（不调用 Embedding/不写库）；存在失败 → `embedding_failed`
  （不写库，退出码 1）；全成功 → `publish` 返回 `published` + `VersionPublication`。
- `runtime.py` 负责装配 `RuntimeIdentity`、`DocumentPreparer` 与 `IngestWorkflow`；
  `cli.py` 只调用用例并渲染输出，`_create_repository` 保留为测试注入点。

## 10. M6：离线检索评测（`domain.py` / `application/evaluation.py` / `eval/`）

### 10.1 数据集（`dataset.py`）

- `eval/golden.jsonl` 每行一个 `GoldenCase`，当前 36 条、`dataset_version=fitness-eval-v1`，
  配套语料在 `eval/corpus/`；`expected_chunk_ids`/`expected_section_ids` 由当前解析器、
  默认切片参数与 `fitness-tags-v2` 确定性生成，单测会复算校验。
- `eval/diverse/` 由 `generate.py` 确定性生成 11 份多格式语料与 41 条金标
  （`dataset_version=fitness-diverse-v1`），覆盖双栏 PDF、跨页表格、DOCX 合并单元格、
  长章节和多证据问题；`generated/` 不入库，金标 ID 与生成语料绑定，解析/切片变化后
  需重跑 `--write-golden` 并审查差异。
- `load_golden_cases` 忽略空行；缺失/不可读抛 `ParseFailedError`；空数据集、重复
  `case_id` 与契约错误抛 `ContractValidationError` 并附行号。

### 10.2 混合检索与融合（`repository/postgres.py` / `domain.py`）

- 向量路：`1 - (embedding <=> query)` 排序，支持 `metadata @> filters`；关键词路：
  `rag_search_tokens` 切分问题并构造 OR `tsquery`，按 `ts_rank` 排序；两路返回
  `SearchHit`。
- `reciprocal_rank_fusion` 按 `(source_uri, chunk_id)` 合并，两路各贡献
  `1/(k + rank)`（默认 `k=60`），同分按两路排名、来源与 `chunk_id` 确定性排序，
  保留各路线排名与原始分数。
- `EvalRunner` 每例取 `RAG_EVAL_CANDIDATE_LIMIT`（默认 20）候选，融合后取
  `RAG_EVAL_TOP_K`（默认 5）。

### 10.3 指标、报告与门禁（`application/evaluation.py` / `domain.py` / `eval/__init__.py`）

- 证据规则：命中期望 chunk 或 section 即覆盖对应期望键；单例 `Recall@K = 覆盖键数 /
  期望键总数`；`reciprocal_rank` 为首个相关命中排名倒数（无命中为 0）；聚合
  `recall_at_k`/`mrr`/分组指标为均值，延迟记录平均与最近秩法 p95。
- `EvalReport` 记录代码版本、数据集版本、解析器版本
  （`name@version/route(fallback)` 去重排序）、Embedding 模型/维度/向量版本、切片参数、
  Top-K/候选/RRF 参数、指标、分组、全部用例与 `bad_cases`（`Recall@K < 1`）。
- 纯规则 `domain.evaluate_gates` 负责阈值 + 基线判断（带 1e-12 容差）；
  `eval/__init__.py` 负责 `load_eval_report`（`ParseFailedError`/`ContractValidationError`）与
  `write_eval_report`（自动创建父目录）等文件 I/O。
- CLI `eval` 写出报告后若门禁失败：向 stderr 输出每条失败原因并以退出码 1 结束；
  `RerankClient` 契约保留但首版不启用重排。

## 11. 配置与 CLI 行为

### 11.1 配置（`config.py`）

- 所有配置以 `RAG_` 为前缀并读取本地 `.env`；不包含密钥默认值。
- Embedding 密钥通过 `SILICONFLOW_API_KEY`（优先）或 `RAG_EMBEDDING_API_KEY` 注入，
  类型为 `SecretStr`。
- 切片参数带范围校验：`chunk_max_tokens > 0`、`0 <= chunk_overlap_ratio < 1`；
  Embedding 批大小/并发 ≥1、超时 >0、重试次数 ≥0、退避基数 ≥0；评测阈值限定
  `[0, 1]`。完整默认值见 `.env.example`。

### 11.2 CLI 输出与退出码

- `ingest`：
  - 无模式选项：摘要 / `--json` ParsedDocument / `--chunks` ChunkDraft 列表；
  - `--dry-run`：DeltaPlan 摘要 / `--json` 完整计划，不向量化不写库；
  - `--embed`：Embedding 摘要 / `--json`，存在失败退出码 1；
  - `--publish`：发布摘要 / `--json`；`unchanged` 退出码 0，`embedding_failed` 退出码 1；
  - 所有 `RagPipelineError` 以 JSON 错误对象输出到 stderr 并返回退出码 1；模式冲突由
    Typer 返回退出码 2。
- `eval`：摘要 / `--json` EvalReport；写报告后评估阈值与基线；门禁失败退出码 1。
- `version`：输出版本号。

## 12. 测试策略与质量门

- 默认单测完全离线，不依赖外网、OCR 模型或真实数据库；夹具由
  `tests/fixture_builders.py` 确定性生成（PDF/DOCX 全覆盖）。
- M1：路由、探针、原生表格/跨页/合并单元格、DOCX 版式与合并单元格、OCR 排序/空页/
  页码/表格重建（`FakeOCREngine`、`FakeTableRecognizer`、`GeometryTableRecognizer` 等）；
  CLI 子进程验证 PDF `--json` 输出纯净。
- M2：章节树（跳级/深层/无标题/代码块/页码）、递归下切与硬切、块内重叠跨章节隔离、
  表格保护与拆行告警、上下文前缀、内容寻址 ID、标签词典与自定义词典。
- M3：canonical JSON、指纹各输入变化、增量分类、跨文档/重复 ID 拒绝、只读 Repository；
  CLI `--dry-run` 摘要与 JSON。
- M4：请求格式、响应契约、float32 归一化、重试分类与退避抖动、并发/批大小、死信内容、
  单批失败隔离、`--embed` 成功/失败/缺密钥/JSON。
- M5：fake DB 覆盖读取、首次发布、复制与停用、基线分区、幂等重放、autocommit 拒绝、
  写失败回滚、版本 ID 与迁移契约；CLI `--publish` 成功/失败/重复 no-op；真实
  PostgreSQL/pgvector 集成测试覆盖迁移、HNSW、`active_chunks`、并发、回滚与 CLI 端到端。
- M6：`FakeSearchRepository` 手算 RRF/Recall/MRR/分组/p95/Bad Case；数据集校验与语料
  切片 ID 复算；CLI 报告、缺密钥、阈值与基线门禁；`PostgresRepository` 检索 SQL 参数
  与行解析；真实集成测试覆盖 `eval` 端到端。
- 架构门：`tests/test_architecture.py` 检查领域核心/`application` 的依赖方向；
  `tests/test_domain_policies.py` 覆盖发布领域策略。
- 质量门：`uv run pytest`、`uv run ruff check .`、`uv run ruff format --check .`、
  `uv run mypy`。新增行为必须同时补测试与文档。

## 13. 维护规则

1. 新增模块、跨层依赖、契约或告警码时，同步更新本文档第 2、3 节与对应阶段小节。
2. 里程碑推进时更新第 2.1 节状态、`ROADMAP.md` 与 README 的阶段表。
3. 注释与 docstring 使用中文；标识符、契约字段与错误码保持英文；复杂算法（表格几何、
   PDF 跨页拼接、PostgreSQL 事务步骤）必须写明不变量与降级策略。
4. 新增可选重依赖必须懒加载，并给出 `details.install` 安装提示；不得阻塞离线测试。
5. 不提交受限全文、大体积二进制、密钥或缓存；优先使用确定性生成器与轻量替身。
6. 新代码必须从 `schema` / `fingerprints` / `domain` / `application` 导入，禁止在领域层或
   应用层引用具体适配器；`pipeline.py` 只用于兼容旧调用方。
