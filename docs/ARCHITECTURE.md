# RAG Pipeline 架构

> 状态：随开发持续演进。当前已完成 M0 契约基线、M1 分层解析、M2 层级切片、M3 增量 Diff、M4 批量 Embedding、M5 PostgreSQL/pgvector 原子发布（含真实集成测试与 CLI `--publish`）与 M6 离线检索评测（`EvalRunner`、CLI `eval`、金标数据集与门禁）。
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
├── config.py            # RAG_ 设置（Embedding 地址/密钥/批处理参数、切片参数与 tokenizer）
├── fingerprints.py      # doc_hash / chunk_hash 与 Embedding/Chunking 身份
├── cli.py               # Typer 命令入口（ingest 解析+切片+dry-run/--embed/--publish，eval 评测报告）
├── parsers/             # M1：读取文件、探针路由与分层解析
│   ├── common.py        # 文本规范化、来源解析、分页组装、表格渲染与 OCR 回退包装
│   ├── loading.py       # 本地文件 -> Doc
│   ├── markdown.py      # Markdown（含 Frontmatter）/纯文本原生解析
│   ├── pdf.py           # PDF 轻量探针 + PyMuPDF 原生解析（含表格还原）
│   ├── pdf_support.py   # PDF 打开、元数据与标题共享辅助
│   ├── ocr.py           # RapidOCR 扫描 PDF 轻量解析（含表格重建）
│   ├── docx.py          # DOCX 轻量探针 + python-docx 原生解析
│   └── routing.py       # 扩展名/媒体类型路由入口 FileParser
├── chunkers/            # M2：章节树、层级切片与健身标签
│   ├── sections.py      # ATX 标题 -> SectionNode 树与页码区间
│   ├── chunker.py       # 递归下切、块内重叠、表格保护、上下文前缀与指纹
│   ├── tags.py          # 从版本化 JSON 词典提取器械/肌群/伤病/动作/训练类型/人群标签
│   ├── data/fitness-tags.json # 标签词典（version + categories）
│   └── tokens.py        # TokenCounter：启发式估算 / 本地 tokenizer
├── strategies/          # Parser/Chunker/MetadataExtractor/TokenCounter Protocol
├── pipeline/            # 编排层：DeltaPlanner、EmbeddingBatcher 与 M5 IngestPipeline
│   ├── delta.py         # 当前文档生效版本只读比对与 DeltaPlan
│   ├── embedding.py     # 批量并发、重试、死信、向量契约与 ReadyChunk 产出
│   └── ingest.py        # 版本 ID、发布组装、当前版本判定与最小摄取编排
├── clients/             # 外部服务边界与硅基流动实现
│   ├── base.py          # EmbeddingClient / RerankClient Protocol
│   ├── http.py          # HttpTransport Protocol 与零依赖 urllib 实现
│   ├── siliconflow.py   # /v1/embeddings 文本请求、响应模型/维度校验
│   ├── vectors.py       # 有限数值校验与 float32 归一化
│   └── errors.py        # 可重试/契约错误分类
├── eval/                # M6 离线检索评测
│   ├── dataset.py       # Golden Dataset JSONL 加载与契约校验
│   ├── retrieval.py     # RRF 融合与阶段排名保留
│   └── runner.py        # EvalRunner：问题向量化、混合检索与指标/Bad Case
└── repository/          # 持久化与只读检索边界
    ├── base.py          # Repository / SearchRepository Protocol
    └── postgres.py      # M5 原子发布 + M6 active_chunks 混合检索/解析器身份查询

tests/
├── fixture_builders.py  # 确定性生成 PDF/DOCX 测试夹具
├── fakes.py             # 解析器测试替身
└── fixtures/            # 轻量文本夹具

docs/
└── ARCHITECTURE.md      # 本文档

eval/
├── golden.jsonl         # 36 条金标检索用例（GoldenCase JSONL）
├── corpus/              # 金标配套 Markdown 语料
├── golden.example.jsonl # 行格式示例
└── README.md            # 评测口径与运行说明

migrations/
├── 0001_m5_repository.sql     # M5 PostgreSQL/pgvector 表与索引
├── 0002_active_chunks_view.sql # 在线只读的当前生效切片视图
└── 0003_cjk_keyword_search.sql # 中文二元分词函数与 search_vector 重建
```

依赖方向：`parsers -> schema/errors/strategies`（解析器共享辅助在 `parsers/common.py`）；
`chunkers -> fingerprints/schema/strategies/errors`；`pipeline -> fingerprints/repository/schema`；
`eval -> clients/schema/repository(base)/fingerprints/errors`；
`repository` 只依赖 `schema`/`errors` 契约，不得反向依赖 CLI 或外部驱动细节；
`psycopg` 作为可选驱动在建立连接时延迟导入。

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
                        │
                        ▼
           HierarchicalChunker.chunk_document
     ┌──────────────────┴──────────────────┐
     ▼                                     ▼
 ParsedDocument（填充 sections）      ChunkDraft[]（raw/prefix/embedding/metadata/hash）
                        │                                     │
                        └──────────────────┬──────────────────┘
                                           ▼
                                  DeltaPlanner
                   （doc_hash/chunk_hash 对比当前文档生效版本）
                                           │
                                           ▼
                 DeltaPlan（unchanged / pending_embed / obsolete_ids）
                        │
                        ▼（仅 pending_embed）
                EmbeddingBatcher
      ┌─────────────────┴─────────────────┐
      ▼                                   ▼
 ReadyChunk[]                        failures -> dead_letter.jsonl
（float32 + 模型/维度契约）        （无原文、无密钥）
```

M5 的 `IngestPipeline` 与 `PostgresRepository.publish_version` 在此之上执行单事务版本
发布，CLI `--publish` 已完成端到端接线。

M6 评测数据流独立于摄取链路：

```text
GoldenCase JSONL ──► EvalRunner ──► embed_questions（与摄取一致的 Embedding 配置）
                             │
                             ▼ 每个问题
                    SearchRepository
          ┌──────────┴──────────┐
          ▼                     ▼
 vector_search            keyword_search
 (active_chunks 余弦)     (active_chunks tsvector)
          └──────────┬──────────┘
                     ▼
              RRF 融合 Top-K
                     │
                     ▼
   Recall@K / MRR / 分组指标 / Bad Case / EvalReport
```

## 4. M1 分层解析设计

### 4.1 格式路由

- `FileParser` 先按 `source_uri` 扩展名判断（`.md/.markdown/.txt/.pdf/.docx`）。
- 无扩展名时才回退 `media_type`；已知扩展名与 `media_type` 冲突时以扩展名为准。
- 不支持的扩展名或媒体类型显式抛出 `UnsupportedInputError`，不做静默降级。
- DOCX 只进入 DOCX 解析分支，禁止误走 PDF 解析。
- CLI `rag-pipeline ingest <单个文件> [--json] [--chunks] [--dry-run] [--embed] [--publish]` 走
  `load_doc -> FileParser -> HierarchicalChunker.chunk_document`，输出解析/切片摘要、
  含 `sections` 的完整 `ParsedDocument` JSON、`ChunkDraft` JSON 列表、只读 `DeltaPlan`，
  或调用 `--embed` 输出 Embedding 结果，或用 `--publish` 完成向量化与 PostgreSQL 原子发布；
  PDF 表格探测会屏蔽 PyMuPDF 首次调用写入 stdout 的提示，保证 `--json` 的 stdout 只包含
  JSON。`eval` 子命令读取 Golden Dataset，调用 `active_chunks` 混合检索并输出摘要与
  `EvalReport`；另有 `version` 子命令输出版本号。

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
    或表格探测失败 → 仍走 PyMuPDF 原生提取；表格结构会被还原为 Markdown 管道表
    （见下），并记录 `complex_table` 或 `table_probe_failed` 版式提示，措辞说明
    “已还原但为近似”。表格探测失败的具体页面还会追加 `pdf_table_probe_failed` 告警。
  - 否则走 PyMuPDF 原生提取。
- 原生表格还原：
  - 对每页调用 `page.find_tables()`，逐格提取行列文本后交给与 DOCX 共享的
    `render_markdown_table` 统一渲染；因此三端表格格式一致
    （首行为表头、`| --- |` 分隔、单元格内换行转 `<br>`、`|` 转义）。调用
    `find_tables()` 时通过 `_find_tables()` 重定向 stdout，屏蔽 PyMuPDF 首次探测提示。
  - 表格覆盖的文本行按文本行 bbox 与表格区域的重叠比例
    （`TABLE_TEXT_OVERLAP_RATIO=0.5`）从纯文本中移除，表格与正文块按 bbox 顶部/左侧
    位置统一排序；未被成功还原的表格区域保留原文本，不做静默删除。
  - 相邻页“页尾延续 + 页首延续 + 列数一致”的表格会拼成一张表：续页重复表头只保留一份，
    续页无其它内容时把起始页的 `PageMapping.page_end` 扩展到续页，保持页码可追溯。
  - 合并单元格：逐格提取中覆盖位置为 `None`，内容保留在锚点单元格、被合并的列留空，
    并记录 `pdf_table_merged_cells` 告警说明近似方式。
  - 单行或单列的“表格”多为版面误判，不参与结构还原。
- 探针结果写入 `parser_info.metadata["probe"]`，表格统计写入
  `parser_info.metadata["tables"]`（`count`、`merged_cells`、`cross_page_stitched`）；
  走 RapidOCR 时会写入 `parser_info.fallback_reason` 并追加 `parser_fallback` 告警，
  最终 `parser_info.route` 为实际使用的 `ocr`。
- 原生解析按页拼接规范化文本，为每个非空页生成 `PageMapping`（`[markdown_start,
  markdown_end)` 半开区间），并保留 PDF 元数据与 `page_count`。
- PDF 标题优先级：调用方 `Doc.title` > PDF 元数据 `title` > 首个非空文本行（最多 120
  字符）> 文件名主干；OCR 路径复用同一标题解析规则。

### 4.4 DOCX 轻量探针（`probe_docx`）

- 轻量检查正文 XML 结构：文本框、正文图片/浮动图形、嵌入对象/altChunk、嵌套表格、
  合并单元格、多栏版式。
- 命中任一复杂特征即记录 `complexity_reasons`，仍使用 python-docx 原生提取，并追加
  `docx_layout_approximation` 告警；页眉/页脚中的图片不算正文复杂版式。
- 简单 DOCX 原生提取保留标题层级（`Title`/`标题` 转为一级标题，`Heading N`/`标题 N`
  转为对应 `#` 前缀）、段落与 Markdown 表格；保留核心属性元数据（作者、主题、关键词、
  时间等）。
- 合并单元格按底层 `<w:tc>` 去重：锚点单元格保留文本，横向/纵向覆盖位置输出空单元格，
  避免重复表头文本；仍会因 `merged_cells` 记录版式近似告警。
- DOCX 标题优先级：调用方 `Doc.title` > 核心属性 `title` > 首个标题 > 首个段落首行
  （最多 120 字符）> 文件名主干。

### 4.5 RapidOCR 轻量 OCR

- RapidOCR 通过 `pyproject.toml` 的可选 extra `ocr` 声明（`rapidocr` +
  `onnxruntime`）；仅在 PDF 路由命中 `ocr` 时懒加载。未安装时抛出
  `UnsupportedInputError`，并在 `details.install` 给出 `uv sync --extra ocr`。
- 使用 PyMuPDF 将每页按 2 倍缩放（144 DPI）渲染为 PNG，再交给 RapidOCR；
  安装包自带轻量 ONNX 模型，安装完成后 OCR 运行时不依赖外网。
- OCR 结果按视觉行从上到下、同行从左到右排序，并根据行间空白恢复段落；
  每页生成 `PageMapping`，保留 `ocr_empty_page` 告警，最终输出仍为
  `ParsedDocument`，与原生路径共享同一契约。
- 扫描件表格重建分两步：几何定位 + 结构还原。
  - 定位：连续且列布局稳定的多列文本行（≥`OCR_TABLE_MIN_ROWS=3` 行、≥2 列且
    ≤`OCR_TABLE_MAX_COLS=20` 列，行间空隙不超过行高的
    `OCR_TABLE_ROW_GAP_RATIO=1.5` 倍，且每列被至少两行复用）才视为表格候选，避免把
    单列正文或偶发并排文本误判为表格。
  - 结构：优先调用 `RapidTableRecognizer`（可选 extra `ocr-table`，首次命中候选表格
    才导入 `rapid_table` 并加载模型）；模型返回的 HTML 用标准库 `html.parser`
    转成行列文本。PNG 解码依赖 `numpy` 与 `cv2`（随 `ocr` extra 安装）。
  - 退化：模型缺失、推理异常或结果不可解析（不足 3 行）时，用
    `GeometryTableRecognizer` 按文本框左边界聚类列、按行聚类行重建管道表，并记录
    `ocr_table_geometry_fallback` 告警；若显式选择几何识别器则不记退化告警。若连几何
    重建也无法产出表格，原始文本行原样保留，不静默删内容。
  - 表格与正文共用 `render_markdown_table`，因此与 DOCX/PDF 原生路径输出格式一致；
    表格行不计入 `line_count`，表格数量与重建方式写入
    `parser_info.metadata["table_count"]` 与 `["table_recognizer"]`（多页混合时为
    `+` 连接的去重值，无表格时为 `none`）；同时记录 `engine`、`render_scale`、
    `line_count`、`empty_pages`、`page_count`，经 `PDFParser` 回退时还会补齐 `probe`。

## 5. M2 层级切片与打标（`chunkers/`）

### 5.1 章节树（`build_sections`）

- 按 ATX 标题（`#`–`######`）构建 `SectionNode` 树，跳过围栏代码块中的伪标题；始终生成
  level 0 的根节点承载标题前正文，无标题文档只有该根节点。
- 跳级标题（如 H1 直接到 H3）挂到最近的更浅层级节点，深层标题按实际层级保留；
  `SectionNode.content` 只存本节点直属正文，不含子章节，标题路径由父链推导。
- `section_id` 由 `source_uri/父节点/标题/同名兄弟序号` 哈希生成，插入不同标题章节不会
  改变已有节点 ID；`order` 为文档顺序；页码区间由 `PageMapping` 与节点字符区间求交得到。

### 5.2 切片算法（`HierarchicalChunker`）

- 以 `Section` 为单位切片；`chunk_document` 在 `sections` 为空时先构建章节树，返回
  `ChunkOutcome(document, chunks)`，并把表格拆分告警追加到 `document.warnings`；
  `chunk` 满足 `Chunker` Protocol，直接返回切片列表。
- 超长 Section 按「段落 → 句子 → 按 Token 预算硬切」递归下切；相邻文本块携带上一块尾部
  作为重叠（默认 `max_tokens=500`、`overlap_ratio=0.15`，仅同一 Section 内连续文本块
  之间生效，跨 Section 与表格边界不重叠）。`embedding_text`（含前缀）整体不超过
  `max_tokens`。
- Markdown 管道表（含 `|---|` 分隔行）整表独立成块且不与相邻文本重叠；整表超过上限时
  按行切分并在每块重复表头，追加 `chunk_table_split` 告警，不静默截断。
- `context_prefix` 为 `[文档标题 > H1 > H2]`，相邻重复标题只保留一次；
  `embedding_text = context_prefix + "\n" + raw_content`，`raw_content` 为不含前缀的正文。
- `chunk_id = chk-<sha256(source_uri, section_id, raw_content, occurrence)[:16]>`，
  同内容重复时用 occurrence 消歧，保证内容寻址且与全局顺序无关；
  `chunk_hash` 由 `embedding_text`、规范化 `metadata` 与 `embedding_signature` 共同计算
  （见第 6.1 节），因此 Embedding 模型、维度或向量版本变化会使同 ID 切片失效。
- `metadata` 顶层携带 small-to-big 所需的结构字段：`chunk_index`（Section 内序号）、
  `token_count`（`embedding_text` 的 Token 数）、`is_standalone`（表格块为 true）；
  拆分表格额外带 `table_split=true`；领域标签由提取器收拢在 `metadata.tags` 下合并。
- Token 计数通过 `TokenCounter` Protocol 注入：默认 `HeuristicTokenCounter`（CJK 字符
  1 Token、英文词每 3 字符 1 Token、符号 1 Token，确定性离线估算）；配置
  `RAG_TOKENIZER_PATH` 指向本地 `tokenizer.json`（如 bge-m3）时改用
  `TokenizerCounter`（可选 extra `tokenizer`，未安装报 `UnsupportedInputError`）。

### 5.3 领域标签（`FitnessTagExtractor`）

- 词典外置在 `chunkers/data/fitness-tags.json`（`version` + `categories`），覆盖六类：
  `equipment`（器械）、`muscle_groups`（肌群）、`contraindications`（伤病禁忌）、
  `movements`（动作）、`training_types`（训练类型）、`populations`（适用人群）；
  中文按子串、英文按词边界忽略大小写并兼容复数，包含常见中文简称（如肩痛、膝痛、
  网球肘）。命中后统一写入 `metadata.tags`（含规范标签列表与 `dictionary_version`，
  当前 `fitness-tags-v2`），与顶层结构字段隔离，全部为 JSON 安全值。
  `FitnessTagExtractor` 支持传入自定义词典路径，改词典时同步升级 `version` 以便通过
  `chunk_hash` 触发重算。

## 6. M3 幂等与增量 Diff（`fingerprints.py` / `pipeline/delta.py`）

### 6.1 指纹组成

- 所有指纹先按 key 排序、无多余空白的 canonical JSON 序列化，再计算 SHA-256；禁止
  `NaN`/`Infinity` 进入载荷。
- `doc_hash` 覆盖 `normalized_markdown`、`parser_signature`、`chunk_params` 与
  `schema_version`。`parser_signature` 只取 `ParserInfo.name/version/route/fallback_reason`，
  不把随文档变化的 probe 统计或告警写入解析器身份；`chunk_params` 覆盖 `max_tokens`、
  `overlap_ratio` 和 tokenizer 身份。启发式 counter 固定为 `heuristic-v1`，本地 tokenizer
  使用文件内容 SHA-256，自定义 counter 使用类身份。
- `chunk_hash` 覆盖 `embedding_text`、`metadata` 和 `embedding_signature`
  （`model_name`、`dimension`、`vector_version`）。`chunk_id` 仍由来源、Section、原始内容
  与 occurrence 决定，不包含 Embedding 配置；模型或维度变化时 ID 保持稳定、hash 变化，
  因而进入 `pending_embed` 而不是被误判为未变化。
- `EmbeddingSignature` 与 `ChunkingSignature` 是不可变值对象；CLI 使用
  `RAG_EMBEDDING_MODEL_NAME`、`RAG_EMBEDDING_DIMENSION`、`RAG_EMBEDDING_VECTOR_VERSION`
  和 TokenCounter 身份构造同一份指纹配置。

### 6.2 `DeltaPlanner`

- `DeltaPlanner.plan()` 只通过 `Repository.get_active_version(source_uri)` 读取当前逻辑文档
  的生效版本，不调用 `publish_version`；测试使用记录型 Repository 证明规划阶段零写入。
- `plan_against()` 接受显式 `ActiveVersion | None`，校验本次切片 ID 唯一、每个
  `chunk_hash` 与当前 `embedding_signature` 匹配、生效版本属于同一 `source_uri`，防止
  跨文档错误淘汰。
- 分类规则：ID 与 hash 都命中为 `unchanged`；新增或同 ID 但 hash 变化为
  `pending_embed`；只在当前文档生效版本中存在而本次不存在的 ID 为 `obsolete_ids`。
  校验失败统一抛出 `ContractValidationError`。
- 计划只记录 `base_version_id` 与 `doc_hash`，`target_version_id` 留给后续发布阶段生成；
  `obsolete_ids` 仅作为计划输出，真正删除或失效切换必须等新向量成功后在 M5 事务内完成。

### 6.3 CLI `--dry-run` 边界

- `ingest --dry-run` 解析、切片并输出 `DeltaPlan` 摘要；配合 `--json` 输出完整计划 JSON，
  不调用 Embedding 或写仓库，且与 `--chunks` 互斥。
- CLI 通过 `PostgresRepository.get_active_version` 读取真实生效版本：首次导入全部进入
  `pending_embed`，重复导入命中 `unchanged`，删除章节进入 `obsolete_ids`。真正的淘汰与
  版本切换由 `--publish` 在向量化成功后的事务内完成；Embedding 失败时原生效版本不变。

## 7. M4 批量向量化与契约护栏（`clients/` / `pipeline/embedding.py`）

### 7.1 硅基流动文本 Embedding 客户端

- 默认端点为 `https://api.siliconflow.cn/v1/embeddings`，默认模型
  `BAAI/bge-m3`、维度 `1024`；全部可通过 `RAG_EMBEDDING_API_BASE_URL`、
  `RAG_EMBEDDING_MODEL_NAME`、`RAG_EMBEDDING_DIMENSION` 覆盖。流水线发送的是
  `input: [text, ...]` 文本切片，不使用图片多模态样例中的 `{"image": ...}` 结构。
- API Key 优先从 `SILICONFLOW_API_KEY` 读取，兼容 `RAG_EMBEDDING_API_KEY`；Settings
  使用 `SecretStr`，错误、日志、死信和 CLI 输出都不回显密钥。密钥环境配置不进入仓库。
- 请求使用标准 `Authorization: Bearer ...` 与 `Content-Type: application/json`；
  不新增 HTTP 第三方依赖，`UrllibHttpTransport` 通过可注入的 `HttpTransport` Protocol
  与测试 Mock Transport 隔离。
- 客户端只校验响应信封：`model` 等于配置；`data` 数量等于请求数量；每个 `index` 唯一、
  在范围内且 `embedding` 是数组，并按 `index` 恢复请求顺序。向量长度、有限数值与
  float32 归一化由管道层的 `EmbeddingBatcher` 统一负责，避免传输层与编排层重复校验。
  任何契约失败都标记为不可重试的 `contract_error`，不截断、不补零、不静默降级。

### 7.2 `EmbeddingBatcher`

- 只接收 `DeltaPlan.pending_embed`；按 `RAG_EMBEDDING_BATCH_SIZE`（默认 32）切批，
  用 `ThreadPoolExecutor` 限制最大并发（默认 3），保持输出切片顺序与输入一致。
- 仅对 429、5xx、超时/网络传输错误重试；4xx 参数/鉴权错误与响应契约错误不重试。
  默认最多重试 3 次，退避基数为 1 秒，按 1s→2s→4s 指数增长并加入 20% 正向抖动。
- 重试耗尽或不可重试失败时，该批次每个切片写入 `dead_letter.jsonl`（可由
  `RAG_EMBEDDING_DEAD_LETTER_PATH` 调整），字段包括 `source_uri`、`chunk_id`、
  `chunk_hash`、`attempts`、`error_type`、`message`、`retryable` 与 `details`；不含
  `embedding_text`、`raw_content` 或任何密钥。其他批次继续执行，结果以
  `EmbeddingBatchResult.complete == False` 标记，为 M5 的文档整体发布门禁提供依据。
- 成功切片产出 `ReadyChunk`：`draft` 与 `EmbeddingRecord` 的 `chunk_id`/`chunk_hash`
  必须一致，向量符合配置模型和维度。

### 7.3 CLI 与配置

- `ingest --dry-run`、`--embed` 与 `--publish` 都会先从 PostgreSQL 读取
  `docs.active_version_id` 对应的真实生效版本，再生成 `DeltaPlan`；无基线时全部切片
  进入 `pending_embed`，重复文档则进入 `unchanged`，删除章节进入 `obsolete_ids`。
- `--embed` 只对 `pending_embed` 调用 API，输出完成/失败计数，不写数据库；没有待处理
  切片时不检查密钥、不发起网络请求。`--embed --json` 输出包含 `ready_chunks` 与
  `failures` 的结构化结果。
- `--publish` 组合规划、Embedding 与发布：Embedding 全成功后才构造确定性版本 ID 并
  调用 `IngestPipeline.publish`；失败时不写库并返回非零退出码。目标文档已与当前生效
  版本一致时不调用 API、不创建冗余版本；`--publish --json` 输出 status、版本 ID 与计数。
- `--dry-run`、`--embed`、`--publish` 与 `--chunks` 按 CLI help 规则互斥。缺少 API Key
  且确实存在待向量化切片时返回结构化 `validation_failed` 错误。
- `.env.example` 提供非敏感默认配置；真实 `SILICONFLOW_API_KEY` 只放用户环境或未提交
  `.env`。本机已验证 `BAAI/bge-m3` 返回 1024 维、2 切片真实调用零失败。

## 8. M5 PostgreSQL 持久化与原子发布

### 8.1 迁移与存储模型

- `migrations/0001_m5_repository.sql` 创建 `docs`、`doc_versions`、`sections` 与 `chunks`：
  `docs.active_version_id` 指向生效版本；`doc_versions` 保存文档快照、解析器信息、版本
  状态与 `doc_hash`；`sections` 保留层级、顺序、内容、页码和 metadata；`chunks` 保留
  `chunk_hash`、Embedding 文本、metadata、`vector(1024)`、模型/维度与 `is_active`。
- 迁移使用外键、`docs_active_version_fkey`、`doc_versions_one_active_idx` 和版本内主键
  保证引用完整性与单一生效版本；`chunks` 的 `search_vector` 为生成式 `tsvector`，
  文本先经 `rag_search_tokens` 做 CJK 二元切分并保留 ASCII 词元，再交给 `simple`
  配置建 GIN 索引；向量使用 HNSW 余弦索引。迁移要求 PostgreSQL 16 已安装 `pgvector`
  扩展，`vector(1024)` 是当前版本化边界。
- `migrations/0002_active_chunks_view.sql` 创建 `active_chunks` 只读视图：通过
  `docs.active_version_id` 与 `is_active` 过滤当前生效切片，向 Go 检索服务暴露
  `version_id`、`chunk_id`、正文/上下文、`metadata`、`embedding`、`search_vector` 与
  Section 信息。`0003_cjk_keyword_search.sql` 重建 `search_vector` 并同步重建该视图；
  集成测试通过该视图执行 pgvector 余弦查询并断言最新版本、标签与全文列。
- 旧版本物理保留，不执行破坏性删除；发布时旧版本标记为 `superseded`、旧版本切片
  `is_active=false`，`obsolete_ids` 不复制到新版本，从而自然退出在线读取集合。

### 8.2 事务边界与并发

- `PostgresRepository.publish_version` 使用 `autocommit=False` 的单连接事务：先获取按
  `source_uri` 哈希的 `pg_advisory_xact_lock`，再锁定 `docs` 行并校验
  `base_version_id` 与当前生效版本一致；不一致抛 `VersionConflictError`，禁止覆盖其他
  并发发布的结果。
- 发布前校验 `ready_chunks + unchanged_ids + obsolete_ids` 完整覆盖基线切片集合；
  `unchanged_ids` 从旧版本复制并在复制后停用旧版本切片。事务内依次写入版本、sections、
  ready chunks、复制未变化切片、更新 `docs.active_version_id`；任一步失败回滚全部写入，
  旧版本在事务提交前始终可读。
- 同一 `version_id` 且 `doc_hash`/切片身份完全一致的重放是幂等 no-op；相同 version_id
  但内容不一致或 version_id 被历史版本占用则拒绝。`get_active_version` 只读返回
  `ActiveVersion`，供 `DeltaPlanner` 使用，不触发写入。
- `pipeline/ingest.py` 基于来源、`doc_hash`、基线版本、切片集合生成确定性 `ver-<sha256>`
  版本 ID；`build_version_publication` 校验 `ready_chunks` 与 `pending_embed` 一一对应。
  CLI 在 `active_version` 与当前文档/切片完全一致时直接返回 unchanged，避免重复
  Embedding 与无效版本写入。
- `psycopg` 属于可选 extra `postgres`，默认测试仍可用 fake DB 在离线环境覆盖事务顺序、
  回滚、并发冲突和幂等行为。

### 8.3 验收与边界

- `tests/test_postgres_integration.py` 在 `RAG_TEST_DATABASE_URL` 指向的 PostgreSQL 16 +
  pgvector 上动态创建并清理临时 schema，逐条执行正式迁移，覆盖 `vector(1024)`、HNSW、
  `active_chunks` 读取、发布/幂等/淘汰/回滚、两个并发发布只允许一个基线写入，以及
  CLI `--publish` 端到端发布。默认测试不依赖真实数据库。
- 单文档版本原子切换是当前边界；跨文档 `kb_version` 批次发布仍按路线图延后。在线 Go
  服务通过 `active_chunks` 读取当前生效内容，不直接拼接 `docs`/`chunks`。

## 9. M6 离线检索评测（`eval/` / CLI `eval`）

### 9.1 金标数据集

- `eval/golden.jsonl` 每行一个 `GoldenCase`，当前 36 条、`dataset_version=fitness-eval-v1`，
  配套语料位于 `eval/corpus/`（四份 Markdown）；`expected_chunk_ids` 与
  `expected_section_ids` 由当前解析器、默认切片参数和标签词典确定性生成，单测会复算
  语料切片 ID 并校验过滤条件。
- `GoldenCase` 在 `0.1.0` 契约上新增可选 `tags`（报告标签分组）与 `question_type`
  （报告题型分组）；`metadata_filters` 按切片 `metadata` 的 JSONB 包含语义过滤。
- `load_golden_cases` 忽略空行，缺失/不可读抛 `ParseFailedError`，契约错误、重复
  `case_id` 与空数据集抛 `ContractValidationError` 并附带行号。

### 9.2 混合检索与 RRF 融合

- `SearchRepository` 只读边界声明 `vector_search`、`keyword_search` 与
  `list_active_parser_infos`；`PostgresRepository` 直接查询 `active_chunks` 视图：
  向量路按 `1 - (embedding <=> query)` 排序，关键词路用 `rag_search_tokens` 将问题
  切成去重后的 CJK 二元/ASCII 词元，构造 OR `tsquery` 并按
  `ts_rank(search_vector, query)` 排序，两路都支持 `metadata @> filters` 过滤并返回
  `SearchHit`（含 `score`）。
- `reciprocal_rank_fusion` 按 `(source_uri, chunk_id)` 去重合并，两路贡献
  `1/(k + rank)`，默认 `k=60`；同分按两路排名、来源与 chunk_id 确定性排序，并保留每路
  原始分数与排名供 Bad Case 定位检索阶段。`EvalRunner` 每例先取
  `RAG_EVAL_CANDIDATE_LIMIT`（默认 20）候选，融合后截取 `RAG_EVAL_TOP_K`（默认 5）。

### 9.3 指标、报告与门禁

- 证据覆盖规则：命中 `expected_chunk_ids` 或 `expected_section_ids` 即覆盖对应期望键；
  单例 `Recall@K` 为覆盖键数 / 期望键总数，首个相关命中的排名倒数为 `reciprocal_rank`；
  聚合 `recall_at_k`、`mrr` 与各分组指标（`tag:<tag>`、`type:<question_type>`）均为
  用例均值，耗时记录平均与最近秩法 p95。
- `EvalReport` 记录代码版本、数据集版本、解析器版本
  （`name@version/route(fallback)` 去重排序）、Embedding 模型/维度/向量版本、切片参数、
  Top-K/候选/RRF 参数、指标、分组、全部用例与 `bad_cases`（`Recall@K < 1`）。每个
  `EvalHit` 包含 `vector_rank/vector_score`、`keyword_rank/keyword_score`、`fused_score`、
  `relevant` 与内容摘要。
- CLI `eval` 用 `RAG_EMBEDDING_*` 配置批量向量化问题，默认把报告写入
  `RAG_EVAL_REPORT_PATH`（`eval/report.json`）；`--json` 向 stdout 输出纯 JSON。
  `--min-recall`、`--min-mrr`、`--baseline`（并支持 `RAG_EVAL_MIN_RECALL`、
  `RAG_EVAL_MIN_MRR`）任一不满足时仍写出报告，但向 stderr 输出门禁失败并以退出码 1
  结束；基线读取失败抛 `ParseFailedError`/`ContractValidationError`。`RerankClient`
  契约保留但首版评测不启用重排。

## 10. 契约与输出约定

- 所有解析器返回同一 `ParsedDocument` 契约；`ContractModel` 固定 `schema_version`
  为 `0.1.0`，并采用不可变、严格校验、JSON 安全的模型配置。
- 当前 `schema.py` 契约包括：`Doc`、`PageMapping`、`ParserInfo`、`ParseWarning`、
  `SectionNode`、`ParsedDocument`、`ChunkDraft`、`ChunkIdentity`、
  `DocumentVersionScope`、`DeltaPlan`、`EmbeddingRecord`、`ReadyChunk`、
  `ActiveVersion`、`VersionPublication`、`GoldenCase`、`SearchHit`、`EvalHit`、
  `EvalCaseResult`、`EvalGroupMetrics`、`EvalReport`。
- `Doc.raw_content` 在 Python 中为 `bytes`，JSON 序列化时转为 base64；`ParsedDocument`
  校验 `SectionNode` ID 唯一、父节点存在且层级无环；`PageMapping` 校验起止区间。
- 解析层只负责填充 `normalized_markdown`、`page_mappings`、`parser_info`、`warnings`
  与 `metadata`；`sections` 章节树由 M2 `chunkers/` 统一构建，解析器不伪造空壳节点。
- 解析错误统一使用 `ParseFailedError`（损坏/不可读/格式错误）或
  `UnsupportedInputError`（不支持格式或缺少可选依赖），不吞掉错误或静默截断内容；
  契约校验失败使用 `ContractValidationError`（包括切片 ID 重复、`chunk_hash` 与当前
  Embedding 配置不匹配、生效版本跨文档）；持久化异常使用 `RepositoryError`，发布基线
  被并发改写使用 `VersionConflictError`，可重试依赖失败使用 `RetryableFailureError`。
- 当前解析告警码：
  - PDF 探针：`complex_table`、`table_probe_failed`；OCR 回退包装：`parser_fallback`。
  - PDF 原生：`pdf_table_probe_failed`、`pdf_table_merged_cells`。
  - OCR：`ocr_empty_page`、`ocr_table_geometry_fallback`。
  - DOCX：`docx_layout_approximation`。
- 切片告警码：`chunk_table_split`（超长表格按行切分并重复表头）。
- 解析器信息元数据：Markdown 记录 `has_frontmatter`；DOCX 记录 `probe`
  （`complexity_reasons`、`paragraph_count`、`table_count`）；PDF 原生记录 `probe`
  与 `tables`（`count`、`merged_cells`、`cross_page_stitched`）；OCR 记录
  `engine`、`render_scale`、`line_count`、`table_count`、`table_recognizer`、
  `empty_pages`、`page_count`（经 `PDFParser` 时附带 `probe`）。
- 所有 `metadata` 必须是 JSON 安全值；禁止把驱动对象、Path 或二进制内容写入契约。

## 11. 测试与真实数据

- 离线单测不依赖外网、OCR 模型或真实数据库；PDF/DOCX 夹具由
  `tests/fixture_builders.py` 确定性生成，覆盖简单 PDF、空白封面、扫描 PDF、跨页复杂
  表格 PDF、普通表格 PDF、合并单元格表格 PDF、简单 DOCX、合并单元格 DOCX、内嵌图片 DOCX。
- PDF 表格还原测试断言表格内容本身（单元格文本、行列数、分隔行数量、页码区间），
  而不只断言告警存在；CLI 通过子进程验证 PDF `--json` 输出为纯 JSON（不受 PyMuPDF
  首次提示污染）。DOCX 合并单元格测试断言锚点保留内容、覆盖位置为空且不重复。
- OCR 路径通过注入 `engine_factory`、`FakeOCREngine` 与 `FakeOCRPDFParser` 验证排序、
  空页告警、页码映射和缺失依赖；表格重建通过 `FakeTableRecognizer`（模型路径）、
  `FailingTableRecognizer`（退化路径）、`FakeTableEngine`（HTML 解析）与
  `GeometryTableRecognizer`（几何重建）覆盖，真实 OCR/RapidTable 仅作为可选 smoke test。
- M2 切片测试使用 `CharCounter` 精确控制预算，覆盖章节树（跳级/深层/无标题/代码块/页码
  映射）、递归下切、块内重叠与跨章节隔离、硬切兜底、表格整表保护与超长表格按行拆分
  （表头重复与 `chunk_table_split` 告警）、上下文前缀去重、内容寻址 ID 与标签提取。
- M3 测试覆盖 canonical JSON、Embedding/Chunking 身份、文档与切片指纹各输入变化，以及
  `DeltaPlanner` 的无基线、全量复用、单段变更、章节删除、同 ID 改 metadata、模型/维度/
  向量版本失效、跨文档拒绝、重复 ID 拒绝和只读 Repository；CLI 测试覆盖摘要与 JSON
  `--dry-run`。
- M4 测试通过 Mock Transport 覆盖硅基流动请求格式、模型/数量/index/维度/NaN 契约、
  float32 归一化、429/5xx/传输重试分类、并发上限、批大小、指数退避与抖动、死信内容、
  非重试错误、单批失败不阻断其他批次、可控 Retry 模拟、CLI `--embed` 成功/失败/缺密钥/
  JSON 输出；真实硅基流动 smoke 仅作为人工执行，不进入默认单测。
- M5 离线测试通过 fake DB 连接覆盖 `get_active_version`、初始发布、旧版本复制与停用、
  基线分区校验、幂等重放、autocommit 拒绝、写失败回滚、版本 ID 确定性与迁移契约；
  CLI 测试覆盖 `--dry-run` 真实基线、`--embed` 不写库、`--publish` 成功/失败/重复
  no-op。真实 PostgreSQL/pgvector 集成测试覆盖正式迁移、HNSW、`active_chunks` 视图、
  并发发布、外键失败回滚与 CLI 端到端发布。
- M6 测试使用 `FakeSearchRepository` 与 fake HTTP Transport 手算覆盖 RRF 排序/截断、
  Recall@K 部分证据、MRR、分组指标、p95 耗时、Bad Case、向量契约错误、数据集行校验与
  重复 `case_id`；`test_eval_dataset.py` 复算 `eval/corpus/` 切片 ID 与标签过滤条件；
  CLI 测试覆盖报告/JSON 输出、缺密钥、阈值门禁、基线回归与通过。`PostgresRepository`
  fake DB 测试覆盖检索 SQL 参数与行解析；真实 PostgreSQL 集成测试新增检索查询与 CLI
  `eval` 端到端流程。
- 本地真实资料位于仓库外 `rag_sources/`，用 `probe_pdf`/`probe_docx` 和
  `FileParser` 做人工 smoke，不将其路径写入默认测试。
- 质量门：`uv run pytest`、`uv run ruff check .`、`uv run ruff format --check .`、
  `uv run mypy`。

## 12. 里程碑演进

| 里程碑 | 状态 | 主要落点 | 对架构文档的更新点 |
| --- | --- | --- | --- |
| M0 契约与测试基线 | 已完成 | `schema.py`、`errors.py`、`strategies/` | 契约模型与错误分类 |
| M1 分层解析 | 已完成 | `parsers/`（原生 + RapidOCR + 表格还原）、`tests/fixture_builders.py` | 本文档第 4 节 |
| M2 层级切片与打标 | 已完成 | `chunkers/`（章节树、递归切片、表格保护、标签、Token 计数） | 本文档第 5 节 |
| M3 幂等与增量 Diff | 已完成 | `fingerprints.py`、`pipeline/delta.py`、CLI `--dry-run`；PostgreSQL 生效版本读取已接入 | 本文档第 6 节 |
| M4 批量向量化 | 已完成 | `clients/siliconflow.py`、`pipeline/embedding.py`、CLI `--embed`、Mock Transport 测试 | 本文档第 7 节 |
| M5 事务入库与版本切换 | 已完成 | `repository/postgres.py`、`pipeline/ingest.py`、CLI `--publish`、两项迁移与真实集成测试 | 本文档第 8 节 |
| M6 自动化检索评测 | 已完成 | `eval/`（数据集、RRF、`EvalRunner`）、`repository` 检索查询、CLI `eval` | 本文档第 9 节 |

## 13. 维护规则

1. 新增模块、跨层依赖或公共契约时，同步更新本文档的目录树、数据流与职责说明。
2. 每次里程碑推进时更新第 12 节状态，并记录新的配置项、错误分支与测试策略。
3. 代码注释与 docstring 统一使用中文；标识符、错误码、契约字段名保持英文。
4. 新增外部依赖需说明必选/可选归属；可选重依赖必须懒加载，不阻塞离线测试。
5. 不为测试提交大型或受版权限制的原始资料；优先使用确定性生成器或轻量替身。
