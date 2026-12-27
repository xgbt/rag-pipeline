# RAG Pipeline Roadmap

> 状态：M0–M6 已完成
> 目标：构建一条可增量运行、可回归评测的离线 RAG 数据处理流水线，并以统一契约向在线 Go 检索服务提供 PostgreSQL 中的切片、向量、全文索引和元数据。

## 当前基线

仓库目前是可运行的 Python 3.12 流水线：M0 核心契约已按 `0.1.0` 版本化，包含解析、切片、增量计划、向量化、版本发布和评测用例模型，以及结构化错误类型与更新后的 `Protocol` 边界。M1 分层解析已落地：`parsers/` 支持 Markdown（含 YAML Frontmatter）/纯文本/PDF/DOCX 路由、PyMuPDF 与 python-docx 原生提取、RapidOCR 轻量 OCR，以及确定性二进制测试夹具；PDF 表格在原生路径与 OCR 路径上均还原为 Markdown 管道表（跨页拼接、合并单元格显式近似），DOCX 合并单元格按锚点去重、覆盖位置留空。M2 层级切片已落地：`chunkers/` 构建章节树、章节内递归下切并保留块内 15% 重叠、表格整表保护与超长表格按行拆分（重复表头并告警）、`[文档 > H1 > H2]` 上下文前缀、small-to-big 所需 metadata（`chunk_index`/`token_count`/`is_standalone`）以及器械/肌群/伤病禁忌标签；Token 计数支持启发式估算与本地 tokenizer。M3 指纹与只读增量计划已落地：`fingerprints.py` 统一计算 `doc_hash`/`chunk_hash`，`pipeline/delta.py` 的 `DeltaPlanner` 按当前文档生效版本输出 `unchanged`/`pending_embed`/`obsolete_ids`，CLI `ingest` 支持 `--dry-run`（及 `--json`）查看计划。M4 批量 Embedding 已落地：`clients/siliconflow.py` 对接硅基流动文本 `/v1/embeddings`，`pipeline/embedding.py` 负责批次、并发上限、429/5xx/传输重试、抖动退避、死信和模型/数量/index/维度/有限数值/float32 契约；CLI `ingest --embed` 可真实调用并输出完成/失败摘要或 JSON。默认模型 `BAAI/bge-m3`、1024 维，API Key 从 `SILICONFLOW_API_KEY`（兼容 `RAG_EMBEDDING_API_KEY`）读取。M5 已完成：`migrations/0001_m5_repository.sql` 定义 `docs/doc_versions/sections/chunks`、pgvector/tsvector 索引，`0002_active_chunks_view.sql` 提供当前生效切片的只读视图；`PostgresRepository`、`IngestPipeline` 与 CLI `--publish` 实现真实基线读取、单事务发布、未变化切片复制、旧版本停用、确定性版本 ID、幂等重放和过期基线拒绝；离线与真实 PostgreSQL/pgvector 集成测试已覆盖回滚、并发、淘汰和读取契约。M6 也已完成：`eval/golden.jsonl` 包含 36 条健身检索金标问题与 `eval/corpus/` 语料，`eval/` 模块实现 RRF 融合与 `EvalRunner`，CLI `eval` 基于 `active_chunks` 执行 pgvector 余弦 + `tsvector` 关键词混合检索，输出 Recall@K、MRR、分组指标与 Bad Case，并支持 `--min-recall`/`--min-mrr`/`--baseline` 非零退出码门禁；离线 fake 测试与真实 PostgreSQL 集成测试均已覆盖。架构说明见 `docs/ARCHITECTURE.md`。

## 路线图总览

| 里程碑 | 主题 | 核心交付 | 进入下一阶段的条件 |
| --- | --- | --- | --- |
| M0 | 契约与测试基线 | 数据契约、错误模型、样例文档、接口冻结 | 契约可序列化且测试通过 |
| M1 | 分层解析 | MD/TXT/PDF/DOCX 解析路由，RapidOCR 轻量 OCR，PDF 表格结构还原，统一 `ParsedDocument` | 常见文档走轻量路径，扫描件可 OCR，PDF 表格还原为管道表，近似行为显式告警 |
| M2 | 层级切片与打标 | 章节树、递归切片、表格保护、上下文前缀、领域标签 | 切片结果稳定、可复现并符合 Token 约束 |
| M3 | 幂等与增量 Diff | 文档/切片指纹、与生效版本比对、增量计划 | 重跑零重复 Embedding、零无效写入 |
| M4 | 批量向量化 | 批处理、并发限制、重试、死信队列、向量契约校验 | 限流/失败可恢复，坏响应不进入数据库 |
| M5 | 事务入库与版本切换 | PostgreSQL/pgvector 表结构、原子 Upsert、版本发布、active_chunks 只读视图 | 失败整体回滚，在线读取不会看到半成品 |
| M6 | 离线检索评测 | 已完成：Golden Dataset、混合检索复现、指标报告、Bad Case 与门禁 | 能够对解析/切片/模型调整做客观回归门禁 |

## 目标流水线

```text
ingest(source)
  -> Parser（Markdown/Plaintext / PyMuPDF / RapidOCR / python-docx）
  -> ParsedDocument（Markdown 正文 + 章节树 + 页码/来源元数据）
  -> ChunkDraft（Section 树 + 语义切片 + 上下文前缀 + 标签）
  -> DeltaPlanner（doc_hash / chunk_hash 与生效版本比对）
  -> EmbeddingBatcher（bge-m3，1024 维 float32，重试与死信）
  -> PostgresRepository（单一事务 Upsert、清理旧切片、版本切换）
  -> EvalRunner（与在线 Go 服务同构的混合检索 + 离线指标）
```

## M0：契约与测试基线

**目标**：先把跨模块、跨语言（Python 写入、Go 读取）共享的边界确定下来，避免边实现边改表结构。

- 明确并版本化以下契约：
  - `ParsedDocument`：原始来源、标题、归一化 Markdown、章节树、页码映射、解析器信息与告警。
  - `SectionNode`：稳定 ID、父节点、层级、顺序、标题、内容、页码范围。
  - `ChunkDraft`：原始内容、上下文前缀、实际送入 Embedding 的文本、父 Section、`metadata`、切片指纹。
  - `DeltaPlan`：`unchanged`、`pending_embed`、`obsolete_ids`，以及本次任务的文档/版本范围。
  - `EmbeddingRecord` / `ReadyChunk`：模型名、维度、向量与所属切片。
- 调整现有占位接口：`Parser` 需要返回完整 `ParsedDocument`，`Chunker` 输出带父子关系的切片，`Repository` 支持事务和版本操作。
- 建立 `tests/fixtures/`：带 Frontmatter 的 Markdown、纯文本、文本型 PDF、扫描型 PDF、含跨页表格的 PDF、简单/复杂 DOCX；体积较大或敏感的样例用生成脚本或测试替身，不提交大文件。
- 统一评测集路径与格式（当前 CLI 占位使用 `eval/golden.jsonl`，需在实现评测前固定）。

**验收标准**：契约有 JSON 往返与类型测试；错误类型能区分“不支持、解析失败、校验失败、可重试失败”；测试不依赖外网、OCR 模型或真实数据库。

## M1：读文件与分层解析

**目标**：低成本处理常见文档，扫描件按需启用轻量 OCR，复杂版式显式告警并统一归一化输出。

- `.md / .txt`：直接读取，统一 UTF-8 与换行；Markdown 提取 YAML Frontmatter 元数据。
- `.pdf`：PyMuPDF 顺序向后抽样最多 12 页并收集 3 个内容页，结合文本密度、图片占比、表格/跨页表格迹象做轻量探针：
  - 文本密度高且无复杂表格：PyMuPDF 规则提取。
  - 文本密度低或扫描件：RapidOCR + onnxruntime 轻量 OCR，按需加载可选依赖。
  - 复杂表格或探针不确定：仍走 PyMuPDF 原生提取，把表格还原为 Markdown 管道表并记录版式提示。
- PDF 表格结构还原：原生路径用 `find_tables()` 逐格提取还原管道表并替换对应文本行，跨页延续的表拼成一张、重复表头去重；合并单元格内容留在锚点单元格、其余列留空并记 `pdf_table_merged_cells` 告警。OCR 路径先按文本框几何定位候选表格，优先用 RapidTable（可选 extra `ocr-table`，懒加载）还原结构，模型不可用时退化为行列聚类重建并记 `ocr_table_geometry_fallback` 告警；两条路径与 DOCX 共用同一渲染器。
- `.docx`：先用轻量方式检查段落、表格和嵌入对象；统一使用 python-docx 提取，复杂版式记录告警；合并单元格按锚点保留内容、覆盖位置留空，避免重复表头。PyMuPDF 不用于解析 DOCX。
- OCR 作为可选依赖懒加载，不能阻塞 `rag-pipeline` 基本安装和离线单元测试；探针路径、OCR 回退原因与复杂版式告警写入 `parser_info` 和 `warnings`。
- 解析结果必须保留来源、页码和结构信息；不支持的扩展名、损坏文件或解析失败显式报错，禁止静默降级造成内容丢失。

**验收标准**：路由测试验证“简单 PDF 不触发 OCR”“扫描件走 RapidOCR”“复杂表格走原生并还原为管道表”“DOCX 不误走 PDF 解析”；表格测试断言单元格内容、行列数、页码区间与合并单元格近似行为；各解析器输出同一 `ParsedDocument` 契约；支持用 fake/mock 验证错误分支；真实 OCR 与 RapidTable 验证为可选 smoke test。

## M2：层级切片与上下文增强

**目标**：切片足够细以供向量召回，同时保留父级结构供在线 Agent 获取完整上下文。

- **原生 PDF 保留表格结构**（M2 前置项，M1 已完成）：PyMuPDF 原生路径已用 `page.find_tables()` 输出 Markdown pipe 表格（含表头/分隔行），并同步调整逐页文本归一化与 `page_mappings` 字符区间，M2 的表格保护可直接识别原生 PDF 中的表格；跨页表拼接、合并单元格近似与 OCR 表格重建见上文 M1。
- 按 H1/H2/H3 标题构建章节树并生成 `sections`；处理无标题、跳级标题和深层标题。
- 对超长 Section 按段落/句子边界递归切分，目标 Token 上限可配置（默认 500），同一 Section 内相邻文本切片保留约 15% Overlap（跨 Section 与表格边界不重叠）；Token 计数使用与 Embedding 模型匹配的本地分词器或明确可配置的启发式实现，避免按字符数估算。
- 识别 Markdown 表格块（含 `|---|` 分隔行）并整表独立成块，禁止从表格中间切开；若整表超过模型上下文限制，按行切分并在每块重复表头，记录 `chunk_table_split` 告警，不能静默截断。
- 每个切片保留 `raw_content`、`context_prefix` 与 `embedding_text`：`context_prefix` 拼接 `[文档名 > H1 > H2]` 形式的父级路径，避免重复拼接影响原文展示；`metadata` 顶层记录 `chunk_index`、`token_count`、`is_standalone`，支撑在线 small-to-big 父级/相邻窗口展开。
- 用正则/词典提取器械、肌群、伤病禁忌、动作、训练类型、适用人群等标签，收拢写入 JSONB 兼容的 `metadata.tags` 并记录词典版本，便于后续重算。

**验收标准**：对标题树、长段落、重叠区、多级标题、无标题文档、表格和标签的 fixture 做快照测试；相同输入产生确定性输出；切片顺序、父子引用和 Token 上限可校验。

## M3：幂等判重与增量 Diff

**目标**：只对新增或变更内容调用 Embedding API，避免重复花费并支持可安全重跑。

- 计算两个层级的指纹，并把影响结果的参数纳入哈希：
  - `doc_hash = sha256(normalized_markdown + parser_signature + chunk_params + schema_version)`
  - `chunk_hash = sha256(embedding_text + canonical(metadata) + embedding_signature)`
  - `embedding_signature` 至少包含模型名、维度和向量版本；模型或维度变化必须使已有切片失效并触发重新向量化。
- 增量比对必须限定在当前逻辑文档（`source_uri`/文档 ID）的当前生效版本，禁止拿全局切片做 `obsolete` 判断。
- 输出三组结果：命中且未变化的切片直接跳过；新增/变更的切片进入 `pending_embed`；当前生效版本中存在但本次解析不存在的切片进入 `obsolete_ids`。
- 判重阶段只读数据库并生成计划；真正清理旧切片必须等新切片向量化成功后，在 M5 的同一事务中完成。允许先提供 `ingest --dry-run` 查看计划。

**验收标准**：重复导入不变文档产生零 Embedding 调用和零数据库写入；修改一个段落后只重算受影响切片；删除章节后旧切片进入 `obsolete_ids`；Embedding 失败或任务中断时原生效版本保持完整。

**当前实现**：`fingerprints.py`、`pipeline/delta.py` 与 CLI `--dry-run` 已实现，离线测试通过记录型 Repository 覆盖全量复用、局部变更、删除、Embedding 身份失效、跨文档隔离和零写入。M5 已把 CLI 的 `--dry-run`/`--embed`/`--publish` 接到真实 PostgreSQL 生效版本读取与事务发布，重复导入未变化文档为零 Embedding、零新版本。

## M4：批量向量化与契约护栏

**目标**：在 RPM/TPM 限制下稳定吞吐，确保写入向量空间的模型、维度和数值始终符合契约。

- 使用 `Settings` 中的 Embedding API URL、模型名（默认 `BAAI/bge-m3`）、维度（1024）、向量版本、批大小（默认 32）、最大并发（默认 3）、超时、最大重试次数与死信路径；配置使用 `RAG_` 前缀，API Key 只从 `SILICONFLOW_API_KEY`/`RAG_EMBEDDING_API_KEY` 环境读取。
- 按批打包请求并保持切片与响应的顺序对应；用线程池并发上限（等价于信号量）限制飞行请求；仅对 429、5xx、超时/连接抖动执行指数退避，按 1s → 2s → 4s 增长并加入抖动，最多重试 3 次；4xx 参数/鉴权错误不盲目重试。
- 重试耗尽后把失败信息追加到死信文件（默认 `dead_letter.jsonl`，路径可配置），包含文档/切片指纹、尝试次数、错误类型和关联 ID；不得记录 API Key 或整段敏感原文。单条死信不阻断其他批次，但只要某文档存在失败切片，该文档整体不得切换新版本。
- 成功响应必须断言：返回模型名等于配置、向量数量等于请求数量、每条向量长度等于配置维度（1024）、所有值为有限 float（无 NaN/Inf），并统一为 float32。任何契约失败按失败处理，禁止截断、补零或静默降级。

**验收标准**：使用 fake HTTP 服务或 mock 传输验证批大小、并发上限、重试时序、死信输出和“部分失败不发布文档”；模型名/维度/NaN 错误用例均能拒绝；不动文档不产生网络请求；真实 API smoke test 可选且不计入默认单测。

**当前实现**：`SiliconFlowEmbeddingClient`、`UrllibHttpTransport`、`EmbeddingBatcher` 与 CLI `--embed` 已实现；离线 Tests 通过 Mock Transport 覆盖请求契约、重试/退避/抖动、并发、死信和失败隔离。已使用用户环境中的 `SILICONFLOW_API_KEY` 对 `BAAI/bge-m3` 做真实 smoke：2 个切片返回 1024 维、零失败。M5 发布链路以 `EmbeddingBatchResult.complete` 作为文档整体发布门禁，任一失败不切换版本。

## M5：原子事务入库与版本切换

**目标**：保证向量、全文索引、元数据和版本指针强一致，在线 Go 服务永远只读到完整版本。

- 设计并提交 PostgreSQL 迁移，至少包含：
  - `docs`：逻辑文档标识、`source_uri`、当前生效版本与 `doc_hash`。
  - `doc_versions`：版本状态、参数指纹、解析器信息和创建时间。
  - `sections`：版本、父 Section、层级、顺序、内容、页码范围、元数据。
  - `chunks`：版本、Section 外键、`chunk_hash`、原文/上下文前缀、`metadata JSONB`、`vector(1024)`、`tsvector` 全文索引列和 `is_active`。
  - 可选的 `kb_versions`：只有在多文档批次发布语义确认后才启用。
- 向量化在数据库事务外完成；数据库事务内依次 Upsert `docs/doc_versions/sections/chunks`、更新生效版本指针、清理或标记 `obsolete_ids`。任一步失败整体 `ROLLBACK`，旧版本保持可读。
- 默认采用“单文档版本原子切换”；全局 `kb_version` 作为后续增量能力，避免首版引入跨文档长事务。
- 索引方案需覆盖 pgvector 余弦相似度和 `tsvector` 关键词检索（GIN + 向量索引），具体向量索引类型通过基准测试决定；迁移脚本纳入仓库并与 Go 端共享读取契约测试。
- SQL 和写入逻辑必须有唯一约束、外键和并发保护，保证同一文档并发重跑不会产生重复切片或错误版本切换。

**验收标准**：使用临时 PostgreSQL/pgvector 做集成测试；注入数据库异常后验证完整回滚且旧版本仍可查询；重复写入幂等；并发导入结果一致；Go 端读取 SQL 能查到预期向量、内容、标签和最新版本；迁移可在干净库和上一版结构上执行。

**当前实现（已完成）**：`migrations/0001_m5_repository.sql` 定义 `docs`、`doc_versions`、`sections`、`chunks`、外键/唯一约束、`vector(1024)`、生成式 `tsvector` GIN 索引、HNSW 余弦索引与单一生效版本部分唯一索引；`0002_active_chunks_view.sql` 提供只读 `active_chunks` 视图，返回当前生效版本的切片内容、向量、全文索引列、标签 metadata 与 Section 信息。`PostgresRepository`、`IngestPipeline` 与 CLI `--publish` 已接通：按 `source_uri` 获取 advisory lock、锁定 `docs` 行、拒绝过期基线与重复占用 `version_id`、校验基线切片分组完整性、复制 `unchanged_ids`、停用旧版本切片并切换指针；版本 ID 由发布内容确定性生成，同一版本/同一内容重放为幂等 no-op。`--dry-run` 与 `--embed` 读取真实生效版本，`--publish` 在 Embedding 全成功后发布，失败不写库。真实 PostgreSQL 16.16 + pgvector 0.8.7 集成测试覆盖正式迁移、`active_chunks` 检索、并发发布串行化、幂等、淘汰、冲突拒绝、外键失败整体回滚和 CLI 端到端发布；运行方式为 `RAG_TEST_DATABASE_URL=... uv run pytest tests/test_postgres_integration.py`。

## M6：自动化检索回归评测

**目标**：每次调整解析器、切片参数、标签或模型前，都能量化检索效果是否回退。

- 在 `eval/` 维护 30–50 条口语化问题和人工标注答案，至少包含 `question`、期望的 `chunk_id` / `section_id`、必要的元数据过滤条件和版本说明；数据集变更需单独记录。
- 评测流程模拟在线 Go 服务：用同一配置的 Embedding 模型向量化问题，执行同构 PostgreSQL 混合检索（pgvector 余弦相似度 + `tsvector` 关键词 + RRF 融合），取 Top-5 与标注比对。
- 输出结构化报告和可读摘要：`Recall@5`、`MRR`、平均检索耗时（建议同时记录 p95）、按标签/题型分组的指标，以及逐条 Bad Case（问题、期望答案、实际 Top-5、分数和过滤条件）。
- 报告必须记录本次评测的解析器版本、切片参数、Embedding 模型/维度、数据集版本和代码版本；先建立基线，再设置回归阈值，默认在核心指标下降或命令失败时返回非零退出码。
- `RerankClient` 契约保留但首版评测不强行启用重排，只有基线证明混合检索需要且收益可量化时再加入。

**验收标准**：不连真实 API/数据库的 fake 评测测试可手算验证 Recall/MRR；连接测试库的评测可复现运行 `uv run rag-pipeline eval` 并生成报告；Bad Case 能定位到具体切片和检索阶段；阈值判定在 CI 或本地门禁中有明确退出码。

**当前实现（已完成）**：`eval/golden.jsonl` 维护 36 条带 `chunk_id`/`section_id`、`metadata_filters`、标签与题型的金标问题，配套 `eval/corpus/` 四份语料；`eval/dataset.py`、`eval/retrieval.py` 与 `eval/runner.py` 实现 JSONL 校验、RRF 融合（默认 `k=60`）和 `EvalRunner` 指标/Bad Case 输出；`PostgresRepository.vector_search`、`keyword_search` 与 `list_active_parser_infos` 通过 `active_chunks` 执行真实混合检索；CLI `eval` 输出可读摘要与 `EvalReport` JSON（默认 `eval/report.json`），支持 `--min-recall`、`--min-mrr`、`--baseline` 退化门禁与非零退出码。默认测试使用 fake 仓库与 fake Embedding Transport 手算验证 Recall/MRR、映射与门禁，`tests/test_postgres_integration.py` 覆盖真实 PostgreSQL/pgvector 端到端 `eval`。

## 目标 CLI 与质量门

实现阶段逐步把占位命令替换为真实流程，建议最终形态：

```bash
uv run rag-pipeline ingest path/to/docs --dry-run   # 只解析、切片并展示 DeltaPlan
uv run rag-pipeline ingest path/to/docs             # 增量解析、向量化、入库与版本切换
uv run rag-pipeline eval --dataset eval/golden.jsonl
```

所有里程碑均需满足：`uv run pytest`、`uv run ruff check .`、`uv run ruff format --check .`、`uv run mypy` 通过；新增配置同步 `.env.example`；涉及数据库结构时提供迁移与兼容说明；日志不泄露密钥和敏感正文。

## 依赖顺序、风险与待决问题

- **依赖顺序**：M0 先冻结跨语言契约；M1 → M2 串联；M3 依赖 M2 的切片指纹；M4 可与 M3 并行开发，但接口按 M0/M3 契约；M5 依赖 M4 的向量记录格式；M6 依赖 M5 的混合检索 SQL，可先用 fake repository 搭指标框架。
- **待决 1：数据库契约归属**。`docs/sections/chunks` 以及 `tsvector`、版本指针需要与在线 Go 服务共同评审，先确认谁是迁移和查询 SQL 的唯一事实来源。
- **待决 2：Token 与表格上限**（已定）：默认 500 Token 上限；超长表格按行切分、每块重复表头并记录 `chunk_table_split` 告警，不报错也不静默截断。
- **待决 3：版本粒度**。首版默认单文档原子切换；是否需要全局 `kb_version` 批次发布，应在多文档一致性需求明确后再定。
- **主要风险**：扫描件 OCR 质量波动；表格还原仍为近似（PDF 合并单元格按锚点单元格展开、无边框表格依赖模型、OCR 两栏正文可能被误判为表格）；RapidTable 非 `slanet_plus` 模型首次使用需下载权重，离线环境只能走几何退化；大文档内存和事务时长；并发重试造成的 API 成本；Python 写入与 Go 读取的 SQL 漂移。
- **暂不在范围**：在线问答生成、Web UI、权限/多租户模型、分布式任务队列、非 PostgreSQL 存储和模型训练；先把解析—切片—增量向量化—事务入库—离线评测闭环做稳。
