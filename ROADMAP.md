# RAG Pipeline Roadmap

> 状态：M0–M6 已完成。设计细节以 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) 为准，
> 本文档记录里程碑目标、验收结果、关键决策与后续风险。

## 目标

构建一条可增量运行、可回归评测的离线 RAG 数据处理流水线，并以统一契约向在线 Go
检索服务提供 PostgreSQL 中的切片、向量、全文索引与 metadata。

```text
ingest(source)
  M1  FileParser       -> ParsedDocument（正文 + 页码映射 + 解析器信息 + 告警）
  M2  HierarchicalChunker -> ChunkDraft[]（章节树 + 切片 + 上下文前缀 + 标签）
  M3  DeltaPlanner     -> DeltaPlan（unchanged / pending_embed / obsolete_ids）
  M4  EmbeddingBatcher -> ReadyChunk[] + dead_letter.jsonl
  M5  IngestWorkflow   -> PostgresRepository 单事务版本切换
  M6  EvalRunner       -> EvalReport（Recall@K / MRR / Bad Case / 门禁）
```

## 里程碑状态

| 里程碑 | 状态 | 核心交付 | 验收要点 |
| --- | --- | --- | --- |
| M0 契约与测试基线 | 已完成 | `schema.py`、`fingerprints.py`、`domain.py`、`errors.py`、`config.py` | 契约可序列化且 JSON 安全；错误分类清晰；离线测试基线 |
| M1 分层解析 | 已完成 | `parsers/`：路由、MD/TXT/DOCX/PDF 原生、RapidOCR、表格还原 | 常见文档走轻量路径；扫描件可 OCR；表格还原为管道表并显式告警 |
| M2 层级切片与打标 | 已完成 | `chunkers/`：章节树、递归下切、表格保护、标签、Token 计数 | 确定性切片，满足 Token 上限、重叠与表格拆分规则 |
| M3 幂等与增量 Diff | 已完成 | `domain.py`、`application/ingestion.py`、`--dry-run` | 重复文档零 Embedding；只对变化切片重算；删除进入 `obsolete_ids` |
| M4 批量向量化 | 已完成 | `application/ingestion.py`、`clients/`、`runtime.py`、`--embed` | 批次/并发/重试/死信；向量契约严格校验；失败不进入发布 |
| M5 事务发布 | 已完成 | `domain.py`、`application/ingestion.py`、`repository/`、`--publish` | 单事务原子切换；失败回滚；幂等重放；并发基线保护 |
| M6 离线检索评测 | 已完成 | `eval/`、`--min-recall`/`--min-mrr`/`--baseline` | 与在线服务同构的混合检索；指标、Bad Case 与退出码门禁 |

## 各里程碑关键结论

### M0 契约与测试基线

- 冻结跨语言共享契约：`ParsedDocument`、`SectionNode`、`ChunkDraft`、`DeltaPlan`、
  `EmbeddingRecord`、`ReadyChunk`、`ActiveVersion`、`VersionPublication`、评测模型等，
  统一版本 `0.1.0`。
- 错误模型区分不支持输入、解析失败、契约校验、可重试依赖、持久化与版本冲突；错误
  上下文 JSON 安全，不含密钥与原文。

### M1 分层解析

- 路由：扩展名优先，无扩展名回退 `media_type`；不支持格式显式报错。
- PDF：前 12 页抽样探针决定 native/ocr；复杂表格仍走原生并还原管道表（跨页拼接、
  重复表头去重、合并单元格锚点近似）；扫描件懒加载 RapidOCR，表格优先 RapidTable，
  不可用时几何重建；所有近似行为写入 `warnings`。
- DOCX：结构探针识别复杂版式，python-docx 原生提取并保留标题/表格/核心属性；合并
  单元格按锚点去重。
- 解析库与 OCR 引擎均为可选重依赖懒加载，默认安装与离线测试不加载模型。

### M2 层级切片与打标

- 章节树由 ATX 标题构建，跳级/深层/无标题/代码块均有明确规则；章节内容只含直属正文。
- 切片：500 Token 默认上限、同章节 15% 重叠、表格独立成块且超长按行拆并重复表头
  （`chunk_table_split`）；上下文前缀 `[文档 > H1 > H2]` 相邻去重。
- metadata 含 `chunk_index/token_count/is_standalone/tags`；标签词典外置并带版本，
  版本变化通过 `chunk_hash` 触发重新向量化。
- Token 计数支持启发式估算与本地 `tokenizer.json` 精确计数。

### M3 幂等与增量 Diff

- `doc_hash` 覆盖正文、解析器身份、切片参数与 schema 版本；`chunk_hash` 覆盖
  `embedding_text`、metadata 与 Embedding 身份；`chunk_id` 与 Embedding 配置解耦。
- 增量比对限定在当前逻辑文档的生效版本；规划阶段只读，不写库；真正淘汰与切换等新
  向量成功后在 M5 事务内完成。

### M4 批量向量化

- 默认硅基流动 `BAAI/bge-m3`（1024 维）；批大小 32、并发 3、最多重试 3 次；仅
  429/5xx/网络错误按指数退避 + 抖动重试；4xx 参数/鉴权与契约错误不重试。
- 响应校验模型名、数量、index、维度与有限数值，统一 float32；失败进入死信 JSONL
  （不含原文与密钥）。
- 已用真实 `BAAI/bge-m3` smoke 验证：2 个切片返回 1024 维、零失败（不计入默认单测）。

### M5 事务发布

- 迁移定义 `docs/doc_versions/sections/chunks`、`active_chunks` 视图与中文二元分词全文
  索引；旧版本物理保留，旧切片停用，不破坏历史。
- 发布事务：advisory lock + docs 行锁 → 基线/版本占用校验 → 写入新版本 → 复制未变化
  切片 → 停用旧切片 → 切换指针；任一步失败整体回滚，旧版本始终可读。
- 真实 PostgreSQL 16 + pgvector 集成测试覆盖迁移、HNSW、并发发布串行化、幂等、
  淘汰、冲突拒绝、外键失败回滚与 CLI 端到端发布。

### M6 离线检索评测

- `eval/golden.jsonl` 维护 36 条金标问题（`fitness-eval-v1`），配套 `eval/corpus/`
  四份语料；切片 ID 与过滤条件由单测复算校验。
- 检索：pgvector 余弦 + `tsvector` 关键词两路各取候选，RRF（`k=60`）融合取 Top-5；
  输出 Recall@K、MRR、平均/p95 耗时、分组指标与 Bad Case。
- 报告记录代码/数据集/解析器/切片/Embedding 配置；阈值与基线门禁失败时仍写报告并
  返回非零退出码。`RerankClient` 契约保留，首版不启用重排。

## 已定决策

1. **Token 与表格上限**：默认 500 Token；超长表格按行切分、每块重复表头并告警，不报错
   也不静默截断。
2. **版本粒度**：单文档版本原子切换；跨文档 `kb_version` 批次发布延后。
3. **数据库事实来源**：Python 写入端维护迁移与契约，Go 服务通过 `active_chunks` 只读；
   SQL 变更需同步更新集成测试与架构文档。
4. **失败语义**：Embedding 任一失败则整篇文档不发布；版本发布失败整事务回滚；旧版本
   保持可读。
5. **可选依赖**：`psycopg`、`rapidocr`/`onnxruntime`、`rapid-table`、`tokenizers` 均为
   extra，按需安装，缺失时给出安装提示。

## 风险与后续

- **主要风险**：扫描件 OCR 质量波动；表格还原为近似（合并单元格按锚点展开、无边框
  表格依赖模型、OCR 双栏正文可能误判表格）；RapidTable 首次使用可能下载模型权重；
  大文档内存与事务时长；重试带来的 API 成本；Python 写入 SQL 与 Go 读取的漂移。
- **后续工作**：
  - 用本地 `rag_sources/` 做真实资料增量发布与检索回归 smoke；
  - 按基线报告调优金标集、切片参数与标签词典，再设置 CI 回归阈值；
  - 若混合检索基线证明重排有收益，再接入 `RerankClient`；
  - 多文档批次发布需求明确后再评估全局 `kb_version`。

## 质量门

所有里程碑均需通过：`uv run pytest`、`uv run ruff check .`、
`uv run ruff format --check .`、`uv run mypy`。默认测试保持离线且不依赖本机绝对路径。
