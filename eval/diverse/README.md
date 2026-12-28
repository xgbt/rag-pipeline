# 多格式压力评测集

`eval/diverse/` 提供一套可复现的多格式、多版式检索回归集，用来补充偏容易的
`eval/golden.jsonl`。语料由 `generate.py` 确定性生成，覆盖：

- Markdown（含 Frontmatter、标题、表格）
- `.markdown` 扩展名与纯文本 TXT
- DOCX（标题、段落、普通表格、合并单元格）
- 中文单栏 PDF（字号标题、长段落）
- 英文/中文双栏 PDF（栏内标题与正文、跨栏页脚）
- 两页跨页表格 PDF
- 多页长章节 PDF
- 单证据与多证据问题（同一问题需要同时命中两个切片）

`generated/` 下的二进制文件不提交，`golden.jsonl` 中的 `chunk_id` 固定按
`eval/diverse/generated/<filename>` 作为 `source_uri` 计算。

## 生成语料与金标

在仓库根目录执行：

```bash
.venv/bin/python eval/diverse/generate.py --write-golden
```

生成 11 份语料和 41 条问题。修改解析器、切片参数或标签词典后，需要重新运行该命令
并审查 `golden.jsonl` 的 ID 变化。

## 隔离评测

不要直接把压力语料混入正式知识库。可创建临时 schema、应用迁移、摄取语料后评测，
结束后删除 schema：

```bash
SCHEMA=rag_diverse_eval
DSN='postgresql://postgres:postgres@localhost:5432/rag'
# 先按 migrations/README.md 在 $SCHEMA 中应用 0001-0003 迁移
for file in eval/diverse/generated/*; do
  RAG_DATABASE_URL="$DSN?options=-csearch_path%3D$SCHEMA,public" \
    .venv/bin/rag-pipeline ingest "$file" --publish
done
RAG_DATABASE_URL="$DSN?options=-csearch_path%3D$SCHEMA,public" \
  .venv/bin/rag-pipeline eval \
  --dataset eval/diverse/golden.jsonl \
  --output /tmp/diverse-report.json
```

评测会同时覆盖向量检索、关键词检索、RRF、metadata filter、PDF 双栏阅读顺序、
跨页表格拼接、DOCX 合并单元格、PDF 章节上下文和多证据召回。
