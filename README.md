# RAG Pipeline Skeleton

当前仓库只保留可运行的项目骨架、版本化数据契约和接口，不包含解析、切片、Embedding、数据库写入或任何业务策略实现。

## 当前结构

```text
rag-pipeline/
├── pyproject.toml
├── src/rag_pipeline/
│   ├── cli.py             # ingest / eval 命令占位
│   ├── config.py          # pydantic-settings 配置
│   ├── errors.py          # 稳定的错误分类与序列化
│   ├── schema.py          # 版本化摄取与评测契约
│   ├── pipeline/          # 编排入口占位
│   ├── strategies/        # Parser / Chunker / MetadataExtractor 接口
│   ├── clients/           # Embedding / Rerank 接口
│   └── repository/        # Repository 接口
├── eval/                  # 评估数据格式说明
├── tests/fixtures/        # 离线解析样例说明与轻量文本样例
└── tests/                 # 骨架测试
```

## 先跑起来

```bash
uv sync
uv run rag-pipeline --help
uv run rag-pipeline ingest demo.md
uv run rag-pipeline eval
uv run pytest
```

目前 `ingest` 和 `eval` 只打印占位信息，不会读写文件、调用外部服务或操作数据库。

## 下一步

当前契约版本为 `0.1.0`。下一步：

1. 补齐 M0 的二进制 fixture 生成脚本或轻量测试替身。
2. 进入 M1，实现 Markdown/纯文本解析和 PDF/DOCX 路由探针。
3. 用真实本地 PDF 做人工 smoke test，但默认测试保持离线且不依赖本机绝对路径。
