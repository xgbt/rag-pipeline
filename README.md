# RAG Pipeline Skeleton

当前仓库只保留可运行的项目骨架和核心接口，不包含解析、切片、Embedding、数据库写入或任何业务策略实现。

## 当前结构

```text
rag-pipeline/
├── pyproject.toml
├── src/rag_pipeline/
│   ├── cli.py             # ingest / eval 命令占位
│   ├── config.py          # pydantic-settings 配置
│   ├── schema.py          # Doc / Section / Chunk 契约
│   ├── pipeline/          # 编排入口占位
│   ├── strategies/        # Parser / Chunker / MetadataExtractor 接口
│   ├── clients/           # Embedding / Rerank 接口
│   └── repository/        # Repository 接口
├── eval/                  # 评估目录占位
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

等接口和流程确认后，再按顺序推进：

1. 确认 `Doc / Section / Chunk` 的字段。
2. 确认 Parser、Chunker、MetadataExtractor 的最小接口。
3. 实现一个最简单的摄取流程。
4. 接入 PostgreSQL/pgvector。
5. 补充黄金评估集和指标。
