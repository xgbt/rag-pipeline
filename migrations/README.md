# PostgreSQL 迁移

按顺序执行 `migrations/*.sql`。`0001_m5_repository.sql` 创建文档、版本、Section、切片与
pgvector 索引；`0002_active_chunks_view.sql` 提供在线服务只读当前生效切片的稳定视图。
迁移要求 PostgreSQL 16 已安装 `pgvector` 扩展。

```bash
for migration in migrations/*.sql; do
  psql "$RAG_DATABASE_URL" -v ON_ERROR_STOP=1 -f "$migration"
done
```

当前 M5 基线固定使用 1024 维 `vector(1024)`、HNSW 余弦距离索引与 `simple` 配置的
`tsvector` GIN 索引。`active_chunks` 只返回 `docs.active_version_id` 指向版本中的生效
切片，供 Go 检索服务直接读取内容、向量、全文索引列与标签 metadata。
