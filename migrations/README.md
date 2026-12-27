# PostgreSQL 迁移

按顺序执行 `migrations/*.sql`；要求 PostgreSQL 16 并已安装 `pgvector` 扩展：

```bash
for migration in migrations/*.sql; do
  psql "$RAG_DATABASE_URL" -v ON_ERROR_STOP=1 -f "$migration"
done
```

## 迁移清单

| 文件 | 作用 |
| --- | --- |
| `0001_m5_repository.sql` | 创建 `docs`、`doc_versions`、`sections`、`chunks`，外键/唯一约束、`vector(1024)`、HNSW 余弦索引、生成式 `tsvector` GIN 索引与单一生效版本部分唯一索引 |
| `0002_active_chunks_view.sql` | 创建只读 `active_chunks` 视图，仅暴露 `docs.active_version_id` 指向版本的生效切片，供在线服务与评测直接读取 |
| `0003_cjk_keyword_search.sql` | 增加 `rag_search_tokens`（CJK 二元切分 + ASCII 词元化），重建 `chunks.search_vector`、GIN 索引与 `active_chunks` 视图 |

## 读取与一致性约定

- 当前基线固定 `vector(1024)`；配置的 `RAG_EMBEDDING_DIMENSION` 必须与迁移一致，
  否则发布前校验会拒绝。
- `active_chunks` 返回当前生效切片的内容、上下文前缀、标签 metadata、向量、全文索引列与
  Section 信息；Go 检索服务与 Python 评测共用该视图，不直接拼接 `docs`/`chunks`。
- 发布在单事务内完成版本写入与指针切换；旧版本标记 `superseded`、旧切片
  `is_active=false` 并物理保留，不执行破坏性删除。
- 修改表结构或检索 SQL 时，必须同步更新 `repository/postgres.py`、集成测试与
  `docs/ARCHITECTURE.md` 第 9、10 节。
