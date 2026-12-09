# SQLite concurrency and full-text search

## Write transactions and contention

在本地笔记库中，WAL（write-ahead log）允许读事务和写事务并行，但同一时刻仍只有一个 writer。给每个连接设置 `busy_timeout`，为短暂的锁争用留出等待时间。用 `BEGIN IMMEDIATE` 在事务开头取得写权限，把模型调用和文件读取放到事务外。

```sql
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;
BEGIN IMMEDIATE;
UPDATE notes SET dirty = 1 WHERE id = 42;
COMMIT;
```

| Setting | Scope |
| --- | --- |
| journal_mode | Database file |
| busy_timeout | Connection |

## Checkpoint lag

A reader holds a snapshot until its transaction ends. A long-lived snapshot can prevent WAL checkpoint progress and delay log reuse even while writes succeed. Inspect a passive checkpoint first. Look for a persistent gap between the WAL frame count and the checkpointed frame count, then close stale read transactions.

```sql
PRAGMA wal_checkpoint(PASSIVE);
```

| Signal | Interpretation |
| --- | --- |
| Frame gap grows | Check for a long-lived reader |
| Gap falls after the reader closes | The checkpoint can make progress again |

## Full-text ranking

SQLite FTS5 uses `MATCH` to select candidates. The built-in `bm25()` helper assigns lower numbers to better matches. For a notes table, weight title matches above body matches and retain an explicit tie breaker if pagination requires a stable order.

```sql
SELECT rowid, bm25(notes_fts, 3.0, 1.0) AS rank
FROM notes_fts
WHERE notes_fts MATCH 'migration'
ORDER BY rank ASC, rowid ASC
LIMIT 10;
```

| Column | Weight |
| --- | --- |
| title | 3.0 |
| body | 1.0 |

## Incremental full-text synchronization

如果 FTS5 使用 external content table，普通表负责保存正文，全文索引需要随正文做增量维护。安装 INSERT、UPDATE、DELETE triggers，把更新放在同一个事务。已有笔记需要一次 `rebuild`，新建触发器只会处理后续写入。

```sql
CREATE VIRTUAL TABLE notes_fts USING fts5(title, body, content='notes');
INSERT INTO notes_fts(notes_fts) VALUES ('rebuild');
```

| Event | Index operation |
| --- | --- |
| INSERT | Add the new row |
| UPDATE | Remove old terms and add new terms |
| DELETE | Remove the old terms |

### Trigger migration

The migration assumes `notes.id` is an `INTEGER PRIMARY KEY`, and the full-text rowid follows that ID. The FTS5 delete command takes the old indexed values. An UPDATE therefore removes the old terms before inserting the new ones.

```sql
BEGIN IMMEDIATE;

CREATE VIRTUAL TABLE notes_fts USING fts5(
    title, body, content='notes', content_rowid='id'
);

-- New notes are indexed atomically with their source rows.
CREATE TRIGGER notes_search_after_insert AFTER INSERT ON notes BEGIN
    INSERT INTO notes_fts(rowid, title, body)
    VALUES (new.id, new.title, new.body);
END;

-- Supply the old values so the index can remove their original terms.
CREATE TRIGGER notes_search_after_delete AFTER DELETE ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, title, body)
    VALUES ('delete', old.id, old.title, old.body);
END;

-- Include id so the index also follows changes to the source rowid.
CREATE TRIGGER notes_search_after_update AFTER UPDATE OF id, title, body ON notes BEGIN
    INSERT INTO notes_fts(notes_fts, rowid, title, body)
    VALUES ('delete', old.id, old.title, old.body);
    INSERT INTO notes_fts(rowid, title, body)
    VALUES (new.id, new.title, new.body);
END;

-- Backfill rows that existed before these triggers were installed.
INSERT INTO notes_fts(notes_fts) VALUES ('rebuild');

COMMIT;
```

Smoke-test the migration by inserting a note with a unique word, updating it to a different word, then deleting it. Check `MATCH` after each step so stale tokens cannot pass the smoke test.
