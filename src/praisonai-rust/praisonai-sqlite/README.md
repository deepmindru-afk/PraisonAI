# praisonai-sqlite

SQLite storage backend for [PraisonAI](https://docs.praison.ai) — providing a single embedded database file for sessions, durable run checkpoints, short-term and FTS5 long-term memory, and vector similarity search.

## Features

- **`SqliteDatabase`**: Shared, `Clone`able handle with WAL mode, `busy_timeout`, owner-private file permissions (`0600` on Unix), and idempotent `PRAGMA user_version` migrations.
- **`SqliteSessionStore`**: Implements `praisonai::SessionStore` with `BEGIN IMMEDIATE` transactional updates and optional `keep_newest` history trimming.
- **`SqliteCheckpointStore`**: Implements `praisonai::CheckpointStore` for durable step checkpoints and crash recovery via `Agent::resume_run`.
- **`SqliteMemoryAdapter`**: Implements `praisonai::MemoryAdapter` with transactional `store_turn`, namespace isolation, and FTS5 BM25-ranked long-term memory.
- **`SqliteVectorStore`**: Implements `praisonai::VectorStoreProtocol` with compact little-endian `f32` `BLOB` embeddings, precomputed norms, dimension enforcement, and namespace isolation.

By default the `bundled` feature is enabled so SQLite (with FTS5) is compiled in with no external system library required. Disable default features (`default-features = false`) to link against a system SQLite library instead.

## Quickstart

```rust,no_run
use praisonai::{Agent, Memory, MemoryConfig};
use praisonai_sqlite::SqliteDatabase;

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let db = SqliteDatabase::open("agent_state.db")?;

    let memory = Memory::new(
        db.memory_adapter_for("assistant"),
        MemoryConfig::new().with_long_term(),
    );

    let agent = Agent::new()
        .name("assistant")
        .instructions("You are a helpful assistant.")
        .session_id("session-1")
        .session_store(db.session_store())
        .checkpoint_store(db.checkpoint_store())
        .with_memory(memory)
        .build()?;

    let reply = agent.chat("Hello from SQLite!").await?;
    println!("{reply}");
    Ok(())
}
```
