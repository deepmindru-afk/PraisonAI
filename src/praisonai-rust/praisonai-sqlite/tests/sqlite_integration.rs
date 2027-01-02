//! Integration tests for `praisonai-sqlite`.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use praisonai::{
    async_trait, Agent, CheckpointStatus, CheckpointStore, EmbeddingProvider, Error, Knowledge,
    LlmErrorKind, LlmFailure, LlmProvider, LlmResponse, Memory, MemoryAdapter, MemoryConfig,
    Message, Result, RetrieverProtocol, Role, RunCheckpoint, SessionData,
    SessionMessage, SessionStore, Tool, ToolCall, ToolDefinition, Usage, VectorRecord,
    VectorStoreProtocol,
};
use praisonai_sqlite::{
    SqliteCheckpointStore, SqliteDatabase, SqliteMemoryAdapter, SqliteSessionStore,
    SqliteVectorStore,
};
use serde_json::{json, Value};

/// Temporary directory cleaned up automatically when dropped.
struct TestDir(PathBuf);

impl TestDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "praisonai-sqlite-{label}-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn db_path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Scripted LLM provider supporting both successes and simulated mid-run crashes.
struct ScriptedProvider {
    responses: Mutex<VecDeque<Result<LlmResponse>>>,
    calls: AtomicUsize,
}

impl ScriptedProvider {
    fn new(responses: Vec<Result<LlmResponse>>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
            calls: AtomicUsize::new(0),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    fn model(&self) -> &str {
        "scripted-sqlite-model"
    }

    async fn chat(
        &self,
        _messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.responses
            .lock()
            .expect("lock responses")
            .pop_front()
            .unwrap_or_else(|| Err(Error::llm("scripted provider ran out of responses")))
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        let text = self.chat(messages, tools).await?.content;
        Ok(Box::new(futures::stream::iter([Ok(text)])))
    }
}

/// Tool that counts how many times it executes so crash/resume tests can prove
/// step 1 tools are NOT re-executed on resume.
struct CountingTool {
    name: String,
    calls: Arc<AtomicUsize>,
}

impl CountingTool {
    fn new(name: impl Into<String>, calls: Arc<AtomicUsize>) -> Self {
        Self {
            name: name.into(),
            calls,
        }
    }
}

#[async_trait]
impl Tool for CountingTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "Counts invocations and echoes input"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "item": { "type": "string" }
            },
            "required": ["item"]
        })
    }

    async fn execute(&self, args: Value) -> Result<Value> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(json!({
            "call_number": n,
            "item": args.get("item").cloned().unwrap_or(Value::Null),
        }))
    }
}

/// Deterministic embedding provider mapping keywords to 3D unit-ish vectors.
struct KeywordEmbeddingProvider;

#[async_trait]
impl EmbeddingProvider for KeywordEmbeddingProvider {
    async fn embed_texts(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|text| {
                let lower = text.to_lowercase();
                let rust = if lower.contains("rust") || lower.contains("borrow") {
                    1.0
                } else {
                    0.05
                };
                let sqlite = if lower.contains("sqlite") || lower.contains("wal") {
                    1.0
                } else {
                    0.05
                };
                let space = if lower.contains("mars") || lower.contains("rocket") {
                    1.0
                } else {
                    0.05
                };
                vec![rust, sqlite, space]
            })
            .collect())
    }
}

#[tokio::test]
async fn end_to_end_agent_shares_one_db_and_resumes_after_crash_without_rerunning_tools()
-> Result<()> {
    let dir = TestDir::new("e2e-agent");
    let db_path = dir.db_path("nested/state/agent.db");

    // 1. First process / database handle: chat once, store long-term memory, then crash mid-run.
    let step1_tool_calls = Arc::new(AtomicUsize::new(0));
    {
        let db = SqliteDatabase::open(&db_path)?;
        let memory = Memory::new(
            db.memory_adapter_for("agent-alpha"),
            MemoryConfig::new().with_long_term(),
        );
        memory
            .store_long_term(
                "User prefers dark mode and concise Rust examples.",
                Some(json!({"source": "onboarding"})),
            )
            .await?;

        let llm1 = Arc::new(ScriptedProvider::new(vec![
            // Turn 1: simple chat saved to session + short-term memory.
            Ok(LlmResponse::text("Welcome! Remembered your preferences.")
                .with_finish_reason("stop")),
            // Turn 2 (run-crash-1), step 0: request step1 tool call.
            Ok(LlmResponse::text("")
                .with_tool_calls(vec![ToolCall::new(
                    "tc_step1",
                    "charge_card",
                    r#"{"item":"pro-plan"}"#,
                )])
                .with_finish_reason("tool_calls")
                .with_usage(Usage::new(10, 5))),
            // Turn 2, step 1: simulated network crash AFTER step 0 tool already executed.
            Err(LlmFailure::new(LlmErrorKind::Connection, "simulated process crash").into()),
        ]));

        let agent1 = Agent::new()
            .name("billing-agent")
            .instructions("Process requests safely.")
            .llm_provider(llm1)
            .session_id("sess-shared-1")
            .session_store(db.session_store())
            .checkpoint_store(db.checkpoint_store())
            .with_memory(memory)
            .tool(CountingTool::new("charge_card", Arc::clone(&step1_tool_calls)))
            .build()?;

        let turn1 = agent1.chat("Hi, I am setting up my account.").await?;
        assert_eq!(turn1, "Welcome! Remembered your preferences.");

        let crashed = agent1
            .execute_with_run_id("Charge pro-plan once", "run-crash-1")
            .await;
        assert!(crashed.is_err(), "expected simulated mid-run crash");
        assert_eq!(
            step1_tool_calls.load(Ordering::SeqCst),
            1,
            "step 1 tool should have executed exactly once before crash"
        );
    }

    // 2. Brand-new SqliteDatabase::open(&db_path) + brand-new Agent:
    //    verify session, long-term memory, and checkpoint all persisted, and resume_run
    //    completes WITHOUT re-executing the step 1 tool.
    {
        let db2 = SqliteDatabase::open(&db_path)?;

        // Session persisted across reopen.
        let sessions = db2.session_store();
        assert!(sessions.exists("sess-shared-1").await);
        let stored_session = sessions.load("sess-shared-1").await?;
        assert_eq!(stored_session.messages.len(), 2);

        // Long-term memory persisted across reopen.
        let mem_adapter = db2.memory_adapter_for("agent-alpha");
        let lt_hits = mem_adapter.search_long_term("dark mode Rust", 5).await?;
        assert_eq!(lt_hits.len(), 1);
        assert!(lt_hits[0].contains("dark mode"));

        // Checkpoint persisted across reopen.
        let cp = db2
            .checkpoint_store()
            .load("run-crash-1")
            .await?
            .expect("checkpoint should exist after crash");
        assert_ne!(cp.status, CheckpointStatus::Completed);
        assert_eq!(cp.completed_tool_calls.len(), 1);

        let llm2 = Arc::new(ScriptedProvider::new(vec![
            // Resume continues from step 1 with the already-recorded tool result.
            Ok(LlmResponse::text("Charged pro-plan once successfully.")
                .with_finish_reason("stop")
                .with_usage(Usage::new(15, 7))),
        ]));

        let memory2 = Memory::new(
            db2.memory_adapter_for("agent-alpha"),
            MemoryConfig::new().with_long_term(),
        );
        let agent2 = Agent::new()
            .name("billing-agent")
            .instructions("Process requests safely.")
            .llm_provider(llm2.clone())
            .session_id("sess-shared-1")
            .session_store(db2.session_store())
            .checkpoint_store(db2.checkpoint_store())
            .with_memory(memory2)
            .tool(CountingTool::new("charge_card", Arc::clone(&step1_tool_calls)))
            .build()?;

        let resumed = agent2.resume_run("run-crash-1").await?;
        assert_eq!(resumed.content, "Charged pro-plan once successfully.");
        assert_eq!(
            step1_tool_calls.load(Ordering::SeqCst),
            1,
            "step 1 tool MUST NOT be re-executed on resume"
        );
        assert_eq!(llm2.call_count(), 1);

        // Calling resume_run again on a completed checkpoint is idempotent and calls neither LLM nor tools.
        let replay = agent2.resume_run("run-crash-1").await?;
        assert_eq!(replay.content, "Charged pro-plan once successfully.");
        assert_eq!(llm2.call_count(), 1);
        assert_eq!(step1_tool_calls.load(Ordering::SeqCst), 1);

        // Session now includes both turn 1 and the resumed turn 2.
        let final_session = db2.session_store().load("sess-shared-1").await?;
        assert!(final_session.messages.len() >= 4);
    }

    Ok(())
}

#[tokio::test]
async fn sqlite_session_store_semantics_concurrency_trimming_and_validation() -> Result<()> {
    let dir = TestDir::new("session-store");
    let db_path = dir.db_path("sessions.db");
    let db = SqliteDatabase::open(&db_path)?;
    let store: SqliteSessionStore = db.session_store();

    // Missing session returns empty SessionData with matching ID.
    assert!(!store.exists("missing-session").await);
    let empty = store.load("missing-session").await?;
    assert_eq!(empty.session_id, "missing-session");
    assert!(empty.messages.is_empty());

    // Empty / whitespace IDs are rejected with Error::Config.
    for bad in ["", "   ", "\t\n"] {
        assert!(matches!(store.load(bad).await, Err(Error::Config(_))));
        assert!(matches!(store.delete(bad).await, Err(Error::Config(_))));
        assert!(matches!(
            store.save(&SessionData::new(bad)).await,
            Err(Error::Config(_))
        ));
        assert!(matches!(
            store.update(bad, Box::new(|_| {})).await,
            Err(Error::Config(_))
        ));
        assert!(!store.exists(bad).await);
    }

    // Concurrent update() stress test across multiple handles AND tasks loses 0 messages.
    let writers = 16usize;
    let per_writer = 4usize;
    let mut handles = Vec::with_capacity(writers);
    for w in 0..writers {
        let store_clone = if w % 2 == 0 {
            store.clone()
        } else {
            SqliteDatabase::open(&db_path)?.session_store()
        };
        handles.push(tokio::spawn(async move {
            for k in 0..per_writer {
                let text = format!("w{w}-m{k}");
                store_clone
                    .update(
                        "concurrent-session",
                        Box::new(move |data| {
                            data.add_message(SessionMessage::user(text));
                        }),
                    )
                    .await?;
            }
            Result::Ok(())
        }));
    }
    for handle in handles {
        handle.await.expect("writer task join")?;
    }
    let merged = store.load("concurrent-session").await?;
    assert_eq!(
        merged.messages.len(),
        writers * per_writer,
        "concurrent BEGIN IMMEDIATE updates must lose zero messages"
    );

    // with_max_messages preserves tool call/result pairs via SessionData::keep_newest.
    let capped = db.session_store().with_max_messages(4);
    capped
        .update(
            "trimmed-session",
            Box::new(|data| {
                data.add_message(SessionMessage::user("old question"));
                data.add_message(SessionMessage::assistant("old answer"));
                data.add_message(SessionMessage::user("new question"));
                let mut call_msg = SessionMessage::assistant("");
                call_msg.tool_calls = Some(vec![ToolCall::new("tc1", "lookup", "{}")]);
                data.add_message(call_msg);
                let mut tool_msg = SessionMessage::new("tool", "lookup result");
                tool_msg.tool_call_id = Some("tc1".to_string());
                data.add_message(tool_msg);
                data.add_message(SessionMessage::assistant("new answer"));
            }),
        )
        .await?;

    let trimmed = capped.load("trimmed-session").await?;
    assert_eq!(trimmed.messages.len(), 4);
    assert_eq!(trimmed.messages[0].role, "user");
    assert_eq!(trimmed.messages[0].content, "new question");
    assert_eq!(trimmed.messages[1].role, "assistant");
    assert!(trimmed.messages[1].tool_calls.is_some());
    assert_eq!(trimmed.messages[2].role, "tool");
    assert_eq!(trimmed.messages[2].tool_call_id.as_deref(), Some("tc1"));
    assert_eq!(trimmed.messages[3].role, "assistant");
    assert_eq!(trimmed.messages[3].content, "new answer");

    // list(limit) returns newest updated_at first, bounded by limit.
    for (id, ts) in [
        ("s-oldest", "2026-01-01T00:00:00Z"),
        ("s-middle", "2026-06-01T00:00:00Z"),
        ("s-newest", "2027-01-01T00:00:00Z"),
    ] {
        let mut s = SessionData::new(id);
        s.agent_name = Some("list-agent".to_string());
        s.updated_at = ts.to_string();
        s.messages.push(SessionMessage::user("hi"));
        store.save(&s).await?;
    }
    // Delete earlier stress sessions so ordering assertion is exact.
    store.delete("concurrent-session").await?;
    store.delete("trimmed-session").await?;

    let top2 = store.list(2).await?;
    assert_eq!(top2.len(), 2);
    assert_eq!(top2[0].session_id, "s-newest");
    assert_eq!(top2[1].session_id, "s-middle");
    assert_eq!(top2[0].agent_name.as_deref(), Some("list-agent"));
    assert_eq!(top2[0].message_count, 1);

    // Delete removes session and is idempotent.
    store.delete("s-newest").await?;
    assert!(!store.exists("s-newest").await);
    store.delete("s-newest").await?;

    Ok(())
}

#[tokio::test]
async fn sqlite_checkpoint_store_crud_and_validation() -> Result<()> {
    let db = SqliteDatabase::open_in_memory()?;
    let store: SqliteCheckpointStore = db.checkpoint_store();

    for bad in ["", "   "] {
        assert!(matches!(store.load(bad).await, Err(Error::Config(_))));
        assert!(matches!(store.delete(bad).await, Err(Error::Config(_))));
        assert!(matches!(
            store.save(&RunCheckpoint::new(bad, "agent")).await,
            Err(Error::Config(_))
        ));
    }

    assert!(store.load("run-1").await?.is_none());

    let mut cp = RunCheckpoint::new("run-1", "worker");
    cp.step = 1;
    cp.messages = vec![Message::user("hello")];
    store.save(&cp).await?;

    // Atomic upsert updates existing row.
    cp.step = 2;
    cp.status = CheckpointStatus::Completed;
    cp.final_text = Some("done".to_string());
    store.save(&cp).await?;

    let loaded = store.load("run-1").await?.expect("checkpoint exists");
    assert_eq!(loaded.step, 2);
    assert_eq!(loaded.status, CheckpointStatus::Completed);
    assert_eq!(loaded.final_text.as_deref(), Some("done"));

    // Idempotent delete.
    store.delete("run-1").await?;
    assert!(store.load("run-1").await?.is_none());
    store.delete("run-1").await?;

    Ok(())
}

#[tokio::test]
async fn sqlite_memory_adapter_turns_namespaces_and_fts5_hostile_queries() -> Result<()> {
    let db = SqliteDatabase::open_in_memory()?;
    let ns_a: SqliteMemoryAdapter = db.memory_adapter_for("alpha");
    let ns_b: SqliteMemoryAdapter = db.memory_adapter_for("beta");
    let default_ns = db.memory_adapter();
    assert_eq!(default_ns.namespace(), "default");

    // Transactional store_turn preserves exact order.
    ns_a.store_turn(vec![
        Message::user("Explain SQLite WAL mode"),
        Message::assistant("WAL allows concurrent readers with a single writer."),
    ])
    .await?;
    ns_b.store_short_term(Message::user("Unrelated beta message about SQLite"))
        .await?;

    let a_msgs = ns_a.get_short_term().await?;
    assert_eq!(a_msgs.len(), 2);
    assert_eq!(a_msgs[0].role, Role::User);
    assert_eq!(a_msgs[1].role, Role::Assistant);

    // Short-term search is case-insensitive, relevance-ranked, bounded, and namespace-isolated.
    let st_hits = ns_a.search_short_term("sqlite wal", 1).await?;
    assert_eq!(st_hits.len(), 1);
    assert!(st_hits[0].content.contains("SQLite WAL"));

    // Clearing alpha does not affect beta.
    ns_a.clear_short_term().await?;
    assert!(ns_a.get_short_term().await?.is_empty());
    assert_eq!(ns_b.get_short_term().await?.len(), 1);

    // FTS5 long-term storage, BM25 ranking, and namespace isolation.
    ns_a.store_long_term(
        "Rust ownership guarantees memory safety without garbage collection.",
        Some(json!({"topic": "rust"})),
    )
    .await?;
    ns_a.store_long_term(
        "Rust SQLite FTS5 provides fast BM25 full-text search in Rust.",
        Some(json!({"topic": "sqlite"})),
    )
    .await?;
    ns_a.store_long_term("Gardening tips for spring tomatoes.", None)
        .await?;
    ns_a.store_long_term("Edge case markers: *** () :: \"quoted\"", None)
        .await?;
    ns_b.store_long_term("Beta namespace also mentions Rust SQLite FTS5.", None)
        .await?;

    let ranked = ns_a.search_long_term("Rust SQLite FTS5", 5).await?;
    assert!(ranked.len() >= 2);
    assert!(
        ranked[0].contains("FTS5"),
        "expected BM25 to rank the doc matching all terms first, got: {ranked:?}"
    );
    assert!(
        ranked.iter().all(|doc| !doc.contains("Beta namespace")),
        "namespace isolation violated: {ranked:?}"
    );

    // Hostile FTS5 punctuation / operator query MUST NOT fail.
    let hostile = ns_a.search_long_term("a:b (c) * \"d\" OR NOT", 5).await?;
    assert!(hostile.len() <= 5);

    // Punctuation-only query with zero FTS tokens falls back to escaped LIKE search cleanly.
    let punct_hits = ns_a.search_long_term("*** () ::", 5).await?;
    assert_eq!(punct_hits.len(), 1);
    assert!(punct_hits[0].contains("Edge case markers"));

    Ok(())
}

#[tokio::test]
async fn sqlite_vector_store_crud_validation_isolation_and_knowledge_integration() -> Result<()> {
    let dir = TestDir::new("vector-store");
    let db_path = dir.db_path("vectors.db");

    let db1 = SqliteDatabase::open(&db_path)?;
    let db2 = SqliteDatabase::open(&db_path)?;

    let store1: SqliteVectorStore = db1.vector_store_for("docs");
    let store1_other_handle: SqliteVectorStore = db2.vector_store_for("docs");
    let store_isolated: SqliteVectorStore = db1.vector_store_for("other-ns");

    assert!(store1.is_empty().await?);
    assert_eq!(store1.len().await?, 0);
    assert!(store1_other_handle.is_empty().await?);

    // Add + metadata + cross-handle live is_empty()/len() visibility.
    let mut rec1 = VectorRecord::new("v1", "Rust borrow checker", vec![1.0, 0.0, 0.0]);
    rec1.metadata.insert("lang".into(), "rust".into());
    assert_eq!(store1.add(rec1).await?, "v1");

    assert!(!store1_other_handle.is_empty().await?);
    assert_eq!(store1_other_handle.len().await?, 1);
    assert!(store_isolated.is_empty().await?);

    // Upsert replaces text, embedding, and metadata.
    let mut rec1_updated =
        VectorRecord::new("v1", "Rust borrow checker updated", vec![0.9, 0.1, 0.0]);
    rec1_updated.metadata.insert("lang".into(), "rust-2024".into());
    store1.add(rec1_updated).await?;
    assert_eq!(store1.len().await?, 1);

    let fetched = store1.get("v1").await?.expect("record v1");
    assert_eq!(fetched.text, "Rust borrow checker updated");
    assert_eq!(fetched.metadata.get("lang").map(String::as_str), Some("rust-2024"));

    // Add second vector and verify cosine similarity ordering.
    store1
        .add(VectorRecord::new("v2", "SQLite WAL", vec![0.0, 1.0, 0.0]))
        .await?;
    let hits = store1.search(&[0.0, 1.0, 0.0], 2).await?;
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].id, "v2");
    assert!((hits[0].score - 1.0).abs() < 1e-5);
    assert_eq!(hits[1].id, "v1");

    // Dimension mismatch rejected on add and search.
    assert!(matches!(
        store1
            .add(VectorRecord::new("bad-dim", "wrong", vec![1.0, 2.0]))
            .await,
        Err(Error::Embedding(_))
    ));
    assert!(matches!(
        store1.search(&[1.0, 2.0], 5).await,
        Err(Error::Embedding(_))
    ));

    // Empty vector, NaN, and Infinity rejected cleanly.
    for bad_vec in [vec![], vec![f32::NAN, 0.0, 0.0], vec![f32::INFINITY, 0.0, 0.0]] {
        assert!(matches!(
            store1
                .add(VectorRecord::new("bad-val", "bad", bad_vec.clone()))
                .await,
            Err(Error::Embedding(_))
        ));
        assert!(matches!(
            store1.search(&bad_vec, 5).await,
            Err(Error::Embedding(_))
        ));
    }

    // Separate namespace allows a different dimensionality cleanly.
    store_isolated
        .add(VectorRecord::new("iso-1", "2d record", vec![1.0, 0.0]))
        .await?;
    assert_eq!(store_isolated.len().await?, 1);
    assert_eq!(store1.len().await?, 2);

    // get_all, delete, clear scoped to namespace.
    assert_eq!(store1.get_all(10).await?.len(), 2);
    assert_eq!(store1.get_all(1).await?.len(), 1);
    assert!(store1.delete("v1").await?);
    assert!(!store1.delete("v1").await?);
    assert_eq!(store1.len().await?, 1);
    store1.clear().await?;
    assert!(store1.is_empty().await?);
    assert_eq!(store_isolated.len().await?, 1);

    // Arc<dyn VectorStoreProtocol> + Knowledge::new().vector_store(...) integration.
    let shared_store: Arc<dyn VectorStoreProtocol> = Arc::new(db1.vector_store_for("kb"));
    let mut knowledge = Knowledge::new()
        .embedding_provider(Arc::new(KeywordEmbeddingProvider))
        .vector_store(Arc::clone(&shared_store))
        .build()?;

    let mut meta = HashMap::new();
    meta.insert("category".to_string(), "database".to_string());
    knowledge.add(
        "SQLite uses WAL mode for high-concurrency embedded persistence.",
        Some(meta),
    )?;
    knowledge.add("Mars rockets require orbital mechanics calculations.", None)?;
    knowledge.index().await?;

    assert!(!shared_store.is_empty().await?);
    let retrieval = knowledge.retrieve("How does SQLite WAL work?", 1).await?;
    assert_eq!(retrieval.items.len(), 1);
    assert!(retrieval.items[0].text.contains("SQLite"));

    Ok(())
}

#[cfg(unix)]
#[test]
fn created_database_file_has_owner_private_0600_permissions() -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let dir = TestDir::new("unix-perms");
    let db_path = dir.db_path("private/secret.db");
    let _db = SqliteDatabase::open(&db_path)?;

    let file_mode = std::fs::metadata(&db_path)
        .expect("stat db file")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        file_mode, 0o600,
        "expected owner-private 0o600 permissions on db file, got {file_mode:#o}"
    );

    let parent_mode = std::fs::metadata(db_path.parent().expect("parent dir"))
        .expect("stat parent dir")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        parent_mode, 0o700,
        "expected owner-private 0o700 permissions on parent dir, got {parent_mode:#o}"
    );
    Ok(())
}

#[test]
fn works_outside_tokio_runtime_via_futures_executor_block_on() -> Result<()> {
    let db = SqliteDatabase::open_in_memory()?;
    let sessions = db.session_store();
    let checkpoints = db.checkpoint_store();
    let memory = db.memory_adapter();
    let vectors = db.vector_store();

    futures::executor::block_on(async move {
        // SessionStore
        sessions
            .update(
                "non-tokio-sess",
                Box::new(|s| s.add_message(SessionMessage::user("hello"))),
            )
            .await?;
        assert!(sessions.exists("non-tokio-sess").await);
        assert_eq!(sessions.load("non-tokio-sess").await?.messages.len(), 1);

        // CheckpointStore
        let cp = RunCheckpoint::new("non-tokio-run", "agent");
        checkpoints.save(&cp).await?;
        assert!(checkpoints.load("non-tokio-run").await?.is_some());

        // MemoryAdapter
        memory
            .store_turn(vec![Message::user("q"), Message::assistant("a")])
            .await?;
        assert_eq!(memory.get_short_term().await?.len(), 2);
        memory.store_long_term("stored without tokio", None).await?;
        assert_eq!(memory.search_long_term("tokio", 5).await?.len(), 1);

        // VectorStoreProtocol
        vectors
            .add(VectorRecord::new("v1", "inline", vec![1.0, 0.0]))
            .await?;
        assert_eq!(vectors.len().await?, 1);
        assert!(!vectors.is_empty().await?);
        assert_eq!(vectors.search(&[1.0, 0.0], 1).await?.len(), 1);

        Result::Ok(())
    })
}

#[tokio::test]
async fn zero_norm_limit_zero_and_nul_query_edge_cases() -> Result<()> {
    let db = SqliteDatabase::open_in_memory()?;
    let sessions = db.session_store();
    let memory = db.memory_adapter();
    let vectors = db.vector_store();

    sessions.save(&SessionData::new("s1")).await?;
    assert!(sessions.list(0).await?.is_empty());

    memory.store_short_term(Message::user("hello")).await?;
    memory.store_long_term("secret long-term fact", None).await?;
    assert!(memory.search_short_term("hello", 0).await?.is_empty());
    assert!(memory.search_long_term("secret", 0).await?.is_empty());
    assert!(
        memory.search_long_term("\0", 5).await?.is_empty(),
        "NUL-only query must not act like a wildcard"
    );

    vectors
        .add(VectorRecord::new("zero", "zero vector", vec![0.0, 0.0, 0.0]))
        .await?;
    let hits = vectors.search(&[0.0, 0.0, 0.0], 5).await?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].score, 0.0);
    assert!(hits[0].score.is_finite());
    assert!(vectors.search(&[1.0, 0.0, 0.0], 0).await?.is_empty());
    assert!(vectors.get_all(0).await?.is_empty());

    Ok(())
}
