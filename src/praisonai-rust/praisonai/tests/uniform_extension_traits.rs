//! Tests for uniform async/`&self` extension traits and universal `Arc<T>` blanket impls.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use praisonai::conditions::{
    ConditionProtocol, DictCondition, ExpressionCondition, RoutingConditionProtocol,
};
use praisonai::embedding::EmbeddingProvider;
use praisonai::eval::{AccuracyEvaluator, AccuracyResult, Evaluator};
use praisonai::guardrails::{AsyncGuardrail, Guardrail, LengthGuardrail, LlmGuardrail};
use praisonai::knowledge::{
    AddResult, InMemoryVectorStore, Knowledge, KnowledgeStoreProtocol, RerankerProtocol,
    RetrieverProtocol, SearchResult, SearchResultItem, SimpleReranker, VectorRecord,
    VectorStoreProtocol,
};
use praisonai::llm::{LlmProvider, Message, MockLlmProvider};
use praisonai::memory::{InMemoryAdapter, Memory, MemoryAdapter};
use praisonai::sandbox::{ResourceLimits, SandboxProtocol, SandboxResult, SandboxStatusInfo};
use praisonai::session::{
    FileSessionStore, InMemorySessionStore, SessionData, SessionMessage, SessionStore,
};
use praisonai::streaming::{
    AsyncStreamCallback, StreamCallback, StreamEvent, StreamEventType,
};
use praisonai::tools::{FunctionTool, Tool};
use praisonai::trace::{
    ConsoleExporter, ContextEvent, ContextEventType, ContextListSink, ContextTraceSinkProtocol,
    TraceContext, TraceExporter,
};
use praisonai::{async_trait, Agent, MemoryConfig, Result};

fn assert_session_store<T: SessionStore>(_: &T) {}
fn assert_memory_adapter<T: MemoryAdapter>(_: &T) {}
fn assert_llm_provider<T: LlmProvider>(_: &T) {}
fn assert_embedding_provider<T: EmbeddingProvider>(_: &T) {}
fn assert_tool<T: Tool>(_: &T) {}
fn assert_vector_store<T: VectorStoreProtocol>(_: &T) {}
fn assert_retriever<T: RetrieverProtocol>(_: &T) {}
fn assert_reranker<T: RerankerProtocol>(_: &T) {}
fn assert_knowledge_store<T: KnowledgeStoreProtocol>(_: &T) {}
fn assert_sandbox<T: SandboxProtocol>(_: &T) {}
fn assert_guardrail<T: Guardrail>(_: &T) {}
fn assert_async_guardrail<T: AsyncGuardrail>(_: &T) {}
fn assert_condition<T: ConditionProtocol>(_: &T) {}
fn assert_routing_condition<T: RoutingConditionProtocol>(_: &T) {}
fn assert_evaluator<T: Evaluator + Send + Sync>(_: &T) {}
fn assert_trace_exporter<T: TraceExporter>(_: &T) {}
fn assert_context_trace_sink<T: ContextTraceSinkProtocol>(_: &T) {}
fn assert_stream_callback<T: StreamCallback>(_: &T) {}
fn assert_async_stream_callback<T: AsyncStreamCallback>(_: &T) {}

struct DummyEmbeddingProvider;

#[async_trait]
impl EmbeddingProvider for DummyEmbeddingProvider {
    async fn embed_texts(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| vec![t.len() as f32]).collect())
    }
}

struct DummySandbox {
    running: AtomicBool,
}

#[async_trait]
impl SandboxProtocol for DummySandbox {
    fn is_available(&self) -> bool {
        true
    }
    fn sandbox_type(&self) -> &str {
        "dummy"
    }
    async fn start(&self) -> Result<()> {
        self.running.store(true, Ordering::SeqCst);
        Ok(())
    }
    async fn stop(&self) -> Result<()> {
        self.running.store(false, Ordering::SeqCst);
        Ok(())
    }
    async fn execute(
        &self,
        _code: &str,
        _language: &str,
        _limits: Option<ResourceLimits>,
        _env: Option<HashMap<String, String>>,
        _working_dir: Option<String>,
    ) -> Result<SandboxResult> {
        Ok(SandboxResult::new())
    }
    async fn execute_file(
        &self,
        _file_path: &str,
        _args: Option<Vec<String>>,
        _limits: Option<ResourceLimits>,
        _env: Option<HashMap<String, String>>,
    ) -> Result<SandboxResult> {
        Ok(SandboxResult::new())
    }
    async fn run_command(
        &self,
        _command: &str,
        _limits: Option<ResourceLimits>,
        _env: Option<HashMap<String, String>>,
        _working_dir: Option<String>,
    ) -> Result<SandboxResult> {
        Ok(SandboxResult::new())
    }
    async fn write_file(&self, _path: &str, _content: &[u8]) -> Result<bool> {
        Ok(true)
    }
    async fn read_file(&self, _path: &str) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    async fn list_files(&self, _path: &str) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn get_status(&self) -> SandboxStatusInfo {
        SandboxStatusInfo {
            available: true,
            sandbox_type: "dummy".to_string(),
            running: self.running.load(Ordering::SeqCst),
            resource_usage: None,
        }
    }
    async fn cleanup(&self) -> Result<()> {
        self.running.store(false, Ordering::SeqCst);
        Ok(())
    }
    async fn reset(&self) -> Result<()> {
        self.running.store(false, Ordering::SeqCst);
        Ok(())
    }
}

struct DummyKnowledgeStore;

#[async_trait]
impl KnowledgeStoreProtocol for DummyKnowledgeStore {
    async fn search(
        &self,
        query: &str,
        _user_id: Option<&str>,
        _agent_id: Option<&str>,
        _limit: usize,
    ) -> Result<SearchResult> {
        Ok(SearchResult::new(query, Vec::new()))
    }
    async fn add(
        &self,
        _content: &str,
        _user_id: Option<&str>,
        _agent_id: Option<&str>,
        _metadata: Option<HashMap<String, String>>,
    ) -> Result<AddResult> {
        Ok(AddResult::success("1"))
    }
    async fn get(&self, _item_id: &str) -> Result<Option<SearchResultItem>> {
        Ok(None)
    }
    async fn get_all(
        &self,
        _user_id: Option<&str>,
        _agent_id: Option<&str>,
        _limit: usize,
    ) -> Result<SearchResult> {
        Ok(SearchResult::default())
    }
    async fn update(&self, item_id: &str, _content: &str) -> Result<AddResult> {
        Ok(AddResult::success(item_id))
    }
    async fn delete(&self, _item_id: &str) -> Result<bool> {
        Ok(true)
    }
    async fn delete_all(&self, _user_id: Option<&str>, _agent_id: Option<&str>) -> Result<bool> {
        Ok(true)
    }
}

struct CountingCallback(AtomicUsize);

impl StreamCallback for CountingCallback {
    fn on_event(&self, _event: &StreamEvent) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl AsyncStreamCallback for CountingCallback {
    async fn on_event(&self, _event: &StreamEvent) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn arc_dyn_blanket_impls_work_across_all_core_traits() {
    let session_store: Arc<dyn SessionStore> = Arc::new(InMemorySessionStore::new());
    assert_session_store(&session_store);
    assert!(!session_store.exists("missing").await);

    let memory_adapter: Arc<dyn MemoryAdapter> = Arc::new(InMemoryAdapter::default());
    assert_memory_adapter(&memory_adapter);
    memory_adapter
        .store_short_term(Message::user("hi"))
        .await
        .unwrap();
    assert_eq!(memory_adapter.get_short_term().await.unwrap().len(), 1);
    let mem = Memory::new(Arc::clone(&memory_adapter), MemoryConfig::default());
    assert_eq!(mem.history().await.unwrap().len(), 1);

    let llm: Arc<dyn LlmProvider> = Arc::new(MockLlmProvider::with_response("ok"));
    assert_llm_provider(&llm);
    assert_eq!(
        llm.chat(&[Message::user("hi")], None).await.unwrap().content,
        "ok"
    );

    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(DummyEmbeddingProvider);
    assert_embedding_provider(&embedder);
    assert_eq!(embedder.embed_texts(&["abc"]).await.unwrap(), vec![vec![3.0]]);

    let tool: Arc<dyn Tool> = Arc::new(FunctionTool::new(
        "echo",
        "Echoes",
        serde_json::json!({"type": "object"}),
        |args| async move { Ok(args) },
    ));
    assert_tool(&tool);
    assert_eq!(tool.name(), "echo");

    let vector_store: Arc<dyn VectorStoreProtocol> = Arc::new(InMemoryVectorStore::new());
    assert_vector_store(&vector_store);
    assert!(vector_store.is_empty().await.unwrap());
    vector_store
        .add(VectorRecord::new("v1", "hello", vec![1.0, 0.0]))
        .await
        .unwrap();
    assert_eq!(vector_store.len().await.unwrap(), 1);
    assert!(!vector_store.is_empty().await.unwrap());

    let boxed_store: Box<dyn VectorStoreProtocol> = Box::new(InMemoryVectorStore::new());
    assert_vector_store(&boxed_store);
    assert!(boxed_store.is_empty().await.unwrap());

    // KnowledgeBuilder::vector_store accepts concrete, Arc<dyn>, and Box<dyn> stores.
    let embedder_for_kb: Arc<dyn EmbeddingProvider> = Arc::new(DummyEmbeddingProvider);
    let _ = Knowledge::new()
        .embedding_provider(Arc::clone(&embedder_for_kb))
        .vector_store(InMemoryVectorStore::new())
        .build()
        .unwrap();
    let _ = Knowledge::new()
        .embedding_provider(Arc::clone(&embedder_for_kb))
        .vector_store(Arc::clone(&vector_store))
        .build()
        .unwrap();
    let _ = Knowledge::new()
        .embedding_provider(embedder_for_kb)
        .vector_store(boxed_store)
        .build()
        .unwrap();

    let knowledge = Knowledge::new().build().unwrap();
    let retriever: Arc<dyn RetrieverProtocol> = Arc::new(knowledge);
    assert_retriever(&retriever);
    let _ = retriever.retrieve("hello", 5).await.unwrap();

    let reranker: Arc<dyn RerankerProtocol> = Arc::new(SimpleReranker::new());
    assert_reranker(&reranker);
    let reranked = reranker
        .rerank("hello", vec![SearchResultItem::new("1", "hello", 0.5)], 1)
        .await
        .unwrap();
    assert_eq!(reranked.items.len(), 1);

    let knowledge_store: Arc<dyn KnowledgeStoreProtocol> = Arc::new(DummyKnowledgeStore);
    assert_knowledge_store(&knowledge_store);
    assert!(knowledge_store.add("doc", None, None, None).await.unwrap().success);

    let sandbox: Arc<dyn SandboxProtocol> = Arc::new(DummySandbox {
        running: AtomicBool::new(false),
    });
    assert_sandbox(&sandbox);
    sandbox.start().await.unwrap();
    assert!(sandbox.get_status().running);
    sandbox.stop().await.unwrap();
    assert!(!sandbox.get_status().running);

    let guardrail: Arc<dyn Guardrail> = Arc::new(LengthGuardrail::new().min(1));
    assert_guardrail(&guardrail);
    assert!(guardrail.validate("ok").is_success());

    let async_guardrail: Arc<dyn AsyncGuardrail> = Arc::new(LlmGuardrail::new(
        Arc::new(MockLlmProvider::with_response("PASS")),
        "be nice",
    ));
    assert_async_guardrail(&async_guardrail);
    assert!(async_guardrail.validate("hello").await.is_success());

    let condition: Arc<dyn ConditionProtocol> = Arc::new(ExpressionCondition::new("score > 5"));
    assert_condition(&condition);
    let ctx = HashMap::from([("score".to_string(), serde_json::json!(10))]);
    assert!(condition.evaluate(&ctx));

    let routing: Arc<dyn RoutingConditionProtocol> =
        Arc::new(DictCondition::new("status").when("ok", vec!["next".to_string()]));
    assert_routing_condition(&routing);
    let rctx = HashMap::from([("status".to_string(), serde_json::json!("ok"))]);
    assert_eq!(routing.get_target(&rctx), vec!["next"]);

    let evaluator: Arc<dyn Evaluator<Result = Result<AccuracyResult>>> = Arc::new(
        AccuracyEvaluator::new()
            .input("q")
            .expected("4")
            .actual("4")
            .build(),
    );
    assert_evaluator(&evaluator);
    assert!(evaluator.evaluate().unwrap().passed);

    let exporter: Arc<dyn TraceExporter> = Arc::new(ConsoleExporter);
    assert_trace_exporter(&exporter);
    let trace_ctx = TraceContext::new("t");
    exporter.export(&trace_ctx).unwrap();

    let sink: Arc<dyn ContextTraceSinkProtocol> = Arc::new(ContextListSink::new());
    assert_context_trace_sink(&sink);
    sink.record(ContextEvent::new(ContextEventType::Custom, "ev"));
    assert_eq!(sink.events().len(), 1);
    sink.clear();
    assert!(sink.events().is_empty());

    let sync_cb: Arc<dyn StreamCallback> = Arc::new(CountingCallback(AtomicUsize::new(0)));
    assert_stream_callback(&sync_cb);
    sync_cb.on_event(&StreamEvent::new(StreamEventType::RequestStart));

    let async_cb: Arc<dyn AsyncStreamCallback> = Arc::new(CountingCallback(AtomicUsize::new(0)));
    assert_async_stream_callback(&async_cb);
    async_cb
        .on_event(&StreamEvent::new(StreamEventType::StreamEnd))
        .await;
}

#[tokio::test]
async fn session_store_async_round_trip_and_builder_compatibility() {
    let dir = std::env::temp_dir().join(format!(
        "praisonai-uniform-session-{}",
        uuid::Uuid::new_v4()
    ));

    // Round-trip for both FileSessionStore and InMemorySessionStore through Arc<dyn SessionStore>.
    let stores: Vec<Arc<dyn SessionStore>> = vec![
        Arc::new(FileSessionStore::with_dir(&dir)),
        Arc::new(InMemorySessionStore::new()),
    ];
    for store in &stores {
        let mut data = SessionData::new("roundtrip");
        data.add_message(SessionMessage::user("hello"));
        store.save(&data).await.unwrap();
        assert!(store.exists("roundtrip").await);

        let updated = store
            .update(
                "roundtrip",
                Box::new(|d| d.add_message(SessionMessage::assistant("world"))),
            )
            .await
            .unwrap();
        assert_eq!(updated.messages.len(), 2);

        let loaded = store.load("roundtrip").await.unwrap();
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].content, "hello");
        assert_eq!(loaded.messages[1].content, "world");

        let mut trimmed = loaded.clone();
        trimmed.keep_newest(1);
        assert_eq!(trimmed.messages.len(), 1);
        assert_eq!(trimmed.messages[0].content, "world");

        let listed = store.list(10).await.unwrap();
        assert_eq!(listed.len(), 1);

        store.delete("roundtrip").await.unwrap();
        assert!(!store.exists("roundtrip").await);
    }

    // AgentBuilder::session_store accepts both concrete FileSessionStore and Arc<dyn SessionStore>.
    let concrete_agent = Agent::new()
        .llm_provider(Arc::new(MockLlmProvider::with_response("from-concrete")))
        .session_id("concrete-id")
        .session_store(FileSessionStore::with_dir(&dir))
        .build()
        .unwrap();
    assert_eq!(concrete_agent.chat("hi").await.unwrap(), "from-concrete");

    let shared_store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::with_dir(&dir));
    let arc_agent = Agent::new()
        .llm_provider(Arc::new(MockLlmProvider::with_response("from-arc")))
        .session_id("concrete-id")
        .session_store(Arc::clone(&shared_store))
        .build()
        .unwrap();
    assert_eq!(arc_agent.chat("again").await.unwrap(), "from-arc");
    assert_eq!(shared_store.load("concrete-id").await.unwrap().messages.len(), 4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_shared_access_on_memory_adapter_and_vector_store() {
    let memory: Arc<dyn MemoryAdapter> = Arc::new(InMemoryAdapter::new(200));
    let vectors: Arc<dyn VectorStoreProtocol> = Arc::new(InMemoryVectorStore::new());

    let mut set = tokio::task::JoinSet::new();
    for worker in 0..8usize {
        let mem = Arc::clone(&memory);
        let vec_store = Arc::clone(&vectors);
        set.spawn(async move {
            for i in 0..10usize {
                let label = format!("w{worker}-m{i}");
                mem.store_short_term(Message::user(&label)).await.unwrap();
                let _ = mem.get_short_term().await.unwrap();

                vec_store
                    .add(VectorRecord::new(&label, &label, vec![1.0, worker as f32, i as f32]))
                    .await
                    .unwrap();
                let _ = vec_store.search(&[1.0, 0.0, 0.0], 5).await.unwrap();
            }
        });
    }
    while let Some(res) = set.join_next().await {
        res.unwrap();
    }

    assert_eq!(memory.get_short_term().await.unwrap().len(), 80);
    assert_eq!(vectors.len().await.unwrap(), 80);
}
