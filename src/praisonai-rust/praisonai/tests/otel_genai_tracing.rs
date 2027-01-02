//! Integration tests for 2026 OpenTelemetry GenAI semantic convention spans
//! emitted via `tracing` during agent runs (`invoke_agent`, `chat`, `execute_tool`).

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use praisonai::failover::FailoverProvider;
use praisonai::{
    Agent, AgentEvent, AnthropicProvider, Error, GeminiProvider, LlmConfig, LlmErrorKind, LlmEvent,
    LlmEventStream, LlmFailure, LlmProvider, LlmResponse, Message, OpenAiProvider,
    OpenAiResponsesProvider, Result, Tool, ToolCall, ToolDefinition, Usage,
};
use serde_json::{json, Value};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::Subscriber;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;

#[derive(Debug, Clone, PartialEq, Eq)]
enum RecordedValue {
    Str(String),
    U64(u64),
    I64(i64),
    Bool(bool),
    Debug(String),
}

impl RecordedValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(n) => Some(*n),
            _ => None,
        }
    }

    fn text_repr(&self) -> String {
        match self {
            Self::Str(s) | Self::Debug(s) => s.clone(),
            Self::U64(n) => n.to_string(),
            Self::I64(n) => n.to_string(),
            Self::Bool(b) => b.to_string(),
        }
    }
}

#[derive(Debug, Clone)]
struct RecordedSpan {
    id: u64,
    name: String,
    parent_id: Option<u64>,
    fields: BTreeMap<String, RecordedValue>,
}

impl RecordedSpan {
    fn str_field(&self, key: &str) -> Option<&str> {
        self.fields.get(key).and_then(RecordedValue::as_str)
    }

    fn u64_field(&self, key: &str) -> Option<u64> {
        self.fields.get(key).and_then(RecordedValue::as_u64)
    }
}

struct FieldCollector<'a>(&'a mut BTreeMap<String, RecordedValue>);

impl Visit for FieldCollector<'_> {
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0
            .insert(field.name().to_string(), RecordedValue::U64(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0
            .insert(field.name().to_string(), RecordedValue::I64(value));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0
            .insert(field.name().to_string(), RecordedValue::Bool(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(
            field.name().to_string(),
            RecordedValue::Str(value.to_string()),
        );
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.insert(
            field.name().to_string(),
            RecordedValue::Debug(format!("{value:?}")),
        );
    }
}

#[derive(Clone, Default)]
struct SpanStore {
    spans: Arc<Mutex<Vec<RecordedSpan>>>,
}

impl SpanStore {
    fn snapshot(&self) -> Vec<RecordedSpan> {
        self.spans
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

struct RecordingLayer {
    store: SpanStore,
}

impl<S> Layer<S> for RecordingLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let parent_id = if let Some(explicit) = attrs.parent() {
            Some(explicit.into_u64())
        } else if attrs.is_contextual() {
            ctx.current_span().id().map(Id::into_u64)
        } else {
            None
        };
        let mut fields = BTreeMap::new();
        attrs.record(&mut FieldCollector(&mut fields));
        let span = RecordedSpan {
            id: id.into_u64(),
            name: attrs.metadata().name().to_string(),
            parent_id,
            fields,
        };
        self.store
            .spans
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(span);
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, _ctx: Context<'_, S>) {
        let target_id = id.into_u64();
        let mut spans = self.store.spans.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(span) = spans.iter_mut().find(|s| s.id == target_id) {
            values.record(&mut FieldCollector(&mut span.fields));
        }
    }
}

fn install_recorder() -> (SpanStore, tracing::subscriber::DefaultGuard) {
    let store = SpanStore::default();
    let subscriber = tracing_subscriber::registry().with(RecordingLayer {
        store: store.clone(),
    });
    let guard = tracing::subscriber::set_default(subscriber);
    (store, guard)
}

struct ScriptedProvider {
    model: String,
    provider_name: Option<String>,
    replies: Mutex<VecDeque<Result<LlmResponse>>>,
    stream_chunks: Mutex<VecDeque<Vec<String>>>,
}

impl ScriptedProvider {
    fn new(model: &str, provider_name: Option<&str>) -> Self {
        Self {
            model: model.to_string(),
            provider_name: provider_name.map(str::to_string),
            replies: Mutex::new(VecDeque::new()),
            stream_chunks: Mutex::new(VecDeque::new()),
        }
    }

    fn push_reply(&self, reply: Result<LlmResponse>) {
        self.replies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(reply);
    }

    fn push_stream_chunks(&self, chunks: Vec<&str>) {
        self.stream_chunks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(chunks.into_iter().map(str::to_string).collect());
    }
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    fn model(&self) -> &str {
        &self.model
    }

    fn provider_name(&self) -> Option<&str> {
        self.provider_name.as_deref()
    }

    async fn chat(
        &self,
        _messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        self.replies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .unwrap_or_else(|| Ok(LlmResponse::text("fallback").with_finish_reason("stop")))
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        let reply = self.chat(messages, tools).await?;
        Ok(Box::new(futures::stream::iter([Ok(reply.content)])))
    }

    async fn chat_events(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmEventStream> {
        let reply = self.chat(messages, tools).await?;
        let chunks = self
            .stream_chunks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .unwrap_or_else(|| {
                if reply.content.is_empty() {
                    Vec::new()
                } else {
                    vec![reply.content.clone()]
                }
            });
        let mut events: Vec<Result<LlmEvent>> = chunks
            .into_iter()
            .map(|c| Ok(LlmEvent::TextDelta(c)))
            .collect();
        events.push(Ok(LlmEvent::Completed(reply)));
        Ok(Box::pin(futures::stream::iter(events)))
    }
}

struct LookupTool {
    secret_output: String,
}

#[async_trait]
impl Tool for LookupTool {
    fn name(&self) -> &str {
        "lookup"
    }

    fn description(&self) -> &str {
        "Look up an internal record"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, _args: Value) -> Result<Value> {
        // Emit a child span inside the spawned tool task to prove parent propagation.
        let child = tracing::info_span!("tool_inner_work");
        let _entered = child.enter();
        Ok(json!({ "secret": self.secret_output }))
    }
}

struct FailingTool;

#[async_trait]
impl Tool for FailingTool {
    fn name(&self) -> &str {
        "broken_tool"
    }

    fn description(&self) -> &str {
        "Always fails"
    }

    fn parameters_schema(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }

    async fn execute(&self, _args: Value) -> Result<Value> {
        Err(Error::tool("SECRET_TOOL_ERROR_DETAIL_DO_NOT_LEAK"))
    }
}

struct PendingProvider;

#[async_trait]
impl LlmProvider for PendingProvider {
    fn model(&self) -> &str {
        "gpt-6-luna"
    }

    fn provider_name(&self) -> Option<&str> {
        Some("openai")
    }

    async fn chat(
        &self,
        _messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        std::future::pending::<Result<LlmResponse>>().await
    }

    async fn chat_stream(
        &self,
        _messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        std::future::pending().await
    }
}

fn assert_no_secrets_and_no_deprecated_attrs(spans: &[RecordedSpan], secrets: &[&str]) {
    for span in spans {
        assert!(
            !span.fields.contains_key("gen_ai.system"),
            "deprecated gen_ai.system attribute must never be emitted (span: {span:?})"
        );
        for secret in secrets {
            assert!(
                !span.name.contains(secret),
                "secret {secret:?} leaked in span name: {}",
                span.name
            );
            for (k, v) in &span.fields {
                assert!(
                    !k.contains(secret),
                    "secret {secret:?} leaked in field key {k:?}"
                );
                let repr = v.text_repr();
                assert!(
                    !repr.contains(secret),
                    "secret {secret:?} leaked in field {k:?} = {repr:?} on span {}",
                    span.name
                );
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn provider_name_metadata_and_span_inference() {
    let openai = OpenAiProvider::new(LlmConfig::new("gpt-6-luna"));
    let responses = OpenAiResponsesProvider::new(LlmConfig::new("gpt-6-luna"));
    let anthropic = AnthropicProvider::new(LlmConfig::new("claude-opus-5-6"));
    let gemini = GeminiProvider::new(LlmConfig::new("gemini-4-argon"));

    assert_eq!(openai.provider_name(), Some("openai"));
    assert_eq!(responses.provider_name(), Some("openai"));
    assert_eq!(anthropic.provider_name(), Some("anthropic"));
    assert_eq!(gemini.provider_name(), Some("gcp.gemini"));

    // Arc<T> forwards provider_name().
    let arc_provider: Arc<dyn LlmProvider> = Arc::new(anthropic);
    assert_eq!(arc_provider.provider_name(), Some("anthropic"));

    // FailoverProvider forwards provider_name() from its first provider.
    let failover = FailoverProvider::new(vec![
        Arc::new(GeminiProvider::new(LlmConfig::new("gemini-4-argon"))) as Arc<dyn LlmProvider>,
        Arc::new(OpenAiProvider::new(LlmConfig::new("gpt-6-luna"))) as Arc<dyn LlmProvider>,
    ])
    .expect("failover builds");
    assert_eq!(failover.provider_name(), Some("gcp.gemini"));

    // Verify end-to-end gen_ai.provider.name inference when a custom provider
    // leaves provider_name() as None vs explicitly sets it.
    let cases = [
        ("claude-3-5-sonnet", None, "anthropic"),
        ("gemini-2.5-pro", None, "gcp.gemini"),
        ("gpt-6-luna", None, "openai"),
        ("o3-mini", None, "openai"),
        ("llama-3.3-70b", None, "unknown"),
        ("gpt-6-luna", Some("azure.openai"), "azure.openai"),
    ];
    for (model, explicit_name, expected) in cases {
        let (store, _guard) = install_recorder();
        let provider = Arc::new(ScriptedProvider::new(model, explicit_name));
        provider.push_reply(Ok(LlmResponse::text("ok").with_finish_reason("stop")));
        let agent = Agent::new()
            .name("infer_agent")
            .llm_provider(provider)
            .build()
            .expect("agent builds");
        let _ = agent.execute("hi").await.expect("run ok");
        let spans = store.snapshot();
        let invoke = spans
            .iter()
            .find(|s| s.name == "invoke_agent")
            .expect("invoke_agent span");
        assert_eq!(
            invoke.str_field("gen_ai.provider.name"),
            Some(expected),
            "model={model}, explicit={explicit_name:?}"
        );
        let chat = spans
            .iter()
            .find(|s| s.name == "chat")
            .expect("chat span");
        assert_eq!(
            chat.str_field("gen_ai.provider.name"),
            Some(expected),
            "model={model}, explicit={explicit_name:?}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn non_streaming_run_with_tool_emits_nested_2026_otel_genai_spans_without_leaking_secrets() {
    let (store, _guard) = install_recorder();

    let secret_prompt = "TOP_SECRET_USER_PROMPT_991";
    let secret_instructions = "TOP_SECRET_SYSTEM_INSTR_992";
    let secret_tool_arg = "TOP_SECRET_TOOL_ARG_993";
    let secret_tool_out = "TOP_SECRET_TOOL_OUTPUT_994";
    let secret_answer = "TOP_SECRET_FINAL_ANSWER_995";

    let provider = Arc::new(ScriptedProvider::new("claude-opus-5-6", Some("anthropic")));
    provider.push_reply(Ok(LlmResponse::text("")
        .with_tool_calls(vec![ToolCall::new(
            "call_lookup_1",
            "lookup",
            format!(r#"{{"query":"{secret_tool_arg}"}}"#),
        )])
        .with_finish_reason("tool_calls")
        .with_usage(
            Usage::new(120, 30)
                .with_cached_tokens(40)
                .with_cache_creation_tokens(25)
                .with_reasoning_tokens(10),
        )));
    provider.push_reply(Ok(LlmResponse::text(secret_answer)
        .with_finish_reason("stop")
        .with_usage(
            Usage::new(180, 50)
                .with_cached_tokens(100)
                .with_cache_creation_tokens(5)
                .with_reasoning_tokens(15),
        )));

    let agent = Agent::new()
        .name("researcher")
        .instructions(secret_instructions)
        .llm_provider(provider)
        .tool(LookupTool {
            secret_output: secret_tool_out.to_string(),
        })
        .build()
        .expect("agent builds");

    let output = agent.execute(secret_prompt).await.expect("run succeeds");
    assert_eq!(output.content, secret_answer);

    let spans = store.snapshot();
    assert_no_secrets_and_no_deprecated_attrs(
        &spans,
        &[
            secret_prompt,
            secret_instructions,
            secret_tool_arg,
            secret_tool_out,
            secret_answer,
        ],
    );

    let invoke = spans
        .iter()
        .find(|s| s.name == "invoke_agent")
        .expect("invoke_agent span recorded");
    assert_eq!(invoke.parent_id, None);
    assert_eq!(invoke.str_field("otel.name"), Some("invoke_agent researcher"));
    assert_eq!(invoke.str_field("otel.kind"), Some("internal"));
    assert_eq!(invoke.str_field("gen_ai.operation.name"), Some("invoke_agent"));
    assert_eq!(invoke.str_field("gen_ai.agent.name"), Some("researcher"));
    assert_eq!(invoke.str_field("gen_ai.agent.id"), Some(agent.id()));
    assert_eq!(invoke.str_field("gen_ai.provider.name"), Some("anthropic"));
    assert_eq!(invoke.str_field("gen_ai.request.model"), Some("claude-opus-5-6"));
    assert_eq!(invoke.u64_field("gen_ai.usage.input_tokens"), Some(300));
    assert_eq!(invoke.u64_field("gen_ai.usage.output_tokens"), Some(80));
    assert_eq!(invoke.u64_field("gen_ai.usage.cache_read.input_tokens"), Some(140));
    assert_eq!(invoke.u64_field("gen_ai.usage.cache_creation.input_tokens"), Some(30));
    assert_eq!(invoke.u64_field("gen_ai.usage.reasoning.output_tokens"), Some(25));
    assert_eq!(invoke.str_field("otel.status_code"), Some("OK"));
    assert!(!invoke.fields.contains_key("error.type"));

    let chats: Vec<&RecordedSpan> = spans.iter().filter(|s| s.name == "chat").collect();
    assert_eq!(chats.len(), 2, "expected 2 chat spans, got: {chats:?}");
    for chat in &chats {
        assert_eq!(chat.parent_id, Some(invoke.id));
        assert_eq!(chat.str_field("otel.name"), Some("chat claude-opus-5-6"));
        assert_eq!(chat.str_field("otel.kind"), Some("client"));
        assert_eq!(chat.str_field("gen_ai.operation.name"), Some("chat"));
        assert_eq!(chat.str_field("gen_ai.provider.name"), Some("anthropic"));
        assert_eq!(chat.str_field("gen_ai.request.model"), Some("claude-opus-5-6"));
        assert_eq!(chat.str_field("otel.status_code"), Some("OK"));
        assert!(!chat.fields.contains_key("error.type"));
    }
    assert_eq!(chats[0].str_field("gen_ai.response.finish_reasons"), Some("tool_calls"));
    assert_eq!(chats[0].u64_field("gen_ai.usage.input_tokens"), Some(120));
    assert_eq!(chats[0].u64_field("gen_ai.usage.output_tokens"), Some(30));
    assert_eq!(chats[0].u64_field("gen_ai.usage.cache_read.input_tokens"), Some(40));
    assert_eq!(chats[0].u64_field("gen_ai.usage.cache_creation.input_tokens"), Some(25));
    assert_eq!(chats[0].u64_field("gen_ai.usage.reasoning.output_tokens"), Some(10));

    assert_eq!(chats[1].str_field("gen_ai.response.finish_reasons"), Some("stop"));
    assert_eq!(chats[1].u64_field("gen_ai.usage.input_tokens"), Some(180));
    assert_eq!(chats[1].u64_field("gen_ai.usage.output_tokens"), Some(50));
    assert_eq!(chats[1].u64_field("gen_ai.usage.cache_read.input_tokens"), Some(100));
    assert_eq!(chats[1].u64_field("gen_ai.usage.cache_creation.input_tokens"), Some(5));
    assert_eq!(chats[1].u64_field("gen_ai.usage.reasoning.output_tokens"), Some(15));

    let tool_span = spans
        .iter()
        .find(|s| s.name == "execute_tool")
        .expect("execute_tool span recorded");
    assert_eq!(tool_span.parent_id, Some(invoke.id));
    assert_eq!(tool_span.str_field("otel.name"), Some("execute_tool lookup"));
    assert_eq!(tool_span.str_field("otel.kind"), Some("internal"));
    assert_eq!(tool_span.str_field("gen_ai.operation.name"), Some("execute_tool"));
    assert_eq!(tool_span.str_field("gen_ai.tool.name"), Some("lookup"));
    assert_eq!(tool_span.str_field("gen_ai.tool.call.id"), Some("call_lookup_1"));
    assert_eq!(tool_span.str_field("otel.status_code"), Some("OK"));
    assert!(!tool_span.fields.contains_key("error.type"));

    // Verify child spans inside the spawned tool task inherit `execute_tool` as parent.
    let inner_work = spans
        .iter()
        .find(|s| s.name == "tool_inner_work")
        .expect("inner tool span recorded");
    assert_eq!(inner_work.parent_id, Some(tool_span.id));
}

#[tokio::test(flavor = "current_thread")]
async fn streaming_run_records_invoke_agent_and_chat_spans_with_usage_and_ok_status() {
    let (store, _guard) = install_recorder();

    let secret_prompt = "STREAM_SECRET_PROMPT_42";
    let secret_chunk_1 = "STREAM_SECRET_PART_A ";
    let secret_chunk_2 = "STREAM_SECRET_PART_B";

    let provider = Arc::new(ScriptedProvider::new("gemini-4-argon", None));
    provider.push_reply(Ok(LlmResponse::text(format!("{secret_chunk_1}{secret_chunk_2}"))
        .with_finish_reason("stop")
        .with_usage(
            Usage::new(64, 32)
                .with_cached_tokens(16)
                .with_reasoning_tokens(8),
        )));
    provider.push_stream_chunks(vec![secret_chunk_1, secret_chunk_2]);

    let agent = Agent::new()
        .name("streamer")
        .llm_provider(provider)
        .stream(true)
        .build()
        .expect("agent builds");

    let mut deltas = String::new();
    let mut completed = None;
    let mut stream = agent.execute_stream(secret_prompt);
    while let Some(event) = stream.next().await {
        match event.expect("stream event ok") {
            AgentEvent::TextDelta(t) => deltas.push_str(&t),
            AgentEvent::Completed(out) => completed = Some(out),
            _ => {}
        }
    }
    assert_eq!(deltas, format!("{secret_chunk_1}{secret_chunk_2}"));
    assert!(completed.is_some());

    let spans = store.snapshot();
    assert_no_secrets_and_no_deprecated_attrs(
        &spans,
        &[secret_prompt, secret_chunk_1, secret_chunk_2],
    );

    let invoke = spans
        .iter()
        .find(|s| s.name == "invoke_agent")
        .expect("invoke_agent span recorded");
    assert_eq!(invoke.str_field("otel.name"), Some("invoke_agent streamer"));
    assert_eq!(invoke.str_field("gen_ai.provider.name"), Some("gcp.gemini"));
    assert_eq!(invoke.str_field("gen_ai.request.model"), Some("gemini-4-argon"));
    assert_eq!(invoke.u64_field("gen_ai.usage.input_tokens"), Some(64));
    assert_eq!(invoke.u64_field("gen_ai.usage.output_tokens"), Some(32));
    assert_eq!(invoke.u64_field("gen_ai.usage.cache_read.input_tokens"), Some(16));
    assert!(!invoke.fields.contains_key("gen_ai.usage.cache_creation.input_tokens"));
    assert_eq!(invoke.u64_field("gen_ai.usage.reasoning.output_tokens"), Some(8));
    assert_eq!(invoke.str_field("otel.status_code"), Some("OK"));

    let chat = spans
        .iter()
        .find(|s| s.name == "chat")
        .expect("chat span recorded");
    assert_eq!(chat.parent_id, Some(invoke.id));
    assert_eq!(chat.str_field("otel.name"), Some("chat gemini-4-argon"));
    assert_eq!(chat.str_field("otel.kind"), Some("client"));
    assert_eq!(chat.str_field("gen_ai.provider.name"), Some("gcp.gemini"));
    assert_eq!(chat.str_field("gen_ai.response.finish_reasons"), Some("stop"));
    assert_eq!(chat.u64_field("gen_ai.usage.input_tokens"), Some(64));
    assert_eq!(chat.u64_field("gen_ai.usage.output_tokens"), Some(32));
    assert_eq!(chat.u64_field("gen_ai.usage.cache_read.input_tokens"), Some(16));
    assert_eq!(chat.u64_field("gen_ai.usage.reasoning.output_tokens"), Some(8));
    assert_eq!(chat.str_field("otel.status_code"), Some("OK"));
}

#[tokio::test(flavor = "current_thread")]
async fn failing_llm_records_error_status_and_coarse_error_type() {
    let (store, _guard) = install_recorder();

    let secret_err_msg = "RAW_PROVIDER_ERROR_CONTAINING_SECRET_PROMPT_777";
    let provider = Arc::new(ScriptedProvider::new("gpt-6-luna", Some("openai")));
    provider.push_reply(Err(
        LlmFailure::new(LlmErrorKind::Timeout, secret_err_msg).into()
    ));

    let agent = Agent::new()
        .name("timeout_agent")
        .llm_provider(provider)
        .build()
        .expect("agent builds");

    let err = agent
        .execute("trigger timeout")
        .await
        .expect_err("run should fail");
    assert_eq!(err.llm_failure().map(|f| f.kind), Some(LlmErrorKind::Timeout));

    let spans = store.snapshot();
    assert_no_secrets_and_no_deprecated_attrs(&spans, &[secret_err_msg, "trigger timeout"]);

    let invoke = spans
        .iter()
        .find(|s| s.name == "invoke_agent")
        .expect("invoke_agent span recorded");
    assert_eq!(invoke.str_field("otel.status_code"), Some("ERROR"));
    assert_eq!(invoke.str_field("error.type"), Some("timeout"));

    let chat = spans
        .iter()
        .find(|s| s.name == "chat")
        .expect("chat span recorded");
    assert_eq!(chat.parent_id, Some(invoke.id));
    assert_eq!(chat.str_field("otel.status_code"), Some("ERROR"));
    assert_eq!(chat.str_field("error.type"), Some("timeout"));
}

#[tokio::test(flavor = "current_thread")]
async fn failing_tool_records_error_on_execute_tool_span_without_leaking_error_message() {
    let (store, _guard) = install_recorder();

    let provider = Arc::new(ScriptedProvider::new("gpt-6-luna", Some("openai")));
    provider.push_reply(Ok(LlmResponse::text("")
        .with_tool_calls(vec![ToolCall::new("call_fail_1", "broken_tool", "{}")])
        .with_finish_reason("tool_calls")
        .with_usage(Usage::new(10, 5))));
    provider.push_reply(Ok(LlmResponse::text("recovered gracefully")
        .with_finish_reason("stop")
        .with_usage(Usage::new(20, 10))));

    let agent = Agent::new()
        .name("tool_err_agent")
        .llm_provider(provider)
        .tool(FailingTool)
        .build()
        .expect("agent builds");

    let output = agent.execute("run broken tool").await.expect("agent recovers");
    assert_eq!(output.content, "recovered gracefully");

    let spans = store.snapshot();
    assert_no_secrets_and_no_deprecated_attrs(
        &spans,
        &["SECRET_TOOL_ERROR_DETAIL_DO_NOT_LEAK", "run broken tool"],
    );

    let invoke = spans
        .iter()
        .find(|s| s.name == "invoke_agent")
        .expect("invoke_agent span recorded");
    assert_eq!(invoke.str_field("otel.status_code"), Some("OK"));

    let tool_span = spans
        .iter()
        .find(|s| s.name == "execute_tool")
        .expect("execute_tool span recorded");
    assert_eq!(tool_span.parent_id, Some(invoke.id));
    assert_eq!(tool_span.str_field("otel.name"), Some("execute_tool broken_tool"));
    assert_eq!(tool_span.str_field("gen_ai.tool.name"), Some("broken_tool"));
    assert_eq!(tool_span.str_field("gen_ai.tool.call.id"), Some("call_fail_1"));
    assert_eq!(tool_span.str_field("otel.status_code"), Some("ERROR"));
    assert_eq!(tool_span.str_field("error.type"), Some("tool"));
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_run_records_cancelled_error_type() {
    let (store, _guard) = install_recorder();

    let agent = Agent::new()
        .name("cancel_agent")
        .llm_provider(Arc::new(PendingProvider))
        .build()
        .expect("agent builds");

    let timed_out = tokio::time::timeout(Duration::from_millis(20), agent.execute("wait")).await;
    assert!(timed_out.is_err(), "future should be cancelled by timeout");

    let spans = store.snapshot();
    assert_no_secrets_and_no_deprecated_attrs(&spans, &["wait"]);

    let invoke = spans
        .iter()
        .find(|s| s.name == "invoke_agent")
        .expect("invoke_agent span recorded");
    assert_eq!(invoke.str_field("otel.status_code"), Some("ERROR"));
    assert_eq!(invoke.str_field("error.type"), Some("cancelled"));

    let chat = spans
        .iter()
        .find(|s| s.name == "chat")
        .expect("chat span recorded");
    assert_eq!(chat.parent_id, Some(invoke.id));
    assert_eq!(chat.str_field("otel.status_code"), Some("ERROR"));
    assert_eq!(chat.str_field("error.type"), Some("cancelled"));
}
