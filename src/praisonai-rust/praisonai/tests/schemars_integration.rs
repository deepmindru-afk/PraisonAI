//! End-to-end tests for the opt-in `schemars` feature:
//! - `OutputSchema::from_type` / `OutputSchema::for_type`
//! - Strict-mode compatibility across nested structs, `Option`, `Vec`, enums, maps
//! - Cyclic schema rejection
//! - `AgentBuilder::output_schema` and `Agent::execute_structured`
//! - `#[tool]` with custom `#[derive(Deserialize, JsonSchema)]` parameters

#![cfg(feature = "schemars")]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use praisonai::schemars::JsonSchema;
use praisonai::{tool, Agent, Error, MockLlmProvider, OutputSchema, Tool, ToolCall};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
struct Address {
    /// Street name and number
    street: String,
    city: String,
    postal_code: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
enum Priority {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind")]
enum Action {
    Search { query: String, limit: u32 },
    Stop,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
enum Event {
    Ping,
    Message { text: String },
    Score(i32),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
struct Report {
    /// Summary title
    headline: String,
    score: f64,
    approved: bool,
    priority: Priority,
    action: Action,
    event: Event,
    /// Primary address
    primary_address: Address,
    /// Secondary address (shared DAG reference to `Address`)
    backup_address: Option<Address>,
    tags: Vec<String>,
    history: Vec<Address>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
struct WithMaps {
    counts: HashMap<String, i64>,
    addresses: BTreeMap<String, Address>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
struct EmptyStruct {}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct SelfRecursiveNode {
    value: i32,
    next: Option<Box<SelfRecursiveNode>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct MutualA {
    b: Option<Box<MutualB>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct MutualB {
    a: Option<Box<MutualA>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct WrapperAroundCycle {
    root: SelfRecursiveNode,
}

fn assert_no_refs_or_defs(value: &Value) {
    match value {
        Value::Object(map) => {
            assert!(
                !map.contains_key("$ref"),
                "schema should not contain $ref: {value}"
            );
            assert!(
                !map.contains_key("$defs"),
                "schema should not contain $defs: {value}"
            );
            assert!(
                !map.contains_key("definitions"),
                "schema should not contain definitions: {value}"
            );
            assert!(
                !map.contains_key("$schema"),
                "schema should not contain $schema: {value}"
            );
            for child in map.values() {
                assert_no_refs_or_defs(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                assert_no_refs_or_defs(item);
            }
        }
        _ => {}
    }
}

#[test]
fn output_schema_from_type_handles_complex_types_and_inlines_refs() {
    let output = OutputSchema::from_type::<Report>("report").expect("valid report schema");
    assert_eq!(output.name, "report");
    assert!(output.schema.get("title").is_none());
    assert_no_refs_or_defs(&output.schema);

    assert_eq!(output.schema["type"], "object");
    assert_eq!(output.schema["additionalProperties"], false);

    // Every property must be in `required` for strict mode.
    let props = output.schema["properties"].as_object().unwrap();
    let required = output.schema["required"].as_array().unwrap();
    assert_eq!(required.len(), props.len());
    for key in props.keys() {
        assert!(required.contains(&json!(key)), "missing required key {key}");
    }

    // Field doc comment on `$ref` field is preserved after inlining.
    assert_eq!(
        output.schema["properties"]["primary_address"]["description"],
        "Primary address"
    );
    assert_eq!(
        output.schema["properties"]["primary_address"]["additionalProperties"],
        false
    );

    // Numeric format keywords like `double` / `uint32` are stripped for strict mode.
    assert!(output.schema["properties"]["score"].get("format").is_none());

    // `oneOf` on enums is normalized to `anyOf`.
    assert!(output.schema["properties"]["action"].get("oneOf").is_none());
    assert!(output.schema["properties"]["action"].get("anyOf").is_some());
    assert!(output.schema["properties"]["event"].get("oneOf").is_none());
    assert!(output.schema["properties"]["event"].get("anyOf").is_some());
}

#[test]
fn output_schema_for_type_sanitizes_name() {
    let output = OutputSchema::for_type::<Report>().expect("for_type should succeed");
    assert_eq!(output.name, "Report");

    let empty = OutputSchema::for_type::<EmptyStruct>().expect("empty struct should succeed");
    assert_eq!(empty.schema["type"], "object");
    assert_eq!(empty.schema["additionalProperties"], false);
    assert_eq!(empty.schema["properties"], json!({}));
    assert_eq!(empty.schema["required"], json!([]));
}

#[test]
fn output_schema_from_type_rejects_bad_name() {
    let err = OutputSchema::from_type::<EmptyStruct>("bad name!").unwrap_err();
    assert!(matches!(err, Error::Config(_)), "{err:?}");
}

#[test]
fn output_schema_from_type_supports_hash_and_btree_maps() {
    let output = OutputSchema::from_type::<WithMaps>("with_maps").expect("maps schema should work");
    assert_no_refs_or_defs(&output.schema);

    let counts = &output.schema["properties"]["counts"];
    assert_eq!(counts["type"], "object");
    assert_eq!(counts["additionalProperties"]["type"], "integer");

    let addresses = &output.schema["properties"]["addresses"];
    assert_eq!(addresses["type"], "object");
    assert_eq!(addresses["additionalProperties"]["type"], "object");
    assert_eq!(addresses["additionalProperties"]["additionalProperties"], false);
}

#[test]
fn output_schema_from_type_rejects_cyclic_schemas_cleanly() {
    let direct = OutputSchema::from_type::<SelfRecursiveNode>("node").unwrap_err();
    assert!(
        matches!(direct, Error::Config(ref msg) if msg.contains("cyclic")),
        "expected cyclic error, got {direct:?}"
    );

    let mutual = OutputSchema::from_type::<MutualA>("mutual").unwrap_err();
    assert!(
        matches!(mutual, Error::Config(ref msg) if msg.contains("cyclic")),
        "expected cyclic error, got {mutual:?}"
    );

    let wrapped = OutputSchema::from_type::<WrapperAroundCycle>("tree").unwrap_err();
    assert!(
        matches!(wrapped, Error::Config(ref msg) if msg.contains("cyclic")),
        "expected cyclic error, got {wrapped:?}"
    );
}

#[tokio::test]
async fn agent_execute_structured_and_output_schema_work_end_to_end() {
    let schema = OutputSchema::from_type::<Report>("report").unwrap();

    let expected = Report {
        headline: "Q4 Launch".into(),
        score: 9.5,
        approved: true,
        priority: Priority::High,
        action: Action::Search {
            query: "rust".into(),
            limit: 5,
        },
        event: Event::Message {
            text: "ready".into(),
        },
        primary_address: Address {
            street: "10 Downing St".into(),
            city: "London".into(),
            postal_code: Some("SW1A 2AA".into()),
        },
        backup_address: None,
        tags: vec!["release".into(), "rust".into()],
        history: vec![Address {
            street: "1 Main St".into(),
            city: "Oxford".into(),
            postal_code: None,
        }],
    };
    let valid_json = serde_json::to_string(&expected).unwrap();

    // First response is invalid JSON; agent retries and accepts the second valid response.
    let model = Arc::new(MockLlmProvider::new());
    model.add_response(r#"{"headline": "missing fields"}"#);
    model.add_response(&valid_json);

    let agent = Agent::new()
        .llm_provider(model.clone())
        .output_schema(schema.clone())
        .build()
        .unwrap();

    let (parsed, run): (Report, _) = agent
        .execute_structured("Produce report", &schema)
        .await
        .unwrap();
    assert_eq!(parsed, expected);
    assert_eq!(run.iterations, 2);

    // Also test with `WithMaps` end-to-end.
    let maps_schema = OutputSchema::for_type::<WithMaps>().unwrap();
    let expected_maps = WithMaps {
        counts: HashMap::from([("apples".into(), 3)]),
        addresses: BTreeMap::from([(
            "hq".into(),
            Address {
                street: "1 Infinite Loop".into(),
                city: "Cupertino".into(),
                postal_code: None,
            },
        )]),
    };
    let model2 = Arc::new(MockLlmProvider::new());
    model2.add_response(serde_json::to_string(&expected_maps).unwrap());
    let agent2 = Agent::new().llm_provider(model2).build().unwrap();
    let (parsed_maps, _): (WithMaps, _) = agent2
        .execute_structured("Produce maps", &maps_schema)
        .await
        .unwrap();
    assert_eq!(parsed_maps, expected_maps);
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
struct SearchFilter {
    /// Minimum relevance score
    min_score: f64,
    tags: Vec<String>,
    priority: Option<Priority>,
    location: Option<Address>,
}

/// Custom struct without `JsonSchema` to prove additive fallback still works.
#[derive(Debug, Clone, Deserialize)]
struct OpaqueToken {
    raw: String,
}

/// Search catalog items with a structured filter.
#[tool]
async fn search_catalog(
    query: String,
    /// Structured filter options
    filter: SearchFilter,
    extras: Vec<Address>,
    fallback: Option<OpaqueToken>,
) -> String {
    format!(
        "q={query} min={} tags={} prio={:?} city={:?} extras={} tok={:?}",
        filter.min_score,
        filter.tags.len(),
        filter.priority,
        filter.location.as_ref().map(|a| a.city.as_str()),
        extras.len(),
        fallback.map(|t| t.raw)
    )
}

#[tool]
fn inspect_borrowed(address: &Address, cyclic: Option<SelfRecursiveNode>) -> String {
    format!("{} {}", address.city, cyclic.is_some())
}

#[tokio::test]
async fn tool_macro_generates_schemars_schema_and_executes_end_to_end() {
    let def = SearchCatalogTool::new().definition();
    assert_eq!(def.name, "search_catalog");
    assert_eq!(
        def.description,
        "Search catalog items with a structured filter."
    );

    let schema = &def.parameters;
    assert_no_refs_or_defs(schema);

    assert_eq!(schema["type"], "object");
    assert_eq!(schema["required"], json!(["query", "filter", "extras"]));
    assert_eq!(schema["properties"]["query"], json!({"type": "string"}));

    // `filter` has full struct schema from `schemars` + param doc comment.
    let filter_schema = &schema["properties"]["filter"];
    assert_eq!(filter_schema["type"], "object");
    assert_eq!(filter_schema["description"], "Structured filter options");
    assert_eq!(filter_schema["properties"]["min_score"]["type"], "number");
    assert_eq!(
        filter_schema["properties"]["min_score"]["description"],
        "Minimum relevance score"
    );
    assert_eq!(filter_schema["properties"]["tags"]["type"], "array");
    assert_eq!(
        filter_schema["properties"]["tags"]["items"]["type"],
        "string"
    );
    assert_eq!(
        filter_schema["properties"]["location"]["anyOf"][0]["properties"]["city"]["type"],
        "string"
    );

    // `extras: Vec<Address>` has inlined `Address` schema for `items`.
    let extras_schema = &schema["properties"]["extras"];
    assert_eq!(extras_schema["type"], "array");
    assert_eq!(extras_schema["items"]["type"], "object");
    assert_eq!(extras_schema["items"]["properties"]["street"]["type"], "string");

    // `fallback: Option<OpaqueToken>` (no `JsonSchema`) gracefully falls back to `{}`.
    assert_eq!(schema["properties"]["fallback"], json!({}));

    // Execute directly via `Tool::execute`.
    let args = json!({
        "query": "books",
        "filter": {
            "min_score": 0.75,
            "tags": ["rust", "ai"],
            "priority": "High",
            "location": {
                "street": "1 High St",
                "city": "Bristol",
                "postal_code": null
            }
        },
        "extras": [
            {"street": "2 Oak Rd", "city": "Bath", "postal_code": "BA1"}
        ],
        "fallback": {"raw": "abc"}
    });
    let result = SearchCatalogTool::new().execute(args.clone()).await.unwrap();
    assert_eq!(
        result,
        json!("q=books min=0.75 tags=2 prio=Some(High) city=Some(\"Bristol\") extras=1 tok=Some(\"abc\")")
    );

    // Borrowed `&Address` still gets full schemars schema, and cyclic custom
    // struct falls back cleanly to `{}` instead of panicking.
    let borrowed_schema = InspectBorrowedTool::new().parameters_schema();
    assert_eq!(
        borrowed_schema["properties"]["address"]["properties"]["city"]["type"],
        "string"
    );
    assert_eq!(borrowed_schema["properties"]["cyclic"], json!({}));
    assert_eq!(
        InspectBorrowedTool::new()
            .execute(json!({
                "address": {"street": "1 King St", "city": "York", "postal_code": null}
            }))
            .await
            .unwrap(),
        json!("York false")
    );

    // Execute through an `Agent` tool-calling loop.
    let model = Arc::new(MockLlmProvider::new());
    model.add_tool_calls(vec![ToolCall::new(
        "call_1",
        "search_catalog",
        args.to_string(),
    )]);
    model.add_response("");
    model.add_response("Found matching catalog items.");

    let agent = Agent::new()
        .llm_provider(model)
        .tool(SearchCatalogTool::new())
        .build()
        .unwrap();
    let run = agent.execute("Find rust books").await.unwrap();
    assert_eq!(run.content, "Found matching catalog items.");
    assert_eq!(run.tool_calls.len(), 1);
    assert_eq!(run.tool_calls[0].result.name, "search_catalog");
    assert!(run.tool_calls[0].result.error.is_none());
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename = "User Profile")]
struct UserProfile {
    display_name: String,
    balance: i128,
    points: u128,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
struct ProfileEnvelope {
    profile: UserProfile,
    #[serde(flatten)]
    extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
struct FlattenedEnumEnvelope {
    id: String,
    #[serde(flatten)]
    details: Action,
}

#[tokio::test]
async fn schemars_supports_i128_u128_percent_encoded_refs_and_serde_flatten() {
    // Percent-encoded `$ref` (`User%20Profile`), `i128`/`u128`, and `#[serde(flatten)]` open map.
    let profile_schema = OutputSchema::from_type::<ProfileEnvelope>("profile_envelope")
        .expect("profile envelope schema should normalize");
    assert_no_refs_or_defs(&profile_schema.schema);
    assert_eq!(profile_schema.schema["additionalProperties"], json!(true));

    let expected_profile = ProfileEnvelope {
        profile: UserProfile {
            display_name: "Ada".into(),
            balance: -42,
            points: 99,
        },
        extra: HashMap::from([("role".into(), json!("admin")), ("level".into(), json!(3))]),
    };
    let model = Arc::new(MockLlmProvider::new());
    model.add_response(serde_json::to_string(&expected_profile).unwrap());
    let agent = Agent::new().llm_provider(model).build().unwrap();
    let (parsed_profile, _): (ProfileEnvelope, _) = agent
        .execute_structured("Return profile", &profile_schema)
        .await
        .unwrap();
    assert_eq!(parsed_profile, expected_profile);

    // `#[serde(flatten)]` on a tagged enum must remain satisfiable for every variant.
    let flat_enum_schema = OutputSchema::from_type::<FlattenedEnumEnvelope>("flat_enum")
        .expect("flattened enum schema should normalize");
    assert_no_refs_or_defs(&flat_enum_schema.schema);

    for expected in [
        FlattenedEnumEnvelope {
            id: "req-1".into(),
            details: Action::Search {
                query: "schemars".into(),
                limit: 10,
            },
        },
        FlattenedEnumEnvelope {
            id: "req-2".into(),
            details: Action::Stop,
        },
    ] {
        let model = Arc::new(MockLlmProvider::new());
        model.add_response(serde_json::to_string(&expected).unwrap());
        let agent = Agent::new().llm_provider(model).build().unwrap();
        let (parsed, _): (FlattenedEnumEnvelope, _) = agent
            .execute_structured("Return flattened enum", &flat_enum_schema)
            .await
            .unwrap();
        assert_eq!(parsed, expected);
    }
}
