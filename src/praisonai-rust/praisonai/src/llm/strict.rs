//! Which schemas OpenAI's strict mode takes.
//!
//! Rules: <https://developers.openai.com/api/docs/guides/structured-outputs>.
//! Azure's are tighter:
//! <https://learn.microsoft.com/azure/ai-foundry/openai/how-to/structured-outputs>.

use serde_json::Value;
#[cfg(feature = "schemars")]
use serde_json::Map;

use super::schema::children;
#[cfg(feature = "schemars")]
use crate::error::{Error, Result};

/// In all of a schema.
struct Limits {
    properties: usize,
    nesting: usize,
}

/// The characters of all names, enum values and constants.
const MAX_CHARACTERS: usize = 120_000;
const MAX_ENUM_VALUES: usize = 1_000;

const FORMATS: [&str; 9] = [
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uuid",
];

#[derive(Default)]
struct Count {
    properties: usize,
    characters: usize,
    enum_values: usize,
}

/// Whether `schema` can be sent with `strict: true`. When in doubt it cannot:
/// a refused request is worse than an answer that only the agent checks.
///
/// `at_openai`: other servers get only what Azure takes, too.
pub(super) fn is_strict(schema: &Value, at_openai: bool) -> bool {
    let limits = if at_openai {
        Limits {
            properties: 5_000,
            nesting: 10,
        }
    } else {
        Limits {
            properties: 100,
            nesting: 5,
        }
    };
    let mut count = Count::default();
    schema.get("type").is_some_and(|kind| kind == "object")
        && schema.get("anyOf").is_none()
        && fits(schema, 0, at_openai, &limits, &mut count)
        && count.properties <= limits.properties
        && count.characters <= MAX_CHARACTERS
        && count.enum_values <= MAX_ENUM_VALUES
}

fn fits(node: &Value, depth: usize, at_openai: bool, limits: &Limits, count: &mut Count) -> bool {
    let Some(fields) = node.as_object() else {
        return false;
    };
    if depth > limits.nesting {
        return false;
    }
    for (keyword, value) in fields {
        let is_known = match keyword.as_str() {
            "type"
            | "anyOf"
            | "properties"
            | "required"
            | "additionalProperties"
            | "items"
            | "$defs"
            | "definitions"
            | "title"
            | "description"
            | "const" => true,
            "enum" => {
                let values = value.as_array().map_or(&[][..], Vec::as_slice);
                let characters: usize = values.iter().map(length).sum();
                count.enum_values += values.len();
                count.characters += characters;
                values.len() <= 250 || characters <= 15_000
            }
            // Nothing may stand beside it.
            "$ref" => fields.len() == 1,
            "$schema" => depth == 0,
            "format" => at_openai && value.as_str().is_some_and(|name| FORMATS.contains(&name)),
            "pattern" | "minLength" | "maxLength" | "minimum" | "maximum" | "exclusiveMinimum"
            | "exclusiveMaximum" | "multipleOf" | "minItems" | "maxItems" => at_openai,
            _ => false,
        };
        if !is_known {
            return false;
        }
    }
    if !["type", "anyOf", "$ref"]
        .iter()
        .any(|k| fields.contains_key(*k))
    {
        return false;
    }
    count.characters += fields.get("const").map_or(0, length);
    for names in ["$defs", "definitions"] {
        let names = fields.get(names).and_then(Value::as_object);
        count.characters += names.map_or(0, |names| names.keys().map(String::len).sum());
    }

    let is = |kind: &str| match fields.get("type") {
        Some(Value::Array(kinds)) => kinds.iter().any(|one| one == kind),
        one => one.is_some_and(|one| one == kind),
    };
    if is("object") || fields.contains_key("properties") {
        let Some(Value::Object(properties)) = fields.get("properties") else {
            return false;
        };
        count.properties += properties.len();
        count.characters += properties.keys().map(String::len).sum::<usize>();
        let required = fields.get("required").and_then(Value::as_array);
        let required = required.map_or(&[][..], Vec::as_slice);
        // All of them, and nothing else.
        let all_required = required.len() == properties.len()
            && (properties.keys()).all(|name| required.iter().any(|r| r == name));
        if !all_required || fields.get("additionalProperties") != Some(&Value::Bool(false)) {
            return false;
        }
    }
    if is("array") && !fields.contains_key("items") {
        return false;
    }
    children(node)
        .into_iter()
        .filter(|(path, _)| path != "additionalProperties")
        .all(|(path, child)| {
            // Only going into the value is nesting.
            let deeper = path == "items" || path.starts_with("properties/");
            fits(child, depth + usize::from(deeper), at_openai, limits, count)
        })
}

fn length(value: &Value) -> usize {
    value
        .as_str()
        .map_or_else(|| value.to_string().len(), str::len)
}

#[cfg(feature = "schemars")]
const MAX_INLINE_DEPTH: usize = 64;

#[cfg(feature = "schemars")]
const MAX_INLINE_NODES: usize = 10_000;

#[cfg(feature = "schemars")]
const NUMERIC_FORMATS: [&str; 14] = [
    "int8", "int16", "int32", "int64", "int128", "int", "uint8", "uint16", "uint32", "uint64",
    "uint128", "uint", "float", "double",
];

/// Inline local `$ref` definitions and normalize a `schemars`-generated JSON
/// Schema for structured outputs (`strict = true`) or tool parameters
/// (`strict = false`).
///
/// Fails cleanly with [`Error::Config`] on cyclic `$ref` chains, unresolved or
/// external `$ref`s, or excessively deep/large schemas.
#[cfg(feature = "schemars")]
pub(crate) fn normalize_schema(root: &Value, strict: bool) -> Result<Value> {
    let mut normalizer = Normalizer {
        root,
        strict,
        visiting: vec![std::ptr::from_ref(root)],
        nodes: 0,
    };
    normalizer.normalize(root, 0, true, false)
}

#[cfg(feature = "schemars")]
struct Normalizer<'a> {
    root: &'a Value,
    strict: bool,
    visiting: Vec<*const Value>,
    nodes: usize,
}

#[cfg(feature = "schemars")]
impl<'a> Normalizer<'a> {
    fn normalize(
        &mut self,
        node: &Value,
        depth: usize,
        at_top: bool,
        keep_open: bool,
    ) -> Result<Value> {
        self.nodes += 1;
        if self.nodes > MAX_INLINE_NODES {
            return Err(Error::config(
                "schema is too large after inlining `$ref` definitions",
            ));
        }
        if depth > MAX_INLINE_DEPTH {
            return Err(Error::config(
                "schema nesting exceeds the maximum depth while inlining `$ref` definitions",
            ));
        }
        match node {
            Value::Bool(true) => Ok(Value::Object(Map::new())),
            Value::Bool(false) => Ok(Value::Bool(false)),
            Value::Object(fields) => self.normalize_object(fields, depth, at_top, keep_open),
            other => Ok(other.clone()),
        }
    }

    fn normalize_object(
        &mut self,
        fields: &Map<String, Value>,
        depth: usize,
        at_top: bool,
        keep_open: bool,
    ) -> Result<Value> {
        if let Some(ref_val) = fields.get("$ref") {
            return self.inline_ref(fields, ref_val, depth, at_top, keep_open);
        }

        if let Some(Value::Array(items)) = fields.get("allOf") {
            if let [only] = items.as_slice() {
                let branch_keep_open = keep_open || fields.contains_key("properties");
                let mut inner = self.normalize(only, depth + 1, false, branch_keep_open)?;
                if let Value::Object(inlined) = &mut inner {
                    self.merge_siblings(fields, "allOf", inlined, depth, at_top, keep_open)?;
                    if at_top {
                        inlined.remove("title");
                    }
                    self.finalize_object(inlined, keep_open);
                    return Ok(inner);
                }
            }
        }

        let mut out = self.normalize_fields(fields, None, depth, at_top, keep_open)?;
        self.finalize_object(&mut out, keep_open);
        Ok(Value::Object(out))
    }

    fn inline_ref(
        &mut self,
        fields: &Map<String, Value>,
        ref_val: &Value,
        depth: usize,
        at_top: bool,
        keep_open: bool,
    ) -> Result<Value> {
        let Some(target) = ref_val.as_str() else {
            return Err(Error::config("`$ref` must be a string"));
        };
        let Some(fragment) = target.strip_prefix('#') else {
            return Err(Error::config(format!(
                "unsupported schema reference {target:?}: only local `#` references are supported"
            )));
        };
        let decoded = percent_decode_utf8(fragment)?;
        let Some(resolved) = self.root.pointer(&decoded) else {
            return Err(Error::config(format!(
                "unresolved schema reference {target:?}"
            )));
        };
        let target_ptr = std::ptr::from_ref(resolved);
        if self.visiting.contains(&target_ptr) {
            return Err(Error::config(format!(
                "cyclic schema reference {target:?} cannot be inlined"
            )));
        }

        self.visiting.push(target_ptr);
        let ref_keep_open = keep_open || fields.contains_key("properties");
        let mut inlined = self.normalize(resolved, depth + 1, false, ref_keep_open)?;
        self.visiting.pop();

        if let Value::Object(inlined_map) = &mut inlined {
            self.merge_siblings(fields, "$ref", inlined_map, depth, at_top, keep_open)?;
            if at_top {
                inlined_map.remove("title");
            }
            self.finalize_object(inlined_map, keep_open);
        }
        Ok(inlined)
    }

    fn merge_siblings(
        &mut self,
        fields: &Map<String, Value>,
        skip_key: &str,
        target: &mut Map<String, Value>,
        depth: usize,
        at_top: bool,
        keep_open: bool,
    ) -> Result<()> {
        if fields.len() <= 1 {
            return Ok(());
        }
        let siblings = self.normalize_fields(fields, Some(skip_key), depth, at_top, keep_open)?;
        for (k, v) in siblings {
            if k == "description" || !target.contains_key(&k) {
                target.insert(k, v);
            }
        }
        Ok(())
    }

    fn normalize_fields(
        &mut self,
        fields: &Map<String, Value>,
        skip_key: Option<&str>,
        depth: usize,
        at_top: bool,
        keep_open: bool,
    ) -> Result<Map<String, Value>> {
        let mut out = Map::new();
        let has_properties = fields.contains_key("properties");
        let has_any_of = fields.contains_key("anyOf");
        let branch_keep_open = keep_open || has_properties;

        for (key, value) in fields {
            if skip_key == Some(key.as_str()) {
                continue;
            }
            if matches!(key.as_str(), "$schema" | "$defs" | "definitions") {
                continue;
            }
            if at_top && key == "title" {
                continue;
            }
            if self.strict
                && matches!(
                    key.as_str(),
                    "default" | "examples" | "$comment" | "deprecated" | "readOnly" | "writeOnly" | "$id"
                )
            {
                continue;
            }

            match key.as_str() {
                "format" => {
                    if !value
                        .as_str()
                        .is_some_and(|fmt| NUMERIC_FORMATS.contains(&fmt))
                    {
                        out.insert(key.clone(), value.clone());
                    }
                }
                "const"
                    if self.strict
                        && !fields.contains_key("enum")
                        && (value.is_string() || value.is_number()) =>
                {
                    // Single-value `enum` is accepted by OpenAI strict mode,
                    // Anthropic, and Gemini (Gemini rejects `const`).
                    out.insert("enum".to_string(), Value::Array(vec![value.clone()]));
                }
                "properties" => {
                    if let Value::Object(props) = value {
                        let mut new_props = Map::new();
                        for (prop_name, prop_schema) in props {
                            let normalized =
                                self.normalize(prop_schema, depth + 1, false, false)?;
                            new_props.insert(prop_name.clone(), normalized);
                        }
                        out.insert(key.clone(), Value::Object(new_props));
                    } else {
                        out.insert(key.clone(), value.clone());
                    }
                }
                "additionalProperties" => match value {
                    Value::Bool(b) => {
                        // Preserve explicit boolean `additionalProperties`:
                        // `schemars` omits it on normal structs (closed in
                        // `finalize_object`) and emits `true` for flattened
                        // open maps such as `#[serde(flatten)] HashMap<String, Value>`.
                        out.insert(key.clone(), Value::Bool(*b));
                    }
                    other => {
                        let normalized = self.normalize(other, depth + 1, false, false)?;
                        out.insert(key.clone(), normalized);
                    }
                },
                "items" | "not" => {
                    let normalized = self.normalize(value, depth + 1, false, false)?;
                    out.insert(key.clone(), normalized);
                }
                "prefixItems" => {
                    if let Value::Array(arr) = value {
                        let mut normalized = Vec::with_capacity(arr.len());
                        for item in arr {
                            normalized.push(self.normalize(item, depth + 1, false, false)?);
                        }
                        out.insert(key.clone(), Value::Array(normalized));
                    } else {
                        out.insert(key.clone(), value.clone());
                    }
                }
                "allOf" => {
                    if let Value::Array(arr) = value {
                        let mut normalized = Vec::with_capacity(arr.len());
                        for item in arr {
                            normalized.push(self.normalize(
                                item,
                                depth + 1,
                                false,
                                branch_keep_open,
                            )?);
                        }
                        out.insert(key.clone(), Value::Array(normalized));
                    } else {
                        out.insert(key.clone(), value.clone());
                    }
                }
                "anyOf" | "oneOf" => {
                    let target_key = if key == "oneOf" && !has_any_of {
                        "anyOf"
                    } else {
                        key.as_str()
                    };
                    if let Value::Array(arr) = value {
                        let mut normalized = Vec::with_capacity(arr.len());
                        for item in arr {
                            let branch =
                                self.normalize(item, depth + 1, false, branch_keep_open)?;
                            if target_key == "anyOf" {
                                if let Some(inner_branches) = unwrap_pure_any_of(&branch) {
                                    normalized.extend(inner_branches.iter().cloned());
                                    continue;
                                }
                            }
                            normalized.push(branch);
                        }
                        out.insert(target_key.to_string(), Value::Array(normalized));
                    } else {
                        out.insert(target_key.to_string(), value.clone());
                    }
                }
                _ => {
                    out.insert(key.clone(), value.clone());
                }
            }
        }
        Ok(out)
    }

    fn finalize_object(&self, out: &mut Map<String, Value>, keep_open: bool) {
        // Ensure `const` and `enum` schemas carry an explicit `type` when all
        // values share one JSON type (required by OpenAI strict mode).
        let has_combinator_or_type = ["type", "anyOf", "oneOf", "allOf", "$ref"]
            .iter()
            .any(|k| out.contains_key(*k));
        if !has_combinator_or_type {
            if let Some(inferred) = infer_literal_type(out) {
                out.insert("type".to_string(), Value::String(inferred.to_string()));
            }
        }

        if !self.strict || keep_open {
            return;
        }

        let is_object_type = match out.get("type") {
            Some(Value::String(kind)) => kind == "object",
            Some(Value::Array(kinds)) => kinds.iter().any(|k| k == "object"),
            _ => false,
        };
        // Do not close or force-require sibling `properties` when a combinator
        // (`anyOf`/`oneOf`/`allOf`) contributes additional keys (e.g.
        // `#[serde(flatten)]` on an enum).
        let has_combinator = out.contains_key("anyOf")
            || out.contains_key("oneOf")
            || out.contains_key("allOf");

        if !has_combinator {
            if let Some(Value::Object(props)) = out.get("properties") {
                let required: Vec<Value> = props.keys().map(|k| Value::String(k.clone())).collect();
                if !out.contains_key("type") {
                    out.insert("type".to_string(), Value::String("object".to_string()));
                }
                if !out.contains_key("additionalProperties") {
                    out.insert("additionalProperties".to_string(), Value::Bool(false));
                }
                out.insert("required".to_string(), Value::Array(required));
            } else if is_object_type && !out.contains_key("additionalProperties") {
                out.insert("properties".to_string(), Value::Object(Map::new()));
                out.insert("required".to_string(), Value::Array(Vec::new()));
                out.insert("additionalProperties".to_string(), Value::Bool(false));
            }
        }
    }
}

#[cfg(feature = "schemars")]
fn percent_decode_utf8(input: &str) -> Result<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let (Some(&hi), Some(&lo)) = (bytes.get(i + 1), bytes.get(i + 2)) else {
                return Err(Error::config(format!(
                    "malformed percent-encoding in schema reference \"#{input}\""
                )));
            };
            let (Some(hi), Some(lo)) = (hex_val(hi), hex_val(lo)) else {
                return Err(Error::config(format!(
                    "malformed percent-encoding in schema reference \"#{input}\""
                )));
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| {
        Error::config(format!(
            "schema reference \"#{input}\" does not decode to valid UTF-8"
        ))
    })
}

#[cfg(feature = "schemars")]
fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(feature = "schemars")]
fn unwrap_pure_any_of(value: &Value) -> Option<&[Value]> {
    let obj = value.as_object()?;
    if !obj.keys().all(|k| k == "anyOf" || k == "title") {
        return None;
    }
    obj.get("anyOf")?.as_array().map(Vec::as_slice)
}

#[cfg(feature = "schemars")]
fn infer_literal_type(fields: &Map<String, Value>) -> Option<&'static str> {
    let values: &[Value] = if let Some(v) = fields.get("const") {
        std::slice::from_ref(v)
    } else if let Some(Value::Array(list)) = fields.get("enum") {
        list.as_slice()
    } else {
        return None;
    };
    if values.is_empty() {
        return None;
    }
    if values.iter().all(Value::is_string) {
        Some("string")
    } else if values.iter().all(Value::is_boolean) {
        Some("boolean")
    } else if values.iter().all(Value::is_null) {
        Some("null")
    } else if values.iter().all(|v| v.is_i64() || v.is_u64()) {
        Some("integer")
    } else if values.iter().all(Value::is_number) {
        Some("number")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn object(properties: Value) -> Value {
        let required: Vec<_> = properties.as_object().unwrap().keys().cloned().collect();
        json!({"type": "object", "properties": properties, "required": required,
               "additionalProperties": false})
    }

    #[test]
    fn schemas_that_follow_the_rules_are_strict() {
        for schema in [
            object(json!({"a": {"type": ["string", "null"], "description": "x"}})),
            object(
                json!({"a": {"type": "array", "items": object(json!({"b": {"type": "null"}}))}}),
            ),
            object(json!({"next": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}})),
        ] {
            assert!(
                is_strict(&schema, true) && is_strict(&schema, false),
                "{schema}"
            );
        }
        // OpenAI takes these, Azure does not.
        for field in [
            json!({"type": "string", "format": "date"}),
            json!({"type": "integer", "minimum": 1}),
        ] {
            let schema = object(json!({ "a": field }));
            assert!(
                is_strict(&schema, true) && !is_strict(&schema, false),
                "{schema}"
            );
        }
    }

    #[test]
    fn anything_else_is_not() {
        let mut deep = json!({"type": "string"});
        for _ in 0..11 {
            deep = object(json!({ "a": deep }));
        }
        let mut open = object(json!({"a": {"type": "string"}}));
        open["additionalProperties"] = json!(true);
        let mut optional = object(json!({"a": {"type": "string"}}));
        optional["required"] = json!([]);
        let mut unknown = optional.clone();
        unknown["required"] = json!(["a", "ghost"]);
        let mut any = object(json!({}));
        any["anyOf"] = json!([{"type": "object"}]);
        let values: Vec<_> = (0..1001).map(|n| n.to_string()).collect();
        for schema in [
            deep,
            open,
            optional,
            unknown,
            any,
            json!({"type": "array", "items": {"type": "string"}}),
            json!({"type": "object"}),
            object(json!({"a": true})),
            object(json!({"a": {}})),
            object(json!({"a": {"type": "array"}})),
            object(json!({"a": {"type": "object"}})),
            object(json!({"a": {"type": "string", "default": "x"}})),
            object(json!({"a": {"$ref": "#", "description": "x"}})),
            object(json!({"a": {"oneOf": [{"type": "string"}]}})),
            object(json!({"a": {"type": "integer", "format": "uint32"}})),
            object(json!({"a": {"type": "string", "enum": values}})),
        ] {
            assert!(!is_strict(&schema, true), "{schema}");
        }
    }

    #[cfg(feature = "schemars")]
    #[test]
    fn schemars_types_normalize_to_strict_mode() {
        use std::collections::{BTreeMap, HashMap};

        use super::super::OutputSchema;
        use schemars::JsonSchema;

        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct Address {
            street: String,
            city: String,
            zip: Option<String>,
        }

        #[derive(JsonSchema)]
        #[allow(dead_code)]
        enum Color {
            Red,
            Green,
            Blue,
        }

        #[derive(JsonSchema)]
        #[serde(tag = "kind")]
        #[allow(dead_code)]
        enum Action {
            Search { query: String, limit: u32 },
            Stop,
        }

        #[derive(JsonSchema)]
        #[allow(dead_code)]
        enum Event {
            Ping,
            Message { text: String },
            Count(i32),
        }

        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct Complex {
            name: String,
            count: i32,
            ratio: f64,
            flag: bool,
            color: Color,
            action: Action,
            event: Event,
            primary: Address,
            secondary: Option<Address>,
            items: Vec<Address>,
            maybe_tags: Option<Vec<String>>,
        }

        let complex = OutputSchema::from_type::<Complex>("complex").unwrap();
        assert!(
            is_strict(&complex.schema, true),
            "expected Complex to satisfy OpenAI strict mode, got:\n{}",
            serde_json::to_string_pretty(&complex.schema).unwrap()
        );

        let openai_payload = super::super::openai::json_schema(&complex, true)
            .unwrap()
            .unwrap();
        assert_eq!(openai_payload["strict"], json!(true));

        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct ClaudeFriendly {
            title: String,
            status: Color,
            address: Address,
            optional_address: Option<Address>,
            items: Vec<String>,
        }

        let claude = OutputSchema::from_type::<ClaudeFriendly>("claude_friendly").unwrap();
        assert!(
            is_strict(&claude.schema, true) && is_strict(&claude.schema, false),
            "expected ClaudeFriendly to satisfy both OpenAI and Azure strict mode: {}",
            claude.schema
        );
        let req = super::super::LlmRequest::new(&[], None).with_output(&claude);
        let anthropic = super::super::AnthropicProvider::new(super::super::LlmConfig::new(
            "anthropic/claude-sonnet-4-5",
        ));
        let gemini = super::super::GeminiProvider::new(super::super::LlmConfig::new(
            "gemini/gemini-2.5-flash",
        ));
        assert!(
            super::super::LlmProvider::supports_output_schema(&anthropic, &req),
            "expected ClaudeFriendly to satisfy Anthropic schema rules: {}",
            claude.schema
        );
        assert!(
            super::super::LlmProvider::supports_output_schema(&gemini, &req),
            "expected ClaudeFriendly to satisfy Gemini schema rules: {}",
            claude.schema
        );

        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct Mapped {
            scores: HashMap<String, i64>,
            lookup: BTreeMap<String, Address>,
        }

        let mapped = OutputSchema::from_type::<Mapped>("mapped").unwrap();
        assert_eq!(
            mapped.schema["properties"]["scores"]["additionalProperties"]["type"],
            "integer"
        );
        // Open maps are valid schemas (non-strict on OpenAI).
        assert!(!is_strict(&mapped.schema, true));

        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct Cyclic {
            next: Option<Box<Cyclic>>,
        }

        assert!(OutputSchema::from_type::<Cyclic>("cyclic").is_err());

        // External, unresolved, and malformed percent-encoded `$ref`s are rejected cleanly.
        assert!(normalize_schema(&json!({"$ref": "https://example.com/a.json"}), true).is_err());
        assert!(normalize_schema(&json!({"$ref": "#/$defs/Missing"}), true).is_err());
        assert!(normalize_schema(&json!({"$ref": "#/$defs/bad%2"}), true).is_err());
        assert!(normalize_schema(&json!({"$ref": "#/$defs/bad%ZZ"}), true).is_err());
        assert!(normalize_schema(&json!({"$ref": "#/$defs/%FF"}), true).is_err());

        // Canonical cycle detection catches cycles across different percent-encodings
        // pointing to the same target node.
        let alias_cycle = json!({
            "$ref": "#/$defs/A",
            "$defs": {
                "A": { "$ref": "#/$defs/%41" }
            }
        });
        assert!(normalize_schema(&alias_cycle, true).is_err());

        // Percent-encoded and RFC 6901 `~1`/`~0` escaped local `$ref`s resolve cleanly.
        let escaped_ref = json!({
            "type": "object",
            "properties": {
                "item": { "$ref": "#/$defs/a~1b~0c%20d" }
            },
            "$defs": {
                "a/b~c d": {
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } }
                }
            }
        });
        let normalized_escaped = normalize_schema(&escaped_ref, true).unwrap();
        assert_eq!(
            normalized_escaped["properties"]["item"]["properties"]["ok"]["type"],
            "boolean"
        );
        assert!(is_strict(&normalized_escaped, true));

        // `i128` and `u128` formats are stripped and pass `OutputSchema::check()` + strict mode.
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct WideInts {
            signed: i128,
            unsigned: u128,
        }
        let wide = OutputSchema::from_type::<WideInts>("wide_ints").unwrap();
        assert!(wide.schema["properties"]["signed"].get("format").is_none());
        assert!(wide.schema["properties"]["unsigned"].get("format").is_none());
        assert!(is_strict(&wide.schema, true));

        // `#[serde(rename = "User Profile")]` generates a percent-encoded `$ref` (`%20`).
        #[derive(JsonSchema)]
        #[serde(rename = "User Profile")]
        #[allow(dead_code)]
        struct UserProfile {
            name: String,
        }
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct WithSpacedRef {
            profile: UserProfile,
        }
        let spaced = OutputSchema::from_type::<WithSpacedRef>("spaced").unwrap();
        assert_eq!(
            spaced.schema["properties"]["profile"]["properties"]["name"]["type"],
            "string"
        );
        assert!(is_strict(&spaced.schema, true));

        // Tagged enums with string `const` convert to single-value `enum` and
        // pass OpenAI strict mode, Anthropic, and Gemini!
        #[derive(JsonSchema)]
        #[serde(tag = "kind")]
        #[allow(dead_code)]
        enum SimpleTag {
            Ping,
            Say { text: String },
        }
        #[derive(JsonSchema)]
        #[allow(dead_code)]
        struct TaggedEnvelope {
            tag: SimpleTag,
        }
        let tagged = OutputSchema::from_type::<TaggedEnvelope>("tagged").unwrap();
        assert!(is_strict(&tagged.schema, true));
        let tagged_req = super::super::LlmRequest::new(&[], None).with_output(&tagged);
        assert!(super::super::LlmProvider::supports_output_schema(
            &anthropic,
            &tagged_req
        ));
        assert!(super::super::LlmProvider::supports_output_schema(
            &gemini,
            &tagged_req
        ));
    }
}
