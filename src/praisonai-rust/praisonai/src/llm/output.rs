//! The JSON that an answer must be.

use serde_json::Value;

use super::schema;
use crate::error::{Error, Result};

/// A JSON Schema for the answer of a model.
///
/// An agent checks answers itself, whether or not the model's API does, and
/// refuses a schema with keywords that it cannot check. It knows:
///
/// - `type`, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `not`
/// - `properties`, `required`, `additionalProperties`, `minProperties`,
///   `maxProperties`
/// - `items`, `prefixItems`, `minItems`, `maxItems`, `uniqueItems`
/// - `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`
/// - `minLength`, `maxLength`, `pattern` (as in the `regex` crate: no
///   lookaround), and `format` with `date-time`, `date`, `time`, `duration`,
///   `email` (no quoted names, no IP address as host), `hostname`, `ipv4`, `ipv6`,
///   `uuid`, `uri` (ASCII only), or a number type such as `int32`
/// - `$ref` within the schema, `$defs`, `definitions`; nothing is ever fetched
/// - `title`, `description`, `default`, `examples` and other notes, which do
///   not restrict an answer
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OutputSchema {
    /// Names the answer for the model, such as `invoice`. OpenAI allows ASCII
    /// letters, digits, `_` and `-`, up to 64 of them.
    pub name: String,
    /// The JSON Schema.
    pub schema: Value,
}

impl OutputSchema {
    /// A schema with a name for it.
    pub fn new(name: impl Into<String>, schema: Value) -> Self {
        Self {
            name: name.into(),
            schema,
        }
    }

    /// Derive a normalized [`OutputSchema`] from a Rust type implementing
    /// [`schemars::JsonSchema`].
    ///
    /// Local `$ref` definitions are inlined (failing cleanly on cyclic schemas),
    /// top-level `$schema`, `$defs`, `definitions`, and `title` are stripped,
    /// and object schemas are normalized for strict structured outputs across
    /// OpenAI, Anthropic, and Gemini.
    #[cfg(feature = "schemars")]
    pub fn from_type<T: schemars::JsonSchema>(name: impl Into<String>) -> Result<Self> {
        let raw = schemars::schema_for!(T).to_value();
        let normalized = super::strict::normalize_schema(&raw, true)?;
        let output = Self::new(name, normalized);
        output.check()?;
        Ok(output)
    }

    /// Derive a normalized [`OutputSchema`] from `T`, using a sanitized version
    /// of `T::schema_name()` as the schema name.
    #[cfg(feature = "schemars")]
    pub fn for_type<T: schemars::JsonSchema>() -> Result<Self> {
        let name = sanitize_schema_name(T::schema_name().as_ref());
        Self::from_type::<T>(name)
    }

    /// Fail if answers cannot be checked against this, or no model API would
    /// take the name.
    pub(crate) fn check(&self) -> Result<()> {
        if !self.has_valid_name() {
            return Err(Error::config(format!(
                "the output schema name {:?} must be 1 to 64 ASCII letters, digits, `_` or `-`",
                self.name
            )));
        }
        schema::check(&self.schema).map_err(|problem| {
            Error::config(format!("the output schema {:?}: {problem}", self.name))
        })
    }

    pub(super) fn has_valid_name(&self) -> bool {
        let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-');
        (1..=64).contains(&self.name.len()) && self.name.chars().all(allowed)
    }

    /// Say what is wrong with an answer, in words for the model.
    ///
    /// Numbers are compared as they are read, as `f64` if they have a fraction:
    /// whoever reads the answer as JSON gets the same rounded number.
    /// The words contain no part of the answer but names of properties, and with
    /// `hide_names` only names that are in the schema.
    pub(crate) fn validate(
        &self,
        answer: &str,
        hide_names: bool,
    ) -> std::result::Result<(), String> {
        let value: Value = serde_json::from_str(answer)
            .map_err(|error| format!("the answer is not a single JSON value: {error}"))?;
        let problems = schema::problems(&self.schema, &value, hide_names);
        if problems.is_empty() {
            return Ok(());
        }
        Err(format!(
            "the answer does not match the JSON schema: {}",
            problems.join("; ")
        ))
    }

    /// Asks for the answer in words, for models that take no schema.
    pub(crate) fn instruction(&self) -> String {
        instruction(&self.schema)
    }
}

/// See [`OutputSchema::instruction`].
pub(super) fn instruction(schema: &Value) -> String {
    format!(
        "Your final answer must be one JSON value that is valid against the JSON Schema below, \
         and nothing else: no explanation and no Markdown.\n{schema}"
    )
}

/// The JSON of an answer that is nothing but one Markdown code block. Any other
/// text is returned as it is: which part of it is the answer would be a guess.
pub(crate) fn without_fence(answer: String) -> String {
    let inner = || {
        let block = answer.trim().strip_prefix("```")?.strip_suffix("```")?;
        let (language, inner) = block.split_once('\n')?;
        let language = language.trim();
        let is_json = language.is_empty() || language.eq_ignore_ascii_case("json");
        // A second block, or text after the first, is not JSON.
        let is_whole = is_json && serde_json::from_str::<serde::de::IgnoredAny>(inner).is_ok();
        is_whole.then(|| inner.trim().to_string())
    };
    inner().unwrap_or(answer)
}

/// Turn a type/schema name into a valid 1..=64 ASCII schema identifier.
#[cfg(feature = "schemars")]
fn sanitize_schema_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for c in raw.chars() {
        if out.len() >= 64 {
            break;
        }
        if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
            out.push(c);
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let trimmed = out.trim_end_matches('_');
    if trimmed.is_empty() {
        "output".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_an_unambiguous_fence_is_removed() {
        for (answer, expected) in [
            ("```json\n{\"a\": 1}\n```", "{\"a\": 1}"),
            (" ```\n[1]```\n", "[1]"),
            ("```JSON\r\n\"```\"\r\n```", "\"```\""),
        ] {
            assert_eq!(without_fence(answer.to_string()), expected);
        }
        for same in [
            "{\"a\": 1}",
            "Here:\n```json\n1\n```",
            "```json\n1\n```\nDone",
            "```json\n1\n```\n```json\n2\n```",
            "```yaml\n1\n```",
            "```json\n{\n```",
            "```",
            "``````",
        ] {
            assert_eq!(without_fence(same.to_string()), same);
        }
    }

    #[test]
    fn names_and_schemas_are_checked_first() {
        let long = "x".repeat(65);
        for name in ["", "a b", "ä", &long] {
            assert!(OutputSchema::new(name, json!({})).check().is_err());
        }
        assert!(OutputSchema::new("a_B-1", json!({})).check().is_ok());
        let error = OutputSchema::new("a", json!({"if": {}})).check();
        assert!(matches!(error, Err(Error::Config(text)) if text.contains("/if")));
    }

    #[test]
    fn an_answer_must_be_one_json_value() {
        let schema = OutputSchema::new("n", json!({"type": "integer"}));
        assert_eq!(schema.validate(" 5\n", false), Ok(()));
        for wrong in ["", "5 6", "5 apples", "\"5\""] {
            assert!(schema.validate(wrong, false).is_err(), "{wrong:?}");
        }
    }
}
