// SPDX-License-Identifier: Apache-2.0

//! Parsing of generated Qwen4 assistant output.
//!
//! Mirrors the XML tool-call format parsed by `qwen4_detector.py` and the
//! parameter typing rules from `encoding_qwen4.py`/the official tokenizer
//! README: `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n
//! </parameter>\n</function>\n</tool_call>`, with schema-driven conversion of
//! parameter values and raw strings as the fallback for missing schemas or
//! failed conversions.

use std::sync::OnceLock;

use regex::{Captures, Regex};
use serde_json::{Map, Value};

#[cfg(test)]
use kestrel_chat::chat::{ToolCall, ToolCallFunction};
use kestrel_chat::error::ChatError;
use kestrel_chat::py_json;
use kestrel_model_protocol::ToolCallDelta;

use super::encoder::TOOL_CALL_OPEN;

const CALL_PATTERN: &str = concat!(
    r"(?s)<tool_call>\r?\n",
    r"<function=(.*?)>\r?\n",
    r"(.*?)</function>\r?\n</tool_call>"
);
const PARAMETER_PATTERN: &str = concat!(
    r"(?s)(?:^|\r?\n)<parameter=(.*?)>\r?\n",
    r"(.*?)\r?\n</parameter>"
);
const OPEN_TAG_PREFIX_MAX: usize = 10;

#[allow(
    clippy::expect_used,
    reason = "A malformed static parser pattern is a build-time defect covered by parser tests"
)]
fn call_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(CALL_PATTERN).expect("Qwen4 tool-call regex must compile"))
}

#[allow(
    clippy::expect_used,
    reason = "A malformed static parser pattern is a build-time defect covered by parser tests"
)]
fn parameter_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(PARAMETER_PATTERN).expect("Qwen4 parameter regex must compile"))
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParsedToolCall {
    pub(crate) name: String,
    pub(crate) arguments: Vec<(String, Value)>,
}

impl ParsedToolCall {
    pub(crate) fn arguments_json(&self) -> String {
        py_json::dumps_pairs(&self.arguments)
    }

    #[cfg(test)]
    pub(crate) fn into_openai_call(self, index: usize) -> ToolCall {
        let arguments = self.arguments_json();
        ToolCall {
            id: format!("call_{index}"),
            kind: "function".to_string(),
            function: ToolCallFunction {
                name: self.name,
                arguments,
            },
        }
    }

    pub(crate) fn into_delta(self, index: u32) -> ToolCallDelta {
        let arguments = self.arguments_json();
        ToolCallDelta {
            index,
            id: format!("call_{index}"),
            name: self.name,
            arguments,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct DetectedCalls {
    pub(crate) normal_text: String,
    pub(crate) calls: Vec<ParsedToolCall>,
}

#[cfg(test)]
pub(crate) fn detect_and_parse(text: &str, tools: &[Value]) -> Result<DetectedCalls, ChatError> {
    let Some(open_pos) = text.find(TOOL_CALL_OPEN) else {
        return Ok(DetectedCalls {
            normal_text: text.to_string(),
            calls: Vec::new(),
        });
    };
    let calls = parse_calls(text, tools)?;
    Ok(DetectedCalls {
        normal_text: text[..open_pos].to_string(),
        calls,
    })
}

pub(crate) fn parse_calls(text: &str, tools: &[Value]) -> Result<Vec<ParsedToolCall>, ChatError> {
    let mut calls = Vec::new();
    for captures in call_regex().captures_iter(text) {
        let name = capture_group(&captures, 1);
        let body = capture_group(&captures, 2);
        if let Some(call) = decode_call(name, body, tools)? {
            calls.push(call);
        }
    }
    Ok(calls)
}

fn decode_call(
    name: &str,
    body: &str,
    tools: &[Value],
) -> Result<Option<ParsedToolCall>, ChatError> {
    let name = name.trim();
    if name.is_empty() {
        return Ok(None);
    }
    let body = body.replace("\r\n", "\n");
    let properties = function_properties(name, tools);
    let mut arguments: Vec<(String, Value)> = Vec::new();
    for captures in parameter_regex().captures_iter(&body) {
        let key = capture_group(&captures, 1).to_string();
        let raw_value = capture_group(&captures, 2);
        let schema = properties.and_then(|map| map.get(&key));
        let value = decode_value(raw_value, schema);
        if let Some(existing) = arguments.iter_mut().find(|(existing, _)| *existing == key) {
            existing.1 = value;
        } else {
            arguments.push((key, value));
        }
    }
    Ok(Some(ParsedToolCall {
        name: name.to_string(),
        arguments,
    }))
}

fn function_properties<'a>(
    function_name: &str,
    tools: &'a [Value],
) -> Option<&'a Map<String, Value>> {
    for tool in tools {
        let Some(tool) = tool.as_object() else {
            continue;
        };
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let Some(function) = tool.get("function").and_then(Value::as_object) else {
            continue;
        };
        if function.get("name").and_then(Value::as_str) != Some(function_name) {
            continue;
        }
        let parameters = function.get("parameters").and_then(Value::as_object)?;
        return parameters.get("properties").and_then(Value::as_object);
    }
    None
}

pub(crate) fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    if kind.as_deref() == Some("string") {
        return Value::String(raw.to_string());
    }
    let Ok(parsed) = serde_json::from_str::<Value>(raw) else {
        return Value::String(raw.to_string());
    };
    match kind.as_deref() {
        Some("integer") => {
            convert_integer(&parsed).unwrap_or_else(|| Value::String(raw.to_string()))
        }
        Some("number") => {
            if parsed.is_number() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if parsed.is_boolean() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if parsed.is_object() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if parsed.is_array() {
                parsed
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if parsed.is_null() {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => Value::String(raw.to_string()),
    }
}

fn convert_integer(value: &Value) -> Option<Value> {
    let Value::Number(number) = value else {
        return None;
    };
    if number.is_i64() || number.is_u64() {
        return Some(Value::Number(number.clone()));
    }
    let float = number.as_f64()?;
    if float.is_finite()
        && float.fract() == 0.0
        && float >= i64::MIN as f64
        && float <= i64::MAX as f64
    {
        return Some(Value::Number(serde_json::Number::from(float as i64)));
    }
    None
}

pub(crate) fn schema_type(schema: Option<&Value>) -> Option<String> {
    let schema = schema?.as_object()?;
    if let Some(direct) = schema.get("type") {
        if let Some(text) = direct.as_str() {
            return Some(text.to_lowercase());
        }
        if let Some(items) = direct.as_array() {
            for item in items {
                if item.as_str() != Some("null") {
                    return Some(type_label(item));
                }
            }
            return Some("null".to_string());
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = schema.get(union_key) {
            for choice in choices {
                if let Some(kind) = schema_type(Some(choice))
                    && kind != "null"
                {
                    return Some(kind);
                }
            }
            return None;
        }
    }
    if schema.contains_key("properties") {
        return Some("object".to_string());
    }
    if schema.contains_key("items") {
        return Some("array".to_string());
    }
    if let Some(Value::Array(enum_values)) = schema.get("enum") {
        let values: Vec<&Value> = enum_values
            .iter()
            .filter(|value| !value.is_null())
            .collect();
        if values.is_empty() {
            return Some("null".to_string());
        }
        if values.iter().all(|value| value.is_string()) {
            return Some("string".to_string());
        }
        if values.iter().all(|value| value.is_boolean()) {
            return Some("boolean".to_string());
        }
        if values.iter().all(|value| is_integer_number(value)) {
            return Some("integer".to_string());
        }
        if values.iter().all(|value| is_numeric_value(value)) {
            return Some("number".to_string());
        }
    }
    None
}

fn type_label(value: &Value) -> String {
    match value {
        Value::String(text) => text.to_lowercase(),
        other => py_json::dumps(other).to_lowercase(),
    }
}

fn is_integer_number(value: &Value) -> bool {
    matches!(value, Value::Number(number) if number.is_i64() || number.is_u64())
}

fn is_numeric_value(value: &Value) -> bool {
    matches!(value, Value::Number(_))
}

fn capture_group<'t>(captures: &Captures<'t>, index: usize) -> &'t str {
    captures
        .get(index)
        .map(|matched| matched.as_str())
        .unwrap_or("")
}

/// Streaming detector ported from `Qwen4Detector`.
pub(crate) struct Qwen4StreamDetector {
    tools: Vec<Value>,
    buffer: String,
    normal_pos: usize,
    emitted_calls: usize,
    finished: bool,
}

impl Qwen4StreamDetector {
    pub(crate) fn new(tools: Vec<Value>) -> Self {
        Self {
            tools,
            buffer: String::new(),
            normal_pos: 0,
            emitted_calls: 0,
            finished: false,
        }
    }

    pub(crate) fn parse_increment(&mut self, new_text: &str) -> Result<DetectedCalls, ChatError> {
        self.buffer.push_str(new_text);
        let search_from = self.normal_pos.min(self.buffer.len());
        if let Some(relative_open) = self.buffer[search_from..].find(TOOL_CALL_OPEN) {
            let open_pos = search_from + relative_open;
            let normal_text = self.take_normal(Some(open_pos));
            let calls = parse_calls(&self.buffer[open_pos..], &self.tools)?;
            let new_calls = if calls.len() > self.emitted_calls {
                calls[self.emitted_calls..].to_vec()
            } else {
                Vec::new()
            };
            if calls.len() > self.emitted_calls {
                self.emitted_calls = calls.len();
            }
            Ok(DetectedCalls {
                normal_text,
                calls: new_calls,
            })
        } else {
            let normal_text = self.take_normal(None);
            // Keep only a possible partial opening tag; dropping emitted
            // prefix keeps streaming memory linear and avoids rescanning
            // the whole response on every token.
            if self.normal_pos > 0 {
                self.buffer.drain(..self.normal_pos);
                self.normal_pos = 0;
            }
            Ok(DetectedCalls {
                normal_text,
                calls: Vec::new(),
            })
        }
    }

    pub(crate) fn finish(&mut self) -> Result<DetectedCalls, ChatError> {
        if self.finished {
            return Ok(DetectedCalls::default());
        }
        let mut result = self.parse_increment("")?;
        if !self.buffer.contains(TOOL_CALL_OPEN) && self.normal_pos < self.buffer.len() {
            result.normal_text.push_str(&self.buffer[self.normal_pos..]);
            self.normal_pos = self.buffer.len();
        }
        self.finished = true;
        Ok(result)
    }

    fn take_normal(&mut self, limit: Option<usize>) -> String {
        let limit = match limit {
            Some(limit) => limit,
            None => self
                .buffer
                .len()
                .saturating_sub(partial_open_suffix(&self.buffer)),
        };
        if limit <= self.normal_pos {
            return String::new();
        }
        let text = self.buffer[self.normal_pos..limit].to_string();
        self.normal_pos = limit;
        text
    }
}

fn partial_open_suffix(text: &str) -> usize {
    let max = OPEN_TAG_PREFIX_MAX.min(text.len());
    for size in (1..=max).rev() {
        if !text.is_char_boundary(text.len() - size) {
            continue;
        }
        if TOOL_CALL_OPEN
            .as_bytes()
            .starts_with(&text.as_bytes()[text.len() - size..])
        {
            return size;
        }
    }
    0
}

#[cfg(test)]
mod tests;
