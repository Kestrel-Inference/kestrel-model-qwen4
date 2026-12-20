// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust port of the Qwen4 chat protocol encoder (`encoding_qwen4.py`).
//!
//! The encoder turns OpenAI-compatible messages plus optional tool schemas
//! into an ordered list of `EncodeSegment`s. Every segment carries its own
//! `allow_special` flag: only protocol scaffolding may recognize special
//! tokens, while user/assistant data is tokenized as ordinary BPE so message
//! text can never inject control tokens.

use serde_json::{Map, Value};

use kestrel_chat::error::ChatError;
use kestrel_chat::py_json;

pub(crate) use kestrel_chat::encode::{EncodeSegment, segments_to_string};

pub(crate) const IM_START: &str = "<|im_start|>";
pub(crate) const IM_END: &str = "<|im_end|>";
pub(super) const TOOL_CALL_OPEN: &str = "<tool_call>";
pub(crate) const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub(crate) const THINK_OPEN: &str = "<think>";
pub(crate) const THINK_CLOSE: &str = "</think>";
pub(crate) const VISION_START: &str = "<|vision_start|>";
pub(crate) const VISION_END: &str = "<|vision_end|>";
pub(crate) const IMAGE_PAD: &str = "<|image_pad|>";
pub(crate) const VIDEO_PAD: &str = "<|video_pad|>";
pub(crate) const AUDIO_START: &str = "<|audio_start|>";
pub(crate) const AUDIO_END: &str = "<|audio_end|>";
pub(crate) const AUDIO_PAD: &str = "<|audio_pad|>";

const SUPPORTED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];
const TOOL_SYSTEM_DEFAULT: &str = "";
const TOOLS_PROSE: &str = concat!(
    "# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n",
    "<tools>\n"
);
const TOOLS_PROSE_AFTER: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const TOOLS_EXAMPLE: &str = concat!(
    "<function={function-name}>\n",
    "<parameter={parameter-name}>\n",
    "{parameter-value}\n",
    "</parameter>\n",
    "</function>\n"
);

#[derive(Debug, Clone)]
pub(crate) struct ChatEncodeOptions {
    pub(crate) add_generation_prompt: bool,
    pub(crate) enable_thinking: Option<bool>,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) preserve_thinking: Option<bool>,
}

impl Default for ChatEncodeOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: Some(true),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Qwen4ChatEncoder;

impl Qwen4ChatEncoder {
    pub(crate) fn encode(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: &ChatEncodeOptions,
    ) -> Result<Vec<EncodeSegment>, ChatError> {
        let reasoning_effort = normalize_thinking_controls(
            options.enable_thinking,
            options.reasoning_effort.as_deref(),
        )?;
        let mut messages = normalize_messages(messages, options.preserve_thinking)?;
        let tools_norm = normalize_tools(tools)?;

        if let Some(instruction) = reasoning_instruction(reasoning_effort) {
            messages.insert(
                0,
                message_object(
                    "system",
                    Value::String(format!("Reasoning effort is set to {instruction}.")),
                ),
            );
        }

        let tools_target = if tools_norm.is_empty() {
            None
        } else if messages
            .first()
            .and_then(|message| message.get("role"))
            .and_then(Value::as_str)
            == Some("system")
        {
            Some(0usize)
        } else {
            messages.insert(
                0,
                message_object("system", Value::String(TOOL_SYSTEM_DEFAULT.to_string())),
            );
            Some(0usize)
        };

        let mut segments = Vec::new();
        for (index, message) in messages.iter().enumerate() {
            let role = message.get("role").and_then(Value::as_str).unwrap_or("");
            match role {
                "system" => render_system(
                    &mut segments,
                    message,
                    (tools_target == Some(index)).then_some(tools_norm.as_slice()),
                )?,
                "user" => render_user(&mut segments, message)?,
                "assistant" => render_assistant(&mut segments, message, reasoning_effort == "off")?,
                "tool" => render_tool(&mut segments, message)?,
                other => {
                    return Err(ChatError::Config(format!(
                        "unsupported message role: {other}"
                    )));
                }
            }
        }

        if options.add_generation_prompt {
            push_special(
                &mut segments,
                format!("{IM_START}assistant\n"),
                "gen",
                false,
            );
            push_special(&mut segments, THINK_OPEN, "gen", false);
            if reasoning_effort == "off" {
                push_special(&mut segments, THINK_CLOSE, "gen", false);
            }
        }
        Ok(segments)
    }
}

pub(crate) fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<&'static str, ChatError> {
    let effort: Option<&'static str> = match reasoning_effort {
        None => None,
        Some("xhigh") => Some("xhigh"),
        Some("high") => Some("high"),
        Some("low") => Some("low"),
        Some("off") => Some("off"),
        Some(value) => {
            return Err(ChatError::Config(format!(
                "unsupported reasoning_effort value: {value:?}, expected one of xhigh, high, low, off"
            )));
        }
    };
    let conflict = |enable: bool, effort: &str| {
        Err(ChatError::Config(format!(
            "conflicting thinking settings: enable_thinking={}, reasoning_effort={effort}",
            if enable { "true" } else { "false" }
        )))
    };
    match (enable_thinking, effort) {
        (None, None) => Ok("high"),
        (None, Some(effort)) => Ok(effort),
        (Some(false), None) => Ok("off"),
        (Some(false), Some("off")) => Ok("off"),
        (Some(false), Some(effort)) => conflict(false, effort),
        (Some(true), None) => Ok("high"),
        (Some(true), Some("off")) => conflict(true, "off"),
        (Some(true), Some(effort)) => Ok(effort),
    }
}

fn reasoning_instruction(effort: &str) -> Option<&str> {
    match effort {
        "xhigh" => Some("xhigh"),
        "high" => Some("high"),
        "low" => Some("low"),
        "off" => Some("off"),
        _ => None,
    }
}

fn message_object(role: &str, content: Value) -> Value {
    let mut object = Map::new();
    object.insert("role".to_string(), Value::String(role.to_string()));
    object.insert("content".to_string(), content);
    Value::Object(object)
}

fn normalize_messages(
    messages: &[Value],
    preserve_thinking: Option<bool>,
) -> Result<Vec<Value>, ChatError> {
    let preserve_thinking = preserve_thinking.unwrap_or(true);
    let mut normalized = Vec::with_capacity(messages.len());
    for message in messages {
        let Some(object) = message.as_object() else {
            return Err(ChatError::Config(
                "chat messages must be objects".to_string(),
            ));
        };
        let mut object = object.clone();
        let role = object
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let role = if role == "developer" {
            "system".to_string()
        } else {
            role
        };
        if !SUPPORTED_ROLES.contains(&role.as_str()) {
            return Err(ChatError::Config(format!(
                "unsupported message role: {role}"
            )));
        }
        object.insert("role".to_string(), Value::String(role));
        if !object.contains_key("reasoning_content")
            && let Some(reasoning) = object.remove("reasoning")
        {
            object.insert("reasoning_content".to_string(), reasoning);
        }
        normalized.push(Value::Object(object));
    }

    if !preserve_thinking {
        let last_user = normalized
            .iter()
            .rposition(|message| message.get("role").and_then(Value::as_str) == Some("user"));
        if let Some(last_user) = last_user {
            for message in normalized.iter_mut().take(last_user) {
                if message.get("role").and_then(Value::as_str) == Some("assistant")
                    && let Some(object) = message.as_object_mut()
                {
                    object.insert(
                        "reasoning_content".to_string(),
                        Value::String(String::new()),
                    );
                }
            }
        }
    }

    Ok(reorder_tool_results(normalized))
}

fn reorder_tool_results(messages: Vec<Value>) -> Vec<Value> {
    let mut output = Vec::with_capacity(messages.len());
    let mut id_index: std::collections::HashMap<String, (usize, Option<String>)> =
        std::collections::HashMap::new();
    let mut index = 0usize;
    while index < messages.len() {
        let role = messages[index]
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("");
        if role == "assistant" {
            id_index = tool_call_id_index(messages[index].get("tool_calls"));
            output.push(messages[index].clone());
            index += 1;
            continue;
        }
        if role != "tool" {
            output.push(messages[index].clone());
            index += 1;
            continue;
        }
        let mut run: Vec<(usize, usize, Value, Option<String>)> = Vec::new();
        let mut offset = 0usize;
        let mut unresolved = false;
        while index < messages.len()
            && messages[index].get("role").and_then(Value::as_str) == Some("tool")
        {
            let tool_message = &messages[index];
            let call_id = tool_message
                .get("tool_call_id")
                .or_else(|| tool_message.get("id"))
                .and_then(python_key_string);
            let matched = call_id.as_ref().and_then(|key| id_index.get(key));
            match matched {
                Some((position, name)) => {
                    run.push((*position, offset, tool_message.clone(), name.clone()));
                }
                None => {
                    unresolved = true;
                    run.push((usize::MAX, offset, tool_message.clone(), None));
                }
            }
            offset += 1;
            index += 1;
        }
        if unresolved {
            output.extend(run.into_iter().map(|(_, _, message, _)| message));
        } else {
            run.sort_by_key(|(position, offset, _, _)| (*position, *offset));
            for (_, _, mut message, name) in run {
                if let Some(name) = name
                    && let Some(object) = message.as_object_mut()
                {
                    object.insert("tool".to_string(), Value::String(name.clone()));
                    if object.contains_key("name") {
                        object.insert("name".to_string(), Value::String(name));
                    }
                }
                output.push(message);
            }
        }
    }
    output
}

fn python_key_string(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(if *flag { "True" } else { "False" }.to_string()),
        other => Some(py_json::dumps(other)),
    }
}

fn tool_call_id_index(
    tool_calls: Option<&Value>,
) -> std::collections::HashMap<String, (usize, Option<String>)> {
    let mut index = std::collections::HashMap::new();
    let Some(Value::Array(tool_calls)) = tool_calls else {
        return index;
    };
    for (position, tool_call) in tool_calls.iter().enumerate() {
        let Some(object) = tool_call.as_object() else {
            continue;
        };
        let Some(call_id) = object.get("id").and_then(python_key_string) else {
            continue;
        };
        if index.contains_key(&call_id) {
            continue;
        }
        let name = match object.get("function") {
            Some(Value::Object(function)) => function.get("name").and_then(python_key_string),
            _ => object.get("name").and_then(python_key_string),
        };
        index.insert(call_id, (position + 1, name));
    }
    index
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>, ChatError> {
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
    let mut normalized = Vec::with_capacity(tools.len());
    for tool in tools {
        let Some(object) = tool.as_object() else {
            return Err(ChatError::Config(format!(
                "unsupported tool spec: {}",
                py_json::dumps(tool)
            )));
        };
        if object.get("type").and_then(Value::as_str) == Some("function")
            && object.contains_key("function")
        {
            normalized.push(tool.clone());
        } else if let Some(function) = object.get("function") {
            let mut wrapped = Map::new();
            wrapped.insert("type".to_string(), Value::String("function".to_string()));
            wrapped.insert("function".to_string(), function.clone());
            normalized.push(Value::Object(wrapped));
        } else {
            let mut wrapped = Map::new();
            wrapped.insert("type".to_string(), Value::String("function".to_string()));
            wrapped.insert("function".to_string(), tool.clone());
            normalized.push(Value::Object(wrapped));
        }
    }
    Ok(normalized)
}

fn push_special(
    segments: &mut Vec<EncodeSegment>,
    text: impl Into<String>,
    tag: &str,
    trainable: bool,
) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    segments.push(EncodeSegment::new(text, true, trainable, tag));
}

fn push_data(
    segments: &mut Vec<EncodeSegment>,
    text: impl Into<String>,
    tag: &str,
    trainable: bool,
) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    segments.push(EncodeSegment::new(text, false, trainable, tag));
}

fn render_system(
    segments: &mut Vec<EncodeSegment>,
    message: &Value,
    tools: Option<&[Value]>,
) -> Result<(), ChatError> {
    push_special(segments, format!("{IM_START}system\n"), "sys/role", false);
    let mut content_segments = Vec::new();
    render_content(
        &mut content_segments,
        message.get("content"),
        "sys/content",
        false,
    )?;
    let has_content = content_segments
        .iter()
        .any(|segment| !segment.text.is_empty());
    segments.extend(content_segments);
    if let Some(tools) = tools
        && !tools.is_empty()
    {
        if has_content {
            push_special(segments, "\n\n", "sys/sep", false);
        }
        render_tools_block(segments, tools);
    }
    push_special(segments, format!("{IM_END}\n"), "sys/role", false);
    Ok(())
}

fn render_user(segments: &mut Vec<EncodeSegment>, message: &Value) -> Result<(), ChatError> {
    push_special(segments, format!("{IM_START}user\n"), "user/role", false);
    render_content(segments, message.get("content"), "user/content", false)?;
    push_special(segments, format!("{IM_END}\n"), "user/role", false);
    Ok(())
}

fn render_tool(segments: &mut Vec<EncodeSegment>, message: &Value) -> Result<(), ChatError> {
    push_special(segments, format!("{IM_START}tool\n"), "tool/role", false);
    render_content(segments, message.get("content"), "tool/content", false)?;
    push_special(segments, format!("\n{IM_END}\n"), "tool/role", false);
    Ok(())
}

fn render_assistant(
    segments: &mut Vec<EncodeSegment>,
    message: &Value,
    thinking_off: bool,
) -> Result<(), ChatError> {
    push_special(
        segments,
        format!("{IM_START}assistant\n"),
        "asst/role",
        false,
    );
    let content = message.get("content");
    let reasoning = message.get("reasoning_content");
    let tool_calls = match message.get("tool_calls") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(calls)) => calls.as_slice(),
        Some(_) => {
            return Err(ChatError::Config(
                "message tool_calls must be an array".to_string(),
            ));
        }
    };

    let mut content_block = Vec::new();
    render_content(&mut content_block, content, "asst/content", true)?;
    trim_outer_data_whitespace(&mut content_block);

    let reasoning_text = reasoning_to_text(reasoning).trim().to_string();
    push_special(segments, THINK_OPEN, "asst/think", false);
    push_data(segments, reasoning_text.clone(), "asst/think", true);
    push_special(
        segments,
        THINK_CLOSE,
        "asst/think",
        !(thinking_off && reasoning_text.is_empty()),
    );

    if !content_block.is_empty() {
        segments.extend(content_block);
    }
    for tool_call in tool_calls {
        segments.extend(tool_call_segments(tool_call, true)?);
    }

    push_special(segments, IM_END, "asst/role", true);
    push_special(segments, "\n", "asst/role", false);
    Ok(())
}

fn trim_outer_data_whitespace(segments: &mut [EncodeSegment]) {
    for segment in segments.iter_mut() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.allow_special {
            break;
        }
        segment.text = segment.text.trim_start().to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    for segment in segments.iter_mut().rev() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.allow_special {
            break;
        }
        segment.text = segment.text.trim_end().to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
}

fn render_tools_block(segments: &mut Vec<EncodeSegment>, tools: &[Value]) {
    push_special(segments, TOOLS_PROSE, "tools/prose", false);
    for tool in tools {
        push_data(segments, py_json::dumps(tool), "tools/schema", false);
        push_special(segments, "\n", "tools/sep", false);
    }
    push_special(segments, TOOLS_PROSE_AFTER, "tools/prose2", false);
    push_special(segments, format!("{TOOL_CALL_OPEN}\n"), "tools/ex", false);
    push_data(segments, TOOLS_EXAMPLE, "tools/ex", false);
    push_special(segments, TOOL_CALL_CLOSE, "tools/ex", false);
}

fn tool_call_segments(tool_call: &Value, trainable: bool) -> Result<Vec<EncodeSegment>, ChatError> {
    let Some(object) = tool_call.as_object() else {
        return Err(ChatError::Config(
            "tool_calls entries must be objects".to_string(),
        ));
    };
    let (name, arguments) = match object.get("function") {
        Some(Value::Object(function)) => (function.get("name"), function.get("arguments")),
        _ => (object.get("name"), object.get("arguments")),
    };
    let name = match name {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => {
            return Err(ChatError::Config(
                "tool_call function name must be a string".to_string(),
            ));
        }
    };
    let pairs = normalize_arguments(arguments)?;
    let mut body = String::from("<function=");
    body.push_str(&name);
    body.push_str(">\n");
    for (key, value) in pairs {
        body.push_str("<parameter=");
        body.push_str(&key);
        body.push_str(">\n");
        body.push_str(&value_as_text(&value));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    Ok(vec![
        EncodeSegment::new(format!("{TOOL_CALL_OPEN}\n"), true, trainable, "tc/open"),
        EncodeSegment::new(body, false, trainable, "tc/body"),
        EncodeSegment::new(TOOL_CALL_CLOSE.to_string(), true, trainable, "tc/close"),
    ])
}

fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>, ChatError> {
    let Some(arguments) = arguments else {
        return Ok(Vec::new());
    };
    match arguments {
        Value::Null => Ok(Vec::new()),
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            let parsed: Value = serde_json::from_str(trimmed).map_err(|error| {
                ChatError::Config(format!("tool arguments not valid JSON: {raw:?} ({error})"))
            })?;
            normalize_parsed_arguments(parsed)
        }
        other => normalize_parsed_arguments(other.clone()),
    }
}

fn normalize_parsed_arguments(value: Value) -> Result<Vec<(String, Value)>, ChatError> {
    match value {
        Value::Object(map) => Ok(map.into_iter().collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    Value::Object(map) => pairs.extend(map),
                    other => {
                        return Err(ChatError::Config(format!(
                            "list argument element must be an object, got {}",
                            py_json::dumps(&other)
                        )));
                    }
                }
            }
            Ok(pairs)
        }
        other => Err(ChatError::Config(format!(
            "unsupported tool arguments type: {}",
            py_json::dumps(&other)
        ))),
    }
}

fn value_as_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_json::dumps(other),
    }
}

fn reasoning_to_text(reasoning: Option<&Value>) -> String {
    let Some(reasoning) = reasoning else {
        return String::new();
    };
    match reasoning {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Array(parts) => {
            let mut output = String::new();
            for part in parts {
                match part {
                    Value::String(text) => output.push_str(text),
                    Value::Object(object) => {
                        let part_type = object.get("type").and_then(Value::as_str);
                        if matches!(part_type, None | Some("text")) {
                            if let Some(text) = object.get("text").and_then(Value::as_str) {
                                output.push_str(text);
                            }
                        } else {
                            output.push_str(&value_as_text(part));
                        }
                    }
                    other => output.push_str(&value_as_text(other)),
                }
            }
            output
        }
        other => value_as_text(other),
    }
}

fn render_content(
    segments: &mut Vec<EncodeSegment>,
    content: Option<&Value>,
    tag: &str,
    trainable: bool,
) -> Result<(), ChatError> {
    let Some(content) = content else {
        return Ok(());
    };
    match content {
        Value::Null => Ok(()),
        Value::String(text) => {
            push_data(segments, text.clone(), tag, trainable);
            Ok(())
        }
        Value::Array(parts) => {
            for part in parts {
                match part {
                    Value::String(text) => {
                        push_data(segments, text.clone(), tag, trainable);
                    }
                    Value::Object(object) => {
                        let part_type = object.get("type").and_then(Value::as_str);
                        match part_type {
                            Some("text") => {
                                let text = match object.get("text") {
                                    None => "",
                                    Some(Value::String(text)) => text.as_str(),
                                    Some(_) => {
                                        return Err(ChatError::Config(
                                            "content text part must have a string 'text' field"
                                                .to_string(),
                                        ));
                                    }
                                };
                                push_data(segments, text.to_string(), tag, trainable);
                            }
                            Some("image" | "image_url") => {
                                push_special(
                                    segments,
                                    format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                                    &format!("{tag}/image"),
                                    false,
                                );
                            }
                            Some("video" | "video_url") => {
                                push_special(
                                    segments,
                                    format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                                    &format!("{tag}/video"),
                                    false,
                                );
                            }
                            Some("audio" | "audio_url") => {
                                push_special(
                                    segments,
                                    format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                                    &format!("{tag}/audio"),
                                    false,
                                );
                            }
                            other => {
                                return Err(ChatError::Config(format!(
                                    "unsupported content part type: {}",
                                    other.unwrap_or("null")
                                )));
                            }
                        }
                    }
                    _ => {
                        return Err(ChatError::Config(
                            "content parts must be strings or objects".to_string(),
                        ));
                    }
                }
            }
            Ok(())
        }
        other => {
            push_data(segments, value_as_text(other), tag, trainable);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
