// SPDX-License-Identifier: Apache-2.0

//! Qwen4 chat template selection layered over the generic `kestrel-chat`
//! Jinja/ChatML renderer.
//!
//! The official Qwen4 tiktoken directory uses the segment encoder directly.
//! Qwen3.8/Exp-family directories prefer an external `chat_template`
//! sidecar/config. Any other directory prefers an external template, then
//! falls back to the built-in Qwen4 official/mini Jinja templates and finally
//! to generic ChatML. Variant detection stays in the Qwen4 model package.

use std::path::Path;
use std::sync::Arc;

use kestrel_chat::chat_options::validate_thinking_kwargs;
use kestrel_chat::chat_template::{
    ChatRequestMessage, ChatTemplate as GenericChatTemplate, RenderedChatPrompt,
    detect_open_thinking, load_external_template, read_json,
};
use kestrel_chat::error::ChatError;
use kestrel_chat::tiktoken::is_tiktoken_model_dir;
use serde_json::{Map, Value};

use super::encoder::{ChatEncodeOptions, Qwen4ChatEncoder, segments_to_string};

const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";
const MODEL_CONFIG_FILE: &str = "config.json";
pub(super) const QWEN4_FALLBACK_TEMPLATE: &str =
    include_str!("templates/qwen4_chat_template.jinja");
pub(super) const QWEN4_OFFICIAL_TEMPLATE: &str =
    include_str!("templates/qwen4_official_chat_template.jinja");
const QWEN4_MOE_MODEL_TYPE: &str = "qwen4_moe";
const QWEN4_TEXT_MODEL_TYPE: &str = "qwen4_moe_text";
const QWEN4_EXP_MODEL_TYPE: &str = "qwen4_exp";
const QWEN4_EXP_TEXT_MODEL_TYPE: &str = "qwen4_exp_text";
const KEY_ENABLE_THINKING: &str = "enable_thinking";
const KEY_REASONING_EFFORT: &str = "reasoning_effort";
const KEY_PRESERVE_THINKING: &str = "preserve_thinking";
const KEY_CONTENT: &str = "content";
const KEY_ROLE: &str = "role";
const KEY_REASONING_CONTENT: &str = "reasoning_content";
const KEY_TOOL_CALLS: &str = "tool_calls";
const KEY_NAME: &str = "name";
const KEY_TOOL_CALL_ID: &str = "tool_call_id";
const IM_END_TOKEN: &str = "<|im_end|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Qwen4Variant {
    Official,
    Mini,
}

enum TemplateKind {
    Generic(GenericChatTemplate),
    Qwen4Official(Qwen4ChatEncoder),
}

/// Loaded Qwen4 chat template: official segment encoder, external Jinja
/// template, built-in Qwen4 Jinja fallback, or generic ChatML.
#[derive(Clone)]
pub struct Qwen4Template {
    kind: Arc<TemplateKind>,
}

impl std::fmt::Debug for Qwen4Template {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Qwen4Template")
            .field("official_encoder", &self.is_official_encoder())
            .field("jinja", &self.is_jinja())
            .finish_non_exhaustive()
    }
}

impl Qwen4Template {
    /// Loads the chat template for `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self, ChatError> {
        if is_qwen4_official_protocol_dir(model_dir) {
            return Ok(Self {
                kind: Arc::new(TemplateKind::Qwen4Official(Qwen4ChatEncoder)),
            });
        }
        if let Some(source) = load_external_template(model_dir)? {
            return Self::from_jinja(source);
        }
        match qwen4_variant(model_dir) {
            Some(Qwen4Variant::Official) => {
                return Self::from_jinja(QWEN4_OFFICIAL_TEMPLATE.to_string());
            }
            Some(Qwen4Variant::Mini) => {
                return Self::from_jinja(QWEN4_FALLBACK_TEMPLATE.to_string());
            }
            None => {}
        }
        Ok(Self {
            kind: Arc::new(TemplateKind::Generic(GenericChatTemplate::from_chatml())),
        })
    }

    fn from_jinja(source: String) -> Result<Self, ChatError> {
        let template = GenericChatTemplate::from_jinja_source(source)?;
        Ok(Self {
            kind: Arc::new(TemplateKind::Generic(template)),
        })
    }

    fn is_jinja(&self) -> bool {
        match self.kind.as_ref() {
            TemplateKind::Generic(template) => template.is_jinja(),
            TemplateKind::Qwen4Official(_) => false,
        }
    }

    pub(crate) fn is_official_encoder(&self) -> bool {
        matches!(self.kind.as_ref(), TemplateKind::Qwen4Official(_))
    }

    /// Additional literal stop tokens implied by the template.
    pub fn derived_stop_tokens(&self) -> Vec<&'static str> {
        match self.kind.as_ref() {
            TemplateKind::Generic(template) => template.derived_stop_tokens(),
            TemplateKind::Qwen4Official(_) => vec![IM_END_TOKEN],
        }
    }

    /// Renders messages plus optional tools and template kwargs.
    pub fn render(
        &self,
        messages: &[ChatRequestMessage],
        tools: Option<&[Value]>,
        chat_template_kwargs: Option<&Map<String, Value>>,
    ) -> Result<RenderedChatPrompt, ChatError> {
        if messages.is_empty() {
            return Err(ChatError::Config("messages must not be empty".to_string()));
        }
        let tools_slice = tools.unwrap_or(&[]);
        match self.kind.as_ref() {
            TemplateKind::Generic(template) => {
                Ok(template.render(messages, tools_slice, chat_template_kwargs)?)
            }
            TemplateKind::Qwen4Official(encoder) => {
                render_official(encoder, messages, tools_slice, chat_template_kwargs)
            }
        }
    }
}

fn render_official(
    encoder: &Qwen4ChatEncoder,
    messages: &[ChatRequestMessage],
    tools: &[Value],
    chat_template_kwargs: Option<&Map<String, Value>>,
) -> Result<RenderedChatPrompt, ChatError> {
    validate_thinking_kwargs(chat_template_kwargs.unwrap_or(&Map::new()))?;
    let kwargs = chat_template_kwargs;
    let enable_thinking = kwargs
        .and_then(|map| map.get(KEY_ENABLE_THINKING))
        .and_then(Value::as_bool);
    let reasoning_effort = kwargs
        .and_then(|map| map.get(KEY_REASONING_EFFORT))
        .and_then(Value::as_str)
        .map(str::to_string);
    let preserve_thinking = kwargs
        .and_then(|map| map.get(KEY_PRESERVE_THINKING))
        .and_then(Value::as_bool);
    let message_values: Vec<Value> = messages
        .iter()
        .map(request_message_to_value)
        .collect::<Result<_, ChatError>>()?;
    let options = ChatEncodeOptions {
        add_generation_prompt: true,
        enable_thinking,
        reasoning_effort,
        preserve_thinking: Some(preserve_thinking.unwrap_or(true)),
    };
    let segments = encoder.encode(&message_values, Some(tools), &options)?;
    let prompt = segments_to_string(&segments);
    let open_thinking = detect_open_thinking(&prompt);
    Ok(RenderedChatPrompt {
        prompt,
        open_thinking,
        segments: Some(segments),
    })
}

fn request_message_to_value(message: &ChatRequestMessage) -> Result<Value, ChatError> {
    let mut object = Map::new();
    object.insert(KEY_ROLE.to_string(), Value::String(message.role.clone()));
    if let Some(content) = &message.content {
        object.insert(KEY_CONTENT.to_string(), content.clone());
    }
    if let Some(reasoning) = message
        .reasoning_content
        .as_ref()
        .or(message.reasoning.as_ref())
    {
        object.insert(
            KEY_REASONING_CONTENT.to_string(),
            Value::String(reasoning.clone()),
        );
    }
    if let Some(tool_calls) = &message.tool_calls {
        object.insert(KEY_TOOL_CALLS.to_string(), Value::Array(tool_calls.clone()));
    }
    if let Some(name) = &message.name {
        object.insert(KEY_NAME.to_string(), Value::String(name.clone()));
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        object.insert(
            KEY_TOOL_CALL_ID.to_string(),
            Value::String(tool_call_id.clone()),
        );
    }
    if let Some(id) = &message.id {
        object.insert("id".to_string(), Value::String(id.clone()));
    }
    Ok(Value::Object(object))
}

fn qwen4_variant(model_dir: &Path) -> Option<Qwen4Variant> {
    let config = read_json(&model_dir.join(MODEL_CONFIG_FILE))?;
    let model_type = config.get("model_type").and_then(Value::as_str);
    match model_type {
        Some(QWEN4_MOE_MODEL_TYPE) | Some(QWEN4_EXP_MODEL_TYPE) => {
            return Some(Qwen4Variant::Official);
        }
        Some(QWEN4_TEXT_MODEL_TYPE) => return Some(Qwen4Variant::Mini),
        Some(QWEN4_EXP_TEXT_MODEL_TYPE) => return Some(Qwen4Variant::Official),
        _ => {}
    }
    if let Some(text_config) = config.get("text_config") {
        let nested_type = text_config.get("model_type").and_then(Value::as_str);
        if matches!(
            nested_type,
            Some(
                QWEN4_MOE_MODEL_TYPE
                    | QWEN4_TEXT_MODEL_TYPE
                    | QWEN4_EXP_MODEL_TYPE
                    | QWEN4_EXP_TEXT_MODEL_TYPE
            )
        ) || is_qwen4_config(text_config)
        {
            return Some(Qwen4Variant::Official);
        }
    }
    is_qwen4_config(&config).then_some(Qwen4Variant::Mini)
}

/// Returns true when `model_dir` should use the Qwen4 chat protocol
/// (official tiktoken encoder over a Qwen4 model or a Qwen4 template/model config).
pub fn uses_qwen4_protocol(model_dir: &Path) -> bool {
    is_qwen4_official_protocol_dir(model_dir) || qwen4_variant(model_dir).is_some()
}

fn is_qwen4_official_protocol_dir(model_dir: &Path) -> bool {
    if !is_tiktoken_model_dir(model_dir) || is_qwen4_exp_family(model_dir) {
        return false;
    }
    let tokenizer_declares_qwen4 = read_json(&model_dir.join(TOKENIZER_CONFIG_FILE))
        .and_then(|config| {
            config
                .get("tokenizer_class")
                .and_then(Value::as_str)
                .map(|class| class.contains("Qwen4"))
        })
        .unwrap_or(false);
    tokenizer_declares_qwen4 || qwen4_variant(model_dir).is_some()
}

fn is_qwen4_exp_family(model_dir: &Path) -> bool {
    let Some(config) = read_json(&model_dir.join(MODEL_CONFIG_FILE)) else {
        return false;
    };
    let is_exp_type = |value: Option<&Value>| {
        value
            .and_then(Value::as_str)
            .is_some_and(|text| text == QWEN4_EXP_MODEL_TYPE || text == QWEN4_EXP_TEXT_MODEL_TYPE)
    };
    is_exp_type(config.get("model_type"))
        || config
            .get("text_config")
            .is_some_and(|text| is_exp_type(text.get("model_type")))
}

fn is_qwen4_config(config: &Value) -> bool {
    let model_type = config.get("model_type").and_then(Value::as_str);
    if model_type.is_some_and(|value| value == "qwen4_moe_text" || value.starts_with("qwen4")) {
        return true;
    }
    config
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .any(|name| name.contains("Qwen4"))
        })
}

#[cfg(test)]
mod official_tests;
#[cfg(test)]
mod tests;
