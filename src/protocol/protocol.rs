// SPDX-License-Identifier: Apache-2.0

//! Qwen4 model protocol implementation for Model Package ABI v1.0.
//!
//! Owns the model directory's tokenizer, Qwen4 chat template/encoder selection,
//! generation defaults and best-effort model config, and exposes tokenization,
//! chat rendering and streaming output-parser creation through the shared
//! `kestrel_model_protocol::ModelProtocol` contract.

use std::path::Path;
use std::sync::Arc;

use kestrel_chat::chat_options::{parse_chat_request_fields, resolve_thinking_budget};
use kestrel_chat::chat_template::{RenderedChatPrompt, read_json};
use kestrel_chat::defaults::GenerationDefaults;
use kestrel_chat::tokenizer::TokenizerWrapper;
use kestrel_model_protocol::{
    ChatMediaInfo, ChatRenderResult, GenerationDefaultsDto, ModelInfo, ModelProtocol, OutputParser,
    OutputParserOptions, ProtocolError,
};
use serde_json::{Map, Value};

use super::media::expand_media_tokens;
use super::parser::Qwen4OutputParser;
use super::templates::Qwen4Template;
use crate::qwen4::{Qwen4VisionConfig, Qwen4VisionSpecialTokens, checkpoint_has_vision_weights};

const MODEL_CONFIG_FILE: &str = "config.json";
const KEY_MODEL_TYPE: &str = "model_type";
const KEY_ARCHITECTURES: &str = "architectures";
const KEY_VOCAB_SIZE: &str = "vocab_size";
const KEY_MAX_POSITION_EMBEDDINGS: &str = "max_position_embeddings";
const KEY_TEXT_CONFIG: &str = "text_config";
const KEY_TOOLS: &str = "tools";
const FALLBACK_MODEL_FAMILY: &str = "qwen4";
const THINK_CLOSE_TOKEN: &str = "</think>";
const CAPABILITY_TOKENIZER: &str = "tokenizer";
const CAPABILITY_CHAT: &str = "chat";
const CAPABILITY_TOOLS: &str = "tools";
const CAPABILITY_REASONING: &str = "reasoning";
const CAPABILITY_STREAMING: &str = "streaming";
const CAPABILITY_VISION: &str = "vision";

/// Qwen4 model-owned tokenizer, chat protocol and output-parser factory.
pub struct Qwen4Protocol {
    tokenizer: Arc<TokenizerWrapper>,
    template: Qwen4Template,
    defaults: GenerationDefaults,
    info: ModelInfo,
    vision_config: Option<Qwen4VisionConfig>,
    vision_tokens: Qwen4VisionSpecialTokens,
}

impl Qwen4Protocol {
    /// Loads the Qwen4 protocol assets from `model_dir`.
    pub fn new(model_dir: &Path) -> Result<Self, ProtocolError> {
        let tokenizer = Arc::new(TokenizerWrapper::load(model_dir)?);
        let template = Qwen4Template::load(model_dir)?;
        let defaults = GenerationDefaults::load(model_dir);
        let config = read_json(&model_dir.join(MODEL_CONFIG_FILE)).unwrap_or(Value::Null);
        let model_type = config_string(&config, KEY_MODEL_TYPE);
        let architecture = first_architecture(&config)
            .or_else(|| model_type.clone())
            .unwrap_or_else(|| FALLBACK_MODEL_FAMILY.to_string());
        let model_family = model_type.unwrap_or_else(|| architecture.clone());
        let vocab_size = config_u64(&config, KEY_VOCAB_SIZE).unwrap_or(0);
        let context_length = config_u64(&config, KEY_MAX_POSITION_EMBEDDINGS).unwrap_or(0);
        let stop_token_ids = collect_stop_token_ids(&tokenizer, &template);
        let vision_config = Qwen4VisionConfig::parse(&config).map_err(|error| {
            ProtocolError::invalid_argument(format!("invalid vision_config: {error}"))
        })?;
        let vision_tokens =
            Qwen4VisionSpecialTokens::from_config_value(&config).map_err(|error| {
                ProtocolError::invalid_argument(format!(
                    "invalid vision special token ids: {error}"
                ))
            })?;
        let mut capabilities = vec![
            CAPABILITY_TOKENIZER.to_string(),
            CAPABILITY_CHAT.to_string(),
            CAPABILITY_TOOLS.to_string(),
            CAPABILITY_REASONING.to_string(),
            CAPABILITY_STREAMING.to_string(),
        ];
        if vision_config.is_some() && checkpoint_has_vision_weights(model_dir) {
            capabilities.push(CAPABILITY_VISION.to_string());
        }
        let info = ModelInfo {
            model_family,
            architecture,
            vocab_size,
            context_length,
            defaults: defaults_to_dto(&defaults),
            stop_token_ids,
            stop_strings: Vec::new(),
            capabilities,
        };
        Ok(Self {
            tokenizer,
            template,
            defaults,
            info,
            vision_config,
            vision_tokens,
        })
    }

    fn render_request(
        &self,
        request: &Map<String, Value>,
        media: Option<&[ChatMediaInfo]>,
    ) -> Result<ChatRenderResult, ProtocolError> {
        let parsed = parse_chat_request_fields(request)?;
        let rendered = self.template.render(
            &parsed.messages,
            Some(&parsed.tools),
            parsed.kwargs.as_ref(),
        )?;
        let (tokens, media_plans) = match media {
            None => {
                let tokens = tokenize_rendered(&self.tokenizer, &rendered)?;
                (tokens, Vec::new())
            }
            Some(media) => {
                let vision = self.vision_config.as_ref().ok_or_else(|| {
                    ProtocolError::unsupported(
                        "image media requested but config.json has no vision_config",
                    )
                })?;
                expand_media_tokens(
                    &self.tokenizer,
                    &rendered,
                    vision,
                    &self.vision_tokens,
                    media,
                )?
            }
        };
        let stop_token_ids = resolve_stop_token_ids(&self.tokenizer, &self.template);
        let budget =
            resolve_thinking_budget(rendered.open_thinking, parsed.positive_thinking_budget);
        let (thinking_budget_max, thinking_close_token_id) = match budget {
            Some(max_tokens) => {
                let max = u32::try_from(max_tokens).map_err(|_| {
                    ProtocolError::invalid_argument(format!(
                        "thinking_token_budget {max_tokens} exceeds u32 range"
                    ))
                })?;
                let close_token = self.tokenizer.token_id(THINK_CLOSE_TOKEN).ok_or_else(|| {
                    ProtocolError::invalid_argument(
                        "tokenizer lacks a closing think token required for thinking_token_budget",
                    )
                })?;
                (Some(max), Some(close_token))
            }
            None => (None, None),
        };
        Ok(ChatRenderResult {
            tokens,
            open_thinking: rendered.open_thinking,
            thinking_budget_max,
            thinking_close_token_id,
            stop_token_ids,
            stop_strings: Vec::new(),
            media: media_plans,
        })
    }

    /// Shared tokenizer wrapper used by the protocol.
    pub fn tokenizer(&self) -> &Arc<TokenizerWrapper> {
        &self.tokenizer
    }

    /// Loaded model generation defaults.
    pub fn generation_defaults(&self) -> &GenerationDefaults {
        &self.defaults
    }
}

impl ModelProtocol for Qwen4Protocol {
    fn info(&self) -> Result<ModelInfo, ProtocolError> {
        Ok(self.info.clone())
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ProtocolError> {
        if add_special {
            self.tokenizer
                .encode_with_special(text, true)
                .map_err(ProtocolError::from)
        } else {
            // Preserve the legacy Qwen4 prompt tokenization path: HF tokenizers
            // encode without added special tokens, while tiktoken tokenizers
            // always parse configured special tokens inside `encode`.
            self.tokenizer.encode(text).map_err(ProtocolError::from)
        }
    }

    fn detokenize(&self, tokens: &[u32], skip_special: bool) -> Result<String, ProtocolError> {
        self.tokenizer
            .decode(tokens, skip_special)
            .map_err(ProtocolError::from)
    }

    fn chat_render(&self, request: &Map<String, Value>) -> Result<ChatRenderResult, ProtocolError> {
        self.render_request(request, None)
    }

    fn chat_render_with_media(
        &self,
        request: &Map<String, Value>,
        media: &[ChatMediaInfo],
    ) -> Result<ChatRenderResult, ProtocolError> {
        if media.is_empty() {
            return self.chat_render(request);
        }
        self.render_request(request, Some(media))
    }

    fn create_output_parser(
        &self,
        options: &OutputParserOptions,
    ) -> Result<Box<dyn OutputParser>, ProtocolError> {
        let tools = parser_tools(options.request.as_ref())?;
        let parser = Qwen4OutputParser::new(
            Arc::clone(&self.tokenizer),
            options.mode,
            options.open_thinking,
            tools,
            options.stop_token_ids.clone(),
            options.stop_strings.clone(),
        );
        Ok(Box::new(parser))
    }
}

fn tokenize_rendered(
    tokenizer: &TokenizerWrapper,
    rendered: &RenderedChatPrompt,
) -> Result<Vec<u32>, ProtocolError> {
    match &rendered.segments {
        Some(segments) => tokenizer.encode_segments(segments),
        None => tokenizer.encode(&rendered.prompt),
    }
    .map_err(|error| ProtocolError::invalid_argument(format!("failed to tokenize prompt: {error}")))
}

fn parser_tools(request: Option<&Map<String, Value>>) -> Result<Vec<Value>, ProtocolError> {
    match request.and_then(|map| map.get(KEY_TOOLS)) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(_) => Err(ProtocolError::invalid_argument("tools must be an array")),
    }
}

fn resolve_stop_token_ids(tokenizer: &TokenizerWrapper, template: &Qwen4Template) -> Vec<u32> {
    let mut ids = Vec::new();
    for token in template.derived_stop_tokens() {
        if let Some(id) = tokenizer.token_id(token)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
    ids
}

fn collect_stop_token_ids(tokenizer: &TokenizerWrapper, template: &Qwen4Template) -> Vec<u32> {
    let mut ids = tokenizer.eos_token_ids();
    for id in resolve_stop_token_ids(tokenizer, template) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

fn config_string(config: &Value, key: &str) -> Option<String> {
    config
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            config
                .get(KEY_TEXT_CONFIG)
                .and_then(|nested| nested.get(key))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
}

fn config_u64(config: &Value, key: &str) -> Option<u64> {
    config.get(key).and_then(Value::as_u64).or_else(|| {
        config
            .get(KEY_TEXT_CONFIG)
            .and_then(|nested| nested.get(key))
            .and_then(Value::as_u64)
    })
}

fn first_architecture(config: &Value) -> Option<String> {
    let nested = config.get(KEY_TEXT_CONFIG).unwrap_or(&Value::Null);
    for candidate in [config, nested] {
        let Some(items) = candidate.get(KEY_ARCHITECTURES).and_then(Value::as_array) else {
            continue;
        };
        if let Some(name) = items.iter().find_map(Value::as_str) {
            return Some(name.to_string());
        }
    }
    None
}

fn defaults_to_dto(defaults: &GenerationDefaults) -> GenerationDefaultsDto {
    GenerationDefaultsDto {
        temperature: defaults.temperature,
        top_p: defaults.top_p,
        top_k: defaults.top_k,
        min_p: defaults.min_p,
    }
}

#[cfg(test)]
mod media_tests;
#[cfg(test)]
mod tests;
