// SPDX-License-Identifier: Apache-2.0

//! Field-level JSON helpers for Qwen4 config normalization.

use std::path::Path;

use serde_json::Value;

use super::config::{
    QWEN4_EXP_MODEL_TYPE, QWEN4_EXP_TEXT_MODEL_TYPE, QWEN4_MOE_MODEL_TYPE, QWEN4_TEXT_MODEL_TYPE,
    SUPPORTED_QWEN4_ARCHITECTURES,
};
use crate::ModelError;

const GENERATION_CONFIG_FILE: &str = "generation_config.json";
const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";
const EOS_TOKEN_ID_KEY: &str = "eos_token_id";
const EOS_TOKEN_KEY: &str = "eos_token";
const ADDED_TOKENS_DECODER_KEY: &str = "added_tokens_decoder";
const TOKEN_CONTENT_KEY: &str = "content";

/// Outer `model_type` aliases used by official Qwen3.5/3.6/3.8/Qwen4-Exp
/// checkpoints that share the Qwen4 execution layout.
pub(super) const QWEN4_ALIAS_OUTER_MODEL_TYPES: &[&str] = &[
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_6",
    "qwen3_6_moe",
    "qwen3_8",
    "qwen3_8_moe",
    "qwen3_8_exp",
    "qwen3_8_flash_next",
    "qwen3_8_flashnext",
    "qwen3_8_quasar",
    "flash_next",
    "flashnext",
    "quasar",
];

/// Flat text `model_type` aliases.
pub(super) const QWEN4_ALIAS_TEXT_MODEL_TYPES: &[&str] = &[
    "qwen3_5_text",
    "qwen3_5_moe_text",
    "qwen3_6_text",
    "qwen3_6_moe_text",
    "qwen3_8_text",
    "qwen3_8_moe_text",
    "qwen3_8_exp_text",
    "qwen3_8_flash_next_text",
    "qwen3_8_flashnext_text",
    "qwen3_8_quasar_text",
    "flash_next_text",
    "flashnext_text",
    "quasar_text",
];

/// Architecture class aliases accepted for Qwen4-compatible model packages.
pub(super) const QWEN4_ALIAS_ARCHITECTURES: &[&str] = &[
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5MoeForCausalLM",
    "Qwen3_6ForConditionalGeneration",
    "Qwen3_6ForCausalLM",
    "Qwen3_6MoeForConditionalGeneration",
    "Qwen3_6MoeForCausalLM",
    "Qwen3_8ForConditionalGeneration",
    "Qwen3_8ForCausalLM",
    "Qwen3_8MoeForConditionalGeneration",
    "Qwen3_8MoeForCausalLM",
    "Qwen3_8FlashNextForConditionalGeneration",
    "Qwen3_8FlashNextForCausalLM",
    "FlashNextForConditionalGeneration",
    "FlashNextForCausalLM",
    "Qwen3_8QuasarForConditionalGeneration",
    "Qwen3_8QuasarForCausalLM",
    "QuasarForConditionalGeneration",
    "QuasarForCausalLM",
];

fn is_alias_text_model_type(model_type: &str) -> bool {
    QWEN4_ALIAS_TEXT_MODEL_TYPES.contains(&model_type)
}

fn is_recognized_text_model_type(inner: &str) -> bool {
    inner == QWEN4_TEXT_MODEL_TYPE
        || inner == QWEN4_EXP_TEXT_MODEL_TYPE
        || is_alias_text_model_type(inner)
}

pub(super) type ParsedRopeParameters = (Option<f64>, Option<f64>, Option<String>);

pub(super) fn read_config_value(path: &Path) -> Result<Value, ModelError> {
    let json = std::fs::read_to_string(path).map_err(|error| {
        ModelError::Config(format!(
            "failed to read config file {}: {error}",
            path.display()
        ))
    })?;
    serde_json::from_str(&json)
        .map_err(|error| ModelError::Config(format!("invalid config JSON: {error}")))
}

pub(super) fn is_supported_text_model_type(outer: Option<&str>, inner: &str) -> bool {
    match outer {
        Some(QWEN4_MOE_MODEL_TYPE) => inner == QWEN4_TEXT_MODEL_TYPE,
        Some(QWEN4_EXP_MODEL_TYPE) => inner == QWEN4_EXP_TEXT_MODEL_TYPE,
        Some(other)
            if QWEN4_ALIAS_OUTER_MODEL_TYPES.contains(&other)
                || is_alias_text_model_type(other) =>
        {
            is_recognized_text_model_type(inner)
        }
        _ => is_recognized_text_model_type(inner),
    }
}

/// Resolves a missing `config.json` `eos_token_id` from model directory
/// metadata: `generation_config.json` first, then `tokenizer_config.json`
/// (mapping `eos_token` through `added_tokens_decoder` when it is a string).
pub(super) fn resolve_dir_eos(model_dir: Option<&Path>) -> Result<Option<u32>, ModelError> {
    let Some(dir) = model_dir else {
        return Ok(None);
    };
    if let Some(eos) = read_generation_eos(dir)? {
        return Ok(Some(eos));
    }
    read_tokenizer_eos(dir)
}

fn read_optional_metadata(dir: &Path, file_name: &str) -> Result<Option<Value>, ModelError> {
    let path = dir.join(file_name);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(ModelError::Config(format!(
                "failed to read {file_name} at {}: {error}",
                path.display()
            )));
        }
    };
    let value = serde_json::from_str(&text).map_err(|error| {
        ModelError::Config(format!(
            "invalid {file_name} at {}: {error}",
            path.display()
        ))
    })?;
    Ok(Some(value))
}

fn read_generation_eos(dir: &Path) -> Result<Option<u32>, ModelError> {
    let Some(value) = read_optional_metadata(dir, GENERATION_CONFIG_FILE)? else {
        return Ok(None);
    };
    if !value.is_object() {
        return Err(ModelError::Config(format!(
            "{GENERATION_CONFIG_FILE} must be a JSON object"
        )));
    }
    parse_metadata_eos(value.get(EOS_TOKEN_ID_KEY), GENERATION_CONFIG_FILE)
}

fn parse_metadata_eos(value: Option<&Value>, source: &str) -> Result<Option<u32>, ModelError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            let first = items.first().ok_or_else(|| {
                ModelError::Config(format!("{source} eos_token_id list must not be empty"))
            })?;
            parse_metadata_token_id(first, source).map(Some)
        }
        Some(value) => parse_metadata_token_id(value, source).map(Some),
    }
}

fn parse_metadata_token_id(value: &Value, source: &str) -> Result<u32, ModelError> {
    let token_id = value.as_i64().ok_or_else(|| {
        ModelError::Config(format!(
            "{source} eos_token_id must be an integer or a list of integers"
        ))
    })?;
    u32::try_from(token_id).map_err(|_| {
        ModelError::Config(format!(
            "{source} eos_token_id {token_id} is outside the u32 token range"
        ))
    })
}

fn read_tokenizer_eos(dir: &Path) -> Result<Option<u32>, ModelError> {
    let Some(value) = read_optional_metadata(dir, TOKENIZER_CONFIG_FILE)? else {
        return Ok(None);
    };
    if !value.is_object() {
        return Err(ModelError::Config(format!(
            "{TOKENIZER_CONFIG_FILE} must be a JSON object"
        )));
    }
    let eos_id = parse_metadata_eos(value.get(EOS_TOKEN_ID_KEY), TOKENIZER_CONFIG_FILE)?;
    let eos_token = match value.get(EOS_TOKEN_KEY) {
        None | Some(Value::Null) => None,
        Some(token) => Some(extract_eos_token(token)?),
    };
    let Some(eos_token) = eos_token else {
        return Ok(eos_id);
    };
    match resolve_added_token_id(&value, &eos_token)? {
        Some(mapped) => {
            if let Some(id) = eos_id
                && id != mapped
            {
                return Err(ModelError::Config(format!(
                    "ambiguous {TOKENIZER_CONFIG_FILE} eos metadata: eos_token '{eos_token}' maps to token id {mapped} but eos_token_id is {id}"
                )));
            }
            Ok(Some(mapped))
        }
        None => match eos_id {
            Some(id) => Ok(Some(id)),
            None => Err(ModelError::Config(format!(
                "{TOKENIZER_CONFIG_FILE} eos_token '{eos_token}' could not be resolved through {ADDED_TOKENS_DECODER_KEY}"
            ))),
        },
    }
}

fn extract_eos_token(value: &Value) -> Result<String, ModelError> {
    match value {
        Value::String(token) if !token.is_empty() => Ok(token.clone()),
        Value::Object(object) => object
            .get(TOKEN_CONTENT_KEY)
            .and_then(Value::as_str)
            .filter(|token| !token.is_empty())
            .map(str::to_string)
            .ok_or_else(|| {
                ModelError::Config(format!(
                    "{TOKENIZER_CONFIG_FILE} eos_token object must contain a non-empty string {TOKEN_CONTENT_KEY}"
                ))
            }),
        _ => Err(ModelError::Config(format!(
            "{TOKENIZER_CONFIG_FILE} eos_token must be a non-empty string, an object with {TOKEN_CONTENT_KEY}, or null"
        ))),
    }
}

fn resolve_added_token_id(
    tokenizer_config: &Value,
    token: &str,
) -> Result<Option<u32>, ModelError> {
    let Some(decoder) = tokenizer_config.get(ADDED_TOKENS_DECODER_KEY) else {
        return Ok(None);
    };
    if decoder.is_null() {
        return Ok(None);
    }
    let entries = decoder.as_object().ok_or_else(|| {
        ModelError::Config(format!(
            "{TOKENIZER_CONFIG_FILE} {ADDED_TOKENS_DECODER_KEY} must be an object"
        ))
    })?;
    let mut ids = Vec::new();
    for (id_text, entry) in entries {
        let content = match entry {
            Value::String(text) => Some(text.as_str()),
            Value::Object(object) => object.get(TOKEN_CONTENT_KEY).and_then(Value::as_str),
            _ => None,
        };
        if content != Some(token) {
            continue;
        }
        let raw_id = id_text.parse::<u64>().map_err(|_| {
            ModelError::Config(format!(
                "{TOKENIZER_CONFIG_FILE} {ADDED_TOKENS_DECODER_KEY} key '{id_text}' must be an integer token id"
            ))
        })?;
        let id = u32::try_from(raw_id).map_err(|_| {
            ModelError::Config(format!(
                "{TOKENIZER_CONFIG_FILE} {ADDED_TOKENS_DECODER_KEY} token id {id_text} is outside the u32 token range"
            ))
        })?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    match ids.as_slice() {
        [] => Ok(None),
        [id] => Ok(Some(*id)),
        many => Err(ModelError::Config(format!(
            "ambiguous {TOKENIZER_CONFIG_FILE} eos_token '{token}' maps to multiple token ids: {many:?}"
        ))),
    }
}

pub(super) fn parse_rope_parameters(
    rope_parameters: Option<&Value>,
    mut rope_theta: Option<f64>,
    mut partial_rotary_factor: Option<f64>,
    mut rope_type: Option<String>,
) -> Result<ParsedRopeParameters, ModelError> {
    let Some(value) = rope_parameters else {
        return Ok((rope_theta, partial_rotary_factor, rope_type));
    };
    let object = match value {
        Value::Null => return Ok((rope_theta, partial_rotary_factor, rope_type)),
        Value::Object(object) => object,
        _ => {
            return Err(ModelError::Config(
                "rope_parameters must be an object or null".to_string(),
            ));
        }
    };
    if let Some(value) = object.get("rope_theta")
        && let Some(theta) = parse_f64_value(value, "rope_parameters.rope_theta")?
    {
        rope_theta = Some(theta);
    }
    if let Some(value) = object.get("partial_rotary_factor")
        && let Some(factor) = parse_f64_value(value, "rope_parameters.partial_rotary_factor")?
    {
        partial_rotary_factor = Some(factor);
    }
    if let Some(value) = object.get("rope_type").or_else(|| object.get("type"))
        && !value.is_null()
    {
        let parsed = value.as_str().ok_or_else(|| {
            ModelError::Config("rope_parameters.rope_type must be a string".to_string())
        })?;
        rope_type = Some(parsed.to_string());
    }
    Ok((rope_theta, partial_rotary_factor, rope_type))
}

fn parse_f64_value(value: &Value, name: &str) -> Result<Option<f64>, ModelError> {
    if value.is_null() {
        return Ok(None);
    }
    let parsed = value
        .as_f64()
        .filter(|parsed| parsed.is_finite())
        .ok_or_else(|| ModelError::Config(format!("{name} must be a finite number")))?;
    Ok(Some(parsed))
}

pub(super) fn optional_bool(value: Option<&Value>, name: &str) -> Result<Option<bool>, ModelError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(ModelError::Config(format!("{name} must be a boolean"))),
    }
}

pub(super) fn parse_eos_token_id(value: Option<&Value>) -> Result<u32, ModelError> {
    let value = match value {
        None | Some(Value::Null) => {
            return Err(ModelError::Config("eos_token_id is required".to_string()));
        }
        Some(value) => value,
    };
    let first = match value {
        Value::Array(items) => items
            .first()
            .ok_or_else(|| ModelError::Config("eos_token_id list must not be empty".to_string()))?,
        other => other,
    };
    let token_id = first.as_i64().ok_or_else(|| {
        ModelError::Config("eos_token_id must be an integer or a list of integers".to_string())
    })?;
    u32::try_from(token_id).map_err(|_| {
        ModelError::Config(format!(
            "eos_token_id {token_id} is outside the u32 token range"
        ))
    })
}

pub(super) fn validate_architectures(
    object: &serde_json::Map<String, Value>,
) -> Result<(), ModelError> {
    let Some(value) = object.get("architectures") else {
        return Ok(());
    };
    let items = match value {
        Value::Null => return Ok(()),
        Value::Array(items) => items,
        _ => {
            return Err(ModelError::Config(
                "architectures must be an array of strings".to_string(),
            ));
        }
    };
    let mut found_supported = false;
    for item in items {
        let architecture = item.as_str().ok_or_else(|| {
            ModelError::Config("architectures must be an array of strings".to_string())
        })?;
        if SUPPORTED_QWEN4_ARCHITECTURES.contains(&architecture)
            || QWEN4_ALIAS_ARCHITECTURES.contains(&architecture)
        {
            found_supported = true;
        }
    }
    if !found_supported {
        return Err(ModelError::Unsupported(format!(
            "unsupported Qwen4 architectures: {items:?}"
        )));
    }
    Ok(())
}
