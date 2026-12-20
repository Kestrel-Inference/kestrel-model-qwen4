// SPDX-License-Identifier: Apache-2.0

//! Shared Qwen4 protocol test fixtures (compiled only under `cfg(test)`).

use kestrel_chat::tokenizer::test_fixture::{EOS_TOKEN_ID, TestModelDir};
use serde_json::{Value, json};

pub(crate) const TOOL_PLAN_ID: u32 = 4;
pub(crate) const TOOL_THINK_CLOSE_ID: u32 = 5;
pub(crate) const TOOL_DOUBLE_NEWLINE_ID: u32 = 6;
pub(crate) const TOOL_CALL_ID_A: u32 = 7;
pub(crate) const TOOL_CALL_ID_B: u32 = 8;
pub(crate) const TOOL_PARAM_Q_A: u32 = 9;
pub(crate) const TOOL_PARAM_Q_VALUE: u32 = 10;
pub(crate) const TOOL_PARAM_N_A: u32 = 11;
pub(crate) const TOOL_PARAM_N_VALUE: u32 = 12;
pub(crate) const TOOL_CALL_CLOSE_ID: u32 = 13;
pub(crate) const TOOL_OTHER_CALL_ID: u32 = 14;
pub(crate) const TOOL_ANSWER_ID: u32 = 15;

pub(crate) fn lookup_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {"type": "string"},
                    "n": {"type": "integer"}
                }
            }
        }
    }])
}

pub(crate) fn tool_tokens_with_reasoning() -> Vec<u32> {
    vec![
        TOOL_PLAN_ID,
        TOOL_THINK_CLOSE_ID,
        TOOL_DOUBLE_NEWLINE_ID,
        TOOL_CALL_ID_A,
        TOOL_CALL_ID_B,
        TOOL_PARAM_Q_A,
        TOOL_PARAM_Q_VALUE,
        TOOL_PARAM_N_A,
        TOOL_PARAM_N_VALUE,
        TOOL_CALL_CLOSE_ID,
        EOS_TOKEN_ID,
    ]
}

pub(crate) fn tool_call_model_dir() -> TestModelDir {
    let directory = TestModelDir::empty();
    let tokenizer = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0,
                "<|im_start|>": 1,
                "<|im_end|>": 2,
                "<|endoftext|>": 3,
                "plan": 4,
                "</think>": 5,
                "\n\n": 6,
                "<tool": 7,
                "_call>\n<function=lookup>\n": 8,
                "<parameter=q>\n": 9,
                "x\n</parameter>\n": 10,
                "<parameter=n>\n": 11,
                "2\n</parameter>\n": 12,
                "</function>\n</tool_call>": 13,
                "<tool_call>\n<function=other>\n<parameter=x>\nhello\n</parameter>\n</function>\n</tool_call>": 14,
                "answer": 15
            },
            "unk_token": "<unk>"
        }
    });
    directory.write_json("tokenizer.json", &tokenizer);
    directory.write_json(
        "config.json",
        &json!({
            "model_type": "qwen4_moe_text",
            "architectures": ["Qwen4MoeForCausalLM"],
            "eos_token_id": EOS_TOKEN_ID
        }),
    );
    directory
}

pub(crate) fn thinking_qwen4_dir() -> TestModelDir {
    let directory = TestModelDir::with_thinking_tokenizer();
    directory.write_json(
        "config.json",
        &json!({
            "model_type": "qwen4_moe_text",
            "architectures": ["Qwen4MoeForCausalLM"],
            "eos_token_id": EOS_TOKEN_ID
        }),
    );
    directory
}

pub(crate) fn official_thinking_qwen4_dir() -> TestModelDir {
    let directory = TestModelDir::with_thinking_tokenizer();
    directory.write_json(
        "config.json",
        &json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text"},
            "eos_token_id": EOS_TOKEN_ID
        }),
    );
    directory
}
