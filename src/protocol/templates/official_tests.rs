// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use serde_json::{Value, json};

use kestrel_chat::chat_template::ChatRequestMessage;
use kestrel_chat::tokenizer::TokenizerWrapper;
use kestrel_chat::tokenizer::test_fixture::TestModelDir;

use super::Qwen4Template;

fn message(role: &str, content: Option<Value>) -> ChatRequestMessage {
    ChatRequestMessage {
        role: role.to_string(),
        content,
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
        name: None,
        tool_call_id: None,
        id: None,
    }
}

fn synthetic_official_dir() -> TestModelDir {
    let directory = TestModelDir::empty();
    directory.write_raw("tiktoken.model", "dummy\n");
    directory.write_json(
        "tokenizer_config.json",
        &json!({
            "tokenizer_class": "Qwen4Tokenizer",
            "pretokenize_regex": ".",
            "eos_token": "<|im_end|>"
        }),
    );
    directory.write_json("config.json", &json!({"model_type": "qwen4_moe_text"}));
    directory
}

#[test]
fn official_tiktoken_dir_selects_segment_encoder_and_rejects_double_rendering() {
    let directory = synthetic_official_dir();
    let template = Qwen4Template::load(directory.path()).expect("load official template");
    assert!(!template.is_jinja());
    assert_eq!(template.derived_stop_tokens(), vec!["<|im_end|>"]);
    let rendered = template
        .render(&[message("user", Some(json!("Hi")))], None, None)
        .expect("render official prompt");
    assert_eq!(
        rendered.prompt,
        concat!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
            "<|im_start|>user\nHi<|im_end|>\n",
            "<|im_start|>assistant\n<think>"
        )
    );
    assert!(rendered.open_thinking);
    let segments = rendered.segments.expect("official segments");
    assert_eq!(segments.len(), 8);
    assert!(!segments[4].allow_special);
    assert_eq!(segments[4].tag, "user/content");
    assert!(segments[7].allow_special);

    let kwargs = json!({"reasoning_effort": "off"});
    let rendered = template
        .render(
            &[message("user", Some(json!("Hi")))],
            None,
            kwargs.as_object(),
        )
        .expect("render closed");
    assert!(!rendered.open_thinking);
    assert_eq!(
        rendered.prompt,
        concat!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
            "<|im_start|>user\nHi<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>"
        )
    );
    let conflict = json!({"enable_thinking": true, "reasoning_effort": "off"});
    let error = template
        .render(
            &[message("user", Some(json!("Hi")))],
            None,
            conflict.as_object(),
        )
        .expect_err("conflicting thinking settings");
    assert!(error.to_string().contains("conflicting"));
}

#[test]
fn official_tiktoken_dir_renders_tools_history_media_and_reasoning_alias() {
    let directory = synthetic_official_dir();
    let template = Qwen4Template::load(directory.path()).expect("load official template");
    let mut assistant = message("assistant", Some(json!("working")));
    assistant.reasoning = Some("plan".to_string());
    assistant.tool_calls = Some(vec![json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": {"q": "x"}}
    })]);
    let mut tool = message("tool", Some(json!("result")));
    tool.tool_call_id = Some("call-1".to_string());
    let media = message(
        "user",
        Some(json!([
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "x"}}
        ])),
    );
    let tools = vec![json!({
        "type": "function",
        "function": {"name": "lookup", "parameters": {"properties": {"q": {"type": "string"}}}}
    })];
    let rendered = template
        .render(
            &[message("user", Some(json!("go"))), assistant, tool, media],
            Some(&tools),
            None,
        )
        .expect("render official history");
    assert!(rendered.prompt.contains("# Tools"));
    assert!(rendered.prompt.contains(
        r#"{"type": "function", "function": {"name": "lookup", "parameters": {"properties": {"q": {"type": "string"}}}}}"#
    ));
    assert!(rendered.prompt.contains(
        "<|im_start|>assistant\n<think>plan</think>working<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
    ));
    assert!(
        rendered
            .prompt
            .contains("<|im_start|>tool\nresult\n<|im_end|>\n")
    );
    assert!(!rendered.prompt.contains("<tool_response>"));
    assert!(
        rendered
            .prompt
            .contains("look<|vision_start|><|image_pad|><|vision_end|>")
    );
    assert!(rendered.segments.is_some());
}

#[test]
fn tiktoken_dir_detection_requires_regex_and_vocab_file() {
    let directory = TestModelDir::empty();
    directory.write_json(
        "tokenizer_config.json",
        &json!({"tokenizer_class": "AnyTokenizer"}),
    );
    assert!(!kestrel_chat::tiktoken::is_tiktoken_model_dir(
        directory.path()
    ));
    directory.write_json(
        "tokenizer_config.json",
        &json!({"pretokenize_regex": "\\s+|[^\\s]+"}),
    );
    assert!(!kestrel_chat::tiktoken::is_tiktoken_model_dir(
        directory.path()
    ));
    directory.write_raw("tiktoken.model", "dummy\n");
    assert!(kestrel_chat::tiktoken::is_tiktoken_model_dir(
        directory.path()
    ));
    directory.write_raw("vocab.bpe", "dummy\n");
    directory.write_json(
        "tokenizer_config.json",
        &json!({"pretokenize_regex": "\\s+|[^\\s]+", "vocab_file": "vocab.bpe"}),
    );
    assert!(kestrel_chat::tiktoken::is_tiktoken_model_dir(
        directory.path()
    ));
}

fn official_golden_ids() -> Vec<u32> {
    vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
        198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
        248046, 198, 248045, 74455, 198, 248068,
    ]
}

#[test]
fn official_tiktoken_assets_golden_render_segments_and_ids() {
    let Some(directory) = std::env::var_os("KESTREL_TEST_TOKENIZER_DIR") else {
        eprintln!(
            "skipping official Qwen4 encoder golden test: KESTREL_TEST_TOKENIZER_DIR is not set"
        );
        return;
    };
    let directory = PathBuf::from(directory);
    let template = Qwen4Template::load(&directory).expect("load official template");
    assert!(!template.is_jinja());
    let request_message = message(
        "user",
        Some(json!(concat!(
            "Write a P",
            "ython function to merge two sorted linked lists. <think>"
        ))),
    );
    let rendered = template
        .render(&[request_message], None, None)
        .expect("render official golden prompt");
    assert!(rendered.open_thinking);
    let segments = rendered.segments.expect("official segments");
    let tokenizer = TokenizerWrapper::load(&directory).expect("load official tokenizer");
    let ids = tokenizer
        .encode_segments(&segments)
        .expect("encode official segments");
    assert_eq!(ids, official_golden_ids());
    assert_eq!(tokenizer.token_id("<|im_end|>"), Some(248046));
    assert_eq!(tokenizer.token_id("<think>"), Some(248068));
    assert_eq!(tokenizer.eos_token_ids(), vec![248046]);
    let encoded = tokenizer
        .encode("<|im_start|>hello")
        .expect("encode special");
    assert_eq!(encoded.first(), Some(&248045));
    assert_eq!(tokenizer.decode(&encoded, true).expect("decode"), "hello");

    let kwargs = json!({"reasoning_effort": "off"});
    let closed = template
        .render(
            &[message("user", Some(json!("Hi")))],
            None,
            kwargs.as_object(),
        )
        .expect("render closed");
    assert!(!closed.open_thinking);
    assert!(
        closed
            .prompt
            .ends_with("<|im_start|>assistant\n<think></think>")
    );
}
