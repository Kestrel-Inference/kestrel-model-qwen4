// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_chat::tokenizer::test_fixture::{
    EOS_TOKEN_ID, HELLO_ID, IM_START_ID, THINK_CLOSE_ID, TestModelDir, WORLD_ID,
};
use kestrel_model_protocol::{
    ChatRenderResult, GenerationDefaultsDto, ModelProtocol, OutputParserOptions, ParserMode,
    ProtocolError, ProtocolErrorKind,
};
use serde_json::{Value, json};

use super::Qwen4Protocol;
use crate::protocol::test_support::{official_thinking_qwen4_dir, thinking_qwen4_dir};

const OPEN_PROMPT: &str = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n";
const CLOSED_PROMPT: &str =
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const OFFICIAL_META_ENV: &str = "KESTREL_TEST_META_DIR";
const OFFICIAL_TOKENIZER_ENV: &str = "KESTREL_TEST_TOKENIZER_DIR";
const OFFICIAL_IM_START_ID: u32 = 248045;
const OFFICIAL_IM_END_ID: u32 = 248046;
const OFFICIAL_ENDOFTEXT_ID: u32 = 248044;
const OFFICIAL_THINK_OPEN_ID: u32 = 248068;
const OFFICIAL_THINK_CLOSE_ID: u32 = 248069;

fn load(dir: &TestModelDir) -> Qwen4Protocol {
    Qwen4Protocol::new(dir.path()).expect("load Qwen4 protocol")
}

fn render(protocol: &Qwen4Protocol, payload: Value) -> Result<ChatRenderResult, ProtocolError> {
    protocol.chat_render(payload.as_object().expect("request object"))
}

#[test]
fn info_reports_qwen4_config_capabilities_and_stops() {
    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    let info = protocol.info().expect("info");
    assert_eq!(info.model_family, "qwen4_moe_text");
    assert_eq!(info.architecture, "Qwen4MoeForCausalLM");
    assert_eq!(info.vocab_size, 0);
    assert_eq!(info.context_length, 0);
    assert_eq!(info.defaults, GenerationDefaultsDto::default());
    assert_eq!(info.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(info.stop_strings.is_empty());
    assert_eq!(
        info.capabilities,
        vec!["tokenizer", "chat", "tools", "reasoning", "streaming"]
    );
    assert_eq!(protocol.generation_defaults().temperature, None);
}

#[test]
fn info_reads_nested_text_config_and_generation_defaults() {
    let dir = TestModelDir::with_thinking_tokenizer();
    dir.write_json(
        "config.json",
        &json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 6400,
                "max_position_embeddings": 1_048_576,
                "eos_token_id": EOS_TOKEN_ID
            }
        }),
    );
    dir.write_json(
        "generation_config.json",
        &json!({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.25}),
    );
    let protocol = load(&dir);
    let info = protocol.info().expect("nested info");
    assert_eq!(info.model_family, "qwen4_moe");
    assert_eq!(info.architecture, "Qwen4MoeForConditionalGeneration");
    assert_eq!(info.vocab_size, 6400);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(
        info.defaults,
        GenerationDefaultsDto {
            temperature: Some(0.6),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.25),
        }
    );
    assert_eq!(info.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert_eq!(protocol.generation_defaults().temperature, Some(0.6));

    let minimal = TestModelDir::with_tokenizer();
    let protocol = load(&minimal);
    let info = protocol.info().expect("minimal info");
    assert_eq!(info.model_family, "qwen4");
    assert_eq!(info.architecture, "qwen4");
    assert_eq!(info.vocab_size, 0);
    assert_eq!(info.context_length, 0);
    assert!(info.stop_token_ids.is_empty());
    assert_eq!(
        info.capabilities,
        vec!["tokenizer", "chat", "tools", "reasoning", "streaming"]
    );
}

#[test]
fn tokenize_and_detokenize_round_trip() {
    let dir = TestModelDir::with_tokenizer();
    let protocol = load(&dir);
    assert_eq!(
        protocol.tokenize("hello world", false).expect("encode"),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        protocol
            .tokenize("hello world", true)
            .expect("encode special"),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        protocol
            .detokenize(&[HELLO_ID, WORLD_ID], true)
            .expect("decode"),
        "hello world"
    );
    let with_special = vec![IM_START_ID, HELLO_ID, EOS_TOKEN_ID];
    assert_eq!(
        protocol
            .detokenize(&with_special, true)
            .expect("decode skip special"),
        "hello"
    );
    let kept = protocol
        .detokenize(&with_special, false)
        .expect("decode keep special");
    assert!(kept.contains("<|im_start|>"));
    assert!(kept.contains("hello"));
    assert!(kept.contains("<|im_end|>"));
}

#[test]
fn chat_render_attaches_thinking_budget_and_resolves_prompt_tokens() {
    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    let expected_open = protocol.tokenize(OPEN_PROMPT, false).expect("open ids");
    let result = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "thinking_token_budget": 64
        }),
    )
    .expect("render open budget");
    assert_eq!(result.tokens, expected_open);
    assert!(result.open_thinking);
    assert_eq!(result.thinking_budget_max, Some(64));
    assert_eq!(result.thinking_close_token_id, Some(THINK_CLOSE_ID));
    assert_eq!(result.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(result.stop_strings.is_empty());

    let result = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": true,
            "thinking": {"type": "enabled", "budget_tokens": 32}
        }),
    )
    .expect("render thinking object budget");
    assert_eq!(result.tokens, expected_open);
    assert_eq!(result.thinking_budget_max, Some(32));
    assert_eq!(result.thinking_close_token_id, Some(THINK_CLOSE_ID));

    let result = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": true,
            "reasoning_effort": "high",
            "chat_template_kwargs": {
                "enable_thinking": true,
                "reasoning_effort": "high"
            },
            "thinking_token_budget": 16
        }),
    )
    .expect("render matching controls");
    assert_eq!(result.tokens, expected_open);
    assert_eq!(result.thinking_budget_max, Some(16));
    assert_eq!(result.thinking_close_token_id, Some(THINK_CLOSE_ID));
}

#[test]
fn chat_render_zero_and_disabled_thinking_render_closed_prompt_without_budget() {
    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    let expected_closed = protocol.tokenize(CLOSED_PROMPT, false).expect("closed ids");
    for payload in [
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking_token_budget": 0
        }),
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "DISABLED"}
        }),
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": false,
            "thinking_token_budget": 32
        }),
    ] {
        let result = render(&protocol, payload.clone())
            .unwrap_or_else(|error| panic!("render {payload}: {error}"));
        assert!(!result.open_thinking, "payload: {payload}");
        assert_eq!(result.thinking_budget_max, None, "payload: {payload}");
        assert_eq!(result.thinking_close_token_id, None, "payload: {payload}");
        assert_eq!(result.tokens, expected_closed, "payload: {payload}");
    }
}

#[test]
fn chat_render_rejects_conflicting_and_invalid_thinking_settings() {
    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    for (payload, fragment) in [
        (
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "enable_thinking": true,
                "chat_template_kwargs": {"enable_thinking": false}
            }),
            "conflicting",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "high",
                "chat_template_kwargs": {"reasoning_effort": "low"}
            }),
            "conflicting",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": {
                    "enable_thinking": true,
                    "reasoning_effort": "off"
                }
            }),
            "conflicting",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "enable_thinking": true,
                "reasoning_effort": "off"
            }),
            "conflicting",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": 1
            }),
            "reasoning_effort",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "thinking": {"type": "disabled"},
                "chat_template_kwargs": {"enable_thinking": "yes"}
            }),
            "enable_thinking",
        ),
    ] {
        let error =
            render(&protocol, payload.clone()).expect_err("invalid thinking settings must fail");
        assert_eq!(
            error.kind,
            ProtocolErrorKind::InvalidArgument,
            "payload: {payload}"
        );
        assert!(
            error.message.contains(fragment),
            "message {:?} missing {fragment:?} for {payload}",
            error.message
        );
    }
}

#[test]
fn chat_render_thinking_budget_requires_close_token_and_u32_range() {
    let dir = TestModelDir::with_tokenizer();
    dir.write_json(
        "config.json",
        &json!({"model_type": "qwen4_moe_text", "eos_token_id": EOS_TOKEN_ID}),
    );
    let protocol = load(&dir);
    let expected_closed = protocol.tokenize(CLOSED_PROMPT, false).expect("closed ids");
    let closed = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "thinking_token_budget": 16
        }),
    )
    .expect("closed thinking renders without budget");
    assert_eq!(closed.tokens, expected_closed);
    assert_eq!(closed.thinking_budget_max, None);

    let error = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": true,
            "thinking_token_budget": 16
        }),
    )
    .expect_err("missing close token must fail");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(
        error.message.contains("closing think token"),
        "message: {}",
        error.message
    );

    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    let error = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": true,
            "thinking_token_budget": 4_294_967_296u64
        }),
    )
    .expect_err("oversized budget must fail");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(
        error.message.contains("exceeds u32 range"),
        "message: {}",
        error.message
    );
}

#[test]
fn chat_render_official_fallback_handles_developer_role_and_bad_kwargs() {
    let dir = official_thinking_qwen4_dir();
    let protocol = load(&dir);
    let expected = concat!(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
        "<|im_start|>system\nDev rules<|im_end|>\n",
        "<|im_start|>user\nHi<|im_end|>\n",
        "<|im_start|>assistant\n<think>"
    );
    let result = render(
        &protocol,
        json!({
            "messages": [
                {"role": "developer", "content": "Dev rules"},
                {"role": "user", "content": "Hi"}
            ]
        }),
    )
    .expect("render developer role");
    assert_eq!(
        result.tokens,
        protocol.tokenize(expected, false).expect("expected ids")
    );
    assert!(result.open_thinking);
    assert_eq!(result.thinking_budget_max, None);
    assert_eq!(result.stop_token_ids, vec![EOS_TOKEN_ID]);

    for (kwargs, fragment) in [
        (
            json!({"reasoning_effort": "medium"}),
            "Unexpected reasoning effort medium",
        ),
        (json!({"preserve_thinking": "yes"}), "preserve_thinking"),
        (
            json!({"enable_thinking": true, "reasoning_effort": "off"}),
            "conflicting",
        ),
        (
            json!({"enable_thinking": false, "reasoning_effort": "high"}),
            "conflicting",
        ),
    ] {
        let error = render(
            &protocol,
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": kwargs
            }),
        )
        .expect_err("invalid kwargs must fail");
        assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
        assert!(
            error.message.contains(fragment),
            "message {:?} missing {fragment:?} for {kwargs}",
            error.message
        );
    }
}

#[test]
fn chat_render_chatml_fallback_flattens_content_and_accepts_null() {
    let dir = TestModelDir::with_tokenizer();
    let protocol = load(&dir);
    let result = render(
        &protocol,
        json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hel"},
                        {"type": "text", "text": "lo"}
                    ]
                },
                {"role": "assistant", "content": null}
            ]
        }),
    )
    .expect("render chatml content parts");
    let expected = concat!(
        "<|im_start|>user\nhello<|im_end|>\n",
        "<|im_start|>assistant\n<|im_end|>\n",
        "<|im_start|>assistant\n"
    );
    assert_eq!(
        result.tokens,
        protocol.tokenize(expected, false).expect("expected ids")
    );
    assert!(!result.open_thinking);
    assert!(result.stop_token_ids.is_empty());

    let error = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
        }),
    )
    .expect_err("non-text content part must fail");
    assert!(
        error.message.contains("image_url"),
        "message: {}",
        error.message
    );
}

#[test]
fn chat_render_rejects_invalid_request_fields() {
    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    for (payload, fragment) in [
        (json!({}), "messages must be an array"),
        (
            json!({"messages": [{"role": "user", "content": "Hi"}], "tools": "bad"}),
            "tools must be an array",
        ),
        (json!({"messages": []}), "messages must not be empty"),
        (
            json!({
                "messages": [{"role": "bogus", "content": "x"}]
            }),
            "unsupported message role",
        ),
        (
            json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "chat_template_kwargs": {"enable_thinking": "yes"}
            }),
            "enable_thinking",
        ),
    ] {
        let error = render(&protocol, payload.clone()).expect_err("invalid request must fail");
        assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
        assert!(
            error.message.contains(fragment),
            "message {:?} missing {fragment:?} for {payload}",
            error.message
        );
    }
}

#[test]
fn create_output_parser_rejects_non_array_tools_request() {
    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    let mut request = serde_json::Map::new();
    request.insert("tools".to_string(), json!("bad"));
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: Some(request),
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let error = protocol
        .create_output_parser(&options)
        .err()
        .expect("non-array tools must fail");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(error.message.contains("tools must be an array"));
}

struct TempMetaDir {
    path: PathBuf,
}

impl TempMetaDir {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempMetaDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn build_official_meta_dir() -> Option<TempMetaDir> {
    let meta_dir = PathBuf::from(std::env::var_os(OFFICIAL_META_ENV)?);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "kestrel-qwen4-protocol-meta-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&path).expect("create temporary official meta dir");
    let directory = TempMetaDir { path };
    let copies = [
        ("config.json", "config.json"),
        ("generation_config.json", "generation_config.json"),
        ("tokenizer_config.json", "tokenizer_config.json"),
        ("tokenizer-compat/tokenizer.json", "tokenizer.json"),
        (
            "tokenizer-compat/chat_template.jinja",
            "chat_template.jinja",
        ),
    ];
    for (source, target) in copies {
        let source_path = meta_dir.join(source);
        fs::copy(&source_path, directory.path().join(target)).unwrap_or_else(|error| {
            panic!(
                "copy official meta file {} to {}: {error}",
                source_path.display(),
                directory.path().join(target).display()
            )
        });
    }
    Some(directory)
}

#[test]
fn official_meta_dir_protocol_tokenize_render_and_parse() {
    let Some(directory) = build_official_meta_dir() else {
        eprintln!("skipping official Qwen4 meta protocol test: {OFFICIAL_META_ENV} is not set");
        return;
    };
    let protocol = Qwen4Protocol::new(directory.path()).expect("load official protocol");
    let info = protocol.info().expect("info");
    assert!(info.vocab_size > 0, "vocab: {}", info.vocab_size);
    assert!(info.context_length > 0, "context: {}", info.context_length);
    assert!(info.stop_token_ids.contains(&OFFICIAL_IM_END_ID));
    assert!(info.stop_token_ids.contains(&OFFICIAL_ENDOFTEXT_ID));
    assert_eq!(info.stop_strings, Vec::<String>::new());

    let encoded = protocol
        .tokenize("hello world", false)
        .expect("encode official text");
    assert!(!encoded.is_empty());
    assert_eq!(
        protocol
            .detokenize(&encoded, true)
            .expect("decode official text"),
        "hello world"
    );

    let expected_prompt = concat!(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
        "<|im_start|>user\nhello<|im_end|>\n",
        "<|im_start|>assistant\n<think>"
    );
    let rendered = render(
        &protocol,
        json!({"messages": [{"role": "user", "content": "hello"}]}),
    )
    .expect("render official meta prompt");
    assert_eq!(
        rendered.tokens,
        protocol
            .tokenize(expected_prompt, false)
            .expect("prompt ids")
    );
    assert_eq!(rendered.tokens.first(), Some(&OFFICIAL_IM_START_ID));
    assert_eq!(rendered.tokens.last(), Some(&OFFICIAL_THINK_OPEN_ID));
    assert!(rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert!(rendered.stop_token_ids.contains(&OFFICIAL_IM_END_ID));

    let generated_text = "plan</think>\n\nanswer";
    let mut output_tokens = protocol
        .tokenize(generated_text, false)
        .expect("encode generated reply");
    assert!(output_tokens.contains(&OFFICIAL_THINK_CLOSE_ID));
    assert_eq!(
        protocol
            .detokenize(&output_tokens, false)
            .expect("decode generated reply"),
        generated_text
    );
    output_tokens.push(OFFICIAL_IM_END_ID);

    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: info.stop_token_ids.clone(),
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create official parser");
    let mut events = Vec::new();
    for &token in &output_tokens {
        let out = parser.push(&[token], false).expect("push token");
        events.extend(out.events);
        assert!(!out.stopped);
    }
    let out = parser.push(&[], true).expect("final flush");
    events.extend(out.events);
    assert!(
        !out.stopped,
        "final flush without stop string leaves stopped=false"
    );
    let aggregated = kestrel_chat::output_decoder::aggregate_events(&events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.content, "answer");
    assert!(aggregated.tool_calls.is_empty());
}

fn official_golden_ids() -> Vec<u32> {
    vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
        198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
        248046, 198, 248045, 74455, 198, 248068,
    ]
}

#[test]
fn official_tokenizer_dir_protocol_golden_render_and_parse() {
    let Some(directory) = std::env::var_os(OFFICIAL_TOKENIZER_ENV).map(PathBuf::from) else {
        eprintln!(
            "skipping official Qwen4 protocol golden test: {OFFICIAL_TOKENIZER_ENV} is not set"
        );
        return;
    };
    let protocol = Qwen4Protocol::new(&directory).expect("load official tokenizer protocol");
    let rendered = render(
        &protocol,
        json!({
            "messages": [{
                "role": "user",
                "content": concat!(
                    "Write a P",
                    "ython function to merge two sorted linked lists. <think>"
                )
            }]
        }),
    )
    .expect("render official golden prompt");
    assert_eq!(rendered.tokens, official_golden_ids());
    assert!(rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, None);
    assert!(rendered.stop_token_ids.contains(&OFFICIAL_IM_END_ID));

    let info = protocol.info().expect("official info");
    assert!(info.stop_token_ids.contains(&OFFICIAL_IM_END_ID));
    assert_eq!(
        protocol.tokenizer().eos_token_ids(),
        vec![OFFICIAL_IM_END_ID]
    );

    let encoded = protocol
        .tokenize("<|im_start|>hello", false)
        .expect("encode special");
    assert_eq!(encoded.first(), Some(&OFFICIAL_IM_START_ID));
    assert_eq!(
        protocol.detokenize(&encoded, true).expect("decode special"),
        "hello"
    );

    let reasoning_text = "plan</think>\n\nanswer";
    let output_tokens = protocol
        .tokenize(reasoning_text, false)
        .expect("encode reasoning reply");
    assert!(output_tokens.contains(&OFFICIAL_THINK_CLOSE_ID));
    assert_eq!(
        protocol
            .detokenize(&output_tokens, false)
            .expect("decode reasoning reply"),
        reasoning_text
    );
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: info.stop_token_ids.clone(),
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let mut events = Vec::new();
    for &token in &output_tokens {
        events.extend(parser.push(&[token], false).expect("push").events);
    }
    let out = parser.push(&[], true).expect("final flush");
    events.extend(out.events);
    assert!(!out.stopped);
    let aggregated = kestrel_chat::output_decoder::aggregate_events(&events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.content, "answer");
    assert!(aggregated.tool_calls.is_empty());
}
