// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use kestrel_chat::chat_template::ChatRequestMessage;
use kestrel_chat::error::ChatError;
use kestrel_chat::tokenizer::test_fixture::TestModelDir;

use super::{QWEN4_FALLBACK_TEMPLATE, Qwen4Template};

fn user(content: &str) -> ChatRequestMessage {
    message("user", Some(json!(content)))
}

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

fn assistant_with_reasoning(content: &str, reasoning: &str) -> ChatRequestMessage {
    let mut message = message("assistant", Some(json!(content)));
    message.reasoning_content = Some(reasoning.to_string());
    message
}

fn load_template(dir: &TestModelDir) -> Qwen4Template {
    Qwen4Template::load(dir.path()).expect("load template")
}

fn qwen4_dir() -> TestModelDir {
    let dir = TestModelDir::empty();
    dir.write_json(
        "config.json",
        &json!({"model_type": "qwen4_moe_text", "architectures": ["Qwen4MoeForCausalLM"]}),
    );
    dir
}

fn official_qwen4_dir() -> TestModelDir {
    let dir = TestModelDir::empty();
    dir.write_json(
        "config.json",
        &json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text"}
        }),
    );
    dir
}

#[test]
fn qwen4_sidecar_template_matches_official_user_turn_rendering() {
    let dir = qwen4_dir();
    dir.write_raw("chat_template.jinja", QWEN4_FALLBACK_TEMPLATE);
    let template = load_template(&dir);
    assert!(template.is_jinja());
    let rendered = template
        .render(&[user("你好")], None, None)
        .expect("render qwen4 template");
    assert_eq!(
        rendered.prompt,
        "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert!(!rendered.open_thinking);
    assert_eq!(template.derived_stop_tokens(), vec!["<|im_end|>"]);
}

#[test]
fn qwen4_tokenizer_config_template_and_thinking_kwarg_open_tag() {
    let dir = TestModelDir::empty();
    dir.write_json(
        "tokenizer_config.json",
        &json!({"chat_template": QWEN4_FALLBACK_TEMPLATE}),
    );
    let template = load_template(&dir);
    let kwargs = json!({"enable_thinking": true});
    let rendered = template
        .render(&[user("Hi")], None, kwargs.as_object())
        .expect("render thinking");
    assert_eq!(
        rendered.prompt,
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert!(rendered.open_thinking);

    let kwargs = json!({"open_thinking": false});
    let rendered = template
        .render(&[user("Hi")], None, kwargs.as_object())
        .expect("render closed");
    assert!(rendered.prompt.ends_with("<think>\n\n</think>\n\n"));
    assert!(!rendered.open_thinking);
}

#[test]
fn qwen4_fallback_template_used_for_model_without_external_template() {
    let dir = qwen4_dir();
    let template = load_template(&dir);
    let rendered = template
        .render(&[user("Hello")], None, None)
        .expect("render fallback");
    assert_eq!(
        rendered.prompt,
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn qwen4_template_renders_system_assistant_history_and_tools() {
    let dir = qwen4_dir();
    let template = load_template(&dir);
    let mut assistant = message("assistant", Some(json!("Answer")));
    assistant.reasoning_content = Some("thinking".to_string());
    assistant.tool_calls = Some(vec![json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"}
    })]);
    let mut tool = message("tool", Some(json!("result")));
    tool.tool_call_id = Some("call-1".to_string());
    let messages = vec![
        message("system", Some(json!("Be brief."))),
        assistant,
        tool,
        user("Next?"),
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
        }
    })];
    let rendered = template
        .render(&messages, Some(&tools), None)
        .expect("render tools");
    assert!(rendered.prompt.contains("# Tools"));
    assert!(rendered.prompt.contains("<tool_call>"));
    assert!(rendered.prompt.contains("lookup"));
    assert!(rendered.prompt.contains("<tool_response>"));
    assert!(rendered.prompt.contains("thinking"));
    assert!(
        rendered
            .prompt
            .ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    );

    let rendered = template
        .render(&messages, None, None)
        .expect("render history without tools");
    assert!(rendered.prompt.starts_with("<|im_start|>system\nBe brief."));
    assert!(rendered.prompt.contains("Answer"));
    assert!(rendered.prompt.contains("<tool_call>"));
    assert!(
        rendered
            .prompt
            .contains("<tool_response>\nresult\n</tool_response>")
    );
}

#[test]
fn qwen4_template_renders_system_assistant_tools_with_open_thinking() {
    let dir = qwen4_dir();
    let template = load_template(&dir);
    let mut assistant = message("assistant", Some(json!("Answer")));
    assistant.reasoning_content = Some("thinking".to_string());
    let messages = vec![
        message("system", Some(json!("Be brief."))),
        assistant,
        user("Next?"),
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object"}}
    })];
    let kwargs = json!({"enable_thinking": true});
    let rendered = template
        .render(&messages, Some(&tools), kwargs.as_object())
        .expect("render thinking tools");
    assert!(rendered.open_thinking);
    assert!(
        rendered
            .prompt
            .starts_with("<|im_start|>system\nBe brief.\n\n# Tools\n\n")
    );
    assert!(rendered.prompt.contains("lookup"));
    assert!(
        rendered
            .prompt
            .contains("<|im_start|>assistant\n<think>\nthinking\n</think>\n\nAnswer")
    );
    assert!(
        rendered
            .prompt
            .ends_with("<|im_start|>assistant\n<think>\n")
    );
}

#[test]
fn qwen38_tiktoken_dir_uses_external_template_over_segment_encoder() {
    let dir = TestModelDir::empty();
    dir.write_raw("tiktoken.model", "dummy\n");
    dir.write_json(
        "tokenizer_config.json",
        &json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "pretokenize_regex": ".",
            "eos_token": "<|im_end|>"
        }),
    );
    dir.write_json(
        "config.json",
        &json!({
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": {"model_type": "qwen4_exp_text"}
        }),
    );
    dir.write_raw(
        "chat_template.jinja",
        concat!(
            "<|im_start|>assistant\n",
            "{% if enable_thinking is defined and enable_thinking is false %}",
            "<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}"
        ),
    );
    let template = load_template(&dir);
    assert!(template.is_jinja());
    let rendered = template
        .render(&[user("Hi")], None, None)
        .expect("render external Qwen3.8 template");
    assert_eq!(rendered.prompt, "<|im_start|>assistant\n<think>\n");
    assert!(rendered.open_thinking);
    let kwargs = json!({"enable_thinking": false});
    let rendered = template
        .render(&[user("Hi")], None, kwargs.as_object())
        .expect("render closed external Qwen3.8 template");
    assert!(!rendered.open_thinking);
    assert_eq!(
        rendered.prompt,
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn null_chat_template_falls_back_to_sidecar_then_builtin_qwen4() {
    let dir = qwen4_dir();
    dir.write_json("tokenizer_config.json", &json!({"chat_template": null}));
    let template = load_template(&dir);
    assert!(template.is_jinja());
    let rendered = template
        .render(&[user("Hi")], None, None)
        .expect("render builtin fallback");
    assert_eq!(
        rendered.prompt,
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(template.derived_stop_tokens(), vec!["<|im_end|>"]);
    dir.write_raw(
        "chat_template.jinja",
        "{% for message in messages %}{{ message.content }}{% endfor %}",
    );
    let template = load_template(&dir);
    let rendered = template
        .render(&[user("Hi")], None, None)
        .expect("render sidecar");
    assert_eq!(rendered.prompt, "Hi");
    assert!(template.derived_stop_tokens().is_empty());
}

#[test]
fn qwen4_detection_supports_nested_text_config_and_architectures() {
    let dir = TestModelDir::empty();
    dir.write_json(
        "config.json",
        &json!({
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text"}
        }),
    );
    let template = load_template(&dir);
    assert!(template.is_jinja());
    let rendered = template
        .render(&[user("Hi")], None, None)
        .expect("render nested qwen4");
    assert_eq!(
        rendered.prompt,
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert!(rendered.open_thinking);

    let dir = TestModelDir::empty();
    dir.write_json(
        "config.json",
        &json!({"text_config": {"architectures": ["Qwen4MoeForConditionalGeneration"]}}),
    );
    let template = load_template(&dir);
    assert!(template.is_jinja());
    let rendered = template
        .render(&[user("Hi")], None, None)
        .expect("render nested architectures");
    assert!(rendered.open_thinking);
}

#[test]
fn template_flattens_text_content_parts_and_rejects_other_parts() {
    let dir = qwen4_dir();
    let template = load_template(&dir);
    let array_content = message(
        "user",
        Some(json!([
            {"type": "text", "text": "hi"},
            {"type": "text", "text": " there"}
        ])),
    );
    let rendered = template
        .render(&[array_content], None, None)
        .expect("text content parts must flatten");
    assert!(
        rendered
            .prompt
            .starts_with("<|im_start|>user\nhi there<|im_end|>")
    );

    let image_content = message(
        "user",
        Some(json!([{"type": "image_url", "image_url": {"url": "x"}}])),
    );
    let error = template
        .render(&[image_content], None, None)
        .expect_err("non-text part must fail");
    let error_text = error.to_string();
    assert!(
        error_text.contains("image_url"),
        "error should mention the unsupported part type: {error_text}"
    );
    assert!(error_text.contains("unsupported message content part type"));

    let scalar_content = message("user", Some(json!(42)));
    let error = template
        .render(&[scalar_content], None, None)
        .expect_err("scalar content must fail");
    assert!(
        error
            .to_string()
            .contains("must be a string, null, or an array")
    );

    let bad_kwargs = json!({"enable_thinking": "yes"});
    let error = template
        .render(&[user("hi")], None, bad_kwargs.as_object())
        .expect_err("non-bool thinking must fail");
    assert!(error.to_string().contains("must be a boolean"));
}

#[test]
fn template_accepts_null_content_and_renders_null_assistant_tool_call() {
    let dir = qwen4_dir();
    let template = load_template(&dir);
    let mut assistant = message("assistant", None);
    assistant.tool_calls = Some(vec![json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"}
    })]);
    let mut tool = message("tool", None);
    tool.tool_call_id = Some("call-1".to_string());
    let messages = vec![user("call a tool"), assistant, tool];
    let rendered = template
        .render(&messages, None, None)
        .expect("null content must render");
    assert!(rendered.prompt.contains("<tool_call>"));
    assert!(rendered.prompt.contains("<tool_response>"));
}

#[test]
fn official_qwen4_fallback_renders_default_open_thinking_prompt() {
    let dir = official_qwen4_dir();
    let template = load_template(&dir);
    assert!(template.is_jinja());
    assert_eq!(template.derived_stop_tokens(), vec!["<|im_end|>"]);
    let rendered = template
        .render(&[user("Hello")], None, None)
        .expect("render official template");
    assert_eq!(
        rendered.prompt,
        concat!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n<think>"
        )
    );
    assert!(rendered.open_thinking);
}

#[test]
fn official_qwen4_reasoning_modes_and_kwarg_validation() {
    let dir = official_qwen4_dir();
    let template = load_template(&dir);
    let open_cases = [
        json!({"enable_thinking": true}),
        json!({"enable_thinking": null}),
        json!({"reasoning_effort": "high"}),
        json!({"reasoning_effort": "xhigh"}),
        json!({"reasoning_effort": "low"}),
        json!({"preserve_thinking": false}),
    ];
    for kwargs in open_cases {
        let rendered = template
            .render(&[user("Hi")], None, kwargs.as_object())
            .unwrap_or_else(|error| panic!("render kwargs {kwargs}: {error}"));
        assert!(
            rendered.open_thinking,
            "expected open thinking for {kwargs}"
        );
        assert!(
            rendered.prompt.ends_with("<|im_start|>assistant\n<think>"),
            "unexpected prompt for {kwargs}: {}",
            rendered.prompt
        );
    }
    let closed_cases = [
        json!({"reasoning_effort": "off"}),
        json!({"enable_thinking": false}),
        json!({"enable_thinking": false, "reasoning_effort": "off"}),
        json!({"enable_thinking": null, "reasoning_effort": "off"}),
    ];
    for kwargs in closed_cases {
        let rendered = template
            .render(&[user("Hi")], None, kwargs.as_object())
            .unwrap_or_else(|error| panic!("render kwargs {kwargs}: {error}"));
        assert!(
            !rendered.open_thinking,
            "expected closed thinking for {kwargs}"
        );
        assert!(
            rendered
                .prompt
                .contains("Reasoning effort is set to off.<|im_end|>")
        );
        assert!(
            rendered
                .prompt
                .ends_with("<|im_start|>assistant\n<think></think>"),
            "unexpected prompt for {kwargs}: {}",
            rendered.prompt
        );
    }
    for (kwargs, fragment) in [
        (json!({"reasoning_effort": 1}), "reasoning_effort"),
        (json!({"enable_thinking": "yes"}), "enable_thinking"),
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
        let error = template
            .render(&[user("Hi")], None, kwargs.as_object())
            .expect_err("invalid kwargs must fail");
        assert!(matches!(&error, ChatError::Config(_)));
        let text = error.to_string();
        assert!(
            text.contains(fragment),
            "error {text:?} missing {fragment:?} for {kwargs}"
        );
    }
}

#[test]
fn official_qwen4_preserve_thinking_and_developer_role() {
    let dir = official_qwen4_dir();
    let template = load_template(&dir);
    let messages = vec![
        message("developer", Some(json!("Dev rules"))),
        user("q1"),
        assistant_with_reasoning("a1", "r1"),
        user("q2"),
        assistant_with_reasoning("a2", "r2"),
        user("q3"),
        assistant_with_reasoning("a3", "r3"),
    ];
    let preserved = template
        .render(&messages, None, None)
        .expect("render preserve thinking");
    assert!(
        preserved
            .prompt
            .contains("<|im_start|>system\nDev rules<|im_end|>\n")
    );
    assert!(preserved.prompt.contains("<think>r1</think>a1"));
    assert!(preserved.prompt.contains("<think>r2</think>a2"));
    assert!(preserved.prompt.contains("<think>r3</think>a3"));

    let kwargs = json!({"preserve_thinking": false});
    let pruned = template
        .render(&messages, None, kwargs.as_object())
        .expect("render pruned thinking");
    assert!(
        pruned
            .prompt
            .contains("<|im_start|>assistant\n<think></think>a1")
    );
    assert!(
        pruned
            .prompt
            .contains("<|im_start|>assistant\n<think></think>a2")
    );
    assert!(
        pruned
            .prompt
            .contains("<|im_start|>assistant\n<think>r3</think>a3")
    );
}

#[test]
fn official_qwen4_renders_tools_tool_calls_and_sorted_tool_results() {
    let dir = official_qwen4_dir();
    let template = load_template(&dir);
    let mut assistant = assistant_with_reasoning("working", "plan");
    assistant.tool_calls = Some(vec![
        json!({
            "id": "call-2",
            "type": "function",
            "function": {"name": "lookup", "arguments": {"q": "x"}}
        }),
        json!({
            "id": "call-1",
            "type": "function",
            "function": {"name": "other", "arguments": {}}
        }),
    ]);
    let mut tool_first = message("tool", Some(json!("first")));
    tool_first.tool_call_id = Some("call-1".to_string());
    let mut tool_second = message("tool", Some(json!("second")));
    tool_second.tool_call_id = Some("call-2".to_string());
    let messages = vec![
        message("developer", Some(json!("Dev rules"))),
        user("run tools"),
        assistant,
        tool_first,
        tool_second,
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Lookup",
            "parameters": {"type": "object"}
        }
    })];
    let rendered = template
        .render(&messages, Some(&tools), None)
        .expect("render official tools");
    assert!(rendered.prompt.contains("# Tools"));
    assert!(rendered.prompt.contains("<tools>"));
    assert!(rendered.prompt.contains("lookup"));
    assert!(rendered.prompt.contains("<function={function-name}>"));
    assert!(rendered.prompt.contains(
        "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
    ));
    assert!(
        rendered.prompt.contains(
            "<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>tool\nfirst\n<|im_end|>\n"
        )
    );
}

#[test]
fn official_qwen4_normalizes_openai_string_tool_arguments() {
    let dir = official_qwen4_dir();
    let template = load_template(&dir);
    let mut assistant = assistant_with_reasoning("working", "plan");
    assistant.tool_calls = Some(vec![json!({
        "id": "call-1",
        "type": "function",
        "function": {
            "name": "lookup",
            "arguments": "{\"q\":\"x\",\"n\":2}"
        }
    })]);
    let mut tool = message("tool", Some(json!("result")));
    tool.tool_call_id = Some("call-1".to_string());
    let rendered = template
        .render(&[user("go"), assistant, tool], None, None)
        .expect("normalize string tool arguments");
    assert!(rendered.prompt.contains("<function=lookup>"));
    assert!(rendered.prompt.contains("<parameter=q>\nx\n</parameter>"));
    assert!(rendered.prompt.contains("<parameter=n>\n2\n</parameter>"));

    let mut invalid = message("assistant", Some(json!("working")));
    invalid.tool_calls = Some(vec![json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{not json"}
    })]);
    let error = template
        .render(&[user("go"), invalid], None, None)
        .expect_err("invalid tool arguments must fail");
    assert!(matches!(&error, ChatError::Config(_)));
    assert!(error.to_string().contains("arguments"));

    let mut non_object = message("assistant", Some(json!("working")));
    non_object.tool_calls = Some(vec![json!({
        "id": "call-1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "[1, 2]"}
    })]);
    let error = template
        .render(&[user("go"), non_object], None, None)
        .expect_err("non-object tool arguments must fail");
    assert!(matches!(&error, ChatError::Config(_)));
    assert!(error.to_string().contains("JSON object"));
}
