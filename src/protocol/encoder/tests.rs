// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use super::{
    ChatEncodeOptions, EncodeSegment, Qwen4ChatEncoder, normalize_thinking_controls,
    segments_to_string,
};

fn options(reasoning_effort: Option<&str>) -> ChatEncodeOptions {
    ChatEncodeOptions {
        add_generation_prompt: true,
        enable_thinking: None,
        reasoning_effort: reasoning_effort.map(str::to_string),
        preserve_thinking: Some(true),
    }
}

fn encode(messages: &[Value], tools: &[Value], options: &ChatEncodeOptions) -> Vec<EncodeSegment> {
    Qwen4ChatEncoder
        .encode(messages, Some(tools), options)
        .expect("encode Qwen4 messages")
}

fn prompt(messages: &[Value], tools: &[Value], options: &ChatEncodeOptions) -> String {
    segments_to_string(&encode(messages, tools, options))
}

#[test]
fn reasoning_modes_table() {
    let messages = vec![json!({"role": "user", "content": "Hi"})];
    for effort in ["off", "low", "high", "xhigh"] {
        let rendered = prompt(&messages, &[], &options(Some(effort)));
        assert!(rendered.contains(&format!("Reasoning effort is set to {effort}.")));
    }
    let off = prompt(&messages, &[], &options(Some("off")));
    assert!(off.ends_with("assistant\n<think></think>"));
    let high = prompt(&messages, &[], &options(None));
    assert!(high.ends_with("assistant\n<think>"));
}

#[test]
fn renders_documented_text_only_golden_prompt_with_segment_flags() {
    let messages = vec![json!({
        "role": "user",
        "content": concat!(
            "Write a P",
            "ython function to merge two sorted linked lists. <think>"
        )
    })];
    let opts = options(Some("high"));
    let segments = encode(&messages, &[], &opts);
    assert_eq!(
        segments_to_string(&segments),
        concat!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
            "<|im_start|>user\nWrite a P",
            "ython function to merge two sorted linked lists. <think><|im_end|>\n",
            "<|im_start|>assistant\n<think>"
        )
    );
    let flags: Vec<bool> = segments
        .iter()
        .map(|segment| segment.allow_special)
        .collect();
    assert_eq!(
        flags,
        vec![true, false, true, true, false, true, true, true]
    );
    assert_eq!(segments[1].text, "Reasoning effort is set to high.");
    assert_eq!(segments[1].tag, "sys/content");
    assert_eq!(segments[4].tag, "user/content");
    assert!(!segments[4].allow_special);
    assert!(!segments[4].trainable);
    assert_eq!(segments[7].text, "<think>");
    assert!(segments[7].allow_special);
}

#[test]
fn developer_and_preserve_thinking() {
    let messages = vec![
        json!({"role": "developer", "content": "Dev rules"}),
        json!({"role": "user", "content": "q1"}),
        json!({"role": "assistant", "content": "a1", "reasoning_content": "r1"}),
        json!({"role": "user", "content": "q2"}),
        json!({"role": "assistant", "content": "a2", "reasoning": "r2"}),
        json!({"role": "user", "content": "q3"}),
        json!({"role": "assistant", "content": "a3", "reasoning_content": "r3"}),
    ];
    let preserved = prompt(&messages, &[], &options(None));
    assert!(preserved.contains("Dev rules"));
    assert!(preserved.contains("<|im_start|>system\nDev rules<|im_end|>\n"));
    assert!(preserved.contains("<think>r1</think>a1"));
    assert!(preserved.contains("<think>r2</think>a2"));
    assert!(preserved.contains("<think>r3</think>a3"));
    let mut opts = options(None);
    opts.preserve_thinking = Some(false);
    let pruned = prompt(&messages, &[], &opts);
    assert!(pruned.contains("<think></think>a1"));
    assert!(pruned.contains("<think></think>a2"));
    assert!(pruned.contains("<think>r3</think>a3"));
}

#[test]
fn tools_block_and_tool_calls_render() {
    let assistant = json!({
        "role": "assistant",
        "content": "working",
        "reasoning_content": "plan",
        "tool_calls": [
            {"id": "call-2", "type": "function", "function": {"name": "lookup", "arguments": {"q": "x", "n": 2}}},
            {"id": "call-1", "type": "function", "function": {"name": "other", "arguments": "{\"a\":1}"}}
        ]
    });
    let messages = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "run tools"}),
        assistant,
        json!({"role": "tool", "content": "first", "tool_call_id": "call-1"}),
        json!({"role": "tool", "content": "second", "tool_call_id": "call-2"}),
    ];
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
        }
    })];
    let encoded = encode(&messages, &tools, &options(None));
    let rendered = segments_to_string(&encoded);
    assert!(rendered.contains("# Tools"));
    assert!(rendered.contains(r#"{"type": "function", "function": {"name": "lookup", "description": "Lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}"#));
    assert!(rendered.contains("<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"));
    assert!(rendered.contains(
        "<tool_call>\n<function=other>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
    ));
    assert!(
        rendered.contains(
            "<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>tool\nfirst\n<|im_end|>\n"
        )
    );
    let bodies: Vec<&str> = encoded
        .iter()
        .filter(|segment| segment.tag == "tc/body")
        .map(|segment| segment.text.as_str())
        .collect();
    assert_eq!(bodies.len(), 2);
    assert!(bodies.iter().all(|body| body.contains("</function>")));
    assert!(
        encoded
            .iter()
            .filter(|segment| segment.tag == "tc/body")
            .all(|segment| !segment.allow_special)
    );
}

#[test]
fn tool_results_unresolved_keep_order_and_matched_sort() {
    let assistant = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "a", "arguments": {}}},
            {"id": "call-2", "type": "function", "function": {"name": "b", "arguments": {}}}
        ]
    });
    let unresolved = vec![
        json!({"role": "user", "content": "go"}),
        assistant.clone(),
        json!({"role": "tool", "content": "second", "tool_call_id": "call-2"}),
        json!({"role": "tool", "content": "missing"}),
    ];
    let rendered = prompt(&unresolved, &[], &options(Some("off")));
    assert!(
        rendered.contains(
            "<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>tool\nmissing\n<|im_end|>\n"
        )
    );
    let matched = vec![
        json!({"role": "user", "content": "go"}),
        assistant,
        json!({"role": "tool", "content": "second", "tool_call_id": "call-2"}),
        json!({"role": "tool", "content": "first", "tool_call_id": "call-1"}),
    ];
    let rendered = prompt(&matched, &[], &options(Some("off")));
    assert!(
        rendered.contains(
            "<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n<|im_end|>\n"
        )
    );
}

#[test]
fn assistant_trims_outer_whitespace() {
    let messages = vec![
        json!({"role": "user", "content": "hi"}),
        json!({"role": "assistant", "content": "  a  b  ", "reasoning_content": "  plan  "}),
    ];
    let rendered = prompt(&messages, &[], &options(Some("off")));
    assert!(rendered.contains("<think>plan</think>a  b<|im_end|>"));
}

#[test]
fn assistant_media_placeholders_and_reasoning_parts() {
    let messages = vec![json!({
        "role": "assistant",
        "content": [
            {"type": "text", "text": "before "},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "text", "text": " after"}
        ],
        "reasoning_content": ["p", {"type": "text", "text": "q"}]
    })];
    let rendered = prompt(&messages, &[], &options(Some("off")));
    assert!(rendered.contains(
        "<think>pq</think>before <|vision_start|><|image_pad|><|vision_end|> after<|im_end|>"
    ));
    let bad = vec![json!({
        "role": "user",
        "content": [{"type": "bogus"}]
    })];
    let error = Qwen4ChatEncoder
        .encode(&bad, Some(&[]), &options(None))
        .expect_err("unknown content part");
    assert!(
        error
            .to_string()
            .contains("unsupported content part type: bogus")
    );
}

#[test]
fn tools_accept_bare_and_wrapped_specs() {
    let messages = vec![json!({"role": "user", "content": "hi"})];
    let tools = vec![
        json!({"name": "bare", "parameters": {"type": "object"}}),
        json!({"function": {"name": "wrapped"}}),
    ];
    let rendered = prompt(&messages, &tools, &options(None));
    assert!(rendered.contains(
        r#"{"type": "function", "function": {"name": "bare", "parameters": {"type": "object"}}}"#
    ));
    assert!(rendered.contains(r#"{"type": "function", "function": {"name": "wrapped"}}"#));
    let error = Qwen4ChatEncoder
        .encode(&messages, Some(&[json!("bad tool")]), &options(None))
        .expect_err("non-object tool");
    assert!(error.to_string().contains("unsupported tool spec"));
}

#[test]
fn invalid_roles_and_tool_arguments_error() {
    let user = json!({"role": "user", "content": "hi"});
    let bad_arguments = vec![
        user.clone(),
        json!({
            "role": "assistant",
            "content": "a",
            "tool_calls": [{"function": {"name": "f", "arguments": "{not json"}}]
        }),
    ];
    let error = Qwen4ChatEncoder
        .encode(&bad_arguments, Some(&[]), &options(None))
        .expect_err("invalid json arguments");
    assert!(error.to_string().contains("tool arguments not valid JSON"));
    let bad_list = vec![
        user.clone(),
        json!({
            "role": "assistant",
            "content": "a",
            "tool_calls": [{"function": {"name": "f", "arguments": [1]}}]
        }),
    ];
    let error = Qwen4ChatEncoder
        .encode(&bad_list, Some(&[]), &options(None))
        .expect_err("non-object list argument");
    assert!(
        error
            .to_string()
            .contains("list argument element must be an object")
    );
    let bad_type = vec![
        user.clone(),
        json!({
            "role": "assistant",
            "content": "a",
            "tool_calls": [{"function": {"name": "f", "arguments": 7}}]
        }),
    ];
    let error = Qwen4ChatEncoder
        .encode(&bad_type, Some(&[]), &options(None))
        .expect_err("scalar arguments");
    assert!(
        error
            .to_string()
            .contains("unsupported tool arguments type")
    );
    let bad_role = vec![json!({"role": "bogus", "content": "x"})];
    let error = Qwen4ChatEncoder
        .encode(&bad_role, Some(&[]), &options(None))
        .expect_err("bad role");
    assert!(error.to_string().contains("unsupported message role"));
    let bad_calls = vec![
        user,
        json!({"role": "assistant", "content": "a", "tool_calls": "not an array"}),
    ];
    let error = Qwen4ChatEncoder
        .encode(&bad_calls, Some(&[]), &options(None))
        .expect_err("tool_calls must be array");
    assert!(error.to_string().contains("tool_calls must be an array"));
}

#[test]
fn list_arguments_empty_arguments_and_conflicts() {
    let assistant = vec![json!({
        "role": "assistant",
        "content": "a",
        "tool_calls": [{
            "function": {
                "name": "f",
                "arguments": [{"x": 1}, {"y": {"z": true}}, {"s": "a"}]
            }
        }]
    })];
    let rendered = prompt(&assistant, &[], &options(Some("off")));
    assert!(rendered.contains("<function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=y>\n{\"z\": true}\n</parameter>\n<parameter=s>\na\n</parameter>\n</function>\n"));
    let empty = vec![json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{"name": "g", "arguments": "  "}]
    })];
    let rendered = prompt(&empty, &[], &options(Some("off")));
    assert!(rendered.contains("<tool_call>\n<function=g>\n</function>\n</tool_call>"));
    let messages = vec![json!({"role": "user", "content": "Hi"})];
    for (enable, effort, fragment) in [
        (Some(true), Some("off"), "conflicting"),
        (Some(false), Some("low"), "conflicting"),
        (None, Some("medium"), "reasoning_effort"),
    ] {
        let opts = ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: enable,
            reasoning_effort: effort.map(str::to_string),
            preserve_thinking: Some(true),
        };
        let error = Qwen4ChatEncoder
            .encode(&messages, Some(&[]), &opts)
            .expect_err("invalid controls must fail");
        assert!(error.to_string().contains(fragment));
    }
    assert_eq!(
        normalize_thinking_controls(None, None).expect("default"),
        "high"
    );
    assert_eq!(
        normalize_thinking_controls(Some(false), None).expect("disabled"),
        "off"
    );
}

#[test]
fn add_generation_prompt_false_omits_assistant_prefix() {
    let messages = vec![json!({"role": "user", "content": "Hi"})];
    let mut opts = options(Some("low"));
    opts.add_generation_prompt = false;
    assert_eq!(
        prompt(&messages, &[], &opts),
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
    );
}
