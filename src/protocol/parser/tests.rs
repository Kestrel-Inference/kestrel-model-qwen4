// SPDX-License-Identifier: Apache-2.0

use kestrel_chat::output_decoder::aggregate_events;
use kestrel_chat::tokenizer::test_fixture::{
    ANSWER_ID, DOUBLE_NEWLINE_ID, EOS_TOKEN_ID, HELLO_ID, PLAN_ID, THINK_CLOSE_ID, TestModelDir,
    WORLD_ID,
};
use kestrel_model_protocol::{
    ModelProtocol, OutputEvent, OutputParserOptions, ParserMode, ToolCallDelta,
};
use serde_json::{Map, Value, json};

use crate::protocol::Qwen4Protocol;
use crate::protocol::test_support::{
    TOOL_ANSWER_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_ID_A, TOOL_CALL_ID_B, TOOL_DOUBLE_NEWLINE_ID,
    TOOL_OTHER_CALL_ID, TOOL_PARAM_N_A, TOOL_PARAM_N_VALUE, TOOL_PARAM_Q_A, TOOL_PARAM_Q_VALUE,
    TOOL_PLAN_ID, TOOL_THINK_CLOSE_ID, lookup_tools, thinking_qwen4_dir, tool_call_model_dir,
    tool_tokens_with_reasoning,
};

fn load(dir: &TestModelDir) -> Qwen4Protocol {
    Qwen4Protocol::new(dir.path()).expect("load Qwen4 protocol")
}

fn chat_options(
    open_thinking: bool,
    request: Option<Map<String, Value>>,
    stop_token_ids: Vec<u32>,
    stop_strings: Vec<String>,
) -> OutputParserOptions {
    OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking,
        request,
        stop_token_ids,
        stop_strings,
    }
}

fn completion_options(stop_token_ids: Vec<u32>, stop_strings: Vec<String>) -> OutputParserOptions {
    OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: None,
        stop_token_ids,
        stop_strings,
    }
}

fn tools_request(tools: Value) -> Option<Map<String, Value>> {
    let mut request = Map::new();
    request.insert("tools".to_string(), tools);
    Some(request)
}

#[test]
fn chat_parser_streams_reasoning_then_tool_calls() {
    let dir = tool_call_model_dir();
    let protocol = load(&dir);
    let options = chat_options(
        true,
        tools_request(lookup_tools()),
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create chat parser");
    let tokens = tool_tokens_with_reasoning();
    let mut events = Vec::new();
    let mut emitted_tool_calls = false;
    for &token in &tokens {
        let out = parser.push(&[token], false).expect("push token");
        assert!(!out.stopped);
        if token == TOOL_CALL_CLOSE_ID {
            emitted_tool_calls = true;
            assert!(
                out.events
                    .iter()
                    .any(|event| matches!(event, OutputEvent::ToolCalls { .. })),
                "call completion token must emit tool calls"
            );
        }
        assert_eq!(out.has_tool_calls, emitted_tool_calls);
        events.extend(out.events);
    }
    let final_out = parser.push(&[], true).expect("final flush");
    assert!(final_out.events.is_empty());
    assert!(!final_out.stopped);
    assert!(final_out.has_tool_calls);

    let aggregated = aggregate_events(&events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.content, "");
    assert_eq!(
        aggregated.tool_calls,
        vec![ToolCallDelta {
            index: 0,
            id: "call_0".to_string(),
            name: "lookup".to_string(),
            arguments: r#"{"q": "x", "n": 2}"#.to_string(),
        }]
    );

    let mut unary_parser = protocol
        .create_output_parser(&options)
        .expect("create unary parser");
    let unary = unary_parser.push(&tokens, true).expect("unary push");
    assert!(unary.has_tool_calls);
    assert!(!unary.stopped);
    let unary_aggregated = aggregate_events(&unary.events);
    assert_eq!(unary_aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(unary_aggregated.content, "");
    assert_eq!(unary_aggregated.tool_calls, aggregated.tool_calls);
}

#[test]
fn chat_parser_multiple_calls_get_sequential_indices_and_ids() {
    let dir = tool_call_model_dir();
    let protocol = load(&dir);
    let options = chat_options(
        false,
        tools_request(json!([])),
        vec![EOS_TOKEN_ID],
        Vec::new(),
    );
    let tokens = vec![
        TOOL_OTHER_CALL_ID,
        TOOL_CALL_ID_A,
        TOOL_CALL_ID_B,
        TOOL_PARAM_Q_A,
        TOOL_PARAM_Q_VALUE,
        TOOL_PARAM_N_A,
        TOOL_PARAM_N_VALUE,
        TOOL_CALL_CLOSE_ID,
        EOS_TOKEN_ID,
    ];
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let mut events = Vec::new();
    for &token in &tokens {
        let out = parser.push(&[token], false).expect("push token");
        assert!(!out.stopped);
        events.extend(out.events);
    }
    let final_out = parser.push(&[], true).expect("final flush");
    assert!(!final_out.stopped);
    assert!(final_out.has_tool_calls);
    events.extend(final_out.events);

    let tool_events: Vec<&OutputEvent> = events
        .iter()
        .filter(|event| matches!(event, OutputEvent::ToolCalls { .. }))
        .collect();
    assert_eq!(tool_events.len(), 2, "events: {events:?}");
    assert_eq!(
        tool_events[0],
        &OutputEvent::ToolCalls {
            calls: vec![ToolCallDelta {
                index: 0,
                id: "call_0".to_string(),
                name: "other".to_string(),
                arguments: r#"{"x": "hello"}"#.to_string(),
            }],
        }
    );
    assert_eq!(
        tool_events[1],
        &OutputEvent::ToolCalls {
            calls: vec![ToolCallDelta {
                index: 1,
                id: "call_1".to_string(),
                name: "lookup".to_string(),
                arguments: r#"{"q": "x", "n": "2"}"#.to_string(),
            }],
        }
    );
    let aggregated = aggregate_events(&events);
    assert_eq!(
        aggregated.tool_calls,
        vec![
            ToolCallDelta {
                index: 0,
                id: "call_0".to_string(),
                name: "other".to_string(),
                arguments: r#"{"x": "hello"}"#.to_string(),
            },
            ToolCallDelta {
                index: 1,
                id: "call_1".to_string(),
                name: "lookup".to_string(),
                arguments: r#"{"q": "x", "n": "2"}"#.to_string(),
            },
        ]
    );

    let mut unary_parser = protocol
        .create_output_parser(&options)
        .expect("create unary parser");
    let unary = unary_parser.push(&tokens, true).expect("unary push");
    assert!(unary.has_tool_calls);
    assert_eq!(aggregate_events(&unary.events), aggregated);
}

#[test]
fn chat_parser_splits_reasoning_and_content_only_output() {
    let dir = tool_call_model_dir();
    let protocol = load(&dir);
    let options = chat_options(true, None, vec![EOS_TOKEN_ID], Vec::new());
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let tokens = vec![
        TOOL_PLAN_ID,
        TOOL_THINK_CLOSE_ID,
        TOOL_DOUBLE_NEWLINE_ID,
        TOOL_ANSWER_ID,
        EOS_TOKEN_ID,
    ];
    let mut events = Vec::new();
    for &token in &tokens {
        let out = parser.push(&[token], false).expect("push token");
        assert!(!out.stopped);
        events.extend(out.events);
    }
    let final_out = parser.push(&[], true).expect("final flush");
    assert!(!final_out.stopped);
    assert!(!final_out.has_tool_calls);
    events.extend(final_out.events);
    let aggregated = aggregate_events(&events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.content, "answer");
    assert!(aggregated.tool_calls.is_empty());
}

#[test]
fn chat_parser_flushes_partial_tag_at_final_flush_without_stopped_flag() {
    let dir = tool_call_model_dir();
    let protocol = load(&dir);
    let options = chat_options(true, None, vec![EOS_TOKEN_ID], Vec::new());
    let tokens = vec![
        TOOL_PLAN_ID,
        TOOL_THINK_CLOSE_ID,
        TOOL_DOUBLE_NEWLINE_ID,
        TOOL_CALL_ID_A,
        EOS_TOKEN_ID,
    ];
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let mut events = Vec::new();
    for &token in &tokens {
        let out = parser.push(&[token], false).expect("push token");
        assert!(!out.stopped);
        events.extend(out.events);
    }
    let before_flush = aggregate_events(&events);
    assert_eq!(before_flush.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(before_flush.content, "");
    let final_out = parser.push(&[], true).expect("final flush");
    assert!(!final_out.stopped, "final flush alone must not set stopped");
    assert!(!final_out.has_tool_calls);
    assert_eq!(
        final_out.events,
        vec![OutputEvent::Content {
            text: "<tool".to_string(),
        }]
    );
    events.extend(final_out.events);
    let aggregated = aggregate_events(&events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.content, "<tool");
    assert!(aggregated.tool_calls.is_empty());

    let mut unary_parser = protocol
        .create_output_parser(&options)
        .expect("create unary parser");
    let unary = unary_parser.push(&tokens, true).expect("unary push");
    assert!(!unary.stopped);
    let unary_aggregated = aggregate_events(&unary.events);
    assert_eq!(unary_aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(unary_aggregated.content, "<tool");
    assert!(unary_aggregated.tool_calls.is_empty());
}

#[test]
fn completion_parser_holds_stop_strings_and_flushes_final_content() {
    let dir = TestModelDir::with_tokenizer();
    let protocol = load(&dir);
    let options = completion_options(Vec::new(), vec!["xyz".to_string()]);
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create completion parser");
    let out = parser.push(&[HELLO_ID], false).expect("push hello");
    assert!(!out.stopped);
    assert_eq!(
        out.events,
        vec![OutputEvent::Content {
            text: "hel".to_string(),
        }]
    );
    let out = parser.push(&[WORLD_ID], false).expect("push world");
    assert!(!out.stopped);
    assert_eq!(
        out.events,
        vec![OutputEvent::Content {
            text: "lo wor".to_string(),
        }]
    );
    let out = parser.push(&[], true).expect("final flush");
    assert!(
        !out.stopped,
        "final flush without a stop string leaves stopped=false"
    );
    assert!(!out.has_tool_calls);
    assert_eq!(
        out.events,
        vec![OutputEvent::Content {
            text: "ld".to_string(),
        }]
    );
    let late = parser.push(&[HELLO_ID], false).expect("late push ignored");
    assert!(late.events.is_empty());
    assert!(!late.stopped);

    let mut unary_parser = protocol
        .create_output_parser(&options)
        .expect("create unary parser");
    let unary = unary_parser
        .push(&[HELLO_ID, WORLD_ID], true)
        .expect("unary push");
    assert!(!unary.stopped);
    let aggregated = aggregate_events(&unary.events);
    assert_eq!(aggregated.content, "hello world");
    assert!(aggregated.reasoning_content.is_none());
    assert!(aggregated.tool_calls.is_empty());
}

#[test]
fn completion_parser_sets_stopped_when_stop_string_hit_and_ignores_stop_ids() {
    let dir = TestModelDir::with_tokenizer();
    let protocol = load(&dir);
    let options = completion_options(Vec::new(), vec!["ld".to_string()]);
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let mut events = Vec::new();
    for &token in &[HELLO_ID, WORLD_ID] {
        let out = parser.push(&[token], false).expect("push token");
        events.extend(out.events);
        if out.stopped {
            break;
        }
    }
    let stopped_out = parser.push(&[], false).expect("push after stop");
    assert!(stopped_out.stopped);
    let late = parser.push(&[WORLD_ID], false).expect("late token ignored");
    assert!(late.events.is_empty());
    assert!(late.stopped);
    let aggregated = aggregate_events(&events);
    assert_eq!(aggregated.content, "hello wor");

    let options = completion_options(vec![EOS_TOKEN_ID], Vec::new());
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create stop-id parser");
    let out = parser
        .push(&[HELLO_ID, EOS_TOKEN_ID, WORLD_ID], true)
        .expect("push stop id");
    assert!(!out.stopped);
    let aggregated = aggregate_events(&out.events);
    assert_eq!(aggregated.content, "hello world");
    assert!(aggregated.reasoning_content.is_none());
    assert!(aggregated.tool_calls.is_empty());
}

#[test]
fn completion_mode_emits_raw_think_tags_without_reasoning_or_tool_parsing() {
    let dir = thinking_qwen4_dir();
    let protocol = load(&dir);
    let options = completion_options(Vec::new(), Vec::new());
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let tokens = vec![PLAN_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID, ANSWER_ID];
    let out = parser.push(&tokens, true).expect("push completion tokens");
    assert!(!out.stopped);
    assert!(!out.has_tool_calls);
    let aggregated = aggregate_events(&out.events);
    assert_eq!(aggregated.content, "plan</think>\n\nanswer");
    assert!(aggregated.reasoning_content.is_none());
    assert!(aggregated.tool_calls.is_empty());
}
