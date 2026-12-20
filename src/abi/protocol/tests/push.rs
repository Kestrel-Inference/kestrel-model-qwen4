// SPDX-License-Identifier: Apache-2.0

use kestrel_chat::tokenizer::test_fixture::{EOS_TOKEN_ID, HELLO_ID, TestModelDir, WORLD_ID};
use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INVALID_ARG, KESTREL_OK, KestrelModelBuffer,
    KestrelModelTokenSpan, empty_model_parser_output, empty_model_parser_push_args,
};
use kestrel_model_protocol::{OutputEvent, OutputParserOptions, ParserMode, ToolCallDelta};

use super::support::{OpenProtocol, create_parser, push_parser};
use crate::abi::protocol::{output_parser_destroy, output_parser_push};
use crate::protocol::test_support::{
    TOOL_CALL_CLOSE_ID, TOOL_CALL_ID_A, TOOL_DOUBLE_NEWLINE_ID, TOOL_PLAN_ID, TOOL_THINK_CLOSE_ID,
    lookup_tools, tool_call_model_dir, tool_tokens_with_reasoning,
};

#[test]
fn output_parser_push_streams_chat_events_with_buffers_and_flags() {
    let open = OpenProtocol::new(tool_call_model_dir());
    let handle = open.handle();
    let mut request = serde_json::Map::new();
    request.insert("tools".to_string(), lookup_tools());
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: Some(request),
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let parser = create_parser(handle, &options);

    let mut empty_args = empty_model_parser_push_args();
    empty_args.tokens = KestrelModelTokenSpan {
        data: std::ptr::null(),
        length: 0,
    };
    let mut out = empty_model_parser_output();
    assert_eq!(
        unsafe { output_parser_push(parser, &empty_args, &mut out) },
        KESTREL_ERR_BUFFER_TOO_SMALL
    );
    assert_eq!(out.events_json.length, 2, "empty event array is \"[]\"");
    assert_eq!(out.flags, 0);

    let tokens = tool_tokens_with_reasoning();
    let mut events = Vec::new();
    let mut emitted_tool_calls = false;
    for &token in &tokens {
        let pushed = push_parser(parser, &[token], false);
        assert_eq!(pushed.status, KESTREL_OK, "error: {}", pushed.error);
        assert_eq!(pushed.flags & 1, 0, "stopped must be false");
        if token == TOOL_CALL_CLOSE_ID {
            emitted_tool_calls = true;
            assert!(
                pushed
                    .events
                    .iter()
                    .any(|event| matches!(event, OutputEvent::ToolCalls { .. })),
                "call completion token must emit tool calls"
            );
        }
        assert_eq!(pushed.flags & 2 != 0, emitted_tool_calls);
        events.extend(pushed.events);
    }
    let final_push = push_parser(parser, &[], true);
    assert_eq!(final_push.status, KESTREL_OK);
    assert!(final_push.events.is_empty());
    assert_eq!(final_push.flags & 1, 0, "final flush must not set stopped");
    assert_eq!(final_push.flags & 2, 2);
    events.extend(final_push.events);

    let aggregated = kestrel_chat::output_decoder::aggregate_events(&events);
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
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);
}

#[test]
fn output_parser_push_flushes_partial_tag_and_handles_completion_stops() {
    let open = OpenProtocol::new(tool_call_model_dir());
    let handle = open.handle();
    let chat_options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let parser = create_parser(handle, &chat_options);
    let mut events = Vec::new();
    for &token in &[
        TOOL_PLAN_ID,
        TOOL_THINK_CLOSE_ID,
        TOOL_DOUBLE_NEWLINE_ID,
        TOOL_CALL_ID_A,
    ] {
        let pushed = push_parser(parser, &[token], false);
        assert_eq!(pushed.status, KESTREL_OK);
        events.extend(pushed.events);
    }
    let final_push = push_parser(parser, &[], true);
    assert_eq!(final_push.status, KESTREL_OK);
    assert_eq!(final_push.flags & 1, 0);
    assert_eq!(final_push.flags & 2, 0);
    events.extend(final_push.events);
    let aggregated = kestrel_chat::output_decoder::aggregate_events(&events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.content, "<tool");
    assert!(aggregated.tool_calls.is_empty());
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);

    let open = OpenProtocol::new(TestModelDir::with_tokenizer());
    let handle = open.handle();
    let stop_options = OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: None,
        stop_token_ids: Vec::new(),
        stop_strings: vec!["ld".to_string()],
    };
    let parser = create_parser(handle, &stop_options);
    let pushed = push_parser(parser, &[HELLO_ID, WORLD_ID], false);
    assert_eq!(pushed.status, KESTREL_OK);
    assert_eq!(pushed.flags & 1, 1, "stop string must set stopped");
    assert_eq!(pushed.flags & 2, 0);
    let aggregated = kestrel_chat::output_decoder::aggregate_events(&pushed.events);
    assert_eq!(aggregated.content, "hello wor");
    let after_stop = push_parser(parser, &[WORLD_ID], true);
    assert_eq!(after_stop.status, KESTREL_OK);
    assert!(after_stop.events.is_empty());
    assert_eq!(after_stop.flags & 1, 1);
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);

    let final_options = OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: None,
        stop_token_ids: Vec::new(),
        stop_strings: vec!["xyz".to_string()],
    };
    let parser = create_parser(handle, &final_options);
    let pushed = push_parser(parser, &[HELLO_ID, WORLD_ID], false);
    assert_eq!(pushed.status, KESTREL_OK);
    assert_eq!(pushed.flags & 1, 0);
    let aggregated = kestrel_chat::output_decoder::aggregate_events(&pushed.events);
    assert_eq!(aggregated.content, "hello wor");
    let final_push = push_parser(parser, &[], true);
    assert_eq!(final_push.status, KESTREL_OK);
    assert_eq!(
        final_push.flags & 1,
        0,
        "final flush without stop leaves stopped=false"
    );
    let aggregated = kestrel_chat::output_decoder::aggregate_events(&final_push.events);
    assert_eq!(aggregated.content, "ld");
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);
}

#[test]
fn output_parser_push_validates_args_and_reports_errors() {
    let open = OpenProtocol::new(tool_call_model_dir());
    let handle = open.handle();
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: None,
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let parser = create_parser(handle, &options);
    let tokens = [TOOL_PLAN_ID];
    let mut args = empty_model_parser_push_args();
    args.tokens = KestrelModelTokenSpan {
        data: tokens.as_ptr(),
        length: 1,
    };
    let mut error_buf = vec![0u8; 128];
    let mut out = empty_model_parser_output();
    out.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { output_parser_push(std::ptr::null_mut(), &args, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { output_parser_push(parser, std::ptr::null(), &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(out.error_text.length > 0);
    assert_eq!(
        unsafe { output_parser_push(parser, &args, std::ptr::null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut out = empty_model_parser_output();
    out.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    args.flags = 2;
    assert_eq!(
        unsafe { output_parser_push(parser, &args, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(out.error_text.length > 0);

    args.flags = 0;
    args.tokens = KestrelModelTokenSpan {
        data: std::ptr::null(),
        length: 1,
    };
    let mut out = empty_model_parser_output();
    out.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { output_parser_push(parser, &args, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(out.error_text.length > 0);

    let mut small_out = empty_model_parser_output();
    small_out.struct_size = 55;
    assert_eq!(
        unsafe { output_parser_push(parser, &args, &mut small_out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);
}
