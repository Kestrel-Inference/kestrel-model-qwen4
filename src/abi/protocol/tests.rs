// SPDX-License-Identifier: Apache-2.0

use std::ffi::CString;
use std::mem::size_of;
use std::ptr::null_mut;

use kestrel_chat::tokenizer::TokenizerWrapper;
use kestrel_chat::tokenizer::test_fixture::{
    EOS_TOKEN_ID, HELLO_ID, IM_START_ID, THINK_CLOSE_ID, TestModelDir, WORLD_ID,
};
use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG,
    KESTREL_ERR_UNSUPPORTED, KESTREL_OK, KestrelModelBuffer, KestrelModelBytes,
    KestrelModelChatArgs, KestrelModelChatOutput, KestrelModelDetokenizeArgs,
    KestrelModelMediaInfo, KestrelModelOutputParser, KestrelModelParserArgs,
    KestrelModelParserOutput, KestrelModelParserPushArgs, KestrelModelProtocol,
    KestrelModelProtocolCreateArgs, KestrelModelTokenBuffer, KestrelModelTokenSpan,
    KestrelModelTokenizeArgs, empty_model_chat_args, empty_model_chat_output,
    empty_model_detokenize_args, empty_model_parser_args, empty_model_protocol_create_args,
    empty_model_tokenize_args,
};
use kestrel_model_protocol::{ChatRenderMetadata, ModelInfo, OutputParserOptions, ParserMode};
use serde_json::json;

use super::{
    output_parser_destroy, protocol_chat_render, protocol_create, protocol_destroy,
    protocol_detokenize, protocol_model_info, protocol_output_parser_create, protocol_tokenize,
};

mod media;
mod push;
mod support;

use crate::protocol::test_support::thinking_qwen4_dir;
use support::*;

#[test]
fn abi_protocol_struct_sizes_match_header_contract() {
    assert_eq!(size_of::<KestrelModelProtocolCreateArgs>(), 40);
    assert_eq!(size_of::<KestrelModelTokenizeArgs>(), 32);
    assert_eq!(size_of::<KestrelModelDetokenizeArgs>(), 32);
    assert_eq!(size_of::<KestrelModelChatArgs>(), 48);
    assert_eq!(size_of::<KestrelModelChatOutput>(), 88);
    assert_eq!(size_of::<KestrelModelParserArgs>(), 32);
    assert_eq!(size_of::<KestrelModelParserPushArgs>(), 32);
    assert_eq!(size_of::<KestrelModelParserOutput>(), 56);
}

#[test]
fn protocol_create_validates_args_and_handles_options() {
    let dir = TestModelDir::with_tokenizer();
    let model_dir =
        CString::new(dir.path().to_str().expect("utf8 path")).expect("path without NUL");
    let mut handle: *mut KestrelModelProtocol = std::ptr::dangling_mut();

    assert_eq!(
        unsafe { protocol_create(null_mut(), null_mut(), null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { protocol_create(null_mut(), null_mut(), &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    assert_eq!(
        unsafe { protocol_destroy(null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut args = empty_model_protocol_create_args();
    args.model_dir = model_dir.as_ptr();
    args.struct_size = (size_of::<KestrelModelProtocolCreateArgs>() - 1) as u32;
    let mut handle: *mut KestrelModelProtocol = null_mut();
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    args.struct_size = size_of::<KestrelModelProtocolCreateArgs>() as u32;
    args.flags = 1;
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    args.flags = 0;
    args.model_dir = std::ptr::null();
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    args.model_dir = model_dir.as_ptr();
    let array = b"[]";
    args.options_json = KestrelModelBytes {
        data: array.as_ptr(),
        length: array.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    let malformed = b"{bad";
    args.options_json = KestrelModelBytes {
        data: malformed.as_ptr(),
        length: malformed.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    args.options_json = KestrelModelBytes {
        data: std::ptr::null(),
        length: 3,
    };
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    let options = b"{\"generic\": true}";
    args.options_json = KestrelModelBytes {
        data: options.as_ptr(),
        length: options.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_OK
    );
    assert!(!handle.is_null());
    assert_eq!(unsafe { protocol_destroy(handle) }, KESTREL_OK);

    let missing = dir.path().join("missing");
    let missing = CString::new(missing.to_str().expect("utf8 path")).expect("no NUL");
    let mut args = empty_model_protocol_create_args();
    args.model_dir = missing.as_ptr();
    let mut handle: *mut KestrelModelProtocol = null_mut();
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INTERNAL
    );
    assert!(handle.is_null());
}

#[test]
fn protocol_model_info_uses_buffer_protocol() {
    let open = OpenProtocol::new(thinking_qwen4_dir());
    assert_eq!(
        unsafe { protocol_model_info(open.handle(), null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    let mut buffer = KestrelModelBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_model_info(null_mut(), &mut buffer) },
        KESTREL_ERR_INVALID_ARG
    );
    let bytes = model_info_bytes(open.handle());
    let info: ModelInfo = serde_json::from_slice(&bytes).expect("model info JSON");
    assert_eq!(info.model_family, "qwen4_moe_text");
    assert_eq!(info.architecture, "Qwen4MoeForCausalLM");
    assert_eq!(info.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert_eq!(
        info.capabilities,
        vec!["tokenizer", "chat", "tools", "reasoning", "streaming"]
    );
}

#[test]
fn protocol_tokenize_and_detokenize_buffers_and_validation() {
    let open = OpenProtocol::new(TestModelDir::with_tokenizer());
    let handle = open.handle();

    assert_eq!(
        unsafe { protocol_tokenize(handle, std::ptr::null(), null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        tokenize_ids(handle, "hello world", false),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        tokenize_ids(handle, "hello world", true),
        vec![HELLO_ID, WORLD_ID]
    );

    let text = "hello world";
    let mut args = empty_model_tokenize_args();
    args.text = KestrelModelBytes {
        data: text.as_ptr(),
        length: text.len() as u64,
    };
    let mut tokens = KestrelModelTokenBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut tokens) },
        KESTREL_ERR_BUFFER_TOO_SMALL
    );
    assert_eq!(tokens.length, 2);
    let mut token_slots = vec![0u32; 2];
    let mut tokens = KestrelModelTokenBuffer {
        data: token_slots.as_mut_ptr(),
        capacity: 2,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut tokens) },
        KESTREL_OK
    );
    assert_eq!(tokens.length, 2);
    token_slots.truncate(2);
    assert_eq!(token_slots, vec![HELLO_ID, WORLD_ID]);

    args.flags = 2;
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut tokens) },
        KESTREL_ERR_INVALID_ARG
    );
    args.flags = 0;
    args.text = KestrelModelBytes {
        data: std::ptr::null(),
        length: 4,
    };
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut tokens) },
        KESTREL_ERR_INVALID_ARG
    );
    let invalid = [0xffu8, 0xfe];
    args.text = KestrelModelBytes {
        data: invalid.as_ptr(),
        length: invalid.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut tokens) },
        KESTREL_ERR_INVALID_ARG
    );

    assert_eq!(
        detokenize_text(handle, &[HELLO_ID, WORLD_ID], false),
        "hello world"
    );
    assert_eq!(
        detokenize_text(handle, &[IM_START_ID, HELLO_ID, EOS_TOKEN_ID], true),
        "hello"
    );
    let kept = detokenize_text(handle, &[IM_START_ID, HELLO_ID, EOS_TOKEN_ID], false);
    assert!(kept.contains("<|im_start|>"));
    assert!(kept.contains("hello"));
    assert!(kept.contains("<|im_end|>"));

    let mut detok = empty_model_detokenize_args();
    let tokens = [HELLO_ID];
    detok.tokens = KestrelModelTokenSpan {
        data: tokens.as_ptr(),
        length: 1,
    };
    let mut out = KestrelModelBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_detokenize(handle, &detok, &mut out) },
        KESTREL_ERR_BUFFER_TOO_SMALL
    );
    assert_eq!(out.length, 5);
    detok.flags = 2;
    assert_eq!(
        unsafe { protocol_detokenize(handle, &detok, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    detok.flags = 0;
    detok.tokens = KestrelModelTokenSpan {
        data: std::ptr::null(),
        length: 1,
    };
    assert_eq!(
        unsafe { protocol_detokenize(handle, &detok, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { protocol_detokenize(null_mut(), &empty_model_detokenize_args(), &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn protocol_chat_render_retries_buffers_and_returns_metadata_and_budget() {
    let dir = thinking_qwen4_dir();
    let tokenizer = TokenizerWrapper::load(dir.path()).expect("load expected tokenizer");
    let expected_tokens = tokenizer.encode(OPEN_PROMPT).expect("encode open prompt");
    let open = OpenProtocol::new(dir);
    let handle = open.handle();
    let request = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "thinking_token_budget": 64
    }))
    .expect("serialize chat request");
    let rendered = chat_render_call(handle, &request);
    assert_eq!(rendered.status, KESTREL_OK, "error: {}", rendered.error);
    assert_eq!(rendered.tokens, expected_tokens);
    assert_eq!(rendered.output.flags & 1, 1);
    assert_eq!(rendered.output.thinking_budget_max, 64);
    assert_eq!(rendered.output.thinking_close_token_id, THINK_CLOSE_ID);
    let metadata: ChatRenderMetadata =
        serde_json::from_slice(&rendered.metadata).expect("metadata JSON");
    assert_eq!(metadata.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(metadata.stop_strings.is_empty());
    assert_eq!(rendered.error, "");

    let conflict = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "chat_template_kwargs": {
            "enable_thinking": true,
            "reasoning_effort": "off"
        }
    }))
    .expect("serialize conflicting request");
    let rejected = chat_render_call(handle, &conflict);
    assert_eq!(rejected.status, KESTREL_ERR_INVALID_ARG);
    assert!(rejected.error.contains("conflicting"), "{}", rejected.error);
    assert!(rejected.tokens.is_empty());

    let malformed = chat_render_call(handle, b"{not json");
    assert_eq!(malformed.status, KESTREL_ERR_INVALID_ARG);
    assert!(
        malformed.error.contains("request_json"),
        "{}",
        malformed.error
    );

    let not_object = chat_render_call(handle, b"[]");
    assert_eq!(not_object.status, KESTREL_ERR_INVALID_ARG);
    assert!(
        not_object.error.contains("JSON object"),
        "{}",
        not_object.error
    );

    let empty = chat_render_call(handle, &[]);
    assert_eq!(empty.status, KESTREL_ERR_INVALID_ARG);
    assert!(empty.error.contains("JSON object"), "{}", empty.error);

    let args = empty_model_chat_args();
    let mut output = empty_model_chat_output();
    let mut error_buf = vec![0u8; 128];
    output.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_chat_render(handle, &args, &mut output) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(output.error_text.length > 0);

    let mut bad_flags = empty_model_chat_args();
    bad_flags.flags = 1;
    let mut output = empty_model_chat_output();
    output.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_chat_render(handle, &bad_flags, &mut output) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut small_output = empty_model_chat_output();
    small_output.struct_size = 32;
    assert_eq!(
        unsafe { protocol_chat_render(handle, &bad_flags, &mut small_output) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { protocol_chat_render(null_mut(), &bad_flags, &mut output) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn protocol_chat_render_validates_media_descriptors_and_rejects_unsupported_media() {
    let open = OpenProtocol::new(thinking_qwen4_dir());
    let handle = open.handle();
    let request = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "Hi"}]
    }))
    .expect("serialize chat request");
    let media = [KestrelModelMediaInfo {
        struct_size: size_of::<KestrelModelMediaInfo>() as u32,
        flags: 0,
        media_index: 0,
        kind: 0,
        width: 4,
        height: 4,
        frame_count: 1,
        reserved0: 0,
        content_hash: 7,
        reserved1: 0,
    }];
    let mut args = empty_model_chat_args();
    args.request_json = KestrelModelBytes {
        data: request.as_ptr(),
        length: request.len() as u64,
    };
    args.media = media.as_ptr();
    args.media_count = 1;
    let mut error_buf = vec![0u8; 256];
    let mut output = empty_model_chat_output();
    output.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_chat_render(handle, &args, &mut output) },
        KESTREL_ERR_UNSUPPORTED
    );
    assert!(output.error_text.length > 0);

    let bad_media = [KestrelModelMediaInfo {
        struct_size: 8,
        ..media[0]
    }];
    args.media = bad_media.as_ptr();
    assert_eq!(
        unsafe { protocol_chat_render(handle, &args, &mut output) },
        KESTREL_ERR_INVALID_ARG
    );
    args.media = std::ptr::null();
    assert_eq!(
        unsafe { protocol_chat_render(handle, &args, &mut output) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn protocol_output_parser_create_validates_options_and_errors() {
    let open = OpenProtocol::new(thinking_qwen4_dir());
    let handle = open.handle();
    let mut parser: *mut KestrelModelOutputParser = std::ptr::dangling_mut();
    let mut error_buf = vec![0u8; 256];
    let mut error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };

    assert_eq!(
        unsafe {
            protocol_output_parser_create(handle, std::ptr::null(), &mut parser, &mut error_text)
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());

    let mut parser: *mut KestrelModelOutputParser = std::ptr::dangling_mut();
    assert_eq!(
        unsafe {
            protocol_output_parser_create(
                null_mut(),
                &empty_model_parser_args(),
                &mut parser,
                &mut error_text,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());

    assert_eq!(
        unsafe {
            protocol_output_parser_create(
                handle,
                &empty_model_parser_args(),
                null_mut(),
                &mut error_text,
            )
        },
        KESTREL_ERR_INVALID_ARG
    );

    let mut parser: *mut KestrelModelOutputParser = null_mut();
    let mut small_args = empty_model_parser_args();
    small_args.struct_size = 31;
    assert_eq!(
        unsafe { protocol_output_parser_create(handle, &small_args, &mut parser, &mut error_text) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());

    let mut args = empty_model_parser_args();
    args.flags = 1;
    assert_eq!(
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());

    args.flags = 0;
    let bad = b"{not json";
    args.options_json = KestrelModelBytes {
        data: bad.as_ptr(),
        length: bad.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());
    assert!(error_text.length > 0);

    let missing_mode = b"{\"mode\":\"bogus\"}";
    args.options_json = KestrelModelBytes {
        data: missing_mode.as_ptr(),
        length: missing_mode.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());

    let mut request = serde_json::Map::new();
    request.insert("tools".to_string(), json!("bad"));
    let bad_tools = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: Some(request),
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
    };
    let options_bytes = parser_options_json(&bad_tools);
    args.options_json = KestrelModelBytes {
        data: options_bytes.as_ptr(),
        length: options_bytes.len() as u64,
    };
    let mut error_buf = vec![0u8; 256];
    let mut error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());
    let message = String::from_utf8_lossy(
        &error_buf[..usize::try_from(error_text.length)
            .unwrap_or(0)
            .min(error_buf.len())],
    );
    assert!(message.contains("tools must be an array"), "{message}");

    let valid = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let parser = create_parser(handle, &valid);
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);
    assert_eq!(
        unsafe { output_parser_destroy(null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
}
