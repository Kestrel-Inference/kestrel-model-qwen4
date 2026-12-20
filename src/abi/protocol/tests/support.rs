// SPDX-License-Identifier: Apache-2.0

use std::ffi::CString;
use std::ptr::null_mut;

use kestrel_chat::tokenizer::test_fixture::TestModelDir;
use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_OK, KestrelModelBuffer, KestrelModelBytes,
    KestrelModelChatOutput, KestrelModelOutputParser, KestrelModelProtocol,
    KestrelModelTokenBuffer, KestrelModelTokenSpan, KestrelStatus, empty_model_chat_args,
    empty_model_chat_output, empty_model_detokenize_args, empty_model_parser_args,
    empty_model_parser_output, empty_model_parser_push_args, empty_model_protocol_create_args,
    empty_model_token_buffer, empty_model_tokenize_args,
};
use kestrel_model_protocol::{OutputEvent, OutputParserOptions};

use crate::abi::protocol::{
    output_parser_push, protocol_chat_render, protocol_create, protocol_destroy,
    protocol_detokenize, protocol_model_info, protocol_output_parser_create, protocol_tokenize,
};

pub(super) const OPEN_PROMPT: &str =
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n";

pub(super) struct OpenProtocol {
    _dir: TestModelDir,
    _model_dir: CString,
    handle: *mut KestrelModelProtocol,
}

impl OpenProtocol {
    pub(super) fn new(dir: TestModelDir) -> Self {
        let model_dir =
            CString::new(dir.path().to_str().expect("utf8 test path")).expect("path without NUL");
        let mut args = empty_model_protocol_create_args();
        args.model_dir = model_dir.as_ptr();
        let mut handle: *mut KestrelModelProtocol = null_mut();
        let status = unsafe { protocol_create(null_mut(), &args, &mut handle) };
        assert_eq!(status, KESTREL_OK, "protocol_create failed: {status}");
        assert!(!handle.is_null());
        Self {
            _dir: dir,
            _model_dir: model_dir,
            handle,
        }
    }

    pub(super) fn handle(&self) -> *mut KestrelModelProtocol {
        self.handle
    }
}

impl Drop for OpenProtocol {
    fn drop(&mut self) {
        let status = unsafe { protocol_destroy(self.handle) };
        assert_eq!(status, KESTREL_OK);
    }
}

pub(super) fn grow_vec<T: Clone + Default>(data: &mut Vec<T>, required: u64) {
    let required = usize::try_from(required).expect("required length");
    let next = if required > data.len() {
        required
    } else {
        data.len().saturating_add(1)
    };
    data.resize(next, T::default());
}

pub(super) fn model_info_bytes(handle: *mut KestrelModelProtocol) -> Vec<u8> {
    let mut out = KestrelModelBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    let status = unsafe { protocol_model_info(handle, &mut out) };
    assert_eq!(status, KESTREL_ERR_BUFFER_TOO_SMALL);
    assert!(out.length > 0);
    let mut data = vec![0u8; usize::try_from(out.length).expect("required length")];
    let mut out = KestrelModelBuffer {
        data: data.as_mut_ptr(),
        capacity: data.len() as u64,
        length: 0,
    };
    assert_eq!(unsafe { protocol_model_info(handle, &mut out) }, KESTREL_OK);
    data.truncate(usize::try_from(out.length).expect("returned length"));
    data
}

pub(super) fn tokenize_ids(
    handle: *mut KestrelModelProtocol,
    text: &str,
    add_special: bool,
) -> Vec<u32> {
    let mut args = empty_model_tokenize_args();
    if add_special {
        args.flags = 1;
    }
    args.text = KestrelModelBytes {
        data: text.as_ptr(),
        length: text.len() as u64,
    };
    let mut out = empty_model_token_buffer();
    let status = unsafe { protocol_tokenize(handle, &args, &mut out) };
    assert_eq!(status, KESTREL_ERR_BUFFER_TOO_SMALL);
    let mut data = vec![0u32; usize::try_from(out.length).expect("required length")];
    let mut out = KestrelModelTokenBuffer {
        data: data.as_mut_ptr(),
        capacity: data.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut out) },
        KESTREL_OK
    );
    data.truncate(usize::try_from(out.length).expect("returned length"));
    data
}

pub(super) fn detokenize_text(
    handle: *mut KestrelModelProtocol,
    tokens: &[u32],
    skip_special: bool,
) -> String {
    let mut args = empty_model_detokenize_args();
    if skip_special {
        args.flags = 1;
    }
    args.tokens = KestrelModelTokenSpan {
        data: if tokens.is_empty() {
            std::ptr::null()
        } else {
            tokens.as_ptr()
        },
        length: tokens.len() as u64,
    };
    let mut out = KestrelModelBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    let status = unsafe { protocol_detokenize(handle, &args, &mut out) };
    assert_eq!(status, KESTREL_ERR_BUFFER_TOO_SMALL);
    let mut data = vec![0u8; usize::try_from(out.length).expect("required length")];
    let mut out = KestrelModelBuffer {
        data: data.as_mut_ptr(),
        capacity: data.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_detokenize(handle, &args, &mut out) },
        KESTREL_OK
    );
    data.truncate(usize::try_from(out.length).expect("returned length"));
    String::from_utf8(data).expect("utf8 output")
}

pub(super) struct ChatRenderCall {
    pub(super) status: KestrelStatus,
    pub(super) tokens: Vec<u32>,
    pub(super) metadata: Vec<u8>,
    pub(super) output: KestrelModelChatOutput,
    pub(super) error: String,
}

pub(super) fn chat_render_call(
    handle: *mut KestrelModelProtocol,
    request: &[u8],
) -> ChatRenderCall {
    let mut args = empty_model_chat_args();
    args.request_json = KestrelModelBytes {
        data: if request.is_empty() {
            std::ptr::null()
        } else {
            request.as_ptr()
        },
        length: request.len() as u64,
    };
    let mut token_data: Vec<u32> = Vec::new();
    let mut metadata_data: Vec<u8> = Vec::new();
    let mut error_buf = vec![0u8; 512];
    let mut attempts = 0;
    loop {
        attempts += 1;
        assert!(attempts <= 16, "chat_render buffers did not fit");
        let mut output = empty_model_chat_output();
        output.tokens = KestrelModelTokenBuffer {
            data: if token_data.is_empty() {
                null_mut()
            } else {
                token_data.as_mut_ptr()
            },
            capacity: token_data.len() as u64,
            length: 0,
        };
        output.metadata_json = KestrelModelBuffer {
            data: if metadata_data.is_empty() {
                null_mut()
            } else {
                metadata_data.as_mut_ptr()
            },
            capacity: metadata_data.len() as u64,
            length: 0,
        };
        output.error_text = KestrelModelBuffer {
            data: error_buf.as_mut_ptr(),
            capacity: error_buf.len() as u64,
            length: 0,
        };
        let status = unsafe { protocol_chat_render(handle, &args, &mut output) };
        if status == KESTREL_ERR_BUFFER_TOO_SMALL {
            if attempts == 1 {
                assert!(output.tokens.data.is_null());
                assert!(output.metadata_json.data.is_null());
            }
            grow_vec(&mut token_data, output.tokens.length);
            grow_vec(&mut metadata_data, output.metadata_json.length);
            continue;
        }
        if status == KESTREL_OK {
            token_data.truncate(usize::try_from(output.tokens.length).expect("token length"));
            metadata_data
                .truncate(usize::try_from(output.metadata_json.length).expect("meta length"));
        }
        let error_len = usize::try_from(output.error_text.length).unwrap_or(0);
        let error_len = error_len.min(error_buf.len());
        let error = String::from_utf8_lossy(&error_buf[..error_len])
            .trim_matches('\0')
            .to_string();
        return ChatRenderCall {
            status,
            tokens: token_data,
            metadata: metadata_data,
            output,
            error,
        };
    }
}

pub(super) fn parser_options_json(options: &OutputParserOptions) -> Vec<u8> {
    serde_json::to_vec(options).expect("serialize parser options")
}

pub(super) fn create_parser(
    handle: *mut KestrelModelProtocol,
    options: &OutputParserOptions,
) -> *mut KestrelModelOutputParser {
    let options_bytes = parser_options_json(options);
    let mut args = empty_model_parser_args();
    args.options_json = KestrelModelBytes {
        data: options_bytes.as_ptr(),
        length: options_bytes.len() as u64,
    };
    let mut error_buf = vec![0u8; 512];
    let mut error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    let mut parser: *mut KestrelModelOutputParser = null_mut();
    let status =
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) };
    assert_eq!(
        status,
        KESTREL_OK,
        "parser_create failed: {}",
        String::from_utf8_lossy(&error_buf[..usize::try_from(error_text.length).unwrap_or(0)])
    );
    assert!(!parser.is_null());
    parser
}

pub(super) struct PushResult {
    pub(super) status: KestrelStatus,
    pub(super) flags: u32,
    pub(super) events: Vec<OutputEvent>,
    pub(super) error: String,
}

pub(super) fn push_parser(
    parser: *mut KestrelModelOutputParser,
    tokens: &[u32],
    final_flush: bool,
) -> PushResult {
    let mut args = empty_model_parser_push_args();
    if final_flush {
        args.flags = 1;
    }
    args.tokens = KestrelModelTokenSpan {
        data: if tokens.is_empty() {
            std::ptr::null()
        } else {
            tokens.as_ptr()
        },
        length: tokens.len() as u64,
    };
    let mut events_data: Vec<u8> = Vec::new();
    let mut error_buf = vec![0u8; 512];
    let mut attempts = 0;
    loop {
        attempts += 1;
        assert!(attempts <= 16, "parser push buffers did not fit");
        let mut out = empty_model_parser_output();
        out.events_json = KestrelModelBuffer {
            data: if events_data.is_empty() {
                null_mut()
            } else {
                events_data.as_mut_ptr()
            },
            capacity: events_data.len() as u64,
            length: 0,
        };
        out.error_text = KestrelModelBuffer {
            data: error_buf.as_mut_ptr(),
            capacity: error_buf.len() as u64,
            length: 0,
        };
        let status = unsafe { output_parser_push(parser, &args, &mut out) };
        if status == KESTREL_ERR_BUFFER_TOO_SMALL {
            grow_vec(&mut events_data, out.events_json.length);
            continue;
        }
        let error_len = usize::try_from(out.error_text.length).unwrap_or(0);
        let error_len = error_len.min(error_buf.len());
        let error = String::from_utf8_lossy(&error_buf[..error_len])
            .trim_matches('\0')
            .to_string();
        let events = if status == KESTREL_OK {
            events_data.truncate(usize::try_from(out.events_json.length).expect("events length"));
            serde_json::from_slice(&events_data).expect("valid events JSON")
        } else {
            Vec::new()
        };
        return PushResult {
            status,
            flags: out.flags,
            events,
            error,
        };
    }
}
