// SPDX-License-Identifier: Apache-2.0

use std::mem::size_of;
use std::ptr::null_mut;

use kestrel_chat::tokenizer::test_fixture::TestModelDir;
use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_OK, KestrelModelBuffer, KestrelModelBytes,
    KestrelModelChatArgs, KestrelModelChatOutput, KestrelModelMediaInfo, KestrelModelProtocol,
    KestrelModelTokenBuffer, empty_model_chat_args, empty_model_chat_output,
};
use kestrel_model_protocol::ChatRenderMetadata;
use serde_json::{Value, json};

use super::super::protocol_chat_render;
use super::support::OpenProtocol;

const PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const START_ID: u32 = 10;
const END_ID: u32 = 11;
const PAD_ID: u32 = 12;

fn tokenizer_json() -> Value {
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 5, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 10, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 11, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 12, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 13, "content": "<|video_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {
                "<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3,
                "<think>": 4, "</think>": 5, "\n\n": 6, "plan": 7, "answer": 8,
                "user": 9, "<|vision_start|>": 10, "<|vision_end|>": 11,
                "<|image_pad|>": 12, "<|video_pad|>": 13, "hello": 14,
                "assistant": 15, "system": 16, "world": 17
            },
            "unk_token": "<unk>"
        }
    })
}

fn media_dir() -> TestModelDir {
    let dir = TestModelDir::empty();
    dir.write_json("tokenizer.json", &tokenizer_json());
    dir.write_json(
        "config.json",
        &json!({
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "eos_token_id": 2,
            "vision_start_token_id": START_ID,
            "vision_end_token_id": END_ID,
            "image_token_id": PAD_ID,
            "video_token_id": 13,
            "vision_config": {
                "depth": 2,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "hidden_act": "gelu_pytorch_tanh",
                "in_channels": 3,
                "num_position_embeddings": 16,
                "out_hidden_size": 32,
                "patch_size": 2,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "deepstack_visual_indexes": []
            }
        }),
    );
    dir
}

fn media_info(media_index: u32, width: u32, height: u32) -> KestrelModelMediaInfo {
    KestrelModelMediaInfo {
        struct_size: size_of::<KestrelModelMediaInfo>() as u32,
        flags: 0,
        media_index,
        kind: 0,
        width,
        height,
        frame_count: 1,
        reserved0: 0,
        content_hash: 0,
        reserved1: 0,
    }
}

fn chat_render_media_call(
    handle: *mut KestrelModelProtocol,
    request: &[u8],
    media: &[KestrelModelMediaInfo],
) -> (kestrel_model_abi::KestrelStatus, Vec<u32>, Vec<u8>, String) {
    let mut args: KestrelModelChatArgs = empty_model_chat_args();
    args.request_json = KestrelModelBytes {
        data: request.as_ptr(),
        length: request.len() as u64,
    };
    args.media = media.as_ptr();
    args.media_count = media.len() as u32;
    let mut tokens: Vec<u32> = Vec::new();
    let mut metadata: Vec<u8> = Vec::new();
    let mut error_buf = vec![0u8; 512];
    for _ in 0..16 {
        let mut output: KestrelModelChatOutput = empty_model_chat_output();
        output.tokens = KestrelModelTokenBuffer {
            data: if tokens.is_empty() {
                null_mut()
            } else {
                tokens.as_mut_ptr()
            },
            capacity: tokens.len() as u64,
            length: 0,
        };
        output.metadata_json = KestrelModelBuffer {
            data: if metadata.is_empty() {
                null_mut()
            } else {
                metadata.as_mut_ptr()
            },
            capacity: metadata.len() as u64,
            length: 0,
        };
        output.error_text = KestrelModelBuffer {
            data: error_buf.as_mut_ptr(),
            capacity: error_buf.len() as u64,
            length: 0,
        };
        let status = unsafe { protocol_chat_render(handle, &args, &mut output) };
        if status == KESTREL_ERR_BUFFER_TOO_SMALL {
            let token_len = usize::try_from(output.tokens.length).expect("token len");
            let meta_len = usize::try_from(output.metadata_json.length).expect("meta len");
            if tokens.len() < token_len {
                tokens.resize(token_len, 0);
            } else if token_len == tokens.len() {
                tokens.push(0);
            }
            if metadata.len() < meta_len {
                metadata.resize(meta_len, 0);
            } else if meta_len == metadata.len() {
                metadata.push(0);
            }
            continue;
        }
        if status == KESTREL_OK {
            let token_len = usize::try_from(output.tokens.length).expect("token len");
            let meta_len = usize::try_from(output.metadata_json.length).expect("meta len");
            tokens.truncate(token_len);
            metadata.truncate(meta_len);
        }
        let error_len = usize::try_from(output.error_text.length)
            .unwrap_or(0)
            .min(error_buf.len());
        let error = String::from_utf8_lossy(&error_buf[..error_len])
            .trim_matches('\0')
            .to_string();
        return (status, tokens, metadata, error);
    }
    panic!("chat_render media buffers did not fit");
}

#[test]
fn abi_protocol_chat_render_carries_media_plans_and_validates_malformed_media() {
    let dir = media_dir();
    let open = OpenProtocol::new(dir);
    let request = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "text", "text": PLACEHOLDER},
                {"type": "text", "text": PLACEHOLDER},
                {"type": "text", "text": "world"}
            ]
        }],
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let request_bytes = serde_json::to_vec(&request).expect("serialize request");
    let media = [media_info(0, 4, 4), media_info(1, 8, 4)];
    let (status, tokens, metadata_bytes, error) =
        chat_render_media_call(open.handle(), &request_bytes, &media);
    assert_eq!(status, KESTREL_OK, "error: {error}");
    let metadata: ChatRenderMetadata =
        serde_json::from_slice(&metadata_bytes).expect("metadata JSON");
    assert_eq!(metadata.media.len(), 2);
    assert_eq!(metadata.media[0].token_count, 64);
    assert_eq!(metadata.media[1].token_count, 72);
    assert_eq!(metadata.media[1].grid_h, 6);
    assert_eq!(metadata.media[1].grid_w, 12);
    for plan in &metadata.media {
        let offset = plan.token_offset as usize;
        let count = plan.token_count as usize;
        assert_eq!(tokens[offset - 1], START_ID);
        assert!(
            tokens[offset..offset + count]
                .iter()
                .all(|&id| id == PAD_ID)
        );
        assert_eq!(tokens[offset + count], END_ID);
        assert_eq!(plan.visual_token_positions.len(), count);
        assert_eq!(plan.visual_token_positions[0] as usize, offset);
    }

    // Malformed media descriptor fails closed with INVALID_ARG and error text.
    let mut bad = media_info(0, 0, 4);
    bad.width = 0;
    let (status, tokens, _, error) = chat_render_media_call(open.handle(), &request_bytes, &[bad]);
    assert_eq!(status, kestrel_model_abi::KESTREL_ERR_INVALID_ARG);
    assert!(tokens.is_empty());
    assert!(error.contains("width"), "{error}");
}
