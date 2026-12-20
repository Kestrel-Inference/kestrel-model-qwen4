// SPDX-License-Identifier: Apache-2.0

use std::fs;

use kestrel_chat::tokenizer::test_fixture::TestModelDir;
use kestrel_model_protocol::{ChatMediaInfo, ModelProtocol};
use serde_json::{Value, json};

use super::Qwen4Protocol;

const VISION_START_ID: u32 = 10;
const VISION_END_ID: u32 = 11;
const IMAGE_PAD_ID: u32 = 12;
const VIDEO_PAD_ID: u32 = 13;
const PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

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
                "<unk>": 0,
                "<|im_start|>": 1,
                "<|im_end|>": 2,
                "<|endoftext|>": 3,
                "<think>": 4,
                "</think>": 5,
                "\n\n": 6,
                "plan": 7,
                "answer": 8,
                "user": 9,
                "<|vision_start|>": 10,
                "<|vision_end|>": 11,
                "<|image_pad|>": 12,
                "<|video_pad|>": 13,
                "hello": 14,
                "assistant": 15,
                "system": 16,
                "world": 17
            },
            "unk_token": "<unk>"
        }
    })
}

fn config_value(vision_start: u32, vision_end: u32, image: u32, video: u32) -> Value {
    json!({
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "eos_token_id": 2,
        "vision_start_token_id": vision_start,
        "vision_end_token_id": vision_end,
        "image_token_id": image,
        "video_token_id": video,
        "text_config": {
            "model_type": "qwen4_exp_text",
            "eos_token_id": 2,
            "rope_parameters": {
                "mrope_section": [3, 3, 2],
                "mrope_interleaved": true,
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 1.0
            }
        },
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
    })
}

fn media_dir() -> TestModelDir {
    let dir = TestModelDir::empty();
    dir.write_json("tokenizer.json", &tokenizer_json());
    dir.write_json(
        "config.json",
        &config_value(VISION_START_ID, VISION_END_ID, IMAGE_PAD_ID, VIDEO_PAD_ID),
    );
    dir
}

fn protocol() -> (TestModelDir, Qwen4Protocol) {
    let dir = media_dir();
    let protocol = Qwen4Protocol::new(dir.path()).expect("load protocol");
    (dir, protocol)
}

fn media_info(media_index: u32, width: u32, height: u32) -> ChatMediaInfo {
    ChatMediaInfo {
        media_index,
        kind: 0,
        width,
        height,
        frame_count: 1,
        content_hash: 0,
    }
}

fn media_request(placeholders: usize) -> Value {
    let mut content = vec![json!({"type": "text", "text": "hello"})];
    for _ in 0..placeholders {
        content.push(json!({"type": "text", "text": PLACEHOLDER}));
    }
    content.push(json!({"type": "text", "text": "world"}));
    json!({
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": {"enable_thinking": false}
    })
}

#[test]
fn media_expansion_plans_multi_image_wrappers_and_order() {
    let (_dir, protocol) = protocol();
    let request = media_request(2);
    let request_map = request.as_object().expect("request object");
    let media = [media_info(0, 4, 4), media_info(1, 8, 4)];
    let rendered = protocol
        .chat_render_with_media(request_map, &media)
        .expect("render media");
    assert_eq!(rendered.media.len(), 2);
    let first = &rendered.media[0];
    let second = &rendered.media[1];
    assert_eq!(first.token_count, 64);
    assert_eq!((first.grid_t, first.grid_h, first.grid_w), (1, 8, 8));
    assert_eq!(
        first.token_count,
        first.grid_t * first.grid_h * first.grid_w
    );
    assert_eq!(second.token_count, 72);
    assert_eq!((second.grid_t, second.grid_h, second.grid_w), (1, 6, 12));
    assert_eq!(
        second.token_count,
        second.grid_t * second.grid_h * second.grid_w
    );
    assert!(first.token_offset < second.token_offset);
    assert!(first.token_offset + first.token_count <= second.token_offset);
    for plan in &rendered.media {
        let offset = plan.token_offset as usize;
        let count = plan.token_count as usize;
        assert!(offset > 0);
        assert_eq!(rendered.tokens[offset - 1], VISION_START_ID);
        assert!(
            rendered.tokens[offset..offset + count]
                .iter()
                .all(|&token| token == IMAGE_PAD_ID)
        );
        assert_eq!(rendered.tokens[offset + count], VISION_END_ID);
        let expected_positions: Vec<u32> =
            (plan.token_offset..plan.token_offset + plan.token_count).collect();
        assert_eq!(plan.visual_token_positions, expected_positions);
    }
    // Each placeholder expands to exactly one wrapper pair around its pads.
    let start_count = rendered
        .tokens
        .iter()
        .filter(|&&token| token == VISION_START_ID)
        .count();
    let end_count = rendered
        .tokens
        .iter()
        .filter(|&&token| token == VISION_END_ID)
        .count();
    assert_eq!(start_count, 2);
    assert_eq!(end_count, 2);
    assert_eq!(
        rendered
            .tokens
            .iter()
            .filter(|&&token| token == IMAGE_PAD_ID)
            .count(),
        64 + 72
    );
}

#[test]
fn text_only_render_is_byte_identical_and_empty_media_delegates() {
    let (_dir, protocol) = protocol();
    let request = media_request(0);
    let request_map = request.as_object().expect("request object");
    let text_only = protocol.chat_render(request_map).expect("text chat_render");
    let with_empty_media = protocol
        .chat_render_with_media(request_map, &[])
        .expect("empty media");
    assert_eq!(text_only, with_empty_media);
    assert!(text_only.media.is_empty());
}

#[test]
fn media_expansion_rejects_unsupported_and_mismatched_requests() {
    let (_dir, protocol) = protocol();
    let request = media_request(1);
    let request_map = request.as_object().expect("request object");

    let mut video = media_info(0, 4, 4);
    video.kind = 1;
    let error = protocol
        .chat_render_with_media(request_map, &[video])
        .expect_err("video must fail");
    assert!(
        error.message.contains("image media only"),
        "{}",
        error.message
    );

    let mut multi_frame = media_info(0, 4, 4);
    multi_frame.frame_count = 2;
    let error = protocol
        .chat_render_with_media(request_map, &[multi_frame])
        .expect_err("multi-frame must fail");
    assert!(error.message.contains("single-frame"), "{}", error.message);

    let error = protocol
        .chat_render_with_media(request_map, &[media_info(0, 4, 4), media_info(1, 4, 4)])
        .expect_err("too many media items");
    assert!(error.message.contains("placeholder"), "{}", error.message);

    let no_placeholder = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let error = protocol
        .chat_render_with_media(
            no_placeholder.as_object().expect("object"),
            &[media_info(0, 4, 4)],
        )
        .expect_err("missing placeholder");
    assert!(error.message.contains("placeholder"), "{}", error.message);

    let error = protocol
        .chat_render_with_media(request_map, &[media_info(0, 4, 4), media_info(0, 4, 4)])
        .expect_err("duplicate media index");
    assert!(error.message.contains("duplicate"), "{}", error.message);
}

#[test]
fn media_expansion_verifies_tokenizer_special_ids() {
    let dir = TestModelDir::empty();
    dir.write_json("tokenizer.json", &tokenizer_json());
    dir.write_json(
        "config.json",
        &config_value(
            VISION_START_ID + 100,
            VISION_END_ID,
            IMAGE_PAD_ID,
            VIDEO_PAD_ID,
        ),
    );
    let protocol = Qwen4Protocol::new(dir.path()).expect("load protocol");
    let request = media_request(1);
    let error = protocol
        .chat_render_with_media(request.as_object().expect("object"), &[media_info(0, 4, 4)])
        .expect_err("mismatched special token id must fail");
    assert!(
        error.message.contains("does not match config id"),
        "{}",
        error.message
    );
}

#[test]
fn model_info_vision_capability_is_dynamic_on_checkpoint_weights() {
    let dir = media_dir();
    let protocol = Qwen4Protocol::new(dir.path()).expect("load protocol");
    let info = protocol.info().expect("info");
    assert!(!info.capabilities.iter().any(|cap| cap == "vision"));

    let with_weights = media_dir();
    let index = json!({
        "metadata": {},
        "weight_map": {
            "model.visual.patch_embed.proj.weight": "model-00001-of-00001.safetensors",
            "model.language_model.embed_tokens.weight": "model-00001-of-00001.safetensors"
        }
    });
    fs::write(
        with_weights.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&index).expect("serialize index"),
    )
    .expect("write index");
    let protocol = Qwen4Protocol::new(with_weights.path()).expect("load protocol");
    let info = protocol.info().expect("info");
    assert!(info.capabilities.iter().any(|cap| cap == "vision"));
}

#[test]
fn media_expansion_requires_vision_config() {
    let dir = TestModelDir::empty();
    dir.write_json("tokenizer.json", &tokenizer_json());
    let mut config = config_value(VISION_START_ID, VISION_END_ID, IMAGE_PAD_ID, VIDEO_PAD_ID);
    config
        .as_object_mut()
        .expect("object")
        .remove("vision_config");
    dir.write_json("config.json", &config);
    let protocol = Qwen4Protocol::new(dir.path()).expect("load protocol");
    let request = media_request(1);
    let error = protocol
        .chat_render_with_media(request.as_object().expect("object"), &[media_info(0, 4, 4)])
        .expect_err("missing vision_config must fail closed");
    assert!(error.message.contains("vision_config"), "{}", error.message);
}
