// SPDX-License-Identifier: Apache-2.0

//! Qwen4 chat media expansion: replaces each image placeholder with
//! `[vision_start] + image_pad * N + [vision_end]` and returns ordered plans.

use kestrel_chat::chat_template::RenderedChatPrompt;
use kestrel_chat::encode::EncodeSegment;
use kestrel_chat::tokenizer::TokenizerWrapper;
use kestrel_model_protocol::{
    ChatMediaInfo, ChatMediaPlan, ProtocolError, validate_chat_media_info,
    validate_chat_media_plans,
};

use crate::qwen4::{
    IMAGE_PAD_TOKEN, Qwen4VisionConfig, Qwen4VisionSpecialTokens, VISION_END_TOKEN,
    VISION_MEDIA_PLACEHOLDER, VISION_START_TOKEN,
};

#[derive(Debug, Clone, Copy)]
struct MediaTokenIds {
    vision_start: u32,
    vision_end: u32,
    image_pad: u32,
}

fn verify_media_ids(
    tokenizer: &TokenizerWrapper,
    config_tokens: &Qwen4VisionSpecialTokens,
) -> Result<MediaTokenIds, ProtocolError> {
    let require = |token: &str, expected: u32| -> Result<u32, ProtocolError> {
        let id = tokenizer.token_id(token).ok_or_else(|| {
            ProtocolError::invalid_argument(format!(
                "tokenizer lacks special token {token} required for image media"
            ))
        })?;
        if id != expected {
            return Err(ProtocolError::invalid_argument(format!(
                "tokenizer special token {token} id {id} does not match config id {expected}"
            )));
        }
        Ok(id)
    };
    Ok(MediaTokenIds {
        vision_start: require(VISION_START_TOKEN, config_tokens.vision_start_token_id)?,
        vision_end: require(VISION_END_TOKEN, config_tokens.vision_end_token_id)?,
        image_pad: require(IMAGE_PAD_TOKEN, config_tokens.image_token_id)?,
    })
}

fn validate_media_infos(media: &[ChatMediaInfo]) -> Result<(), ProtocolError> {
    validate_chat_media_info(media)?;
    for info in media {
        if info.kind != 0 {
            return Err(ProtocolError::unsupported(format!(
                "media {} has kind {}; Qwen4 vision supports image media only (kind 0)",
                info.media_index, info.kind
            )));
        }
        if info.frame_count != 1 {
            return Err(ProtocolError::unsupported(format!(
                "media {} has frame_count {}; Qwen4 vision supports single-frame images only",
                info.media_index, info.frame_count
            )));
        }
        if info.width == 0 || info.height == 0 {
            return Err(ProtocolError::invalid_argument(format!(
                "media {} width and height must be positive",
                info.media_index
            )));
        }
    }
    Ok(())
}

fn emit_media_item(
    tokens: &mut Vec<u32>,
    plans: &mut Vec<ChatMediaPlan>,
    cursor: &mut usize,
    media: &[ChatMediaInfo],
    vision: &Qwen4VisionConfig,
    ids: MediaTokenIds,
) -> Result<(), ProtocolError> {
    let info = media.get(*cursor).ok_or_else(|| {
        ProtocolError::invalid_argument(format!(
            "chat template has more image placeholders than {} media descriptor(s)",
            media.len()
        ))
    })?;
    let grid = vision.plan_grid(info.width, info.height).map_err(|error| {
        ProtocolError::invalid_argument(format!(
            "media {} grid plan failed: {error}",
            info.media_index
        ))
    })?;
    let token_count = grid.merged_h.checked_mul(grid.merged_w).ok_or_else(|| {
        ProtocolError::invalid_argument("media token count overflows".to_string())
    })?;
    let token_count_u32 = u32::try_from(token_count).map_err(|_| {
        ProtocolError::invalid_argument("media token count exceeds u32".to_string())
    })?;
    let grid_h = u32::try_from(grid.merged_h).map_err(|_| {
        ProtocolError::invalid_argument("media grid height exceeds u32".to_string())
    })?;
    let grid_w = u32::try_from(grid.merged_w)
        .map_err(|_| ProtocolError::invalid_argument("media grid width exceeds u32".to_string()))?;
    let grid_t = 1u32;
    if grid_t
        .checked_mul(grid_h)
        .and_then(|value| value.checked_mul(grid_w))
        != Some(token_count_u32)
    {
        return Err(ProtocolError::invalid_argument(format!(
            "media {} grid product does not match token count {token_count_u32}",
            info.media_index
        )));
    }
    tokens.push(ids.vision_start);
    let token_offset = u32::try_from(tokens.len()).map_err(|_| {
        ProtocolError::invalid_argument(
            "chat prompt token count exceeds u32 for media plan".to_string(),
        )
    })?;
    let pad_start = tokens.len();
    let pad_end = pad_start.checked_add(token_count).ok_or_else(|| {
        ProtocolError::invalid_argument("expanded media token count overflows".to_string())
    })?;
    tokens.resize(pad_end, ids.image_pad);
    let visual_token_positions: Vec<u32> = (token_offset..token_offset + token_count_u32).collect();
    tokens.push(ids.vision_end);
    if visual_token_positions.len() != token_count {
        return Err(ProtocolError::invalid_argument(
            "expanded media visual token count mismatch".to_string(),
        ));
    }
    plans.push(ChatMediaPlan {
        media_index: info.media_index,
        kind: info.kind,
        token_offset,
        token_count: token_count_u32,
        grid_t,
        grid_h,
        grid_w,
        visual_token_positions,
    });
    *cursor += 1;
    Ok(())
}

/// Expands a rendered chat prompt's image placeholders into real vision token
/// spans and returns the prompt tokens plus ordered media plans.
pub(super) fn expand_media_tokens(
    tokenizer: &TokenizerWrapper,
    rendered: &RenderedChatPrompt,
    vision: &Qwen4VisionConfig,
    config_tokens: &Qwen4VisionSpecialTokens,
    media: &[ChatMediaInfo],
) -> Result<(Vec<u32>, Vec<ChatMediaPlan>), ProtocolError> {
    validate_media_infos(media)?;
    let ids = verify_media_ids(tokenizer, config_tokens)?;
    let placeholder = VISION_MEDIA_PLACEHOLDER;
    let mut tokens = Vec::new();
    let mut plans = Vec::with_capacity(media.len());
    let mut cursor = 0usize;
    if let Some(segments) = &rendered.segments {
        for segment in segments {
            let mut rest = segment.text.as_str();
            loop {
                match rest.find(placeholder) {
                    Some(position) => {
                        let before = &rest[..position];
                        if !before.is_empty() {
                            let piece = EncodeSegment::new(
                                before.to_string(),
                                segment.allow_special,
                                segment.trainable,
                                &segment.tag,
                            );
                            let encoded = tokenizer.encode_segments(&[piece]).map_err(|error| {
                                ProtocolError::invalid_argument(format!(
                                    "failed to tokenize prompt segment: {error}"
                                ))
                            })?;
                            tokens.extend(encoded);
                        }
                        emit_media_item(&mut tokens, &mut plans, &mut cursor, media, vision, ids)?;
                        rest = &rest[position + placeholder.len()..];
                    }
                    None => {
                        if !rest.is_empty() {
                            let piece = EncodeSegment::new(
                                rest.to_string(),
                                segment.allow_special,
                                segment.trainable,
                                &segment.tag,
                            );
                            let encoded = tokenizer.encode_segments(&[piece]).map_err(|error| {
                                ProtocolError::invalid_argument(format!(
                                    "failed to tokenize prompt segment: {error}"
                                ))
                            })?;
                            tokens.extend(encoded);
                        }
                        break;
                    }
                }
            }
        }
    } else {
        let mut rest = rendered.prompt.as_str();
        loop {
            match rest.find(placeholder) {
                Some(position) => {
                    let before = &rest[..position];
                    if !before.is_empty() {
                        let encoded = tokenizer.encode(before).map_err(|error| {
                            ProtocolError::invalid_argument(format!(
                                "failed to tokenize prompt: {error}"
                            ))
                        })?;
                        tokens.extend(encoded);
                    }
                    emit_media_item(&mut tokens, &mut plans, &mut cursor, media, vision, ids)?;
                    rest = &rest[position + placeholder.len()..];
                }
                None => {
                    if !rest.is_empty() {
                        let encoded = tokenizer.encode(rest).map_err(|error| {
                            ProtocolError::invalid_argument(format!(
                                "failed to tokenize prompt: {error}"
                            ))
                        })?;
                        tokens.extend(encoded);
                    }
                    break;
                }
            }
        }
    }
    if cursor != media.len() {
        return Err(ProtocolError::invalid_argument(format!(
            "chat template rendered {cursor} image placeholder(s) for {} media descriptor(s)",
            media.len()
        )));
    }
    validate_chat_media_plans(media, &plans, tokens.len())?;
    Ok((tokens, plans))
}
