// SPDX-License-Identifier: Apache-2.0

//! Qwen4 multimodal request validation, image preprocessing/projection and
//! M-RoPE metadata construction for engine prefill/decode.

use std::collections::HashSet;

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_engine::batch::ActiveSequence;
use kestrel_engine::types::{EngineError, GenerateRequest, RequestMedia};
use kestrel_model_protocol::fnv1a_64_rgb_image;
use kestrel_models::device;
use kestrel_vision::RgbImage;

use crate::qwen4::{Qwen4Model, Qwen4TextConfig, build_mrope_3d_positions};

/// Per-sequence 3D M-RoPE coordinates (full prompt) and decode delta.
#[derive(Debug, Clone)]
pub(super) struct SequenceMrope {
    pub coords: Vec<[i32; 3]>,
    pub delta: i32,
}

/// Projected vision rows `[rows, text_hidden]` plus their prompt positions.
pub(super) struct MediaProjection {
    pub buffer: Buffer,
    pub positions: Vec<u32>,
}

/// Batch media runtime entry keyed by request index.
pub(super) struct BatchMediaEntry {
    pub projection: MediaProjection,
    pub mrope: SequenceMrope,
}

fn invalid(message: impl Into<String>) -> EngineError {
    EngineError::InvalidArgument(message.into())
}

fn unsupported(message: impl Into<String>) -> EngineError {
    EngineError::Unsupported(message.into())
}

/// Validates one request's media payloads against the vision config and prompt
/// layout, returning full-prompt M-RoPE state when media is present.
pub(super) fn validate_request_media(
    config: &Qwen4TextConfig,
    request: &GenerateRequest,
    request_index: usize,
) -> Result<Option<SequenceMrope>, EngineError> {
    if request.media.is_empty() {
        return Ok(None);
    }
    let vision = config.vision.as_ref().ok_or_else(|| {
        unsupported(format!(
            "request {request_index} contains image media but config.json has no vision_config"
        ))
    })?;
    let prompt = &request.prompt;
    let mut seen_indices = HashSet::with_capacity(request.media.len());
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(request.media.len());
    let mut mrope_spans: Vec<(usize, [i32; 3])> = Vec::with_capacity(request.media.len());
    for (position, item) in request.media.iter().enumerate() {
        validate_media_item(
            config,
            vision,
            prompt,
            item,
            request_index,
            position,
            &mut seen_indices,
        )?;
        let grid = vision.plan_grid(item.width, item.height).map_err(|error| {
            invalid(format!(
                "request {request_index} media {}: {error}",
                item.media_index
            ))
        })?;
        let token_count = grid.merged_h.checked_mul(grid.merged_w).ok_or_else(|| {
            invalid(format!(
                "request {request_index} media {} token count overflows",
                item.media_index
            ))
        })?;
        let token_offset = usize::try_from(item.token_offset).map_err(|_| {
            invalid(format!(
                "request {request_index} media {} token_offset exceeds usize",
                item.media_index
            ))
        })?;
        let token_end = token_offset.checked_add(token_count).ok_or_else(|| {
            invalid(format!(
                "request {request_index} media {} token span overflows",
                item.media_index
            ))
        })?;
        if token_end > prompt.len() {
            return Err(invalid(format!(
                "request {request_index} media {} span {token_offset}..{token_end} exceeds prompt length {}",
                item.media_index,
                prompt.len()
            )));
        }
        let merged_h = i32::try_from(grid.merged_h).map_err(|_| {
            invalid(format!(
                "request {request_index} media {} grid_h exceeds i32",
                item.media_index
            ))
        })?;
        let merged_w = i32::try_from(grid.merged_w).map_err(|_| {
            invalid(format!(
                "request {request_index} media {} grid_w exceeds i32",
                item.media_index
            ))
        })?;
        let offset_i32 = i32::try_from(token_offset).map_err(|_| {
            invalid(format!(
                "request {request_index} media {} token_offset exceeds i32",
                item.media_index
            ))
        })?;
        if offset_i32 < 0 {
            return Err(invalid(format!(
                "request {request_index} media {} token_offset must be non-negative",
                item.media_index
            )));
        }
        spans.push((token_offset, token_end));
        mrope_spans.push((token_offset, [1, merged_h, merged_w]));
    }
    spans.sort_unstable();
    for pair in spans.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(invalid(format!(
                "request {request_index} media token spans overlap"
            )));
        }
    }
    let (coords, delta) = build_mrope_3d_positions(prompt.len(), &mrope_spans);
    if coords.len() != prompt.len() {
        return Err(EngineError::Backend(format!(
            "request {request_index} M-RoPE positions length {} != prompt length {}",
            coords.len(),
            prompt.len()
        )));
    }
    Ok(Some(SequenceMrope { coords, delta }))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
fn validate_media_item(
    config: &Qwen4TextConfig,
    vision: &crate::qwen4::Qwen4VisionConfig,
    prompt: &[u32],
    item: &RequestMedia,
    request_index: usize,
    position: usize,
    seen_indices: &mut HashSet<u32>,
) -> Result<(), EngineError> {
    let label = format!(
        "request {request_index} media {} (media[{position}])",
        item.media_index
    );
    if !seen_indices.insert(item.media_index) {
        return Err(invalid(format!(
            "request {request_index} duplicate media_index {}",
            item.media_index
        )));
    }
    if item.kind != 0 {
        return Err(unsupported(format!(
            "{label} kind {} is not supported; Qwen4 vision supports image media only (kind 0)",
            item.kind
        )));
    }
    if item.frame_count != 1 {
        return Err(unsupported(format!(
            "{label} frame_count {} is not supported; Qwen4 vision supports single-frame images only",
            item.frame_count
        )));
    }
    if item.width == 0 || item.height == 0 {
        return Err(invalid(format!(
            "{label} width and height must be positive"
        )));
    }
    let expected_pixels = u64::from(item.width)
        .checked_mul(u64::from(item.height))
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| invalid(format!("{label} pixel size overflows")))?;
    if item.pixels.len() as u64 != expected_pixels {
        return Err(invalid(format!(
            "{label} pixels length {} does not match width*height*3={expected_pixels}",
            item.pixels.len()
        )));
    }
    let actual_hash = fnv1a_64_rgb_image(item.width, item.height, &item.pixels);
    if item.content_hash != actual_hash {
        return Err(invalid(format!(
            "{label} content_hash {} does not match payload hash {actual_hash}",
            item.content_hash
        )));
    }
    let grid = vision
        .plan_grid(item.width, item.height)
        .map_err(|error| invalid(format!("{label} grid plan failed: {error}")))?;
    let token_count = grid
        .merged_h
        .checked_mul(grid.merged_w)
        .ok_or_else(|| invalid(format!("{label} token count overflows")))?;
    let expected_count = u32::try_from(token_count)
        .map_err(|_| invalid(format!("{label} token count exceeds u32")))?;
    let expected_grid_t = 1u32;
    let expected_grid_h =
        u32::try_from(grid.merged_h).map_err(|_| invalid(format!("{label} grid_h exceeds u32")))?;
    let expected_grid_w =
        u32::try_from(grid.merged_w).map_err(|_| invalid(format!("{label} grid_w exceeds u32")))?;
    if item.grid_t != expected_grid_t
        || item.grid_h != expected_grid_h
        || item.grid_w != expected_grid_w
    {
        return Err(invalid(format!(
            "{label} grid {}x{}x{} does not match planned grid {}x{}x{}",
            item.grid_t,
            item.grid_h,
            item.grid_w,
            expected_grid_t,
            expected_grid_h,
            expected_grid_w
        )));
    }
    if item.token_count != expected_count {
        return Err(invalid(format!(
            "{label} token_count {} does not match planned token count {expected_count}",
            item.token_count
        )));
    }
    if expected_grid_t
        .checked_mul(expected_grid_h)
        .and_then(|value| value.checked_mul(expected_grid_w))
        != Some(expected_count)
    {
        return Err(invalid(format!(
            "{label} grid product does not match token_count {expected_count}"
        )));
    }
    let token_offset = usize::try_from(item.token_offset)
        .map_err(|_| invalid(format!("{label} token_offset exceeds usize")))?;
    let token_end = token_offset
        .checked_add(token_count)
        .ok_or_else(|| invalid(format!("{label} token span overflows")))?;
    if token_end > prompt.len() {
        return Err(invalid(format!(
            "{label} token span {token_offset}..{token_end} exceeds prompt length {}",
            prompt.len()
        )));
    }
    if item.visual_token_positions.len() != token_count {
        return Err(invalid(format!(
            "{label} visual_token_positions length {} does not match token_count {token_count}",
            item.visual_token_positions.len()
        )));
    }
    for (index, &position_value) in item.visual_token_positions.iter().enumerate() {
        let expected = item
            .token_offset
            .checked_add(
                u32::try_from(index).map_err(|_| invalid(format!("{label} index exceeds u32")))?,
            )
            .ok_or_else(|| invalid(format!("{label} visual position overflows u32")))?;
        if position_value != expected || position_value as usize >= prompt.len() {
            return Err(invalid(format!(
                "{label} visual_token_positions[{index}]={position_value} does not match planned row-major position {expected}"
            )));
        }
    }
    let start = token_offset.checked_sub(1).ok_or_else(|| {
        invalid(format!(
            "{label} token_offset {token_offset} is missing vision_start wrapper"
        ))
    })?;
    if prompt[start] != config.vision_start_token_id {
        return Err(invalid(format!(
            "{label} prompt token {start} is {}, expected vision_start id {}",
            prompt[start], config.vision_start_token_id
        )));
    }
    for (offset, &token) in prompt[token_offset..token_end].iter().enumerate() {
        if token != config.image_token_id {
            let index = token_offset + offset;
            return Err(invalid(format!(
                "{label} prompt token {index} is {token}, expected image_pad id {}",
                config.image_token_id
            )));
        }
    }
    let end_wrapper = prompt.get(token_end).copied().ok_or_else(|| {
        invalid(format!(
            "{label} token span {token_offset}..{token_end} is missing vision_end wrapper at index {token_end}"
        ))
    })?;
    if end_wrapper != config.vision_end_token_id {
        return Err(invalid(format!(
            "{label} prompt token {token_end} is {end_wrapper}, expected vision_end id {}",
            config.vision_end_token_id
        )));
    }
    Ok(())
}

/// Validates all requests and encodes each media-bearing request's images once,
/// producing projections and per-request M-RoPE state.
pub(super) fn prepare_batch_media(
    ctx: &Context,
    stream: &Stream,
    model: &Qwen4Model,
    config: &Qwen4TextConfig,
    requests: &[GenerateRequest],
) -> Result<Vec<Option<BatchMediaEntry>>, EngineError> {
    let mut mropes = Vec::with_capacity(requests.len());
    let mut any_media = false;
    for (index, request) in requests.iter().enumerate() {
        let state = validate_request_media(config, request, index)?;
        if !request.media.is_empty() {
            any_media = true;
        }
        mropes.push(state);
    }
    if !any_media {
        return Ok(Vec::new());
    }
    let vision = model.vision_runtime().ok_or_else(|| {
        unsupported("request contains image media but this checkpoint has no vision tower weights")
    })?;
    if !vision.extension_available() {
        return Err(unsupported(
            "kestrel.vision.ops extension is unavailable for Qwen4 vision media",
        ));
    }
    let mut entries = Vec::with_capacity(requests.len());
    for (index, (request, mrope_slot)) in requests.iter().zip(mropes.iter_mut()).enumerate() {
        if request.media.is_empty() {
            entries.push(None);
            continue;
        }
        let mrope = mrope_slot.take().ok_or_else(|| {
            EngineError::Backend(format!("request {index} media validation state is missing"))
        })?;
        let mut images = Vec::with_capacity(request.media.len());
        let mut expected_rows = 0usize;
        for item in &request.media {
            let width = usize::try_from(item.width)
                .map_err(|_| invalid(format!("request {index} media width exceeds usize")))?;
            let height = usize::try_from(item.height)
                .map_err(|_| invalid(format!("request {index} media height exceeds usize")))?;
            images.push(
                RgbImage::new(width, height, item.pixels.clone()).map_err(|error| {
                    invalid(format!(
                        "request {index} media {} image invalid: {error}",
                        item.media_index
                    ))
                })?,
            );
            expected_rows = expected_rows
                .checked_add(item.visual_token_positions.len())
                .ok_or_else(|| invalid(format!("request {index} media row total overflows")))?;
        }
        let encoded = vision
            .encode_images(ctx, stream, &images)
            .map_err(EngineError::Model)?;
        if encoded.text_hidden != config.hidden_size {
            return Err(EngineError::Model(crate::ModelError::Weights(format!(
                "vision tower text hidden size {} does not match text hidden_size {}",
                encoded.text_hidden, config.hidden_size
            ))));
        }
        if encoded.rows != expected_rows {
            return Err(EngineError::Backend(format!(
                "request {index} vision tower produced {} rows, expected {expected_rows}",
                encoded.rows
            )));
        }
        let mut positions = Vec::with_capacity(expected_rows);
        for item in &request.media {
            positions.extend_from_slice(&item.visual_token_positions);
        }
        entries.push(Some(BatchMediaEntry {
            projection: MediaProjection {
                buffer: encoded.buffer,
                positions,
            },
            mrope,
        }));
    }
    Ok(entries)
}

pub(super) fn media_entry(
    batch_media: &[Option<BatchMediaEntry>],
    request_index: usize,
) -> Option<&BatchMediaEntry> {
    batch_media.get(request_index).and_then(Option::as_ref)
}

/// Builds chunk-local INT32 scatter positions for one media projection.
pub(super) fn build_scatter_positions(
    projection: &MediaProjection,
    sequence_forward_offset: usize,
    chunk_start: usize,
    chunk_len: usize,
) -> Result<Vec<i32>, EngineError> {
    let chunk_end = chunk_start
        .checked_add(chunk_len)
        .ok_or_else(|| invalid("prefill chunk range overflows".to_string()))?;
    let mut positions = Vec::with_capacity(projection.positions.len());
    for &global in &projection.positions {
        let global = usize::try_from(global)
            .map_err(|_| invalid("media visual position exceeds usize".to_string()))?;
        if global >= chunk_start && global < chunk_end {
            let local = sequence_forward_offset
                .checked_add(global - chunk_start)
                .ok_or_else(|| invalid("media scatter position overflows".to_string()))?;
            positions.push(
                i32::try_from(local)
                    .map_err(|_| invalid("media scatter position exceeds i32".to_string()))?,
            );
        } else {
            positions.push(-1);
        }
    }
    Ok(positions)
}

pub(super) fn upload_scatter_positions(
    ctx: &Context,
    stream: &Stream,
    positions: &[i32],
) -> Result<Buffer, EngineError> {
    device::upload_i32s(ctx, stream, positions)
        .map_err(|error| EngineError::Backend(error.to_string()))
}

pub(super) struct ScatterRef {
    pub request_index: usize,
    pub rows: usize,
}

type PrefillExtras = (Vec<Buffer>, Vec<ScatterRef>, Option<Vec<[i32; 3]>>);

/// Builds per-sequence scatter positions and batched M-RoPE coords for one
/// packed prefill forward call.
pub(super) fn build_prefill_extras(
    ctx: &Context,
    stream: &Stream,
    batch_media: &[Option<BatchMediaEntry>],
    active: &[ActiveSequence],
    query_lens: &[u32],
    positions: &[u32],
) -> Result<PrefillExtras, EngineError> {
    let mut buffers = Vec::new();
    let mut refs = Vec::new();
    let mut forward_offset = 0usize;
    for (index, sequence) in active.iter().enumerate() {
        let len = usize::try_from(query_lens.get(index).copied().unwrap_or(0))
            .map_err(|_| invalid("prefill query length exceeds usize".to_string()))?;
        let end = forward_offset
            .checked_add(len)
            .ok_or_else(|| invalid("prefill token offset overflows".to_string()))?;
        if let Some(entry) = media_entry(batch_media, sequence.request_index) {
            let positions_i32 = build_scatter_positions(&entry.projection, forward_offset, 0, len)?;
            buffers.push(upload_scatter_positions(ctx, stream, &positions_i32)?);
            refs.push(ScatterRef {
                request_index: sequence.request_index,
                rows: entry.projection.positions.len(),
            });
        }
        forward_offset = end;
    }
    let mrope = build_prefill_mrope_coords(active, query_lens, positions, batch_media)?;
    Ok((buffers, refs, mrope))
}

/// Builds packed-prefill M-RoPE coords when any active sequence has media.
pub(super) fn build_prefill_mrope_coords(
    active: &[ActiveSequence],
    query_lens: &[u32],
    positions: &[u32],
    batch_media: &[Option<BatchMediaEntry>],
) -> Result<Option<Vec<[i32; 3]>>, EngineError> {
    let any_media = active
        .iter()
        .any(|sequence| media_entry(batch_media, sequence.request_index).is_some());
    if !any_media {
        return Ok(None);
    }
    let mut coords = Vec::with_capacity(positions.len());
    let mut offset = 0usize;
    for (index, sequence) in active.iter().enumerate() {
        let len = usize::try_from(query_lens.get(index).copied().unwrap_or(0))
            .map_err(|_| invalid("prefill query length exceeds usize".to_string()))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| invalid("prefill token offset overflows".to_string()))?;
        if let Some(entry) = media_entry(batch_media, sequence.request_index) {
            let slice = entry.mrope.coords.get(..len).ok_or_else(|| {
                EngineError::Backend(format!(
                    "media sequence {} prompt coords length {} < query length {len}",
                    sequence.seq_id,
                    entry.mrope.coords.len()
                ))
            })?;
            coords.extend_from_slice(slice);
        } else {
            let seq_positions = positions.get(offset..end).ok_or_else(|| {
                EngineError::Backend("prefill positions do not cover tokens".to_string())
            })?;
            for &position in seq_positions {
                let p = i32::try_from(position)
                    .map_err(|_| invalid("prefill position exceeds i32".to_string()))?;
                coords.push([p, p, p]);
            }
        }
        offset = end;
    }
    if offset != positions.len() {
        return Err(EngineError::Backend(format!(
            "prefill query lengths covered {offset} tokens but {} positions supplied",
            positions.len()
        )));
    }
    Ok(Some(coords))
}

pub(super) struct DecodeMrope {
    pub coords: Option<Vec<[i32; 3]>>,
    pub suppress_graph: bool,
}

/// Builds decode M-RoPE coords for active sequences with per-sequence deltas.
pub(super) fn build_decode_mrope(
    active: &[ActiveSequence],
    positions: &[u32],
    batch_media: &[Option<BatchMediaEntry>],
    max_context: usize,
) -> Result<DecodeMrope, EngineError> {
    let any_media = active
        .iter()
        .any(|sequence| media_entry(batch_media, sequence.request_index).is_some());
    if !any_media {
        return Ok(DecodeMrope {
            coords: None,
            suppress_graph: false,
        });
    }
    if active.len() != positions.len() {
        return Err(EngineError::Backend(
            "decode M-RoPE position count mismatch".to_string(),
        ));
    }
    let mut coords = Vec::with_capacity(active.len());
    for (sequence, &position) in active.iter().zip(positions.iter()) {
        if let Some(entry) = media_entry(batch_media, sequence.request_index) {
            let shifted = i64::from(position) + i64::from(entry.mrope.delta);
            let shifted = shifted.max(0);
            if shifted as usize >= max_context {
                return Err(invalid(format!(
                    "decode physical RoPE position {shifted} exceeds max_context {max_context}"
                )));
            }
            let shifted = i32::try_from(shifted)
                .map_err(|_| invalid("decode RoPE position exceeds i32".to_string()))?;
            coords.push([shifted, shifted, shifted]);
        } else {
            let p = i32::try_from(position)
                .map_err(|_| invalid("decode position exceeds i32".to_string()))?;
            coords.push([p, p, p]);
        }
    }
    Ok(DecodeMrope {
        coords: Some(coords),
        suppress_graph: true,
    })
}
