// SPDX-License-Identifier: Apache-2.0

//! Fast slot-to-slot copy of Qwen4 recurrent state and host PLE history.

use kestrel_backend::{Context, Stream};

use super::model::Qwen4Model;
use super::rollback;
use super::state::{
    AttentionWeights, SlotStateLayout, copy_state_slot as copy_buffer_slot, validate_state_slot,
};
use crate::ModelError;
use crate::error::backend_error;

pub(super) fn copy_state_slot(
    model: &mut Qwen4Model,
    ctx: &Context,
    stream: &Stream,
    src_slot: usize,
    dst_slot: usize,
) -> Result<(), ModelError> {
    let total_state_slots = model.total_state_slots();
    let src = validate_state_slot(src_slot, total_state_slots)?;
    let dst = validate_state_slot(dst_slot, total_state_slots)?;
    if model.ple_history.len() != total_state_slots {
        return Err(ModelError::Backend(format!(
            "PLE history table length {} does not match state slots {total_state_slots}",
            model.ple_history.len()
        )));
    }
    let layout = SlotStateLayout::new(&model.config, model.elem_size, model.max_context)?;
    if src_slot != dst_slot {
        for layer in &model.weights.layers {
            match &layer.attention {
                AttentionWeights::Linear(linear) => {
                    copy_buffer_slot(
                        ctx,
                        stream,
                        &linear.conv_state,
                        dst,
                        &linear.conv_state,
                        src,
                        layout.gdn_conv,
                        "gdn conv",
                    )?;
                    copy_buffer_slot(
                        ctx,
                        stream,
                        &linear.ssm_state,
                        dst,
                        &linear.ssm_state,
                        src,
                        layout.gdn_ssm,
                        "gdn ssm",
                    )?;
                }
                AttentionWeights::Indexed(attention) => {
                    copy_buffer_slot(
                        ctx,
                        stream,
                        &attention.index_pooled_keys,
                        dst,
                        &attention.index_pooled_keys,
                        src,
                        layout.index_pooled,
                        "indexer pooled",
                    )?;
                    copy_buffer_slot(
                        ctx,
                        stream,
                        &attention.index_tail_keys,
                        dst,
                        &attention.index_tail_keys,
                        src,
                        layout.index_tail,
                        "indexer tail",
                    )?;
                    copy_buffer_slot(
                        ctx,
                        stream,
                        &attention.index_tail_group_start_pos,
                        dst,
                        &attention.index_tail_group_start_pos,
                        src,
                        layout.index_tail_pos,
                        "indexer tail pos",
                    )?;
                }
            }
            if let Some(ple) = &layer.ple {
                copy_buffer_slot(
                    ctx,
                    stream,
                    &ple.conv_state,
                    dst,
                    &ple.conv_state,
                    src,
                    layout.ple_conv,
                    "PLE conv",
                )?;
            }
        }
        copy_ple_history(&mut model.ple_history, src_slot, dst_slot)?;
    }
    if let Some(rollback) = model.rollback.as_mut() {
        rollback.invalidate_slot(dst_slot);
    }
    stream.sync().map_err(backend_error)?;
    Ok(())
}

fn copy_ple_history(
    histories: &mut [Vec<u32>],
    src_slot: usize,
    dst_slot: usize,
) -> Result<(), ModelError> {
    if src_slot == dst_slot {
        return Ok(());
    }
    let (source, target) = if src_slot < dst_slot {
        let (left, right) = histories.split_at_mut(dst_slot);
        (
            left.get(src_slot)
                .ok_or_else(|| missing_history(src_slot))?,
            right.first_mut().ok_or_else(|| missing_history(dst_slot))?,
        )
    } else {
        let (left, right) = histories.split_at_mut(src_slot);
        (
            right.first().ok_or_else(|| missing_history(src_slot))?,
            left.get_mut(dst_slot)
                .ok_or_else(|| missing_history(dst_slot))?,
        )
    };
    rollback::copy_history_slot(target, source, "model")
}

fn missing_history(slot: usize) -> ModelError {
    ModelError::Backend(format!("PLE history slot {slot} is missing"))
}

#[cfg(test)]
mod tests {
    use super::copy_ple_history;

    #[test]
    fn ple_history_copies_between_slots_in_both_directions() {
        let mut histories = vec![vec![1_u32, 2], vec![3, 4], vec![5, 6]];
        copy_ple_history(&mut histories, 0, 2).expect("forward history copy");
        assert_eq!(histories[2], vec![1, 2]);
        copy_ple_history(&mut histories, 2, 1).expect("backward history copy");
        assert_eq!(histories[1], vec![1, 2]);
        copy_ple_history(&mut histories, 1, 1).expect("self history copy");
        assert_eq!(histories[1], vec![1, 2]);
    }
}
