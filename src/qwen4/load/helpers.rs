// SPDX-License-Identifier: Apache-2.0

//! Small helper functions shared by the Qwen4 safetensors weight loader.

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};

use crate::ModelError;
use crate::device;
use crate::error::backend_error;

pub(super) fn reserve_weights(
    weights: &mut Vec<PreparedWeight>,
    capacity: usize,
) -> Result<(), ModelError> {
    weights
        .try_reserve_exact(capacity)
        .map_err(|_| ModelError::Backend("failed to reserve expert weight list".to_string()))
}

pub(super) fn zero_buffer(
    ctx: &Context,
    stream: &Stream,
    buffer: &Buffer,
) -> Result<(), ModelError> {
    if !buffer.is_empty() {
        ctx.memset_bytes(stream, buffer, 0, 0, buffer.len())
            .map_err(backend_error)?;
    }
    Ok(())
}

pub(super) fn check_bytes_len(
    name: &str,
    bytes: &[u8],
    shape: &[u64],
    elem_size: u64,
) -> Result<(), ModelError> {
    let expected = device::shape_bytes(shape, elem_size)?;
    let actual = u64::try_from(bytes.len())
        .map_err(|_| ModelError::Weights(format!("tensor '{name}' length exceeds u64")))?;
    if actual != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has {actual} bytes, expected {expected}"
        )));
    }
    Ok(())
}
