// SPDX-License-Identifier: Apache-2.0

use crate::ModelError;
use kestrel_dflash2::{DraftConfig, DraftLoadOptions, DraftRuntimeError};

/// Qwen4 captures the next layer's attention input, after the residual mix.
pub fn draft_tap_layers(config: &DraftConfig) -> Result<Vec<usize>, ModelError> {
    config
        .target_layer_ids
        .iter()
        .map(|layer| {
            layer
                .checked_add(1)
                .ok_or_else(|| ModelError::Config("draft tap index overflows".into()))
        })
        .collect()
}

pub(crate) fn draft_error(error: DraftRuntimeError) -> ModelError {
    match error {
        DraftRuntimeError::Config(message) => ModelError::Config(message),
        DraftRuntimeError::Unsupported(message) => ModelError::Unsupported(message),
        DraftRuntimeError::Weights(message) => ModelError::Weights(message),
        DraftRuntimeError::Backend(message) => ModelError::Backend(message),
        DraftRuntimeError::InvalidInput(message) => ModelError::InvalidInput(message),
    }
}

pub struct DraftPlan {
    pub config: DraftConfig,
    pub options: DraftLoadOptions,
}
