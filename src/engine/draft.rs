// SPDX-License-Identifier: Apache-2.0

use super::config::Qwen4EngineConfig;
use crate::qwen4::{DraftPlan, Qwen4Model, Qwen4TextConfig, draft_error, draft_tap_layers};
use kestrel_backend::{Context, Stream};
use kestrel_dflash2::{DraftConfig, DraftLoadOptions, DraftRuntime, DraftRuntimeError};
use kestrel_engine::EngineError;
use kestrel_weights::WeightReader;
use std::path::Path;

pub(super) fn runtime_error(error: DraftRuntimeError) -> EngineError {
    EngineError::Model(draft_error(error))
}

pub(super) struct DraftSidecar<'a> {
    dir: &'a Path,
    taps: Vec<usize>,
    pub plan: DraftPlan,
}

impl<'a> DraftSidecar<'a> {
    pub fn resolve(
        engine: &'a Qwen4EngineConfig,
        target: &Qwen4TextConfig,
    ) -> Result<Option<Self>, EngineError> {
        let Some(dir) = engine.dflash2_model_dir.as_deref() else {
            return Ok(None);
        };
        let config = DraftConfig::from_dir(dir).map_err(|e| runtime_error(e.into()))?;
        if config.vocab_size != target.vocab_size {
            return Err(EngineError::Unsupported(format!(
                "dflash2 draft vocab_size {} does not match target vocab_size {}",
                config.vocab_size, target.vocab_size
            )));
        }
        if config.hidden_size != target.hidden_size {
            return Err(EngineError::Unsupported(format!(
                "dflash2 draft hidden_size {} does not match target hidden_size {}",
                config.hidden_size, target.hidden_size
            )));
        }
        let taps = draft_tap_layers(&config)?;
        if let Some(tap) = taps.iter().find(|&&tap| tap >= target.num_hidden_layers) {
            return Err(EngineError::Unsupported(format!(
                "dflash2 tap layer {tap} is outside target num_hidden_layers {}",
                target.num_hidden_layers
            )));
        }
        let options = match engine.runtime.dflash2_load_options {
            Some(options) => options,
            None => DraftLoadOptions::from_env().map_err(runtime_error)?,
        };
        Ok(Some(Self {
            dir,
            taps,
            plan: DraftPlan { config, options },
        }))
    }

    pub fn load(
        self,
        context: &Context,
        stream: &Stream,
        model: &mut Qwen4Model,
    ) -> Result<DraftRuntime, EngineError> {
        let reader = WeightReader::open(self.dir)?;
        let draft = DraftRuntime::load_with_prefix_slots_and_options(
            context,
            stream,
            self.plan.config,
            &reader,
            model.compute_dtype(),
            model.active_state_slots(),
            model.prefix_state_slots(),
            model.max_context(),
            self.plan.options,
        )
        .map_err(runtime_error)?;
        if draft.active_slots() != model.active_state_slots()
            || draft.prefix_slots() != model.prefix_state_slots()
        {
            return Err(EngineError::Backend(
                "draft state slot layout differs from target".into(),
            ));
        }
        model.enable_tap_capture(&self.taps)?;
        Ok(draft)
    }
}
