// SPDX-License-Identifier: Apache-2.0

use super::{ExpertCache, LayerResident, OffloadRuntime, config_msg, upload};
use crate::ModelError;
use crate::error::backend_error;
use crate::qwen4::kv_tier::KvTierRuntime;
use kestrel_backend::{Context, ExpertPoolLayout, Stream};

pub(super) struct PoolBudget {
    layout: ExpertPoolLayout,
    slot_bytes: u64,
    total: u64,
    shared: Option<(u64, u64)>,
}

impl PoolBudget {
    pub(super) fn new(layout: ExpertPoolLayout, slot_bytes: u64, total: u64) -> Self {
        Self {
            layout,
            slot_bytes,
            total,
            shared: None,
        }
    }
}

fn slots(
    combined: u64,
    cap: u64,
    stage: u64,
    slot_bytes: u64,
    total: u64,
) -> Result<u32, ModelError> {
    let available = combined
        .checked_sub(stage)
        .ok_or_else(|| config_msg("KV staging exceeds shared device budget"))?;
    let n = available
        .min(cap)
        .checked_div(slot_bytes)
        .ok_or_else(|| config_msg("invalid zero expert slot size"))?;
    u32::try_from(n.min(total).min(u64::from(u32::MAX)))
        .map_err(|_| config_msg("expert count exceeds u32"))
}

impl OffloadRuntime {
    pub(crate) fn share_staging_budget(&mut self, combined: u64, cap: u64) {
        self.budget.shared = Some((combined, cap));
    }

    pub(crate) fn rebalance(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        tier: &mut KvTierRuntime,
        tokens: usize,
    ) -> Result<(), ModelError> {
        let Some((combined, cap)) = self.budget.shared else {
            return Ok(());
        };
        let count = slots(
            combined,
            cap,
            tier.staging_bytes(tokens)?,
            self.budget.slot_bytes,
            self.budget.total,
        )?;
        if self.pool.is_some() && count as usize == self.cache.max_slots() {
            return Ok(());
        }
        stream.sync().map_err(backend_error)?;
        tier.release_staging();
        self.pool = None;
        self.cache = ExpertCache::new(0);
        for layer in &mut self.layers {
            *layer = LayerResident::new(self.num_experts);
        }
        let layout = self.budget.layout;
        let pool = ctx
            .create_expert_pool(count, layout)
            .map_err(|error| upload::pool_error(error, layout.quant_kind, "expert_pool_resize"))?;
        self.cache = ExpertCache::new(count as usize);
        self.pool = Some(pool);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::slots;

    #[test]
    fn prefill_borrows_back_decode_slots_and_never_exceeds_manual_cap() {
        let sequence = [90, 10, 10, 90, 100].map(|bytes| slots(100, 70, bytes, 10, 12).unwrap());
        assert_eq!(sequence, [1, 7, 7, 1, 0]);
        assert_eq!(slots(100, 0, 10, 10, 12).unwrap(), 0);
        assert_eq!(slots(100, 100, 10, 10, 2).unwrap(), 2);
        assert!(slots(100, 100, 101, 10, 12).is_err());
    }
}
