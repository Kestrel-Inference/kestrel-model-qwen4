// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use kestrel_engine::EngineError;
use kestrel_weights::WeightReader;

use super::load_plan::LoadPlan;
use crate::qwen4::{Qwen4TextConfig, backing_pages, backing_sizes};

#[derive(Default, Debug)]
pub(crate) struct BackingBudget {
    pub ram: Option<u64>,
    pub ssd: Option<u64>,
    pub root: Option<PathBuf>,
}

#[derive(Clone, Copy, Default)]
struct Store {
    ram: u64,
    file: u64,
    cache: u64,
    explicit_file: bool,
}

impl BackingBudget {
    fn place(&self, experts: Store, kv: Store) -> Result<(bool, bool), EngineError> {
        let fits = |a: u64, b: u64, cap: Option<u64>| {
            a.checked_add(b)
                .is_some_and(|n| cap.is_none_or(|limit| n <= limit))
        };
        for (expert_file, kv_file) in [(false, false), (true, false), (false, true), (true, true)] {
            let allowed = |s: Store, file| {
                s.explicit_file == file || (file && self.root.is_some() && s.file > 0)
            };
            if !allowed(experts, expert_file) || !allowed(kv, kv_file) {
                continue;
            }
            let ram = |s: Store, file| if file { s.cache } else { s.ram };
            let disk = |s: Store, file| if file { s.file } else { 0 };
            if fits(ram(experts, expert_file), ram(kv, kv_file), self.ram)
                && fits(disk(experts, expert_file), disk(kv, kv_file), self.ssd)
            {
                return Ok((expert_file, kv_file));
            }
        }
        Err(EngineError::InvalidArgument(format!(
            "backing exceeds tierRamMb/tierSsdMb: expert RAM/file {}/{}, KV RAM/file {}/{}, file page cache {} bytes. Set tierStoreDir to allow spill",
            experts.ram, experts.file, kv.ram, kv.file, kv.cache
        )))
    }

    pub(super) fn apply(
        self,
        load: &mut LoadPlan,
        config: &Qwen4TextConfig,
        reader: &WeightReader,
    ) -> Result<(), EngineError> {
        if self.ram.is_none() && self.ssd.is_none() {
            return Ok(());
        }
        let experts = if let Some(offload) = &load.offload {
            let (ram, file) = backing_sizes(load.options.experts, config, reader)?;
            Store {
                ram,
                file,
                cache: 0,
                explicit_file: offload.store_dir.is_some(),
            }
        } else {
            Store::default()
        };
        let kv = if let Some(tier) = &load.kv_tier {
            let stage = load
                .plan
                .stages
                .first()
                .ok_or_else(|| EngineError::InvalidArgument("missing stage".into()))?;
            let elem = crate::validate::compute_elem_size(stage.compute_dtype)?;
            let (file, cache) = backing_pages(
                config,
                elem,
                stage.num_kv_blocks,
                load.plan.block_size,
                tier,
            )?;
            Store {
                ram: file,
                file,
                cache,
                explicit_file: tier.store_dir.is_some(),
            }
        } else {
            Store::default()
        };
        let (expert_file, kv_file) = self.place(experts, kv)?;
        if let Some(root) = self.root {
            if expert_file && let Some(config) = &mut load.offload {
                config.store_dir.get_or_insert_with(|| root.join("experts"));
            }
            if kv_file && let Some(config) = &mut load.kv_tier {
                config.store_dir.get_or_insert_with(|| root.join("kv"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_padding_combined_limit_and_explicit_files() {
        let mut budget = BackingBudget {
            ram: Some(12),
            ssd: Some(14),
            root: Some("root".into()),
        };
        let experts = Store {
            ram: 12,
            file: 16,
            ..Default::default()
        };
        let kv = Store {
            ram: 14,
            file: 14,
            cache: 1,
            explicit_file: false,
        };
        assert!(budget.place(experts, kv).is_err());
        budget.ram = Some(13);
        assert_eq!(budget.place(experts, kv).unwrap(), (false, true));
        budget.root = None;
        assert!(budget.place(experts, kv).is_err());
        assert_eq!(
            budget
                .place(
                    experts,
                    Store {
                        explicit_file: true,
                        ..kv
                    }
                )
                .unwrap(),
            (false, true)
        );
        budget.ssd = Some(0);
        assert!(
            budget
                .place(
                    experts,
                    Store {
                        explicit_file: true,
                        ..kv
                    }
                )
                .is_err()
        );
    }
}
