// SPDX-License-Identifier: Apache-2.0

use kestrel_plan::{
    DeviceCandidate, ExecutionPlan, PlanError, PlanRequest, plan_execution_with_fixed_overhead,
};

pub(super) struct Placement {
    pub plan: ExecutionPlan,
    pub expert_bytes: u64,
    pub tier_kv: bool,
}

struct Budget<'a> {
    device: &'a DeviceCandidate,
    fixed: u64,
    base_weights: u64,
    blocks: usize,
}

impl Placement {
    pub fn resolve(
        device: &DeviceCandidate,
        mut request: PlanRequest,
        fixed: u64,
        movable_experts: u64,
        tier_workspace: Option<u64>,
    ) -> Result<Self, PlanError> {
        let base_weights = request
            .model
            .weight_bytes
            .checked_sub(movable_experts)
            .ok_or_else(|| {
                PlanError::InvalidArgument("movable weights exceed the model size".into())
            })?;
        if request.block_size == 0 {
            return Err(PlanError::InvalidArgument("zero KV block size".into()));
        }
        let required = request
            .max_context
            .div_ceil(request.block_size)
            .checked_mul(request.max_sequences)
            .ok_or_else(|| PlanError::InvalidArgument("invalid KV block geometry".into()))?;
        let blocks = request.kv_blocks_per_stage.unwrap_or(required);
        if blocks < required {
            return Err(PlanError::InvalidArgument(
                "KV block limit cannot cover the requested context".into(),
            ));
        }
        let budget = Budget {
            device,
            fixed,
            base_weights,
            blocks,
        };
        if device.caps.vram_total_bytes == 0 && device.caps.vram_free_bytes == 0 {
            return budget.plan(&request, movable_experts);
        }
        request.kv_blocks_per_stage = None;
        if request.kv_cache_resident {
            match budget.fit(&request, movable_experts) {
                Err(PlanError::InsufficientMemory(_)) if tier_workspace.is_some() => {}
                result => return result,
            }
        }
        request.kv_cache_resident = false;
        let workspace = tier_workspace
            .ok_or_else(|| PlanError::Unsupported("tiered KV requires QSA".into()))?;
        let fixed = fixed.checked_add(workspace).ok_or_else(|| {
            PlanError::InsufficientMemory("KV staging and fixed memory overflow".into())
        })?;
        Budget { fixed, ..budget }.fit(&request, movable_experts)
    }
}

impl Budget<'_> {
    fn plan(&self, request: &PlanRequest, expert_bytes: u64) -> Result<Placement, PlanError> {
        let mut request = request.clone();
        request.model.weight_bytes = self.base_weights + expert_bytes;
        let mut plan = plan_execution_with_fixed_overhead(
            std::slice::from_ref(self.device),
            &request,
            self.fixed,
        )?;
        let stage = plan
            .stages
            .first_mut()
            .ok_or_else(|| PlanError::InvalidArgument("missing stage".into()))?;
        if request.kv_cache_resident && stage.num_kv_blocks < self.blocks {
            return Err(PlanError::InsufficientMemory(format!(
                "resident KV capacity is {} blocks, requested {}",
                stage.num_kv_blocks, self.blocks
            )));
        }
        stage.num_kv_blocks = self.blocks;
        Ok(Placement {
            plan,
            expert_bytes,
            tier_kv: !request.kv_cache_resident,
        })
    }

    fn fit(&self, request: &PlanRequest, cap: u64) -> Result<Placement, PlanError> {
        match self.plan(request, cap) {
            Err(PlanError::InsufficientMemory(_)) if cap > 0 => {}
            result => return result,
        }
        let mut best = self.plan(request, 0)?;
        let mut upper = cap;
        while upper - best.expert_bytes > 1 {
            let mid = best.expert_bytes.midpoint(upper);
            match self.plan(request, mid) {
                Ok(plan) => best = plan,
                Err(PlanError::InsufficientMemory(_)) => upper = mid,
                Err(error) => return Err(error),
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests;
