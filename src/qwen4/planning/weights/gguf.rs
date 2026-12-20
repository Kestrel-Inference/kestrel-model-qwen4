// SPDX-License-Identifier: Apache-2.0

//! GGUF prepared-weight inventory and byte estimation for Qwen4.

use super::super::weights_helpers::{
    checked_add, native_gguf_concat_bytes, native_gguf_matrix_bytes, prepared_matrix_bytes,
};
use super::{WeightAccumulator, WeightCategory};
use crate::ModelError;
use crate::device;
use crate::qwen4::options::Qwen4WeightQuant;

impl WeightAccumulator<'_> {
    pub(super) fn source_weight(
        &mut self,
        source_name: &str,
        rows: u64,
        cols: u64,
        mode: Qwen4WeightQuant,
        category: WeightCategory,
    ) -> Result<(), ModelError> {
        let bytes = match native_gguf_matrix_bytes(self.reader, source_name, rows, cols)? {
            Some(bytes) => bytes,
            None => prepared_matrix_bytes(rows, cols, mode, self.elem_size)?,
        };
        self.add(bytes, category)
    }

    pub(super) fn concat_source_weight(
        &mut self,
        names: &[&str],
        rows: u64,
        cols: u64,
        mode: Qwen4WeightQuant,
        category: WeightCategory,
    ) -> Result<(), ModelError> {
        let bytes = match native_gguf_concat_bytes(self.reader, names, rows, cols)? {
            Some(bytes) => bytes,
            None => prepared_matrix_bytes(rows, cols, mode, self.elem_size)?,
        };
        self.add(bytes, category)
    }

    pub(super) fn gguf_top(&mut self) -> Result<(), ModelError> {
        let g = self.geometry;
        self.dense_weight("token_embd.weight", &[g.vocab, g.hidden])?;
        if !self.config.tie_word_embeddings {
            self.dense_weight("output.weight", &[g.vocab, g.hidden])?;
        }
        Ok(())
    }

    pub(super) fn hc_gguf(&mut self, prefix: &str, with_inject: bool) -> Result<(), ModelError> {
        let g = self.geometry;
        let mode = self.dense;
        self.buffer_compute(&format!("{prefix}_norm.weight"), &[g.hc_hidden])?;
        self.dense_weight(&format!("{prefix}_up.weight"), &[g.hc_hidden, g.lowrank])?;
        if with_inject {
            let merged = format!("{prefix}_down_inject.weight");
            if self.reader.has_tensor(&merged) {
                let rows = checked_add(g.lowrank, g.hc_count, "HC down+inject rows")?;
                self.check_tensor(&merged, &[rows, g.hc_hidden])?;
                self.source_weight(&merged, g.lowrank, g.hc_hidden, mode, WeightCategory::Dense)?;
                self.source_weight(
                    &merged,
                    g.hc_count,
                    g.hc_hidden,
                    mode,
                    WeightCategory::Dense,
                )?;
            } else {
                self.dense_weight(&format!("{prefix}_down.weight"), &[g.lowrank, g.hc_hidden])?;
                self.dense_weight(
                    &format!("{prefix}_inject.weight"),
                    &[g.hc_count, g.hc_hidden],
                )?;
            }
        } else {
            self.dense_weight(&format!("{prefix}_down.weight"), &[g.lowrank, g.hc_hidden])?;
        }
        Ok(())
    }

    pub(super) fn linear_gguf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        let mode = self.dense;
        let merged_qkv = format!("{base}.attn_qkv_gate.weight");
        if self.reader.has_tensor(&merged_qkv) {
            let rows = checked_add(g.conv_dim, g.value_dim, "qkv+gate rows")?;
            self.check_tensor(&merged_qkv, &[rows, g.hidden])?;
            self.source_weight(
                &merged_qkv,
                g.conv_dim,
                g.hidden,
                mode,
                WeightCategory::Dense,
            )?;
            self.source_weight(
                &merged_qkv,
                g.value_dim,
                g.hidden,
                mode,
                WeightCategory::Dense,
            )?;
        } else {
            self.dense_weight(&format!("{base}.attn_qkv.weight"), &[g.conv_dim, g.hidden])?;
            self.dense_weight(
                &format!("{base}.attn_gate.weight"),
                &[g.value_dim, g.hidden],
            )?;
        }
        let merged_ba = format!("{base}.ssm_beta_alpha.weight");
        if self.reader.has_tensor(&merged_ba) {
            let rows = device::checked_mul(g.num_value_heads, 2, "beta/alpha rows")?;
            self.check_tensor(&merged_ba, &[rows, g.hidden])?;
            self.source_weight(
                &merged_ba,
                g.num_value_heads,
                g.hidden,
                mode,
                WeightCategory::Dense,
            )?;
            self.source_weight(
                &merged_ba,
                g.num_value_heads,
                g.hidden,
                mode,
                WeightCategory::Dense,
            )?;
        } else {
            self.dense_weight(
                &format!("{base}.ssm_beta.weight"),
                &[g.num_value_heads, g.hidden],
            )?;
            self.dense_weight(
                &format!("{base}.ssm_alpha.weight"),
                &[g.num_value_heads, g.hidden],
            )?;
        }
        self.buffer_f32(&format!("{base}.ssm_a"), &[g.num_value_heads])?;
        self.buffer_f32(&format!("{base}.ssm_dt.bias"), &[g.num_value_heads])?;
        self.buffer_compute(
            &format!("{base}.ssm_conv1d.weight"),
            &[g.conv_dim, g.conv_kernel],
        )?;
        self.buffer_compute(&format!("{base}.ssm_norm.weight"), &[g.value_head_dim])?;
        self.weight_with_mode(
            &format!("{base}.ssm_out.weight"),
            &[g.hidden, g.value_dim],
            mode,
            WeightCategory::Dense,
        )?;
        Ok(())
    }

    pub(super) fn attn_gguf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        let mode = self.dense;
        let q_name = format!("{base}.attn_q.weight");
        self.check_tensor(&q_name, &[g.q_rows, g.hidden])?;
        self.source_weight(
            &q_name,
            g.q_split_rows,
            g.hidden,
            mode,
            WeightCategory::Dense,
        )?;
        self.source_weight(
            &q_name,
            g.q_split_rows,
            g.hidden,
            mode,
            WeightCategory::Dense,
        )?;
        self.dense_weight(&format!("{base}.attn_k.weight"), &[g.kv_rows, g.hidden])?;
        self.dense_weight(&format!("{base}.attn_v.weight"), &[g.kv_rows, g.hidden])?;
        self.dense_weight(&format!("{base}.attn_output.weight"), &[g.o_rows, g.o_cols])?;
        self.buffer_compute(&format!("{base}.attn_q_norm.weight"), &[g.head_dim])?;
        self.buffer_compute(&format!("{base}.attn_k_norm.weight"), &[g.head_dim])?;
        let indexer = format!("{base}.indexer");
        let index_q = format!("{indexer}.q_proj.weight");
        let index_k = format!("{indexer}.k_proj.weight");
        self.check_tensor(&index_q, &[g.indexer_q_rows, g.hidden])?;
        self.check_tensor(&index_k, &[g.indexer_k_rows, g.hidden])?;
        self.source_weight(
            &index_q,
            g.indexer_q_rows,
            g.hidden,
            Qwen4WeightQuant::Dense,
            WeightCategory::Dense,
        )?;
        self.source_weight(
            &index_k,
            g.indexer_k_rows,
            g.hidden,
            Qwen4WeightQuant::Dense,
            WeightCategory::Dense,
        )?;
        self.buffer_compute(&format!("{indexer}.q_norm.weight"), &[g.indexer_head_dim])?;
        self.buffer_compute(&format!("{indexer}.k_norm.weight"), &[g.indexer_head_dim])?;
        Ok(())
    }

    pub(super) fn moe_gguf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        let mode = self.dense;
        let expert_mode = self.experts;
        self.dense_weight(
            &format!("{base}.ffn_gate_inp.weight"),
            &[g.num_experts, g.hidden],
        )?;
        let shared_gate_name = format!("{base}.ffn_gate_shexp.weight");
        let shared_up_name = format!("{base}.ffn_up_shexp.weight");
        self.check_tensor(&shared_gate_name, &[g.shared, g.hidden])?;
        self.check_tensor(&shared_up_name, &[g.shared, g.hidden])?;
        self.concat_source_weight(
            &[&shared_gate_name, &shared_up_name],
            g.two_shared,
            g.hidden,
            mode,
            WeightCategory::Dense,
        )?;
        self.dense_weight(
            &format!("{base}.ffn_down_shexp.weight"),
            &[g.hidden, g.shared],
        )?;
        let shared_gate = format!("{base}.ffn_gate_inp_shexp.weight");
        let shared_gate_shape = self
            .reader
            .shape(&shared_gate)
            .map_err(|error| ModelError::Weights(error.to_string()))?;
        let hidden_shape = [g.hidden];
        let row_hidden_shape = [1, g.hidden];
        if shared_gate_shape != hidden_shape.as_slice()
            && shared_gate_shape != row_hidden_shape.as_slice()
        {
            return Err(ModelError::Weights(format!(
                "tensor '{shared_gate}' has shape {shared_gate_shape:?}, expected [{}] or [1, {}]",
                g.hidden, g.hidden
            )));
        }
        self.add_prepared(1, g.hidden, mode, WeightCategory::Dense)?;
        self.check_tensor(
            &format!("{base}.ffn_down_exps.weight"),
            &[g.num_experts, g.hidden, g.intermediate],
        )?;
        self.add_prepared_times(
            g.hidden,
            g.intermediate,
            expert_mode,
            g.num_experts,
            WeightCategory::Expert,
        )?;
        let fused = format!("{base}.ffn_gate_up_exps.weight");
        if self.reader.has_tensor(&fused) {
            self.check_tensor(&fused, &[g.num_experts, g.two_intermediate, g.hidden])?;
        } else {
            self.check_tensor(
                &format!("{base}.ffn_gate_exps.weight"),
                &[g.num_experts, g.intermediate, g.hidden],
            )?;
            self.check_tensor(
                &format!("{base}.ffn_up_exps.weight"),
                &[g.num_experts, g.intermediate, g.hidden],
            )?;
        }
        self.add_prepared_times(
            g.two_intermediate,
            g.hidden,
            expert_mode,
            g.num_experts,
            WeightCategory::Expert,
        )?;
        Ok(())
    }

    pub(super) fn ple_gguf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        self.dense_weight(
            &format!("{base}_key.weight"),
            &[g.hc_hidden, g.ple_embed_dim],
        )?;
        self.dense_weight(
            &format!("{base}_value.weight"),
            &[g.hidden, g.ple_embed_dim],
        )?;
        for norm in ["norm_key", "norm_query", "norm_conv"] {
            self.buffer_compute(&format!("{base}_{norm}.weight"), &[g.hc_hidden])?;
        }
        self.buffer_compute(
            &format!("{base}_conv1d.weight"),
            &[g.hc_hidden, g.ple_kernel],
        )?;
        Ok(())
    }
}
