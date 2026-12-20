// SPDX-License-Identifier: Apache-2.0

//! Prepared-weight inventory and byte estimation for Qwen4 target weights.

use kestrel_weights::WeightReader;

use super::super::config::{Qwen4LayerKind, Qwen4TextConfig};
use super::super::options::{Qwen4LoadOptions, Qwen4WeightQuant};
use super::super::weights::{ExpertLayout, default_expert_layout};
use crate::ModelError;
use crate::device;
use crate::validate::compute_elem_size;

use super::weights_helpers::{
    F32_BYTES, Geometry, native_gguf_matrix_bytes, quant_concat_bytes, quant_linear_bytes,
    quant_packed_experts_bytes, quant_selected_bytes,
};
pub(super) use super::weights_helpers::{
    checked_add, checked_add_many, prepared_matrix_bytes, product, to_u64,
};

mod gguf;

/// Prepared target-weight bytes split into dense/non-routed weights (including
/// shared experts and the RoPE cache) and routed expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4WeightBreakdown {
    pub dense_weight_bytes: u64,
    pub expert_weight_bytes: u64,
}

#[derive(Clone, Copy)]
enum WeightCategory {
    Dense,
    Expert,
}

struct WeightAccumulator<'a> {
    config: &'a Qwen4TextConfig,
    reader: &'a WeightReader,
    geometry: Geometry,
    elem_size: u64,
    dense: Qwen4WeightQuant,
    experts: Qwen4WeightQuant,
    dense_bytes: u64,
    expert_bytes: u64,
    total: u64,
}

impl WeightAccumulator<'_> {
    fn add(&mut self, bytes: u64, category: WeightCategory) -> Result<(), ModelError> {
        let category_total = match category {
            WeightCategory::Dense => &mut self.dense_bytes,
            WeightCategory::Expert => &mut self.expert_bytes,
        };
        *category_total = category_total.checked_add(bytes).ok_or_else(|| {
            ModelError::Weights("Qwen4 weight estimate overflows u64".to_string())
        })?;
        self.total = self.total.checked_add(bytes).ok_or_else(|| {
            ModelError::Weights("Qwen4 weight estimate overflows u64".to_string())
        })?;
        Ok(())
    }

    fn check_tensor(&self, name: &str, expected: &[u64]) -> Result<(), ModelError> {
        let shape = self
            .reader
            .shape(name)
            .map_err(|error| ModelError::Weights(error.to_string()))?;
        if shape != expected {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' has shape {shape:?}, expected {expected:?}"
            )));
        }
        Ok(())
    }

    fn add_prepared(
        &mut self,
        rows: u64,
        cols: u64,
        mode: Qwen4WeightQuant,
        category: WeightCategory,
    ) -> Result<(), ModelError> {
        let bytes = prepared_matrix_bytes(rows, cols, mode, self.elem_size)?;
        self.add(bytes, category)
    }

    fn add_prepared_times(
        &mut self,
        rows: u64,
        cols: u64,
        mode: Qwen4WeightQuant,
        count: u64,
        category: WeightCategory,
    ) -> Result<(), ModelError> {
        let bytes = prepared_matrix_bytes(rows, cols, mode, self.elem_size)?;
        let total = bytes.checked_mul(count).ok_or_else(|| {
            ModelError::Weights("Qwen4 prepared expert estimate overflows u64".to_string())
        })?;
        self.add(total, category)
    }

    fn weight_with_mode(
        &mut self,
        name: &str,
        shape: &[u64],
        mode: Qwen4WeightQuant,
        category: WeightCategory,
    ) -> Result<(), ModelError> {
        let [rows, cols] = shape else {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' must be rank 2, got shape {shape:?}"
            )));
        };
        if let Some(bytes) =
            quant_linear_bytes(self.reader, name, *rows, *cols, mode, self.elem_size)?
        {
            return self.add(bytes, category);
        }
        self.check_tensor(name, shape)?;
        self.add_prepared(*rows, *cols, mode, category)
    }

    fn dense_weight(&mut self, name: &str, shape: &[u64]) -> Result<(), ModelError> {
        let [rows, cols] = shape else {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' must be rank 2, got shape {shape:?}"
            )));
        };
        if let Some(bytes) =
            quant_linear_bytes(self.reader, name, *rows, *cols, self.dense, self.elem_size)?
        {
            return self.add(bytes, WeightCategory::Dense);
        }
        self.check_tensor(name, shape)?;
        let mode = self.dense;
        let bytes = match native_gguf_matrix_bytes(self.reader, name, *rows, *cols)? {
            Some(bytes) => bytes,
            None => prepared_matrix_bytes(*rows, *cols, mode, self.elem_size)?,
        };
        self.add(bytes, WeightCategory::Dense)
    }

    fn hf_concat_weight(
        &mut self,
        names: &[&str],
        rows_per: u64,
        cols: u64,
        mode: Qwen4WeightQuant,
        category: WeightCategory,
    ) -> Result<(), ModelError> {
        let rows = rows_per
            .checked_mul(names.len() as u64)
            .ok_or_else(|| ModelError::Weights("Qwen4 concat rows overflow".to_string()))?;
        if let Some(bytes) =
            quant_concat_bytes(self.reader, names, rows, cols, mode, self.elem_size)?
        {
            return self.add(bytes, category);
        }
        for &name in names {
            self.check_tensor(name, &[rows_per, cols])?;
        }
        self.add_prepared(rows, cols, mode, category)
    }

    fn buffer_compute(&mut self, name: &str, shape: &[u64]) -> Result<(), ModelError> {
        self.check_tensor(name, shape)?;
        let bytes = device::shape_bytes(shape, self.elem_size)?;
        self.add(bytes, WeightCategory::Dense)
    }

    fn buffer_f32(&mut self, name: &str, shape: &[u64]) -> Result<(), ModelError> {
        self.check_tensor(name, shape)?;
        let bytes = device::shape_bytes(shape, F32_BYTES)?;
        self.add(bytes, WeightCategory::Dense)
    }

    fn hf_top(&mut self) -> Result<(), ModelError> {
        let g = self.geometry;
        let prefix = self.config.tensor_prefix();
        self.dense_weight(
            &format!("{prefix}embed_tokens.weight"),
            &[g.vocab, g.hidden],
        )?;
        if !self.config.tie_word_embeddings {
            self.dense_weight("lm_head.weight", &[g.vocab, g.hidden])?;
        }
        Ok(())
    }

    fn hc_hf(&mut self, base: &str, with_inject: bool) -> Result<(), ModelError> {
        let g = self.geometry;
        self.buffer_compute(&format!("{base}.hc_norm.weight"), &[g.hc_hidden])?;
        self.dense_weight(
            &format!("{base}.input_mix_weight_down.weight"),
            &[g.lowrank, g.hc_hidden],
        )?;
        self.dense_weight(
            &format!("{base}.input_mix_weight_up.weight"),
            &[g.hc_hidden, g.lowrank],
        )?;
        if with_inject {
            self.dense_weight(
                &format!("{base}.block_inject_weight.weight"),
                &[g.hc_count, g.hc_hidden],
            )?;
        }
        Ok(())
    }

    fn linear_hf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        self.dense_weight(
            &format!("{base}.in_proj_qkv.weight"),
            &[g.conv_dim, g.hidden],
        )?;
        self.dense_weight(
            &format!("{base}.in_proj_z.weight"),
            &[g.value_dim, g.hidden],
        )?;
        self.dense_weight(
            &format!("{base}.in_proj_b.weight"),
            &[g.num_value_heads, g.hidden],
        )?;
        self.dense_weight(
            &format!("{base}.in_proj_a.weight"),
            &[g.num_value_heads, g.hidden],
        )?;
        self.buffer_compute(
            &format!("{base}.conv1d.weight"),
            &[g.conv_dim, 1, g.conv_kernel],
        )?;
        self.buffer_f32(&format!("{base}.dt_bias"), &[g.num_value_heads])?;
        self.buffer_f32(&format!("{base}.A_log"), &[g.num_value_heads])?;
        self.buffer_compute(&format!("{base}.norm.weight"), &[g.value_head_dim])?;
        self.dense_weight(&format!("{base}.out_proj.weight"), &[g.hidden, g.value_dim])?;
        Ok(())
    }

    fn attn_hf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        let mode = self.dense;
        let q_name = format!("{base}.q_proj.weight");
        if let Some(bytes) = quant_selected_bytes(
            self.reader,
            &q_name,
            g.q_split_rows,
            g.hidden,
            mode,
            self.elem_size,
        )? {
            self.add(bytes, WeightCategory::Dense)?;
            self.add(bytes, WeightCategory::Dense)?;
        } else {
            self.check_tensor(&q_name, &[g.q_rows, g.hidden])?;
            self.add_prepared(g.q_split_rows, g.hidden, mode, WeightCategory::Dense)?;
            self.add_prepared(g.q_split_rows, g.hidden, mode, WeightCategory::Dense)?;
        }
        self.dense_weight(&format!("{base}.k_proj.weight"), &[g.kv_rows, g.hidden])?;
        self.dense_weight(&format!("{base}.v_proj.weight"), &[g.kv_rows, g.hidden])?;
        self.dense_weight(&format!("{base}.o_proj.weight"), &[g.o_rows, g.o_cols])?;
        self.buffer_compute(&format!("{base}.q_norm.weight"), &[g.head_dim])?;
        self.buffer_compute(&format!("{base}.k_norm.weight"), &[g.head_dim])?;
        let indexer = format!("{base}.indexer");
        let index_qk_name = format!("{indexer}.index_qk_proj.weight");
        let index_q_bytes = quant_selected_bytes(
            self.reader,
            &index_qk_name,
            g.indexer_q_rows,
            g.hidden,
            self.dense,
            self.elem_size,
        )?;
        let index_k_bytes = quant_selected_bytes(
            self.reader,
            &index_qk_name,
            g.indexer_k_rows,
            g.hidden,
            self.dense,
            self.elem_size,
        )?;
        match (index_q_bytes, index_k_bytes) {
            (Some(q_bytes), Some(k_bytes)) => {
                self.add(q_bytes, WeightCategory::Dense)?;
                self.add(k_bytes, WeightCategory::Dense)?;
            }
            _ => {
                self.check_tensor(&index_qk_name, &[g.indexer_qk_rows, g.hidden])?;
                self.add_prepared(
                    g.indexer_q_rows,
                    g.hidden,
                    Qwen4WeightQuant::Dense,
                    WeightCategory::Dense,
                )?;
                self.add_prepared(
                    g.indexer_k_rows,
                    g.hidden,
                    Qwen4WeightQuant::Dense,
                    WeightCategory::Dense,
                )?;
            }
        }
        self.buffer_compute(
            &format!("{indexer}.q_layernorm.weight"),
            &[g.indexer_head_dim],
        )?;
        self.buffer_compute(
            &format!("{indexer}.k_layernorm.weight"),
            &[g.indexer_head_dim],
        )?;
        Ok(())
    }

    fn moe_hf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        let mode = self.dense;
        let expert_mode = self.experts;
        self.dense_weight(&format!("{base}.gate.weight"), &[g.num_experts, g.hidden])?;
        let shared_gate = format!("{base}.shared_expert.gate_proj.weight");
        let shared_up = format!("{base}.shared_expert.up_proj.weight");
        self.hf_concat_weight(
            &[&shared_gate, &shared_up],
            g.shared,
            g.hidden,
            mode,
            WeightCategory::Dense,
        )?;
        self.dense_weight(
            &format!("{base}.shared_expert.down_proj.weight"),
            &[g.hidden, g.shared],
        )?;
        self.dense_weight(&format!("{base}.shared_expert_gate.weight"), &[1, g.hidden])?;
        match default_expert_layout(self.config) {
            ExpertLayout::PerExpert => {
                for expert in 0..self.config.num_experts {
                    let expert_base = format!("{base}.experts.{expert}");
                    let gate = format!("{expert_base}.gate_proj.weight");
                    let up = format!("{expert_base}.up_proj.weight");
                    self.hf_concat_weight(
                        &[&gate, &up],
                        g.intermediate,
                        g.hidden,
                        expert_mode,
                        WeightCategory::Expert,
                    )?;
                    self.weight_with_mode(
                        &format!("{expert_base}.down_proj.weight"),
                        &[g.hidden, g.intermediate],
                        expert_mode,
                        WeightCategory::Expert,
                    )?;
                }
            }
            ExpertLayout::Packed => {
                let gate_prefix = format!("{base}.experts.gate_up_proj");
                let down_prefix = format!("{base}.experts.down_proj");
                if let Some((gate_bytes, down_bytes)) = quant_packed_experts_bytes(
                    self.reader,
                    &gate_prefix,
                    &down_prefix,
                    g.two_intermediate,
                    g.hidden,
                    g.hidden,
                    g.intermediate,
                    g.num_experts,
                    expert_mode,
                    self.elem_size,
                )? {
                    self.add(gate_bytes, WeightCategory::Expert)?;
                    self.add(down_bytes, WeightCategory::Expert)?;
                } else {
                    self.check_tensor(
                        &gate_prefix,
                        &[g.num_experts, g.two_intermediate, g.hidden],
                    )?;
                    self.add_prepared_times(
                        g.two_intermediate,
                        g.hidden,
                        expert_mode,
                        g.num_experts,
                        WeightCategory::Expert,
                    )?;
                    self.check_tensor(&down_prefix, &[g.num_experts, g.hidden, g.intermediate])?;
                    self.add_prepared_times(
                        g.hidden,
                        g.intermediate,
                        expert_mode,
                        g.num_experts,
                        WeightCategory::Expert,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn ple_hf(&mut self, base: &str) -> Result<(), ModelError> {
        let g = self.geometry;
        self.dense_weight(
            &format!("{base}.key_proj.weight"),
            &[g.hc_hidden, g.ple_embed_dim],
        )?;
        self.dense_weight(
            &format!("{base}.value_proj.weight"),
            &[g.hidden, g.ple_embed_dim],
        )?;
        for norm in ["norm_key", "norm_query", "norm_conv"] {
            self.buffer_compute(&format!("{base}.{norm}.weight"), &[g.hc_hidden])?;
        }
        self.buffer_compute(
            &format!("{base}.conv1d.weight"),
            &[g.hc_hidden, 1, g.ple_kernel],
        )?;
        Ok(())
    }

    fn layer(&mut self, layer_idx: usize) -> Result<(), ModelError> {
        let kind = self.config.layer_kind(layer_idx).ok_or_else(|| {
            ModelError::Config(format!("missing layer kind for layer {layer_idx}"))
        })?;
        let has_ple = self.config.is_ple_layer(layer_idx);
        if self.reader.is_gguf() {
            let base = format!("blk.{layer_idx}");
            self.hc_gguf(&format!("{base}.hc_attn"), true)?;
            self.hc_gguf(&format!("{base}.hc_ffn"), true)?;
            match kind {
                Qwen4LayerKind::LinearAttention => self.linear_gguf(&base)?,
                Qwen4LayerKind::IndexedAttention => self.attn_gguf(&base)?,
            }
            self.moe_gguf(&base)?;
            if has_ple {
                self.ple_gguf(&format!("{base}.ple"))?;
            }
        } else {
            let base = format!("{}layers.{layer_idx}", self.config.tensor_prefix());
            self.hc_hf(&format!("{base}.attn_hyper_connection"), true)?;
            self.hc_hf(&format!("{base}.mlp_hyper_connection"), true)?;
            match kind {
                Qwen4LayerKind::LinearAttention => {
                    self.linear_hf(&format!("{base}.linear_attn"))?
                }
                Qwen4LayerKind::IndexedAttention => self.attn_hf(&format!("{base}.self_attn"))?,
            }
            self.moe_hf(&format!("{base}.mlp"))?;
            if has_ple {
                self.ple_hf(&format!("{base}.ple"))?;
            }
        }
        Ok(())
    }
}

/// Estimates resident device bytes for Qwen4 weights prepared with `options`
/// and `compute_dtype` without reading tensor data. The host-only PLE n-gram
/// table, paged KV cache, and forward workspaces are excluded; the F32 RoPE
/// cache sized by `max_context` is included.
pub fn estimate_qwen4_weight_bytes(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
    options: Qwen4LoadOptions,
    compute_dtype: u32,
    max_context: usize,
) -> Result<u64, ModelError> {
    accumulate_qwen4_weights(config, reader, options, compute_dtype, max_context)
        .map(|acc| acc.total)
}

/// Splits the same prepared-weight estimate into dense/non-routed bytes
/// (including shared experts and the RoPE cache) and routed-expert bytes.
pub fn estimate_qwen4_weight_breakdown(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
    options: Qwen4LoadOptions,
    compute_dtype: u32,
    max_context: usize,
) -> Result<Qwen4WeightBreakdown, ModelError> {
    let acc = accumulate_qwen4_weights(config, reader, options, compute_dtype, max_context)?;
    Ok(Qwen4WeightBreakdown {
        dense_weight_bytes: acc.dense_bytes,
        expert_weight_bytes: acc.expert_bytes,
    })
}

fn accumulate_qwen4_weights<'a>(
    config: &'a Qwen4TextConfig,
    reader: &'a WeightReader,
    options: Qwen4LoadOptions,
    compute_dtype: u32,
    max_context: usize,
) -> Result<WeightAccumulator<'a>, ModelError> {
    if max_context == 0 {
        return Err(ModelError::Config(
            "max_context must be positive, got 0".to_string(),
        ));
    }
    let elem_size = compute_elem_size(compute_dtype)?;
    let geometry = Geometry::new(config)?;
    let mut acc = WeightAccumulator {
        config,
        reader,
        geometry,
        elem_size,
        dense: options.dense,
        experts: options.experts,
        dense_bytes: 0,
        expert_bytes: 0,
        total: 0,
    };
    if reader.is_gguf() {
        acc.gguf_top()?;
    } else {
        acc.hf_top()?;
    }
    let rotary_rows = to_u64(max_context, "max_context")?;
    let rotary_bytes = device::shape_bytes(&[rotary_rows, geometry.rotary_dim], F32_BYTES)?;
    acc.add(rotary_bytes, WeightCategory::Dense)?;
    if let Some(vision) = config.vision.as_ref()
        && let Some(bytes) = super::vision::estimate_vision_weight_bytes(vision, reader, elem_size)?
    {
        acc.add(bytes, WeightCategory::Dense)?;
    }
    self_mixer(&mut acc)?;
    for layer_idx in 0..config.num_hidden_layers {
        acc.layer(layer_idx)?;
    }
    Ok(acc)
}

fn self_mixer(acc: &mut WeightAccumulator<'_>) -> Result<(), ModelError> {
    if acc.reader.is_gguf() {
        acc.hc_gguf("output_hc", false)
    } else {
        let base = format!("{}hyper_connection_mixer", acc.config.tensor_prefix());
        acc.hc_hf(&base, false)
    }
}
