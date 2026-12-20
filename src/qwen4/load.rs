// SPDX-License-Identifier: Apache-2.0

//! Host weight loader for Qwen4-MoE text models.

use std::sync::Arc;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_weights::{WeightReader, encode_f32_values};

use super::helpers::rotary_cache_values;
use super::ngram::NgramConfig;
use super::options::Qwen4WeightQuant;
use super::ple_table::PleHostTable;
use super::state::{
    AttentionWeights, DenseAttentionWeights, HcWeights, LayerWeights, LinearWeights, LoadSettings,
    MoeWeights, PleWeights, Qwen4Weights, RoutedExperts,
};
use super::weight_prep::WeightPreparer;
use super::weights::{
    ExpertLayout, default_expert_layout, effective_gamma, merge_gate_up_names, q_proj_row_indices,
};
use crate::ModelError;
use crate::device;
use crate::error::{backend_error, weight_error};

const F32_BYTES: u64 = 4;

mod helpers;
use helpers::{check_bytes_len, reserve_weights, zero_buffer};

pub(super) fn load_weights(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    settings: &LoadSettings<'_>,
) -> Result<Qwen4Weights, ModelError> {
    let weights = if reader.is_gguf() {
        super::gguf_load::load_gguf_weights(ctx, stream, reader, settings)?
    } else {
        let loader = Loader {
            ctx,
            stream,
            reader,
            settings,
            prep: WeightPreparer::new(ctx, reader, settings.compute_dtype),
        };
        loader.load()?
    };
    stream.sync().map_err(backend_error)?;
    Ok(weights)
}

struct Loader<'a> {
    ctx: &'a Context,
    stream: &'a Stream,
    reader: &'a WeightReader,
    settings: &'a LoadSettings<'a>,
    prep: WeightPreparer<'a>,
}

impl Loader<'_> {
    fn load(&self) -> Result<Qwen4Weights, ModelError> {
        let config = self.settings.config;
        let hidden = self.dim(config.hidden_size, "hidden_size")?;
        let vocab = self.dim(config.vocab_size, "vocab_size")?;
        let embed = self.load_dense_prepared(
            &format!("{}embed_tokens.weight", config.tensor_prefix()),
            &[vocab, hidden],
        )?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(self.load_dense_prepared("lm_head.weight", &[vocab, hidden])?)
        };
        let rotary = rotary_cache_values(
            self.settings.max_context,
            config.rotary_dim,
            config.rope_theta,
        )?;
        let cos_sin_cache =
            device::upload_bytes(self.ctx, self.stream, &device::f32s_to_ne_bytes(&rotary))?;
        let final_mixer = self.load_hc(
            &format!("{}hyper_connection_mixer", config.tensor_prefix()),
            false,
        )?;
        let ple_table = if config.ple_layer_ids.is_empty() {
            None
        } else {
            Some(Arc::new(self.load_ple_table()?))
        };
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(config.num_hidden_layers)
            .map_err(|_| ModelError::Backend("failed to reserve layer weights".to_string()))?;
        for layer_idx in 0..config.num_hidden_layers {
            layers.push(self.load_layer(layer_idx)?);
        }
        Ok(Qwen4Weights {
            embed,
            lm_head,
            cos_sin_cache,
            final_mixer,
            layers,
            ple_table,
        })
    }

    fn load_layer(&self, layer_idx: usize) -> Result<LayerWeights, ModelError> {
        let config = self.settings.config;
        let base = format!("{}layers.{layer_idx}", config.tensor_prefix());
        let attn_hc = self.load_hc(&format!("{base}.attn_hyper_connection"), true)?;
        let mlp_hc = self.load_hc(&format!("{base}.mlp_hyper_connection"), true)?;
        let attention = if self.is_indexed(layer_idx) {
            AttentionWeights::Indexed(self.load_attention(&base)?)
        } else {
            AttentionWeights::Linear(self.load_linear(&base)?)
        };
        let moe = self.load_moe(&base, layer_idx)?;
        let ple = if config.is_ple_layer(layer_idx) {
            Some(self.load_ple(&base, layer_idx)?)
        } else {
            None
        };
        Ok(LayerWeights {
            attn_hc,
            mlp_hc,
            attention,
            moe,
            ple,
        })
    }

    fn is_indexed(&self, layer_idx: usize) -> bool {
        self.settings.config.layer_kind(layer_idx)
            == Some(super::config::Qwen4LayerKind::IndexedAttention)
    }

    fn load_hc(&self, base: &str, with_inject: bool) -> Result<HcWeights, ModelError> {
        let config = self.settings.config;
        let hc_hidden = self.dim(config.hc_hidden(), "hc_hidden")?;
        let lowrank = self.dim(config.hc_lowrank, "hc_lowrank")?;
        let hc_count = self.dim(config.hc_count, "hc_count")?;
        let norm = self.load_effective_gamma(&format!("{base}.hc_norm.weight"), &[hc_hidden])?;
        let down = self.load_dense_prepared(
            &format!("{base}.input_mix_weight_down.weight"),
            &[lowrank, hc_hidden],
        )?;
        let up = self.load_dense_prepared(
            &format!("{base}.input_mix_weight_up.weight"),
            &[hc_hidden, lowrank],
        )?;
        let inject = if with_inject {
            Some(self.load_dense_prepared(
                &format!("{base}.block_inject_weight.weight"),
                &[hc_count, hc_hidden],
            )?)
        } else {
            None
        };
        Ok(HcWeights {
            norm,
            down,
            up,
            inject,
        })
    }

    fn load_linear(&self, base: &str) -> Result<LinearWeights, ModelError> {
        let config = self.settings.config;
        let attn = format!("{base}.linear_attn");
        let hidden = self.dim(config.hidden_size, "hidden_size")?;
        let conv_dim = self.dim(config.conv_dim(), "conv_dim")?;
        let value_dim = self.dim(config.value_dim(), "value_dim")?;
        let num_v_heads = self.dim(config.linear_num_value_heads, "linear_num_value_heads")?;
        let key_head_dim = self.dim(config.linear_key_head_dim, "linear_key_head_dim")?;
        let value_head_dim = self.dim(config.linear_value_head_dim, "linear_value_head_dim")?;
        let kernel = self.dim(config.linear_conv_kernel_dim, "linear_conv_kernel_dim")?;
        let state_slots = self.dim(self.settings.total_state_slots, "state_slots")?;
        if kernel < 1 {
            return Err(ModelError::Config(
                "linear_conv_kernel_dim must be positive".to_string(),
            ));
        }
        let in_proj_qkv =
            self.load_dense_prepared(&format!("{attn}.in_proj_qkv.weight"), &[conv_dim, hidden])?;
        let in_proj_z =
            self.load_dense_prepared(&format!("{attn}.in_proj_z.weight"), &[value_dim, hidden])?;
        let in_proj_b =
            self.load_dense_prepared(&format!("{attn}.in_proj_b.weight"), &[num_v_heads, hidden])?;
        let in_proj_a =
            self.load_dense_prepared(&format!("{attn}.in_proj_a.weight"), &[num_v_heads, hidden])?;
        let conv_weight =
            self.load_converted_buffer(&format!("{attn}.conv1d.weight"), &[conv_dim, 1, kernel])?;
        let dt_bias = self.load_f32_buffer(&format!("{attn}.dt_bias"), &[num_v_heads])?;
        let a_log = self.load_f32_buffer(&format!("{attn}.A_log"), &[num_v_heads])?;
        let norm_weight =
            self.load_converted_buffer(&format!("{attn}.norm.weight"), &[value_head_dim])?;
        let out_proj =
            self.load_dense_prepared(&format!("{attn}.out_proj.weight"), &[hidden, value_dim])?;
        let conv_state = device::alloc_shape(
            self.ctx,
            &[state_slots, conv_dim, kernel - 1],
            self.settings.elem_size,
        )?;
        zero_buffer(self.ctx, self.stream, &conv_state)?;
        let ssm_state = device::alloc_shape(
            self.ctx,
            &[state_slots, num_v_heads, key_head_dim, value_head_dim],
            F32_BYTES,
        )?;
        zero_buffer(self.ctx, self.stream, &ssm_state)?;
        Ok(LinearWeights {
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv_weight,
            dt_bias,
            a_log,
            norm_weight,
            out_proj,
            conv_state,
            ssm_state,
        })
    }

    fn load_attention(&self, base: &str) -> Result<DenseAttentionWeights, ModelError> {
        let config = self.settings.config;
        let attn = format!("{base}.self_attn");
        let hidden = self.dim(config.hidden_size, "hidden_size")?;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let q_rows = self.dim(config.q_proj_rows(), "q_proj_rows")?;
        let kv_rows = self.dim(config.kv_proj_rows(), "kv_proj_rows")?;
        let head_dim_u64 = self.dim(head_dim, "head_dim")?;
        let num_heads_u64 = self.dim(num_heads, "num_attention_heads")?;
        let num_kv_heads_u64 = self.dim(num_kv_heads, "num_key_value_heads")?;
        let o_shape = config.o_proj_shape();
        let o_rows = self.dim(o_shape[0], "o_proj_rows")?;
        let o_cols = self.dim(o_shape[1], "o_proj_cols")?;

        let q_name = format!("{attn}.q_proj.weight");
        let q_shape = [q_rows, hidden];
        let (q_indices, gate_indices) = q_proj_row_indices(num_heads, head_dim);
        let selected_rows = device::checked_mul(num_heads_u64, head_dim_u64, "q output rows")?;
        if u64::try_from(q_indices.len()).ok() != Some(selected_rows)
            || u64::try_from(gate_indices.len()).ok() != Some(selected_rows)
            || selected_rows.checked_mul(2) != Some(q_rows)
        {
            return Err(ModelError::Config(
                "q_proj row mapping does not match configured attention geometry".to_string(),
            ));
        }
        let split_shape = [selected_rows, hidden];
        let (q_weight, gate_weight) = if let Some((q_weight, gate_weight)) =
            self.prep.load_quantized_q_proj_split(
                &q_name,
                &q_shape,
                &split_shape,
                &q_indices,
                &gate_indices,
                self.settings.options.dense,
            )? {
            (q_weight, gate_weight)
        } else {
            match self.settings.options.dense {
                Qwen4WeightQuant::Dense => {
                    let q_full = self.read_converted_checked(&q_name, &q_shape)?;
                    let row_bytes =
                        device::checked_mul(hidden, self.settings.elem_size, "q row bytes")?;
                    let q_bytes = select_rows(&q_full, &q_indices, q_rows, row_bytes, &q_name)?;
                    let gate_bytes =
                        select_rows(&q_full, &gate_indices, q_rows, row_bytes, &q_name)?;
                    let q_weight =
                        self.prepare_from_bytes(&format!("{q_name}[q]"), &split_shape, &q_bytes)?;
                    let gate_weight = self.prepare_from_bytes(
                        &format!("{q_name}[gate]"),
                        &split_shape,
                        &gate_bytes,
                    )?;
                    (q_weight, gate_weight)
                }
                mode => {
                    self.require_shape(&q_name, &q_shape)?;
                    let values = self.reader.read_f32(&q_name).map_err(weight_error)?;
                    let cols = usize::try_from(hidden).map_err(|_| {
                        ModelError::Weights("q_proj columns exceed usize".to_string())
                    })?;
                    let expected = usize::try_from(q_rows)
                        .ok()
                        .and_then(|rows| rows.checked_mul(cols))
                        .ok_or_else(|| {
                            ModelError::Weights("q_proj value count overflows".to_string())
                        })?;
                    if values.len() != expected {
                        return Err(ModelError::Weights(format!(
                            "tensor '{q_name}' has {} values, expected {expected}",
                            values.len()
                        )));
                    }
                    let select = |indices: &[u64]| -> Result<Vec<f32>, ModelError> {
                        let mut out = Vec::new();
                        out.try_reserve_exact(indices.len() * cols).map_err(|_| {
                            ModelError::Backend("failed to allocate q_proj split rows".to_string())
                        })?;
                        for &row in indices {
                            let start = usize::try_from(row)
                                .ok()
                                .and_then(|row| row.checked_mul(cols))
                                .ok_or_else(|| {
                                    ModelError::Weights("q_proj row overflows".to_string())
                                })?;
                            let slice = values.get(start..start + cols).ok_or_else(|| {
                                ModelError::Weights(format!("q_proj row {row} is out of range"))
                            })?;
                            out.extend_from_slice(slice);
                        }
                        Ok(out)
                    };
                    let q_values = select(&q_indices)?;
                    let gate_values = select(&gate_indices)?;
                    let q_weight = self.prep.prepare_f32_values(
                        &format!("{q_name}[q]"),
                        &split_shape,
                        &q_values,
                        mode,
                    )?;
                    let gate_weight = self.prep.prepare_f32_values(
                        &format!("{q_name}[gate]"),
                        &split_shape,
                        &gate_values,
                        mode,
                    )?;
                    (q_weight, gate_weight)
                }
            }
        };
        let k_weight =
            self.load_dense_prepared(&format!("{attn}.k_proj.weight"), &[kv_rows, hidden])?;
        let v_weight =
            self.load_dense_prepared(&format!("{attn}.v_proj.weight"), &[kv_rows, hidden])?;
        let o_weight =
            self.load_dense_prepared(&format!("{attn}.o_proj.weight"), &[o_rows, o_cols])?;
        let q_norm =
            self.load_effective_gamma(&format!("{attn}.q_norm.weight"), &[head_dim_u64])?;
        let k_norm =
            self.load_effective_gamma(&format!("{attn}.k_norm.weight"), &[head_dim_u64])?;
        let num_kv_blocks = self.dim(self.settings.num_kv_blocks, "num_kv_blocks")?;
        let block_size = self.dim(self.settings.block_size, "block_size")?;
        let kv_shape = [num_kv_blocks, block_size, num_kv_heads_u64, head_dim_u64];
        let (k_cache, v_cache) = if self.settings.kv_tier_enabled {
            (None, None)
        } else {
            let k_cache = device::alloc_shape(self.ctx, &kv_shape, self.settings.elem_size)?;
            zero_buffer(self.ctx, self.stream, &k_cache)?;
            let v_cache = device::alloc_shape(self.ctx, &kv_shape, self.settings.elem_size)?;
            zero_buffer(self.ctx, self.stream, &v_cache)?;
            (Some(k_cache), Some(v_cache))
        };

        let indexer = super::indexer::load_hf(
            self.ctx,
            self.stream,
            self.reader,
            self.settings,
            &self.prep,
            &attn,
            hidden,
        )?;
        Ok(DenseAttentionWeights {
            q_weight,
            gate_weight,
            k_weight,
            v_weight,
            o_weight,
            q_norm,
            k_norm,
            index_q_weight: indexer.q_weight,
            index_k_weight: indexer.k_weight,
            index_q_norm: indexer.q_norm,
            index_k_norm: indexer.k_norm,
            index_pooled_keys: indexer.pooled_keys,
            index_tail_keys: indexer.tail_keys,
            index_tail_group_start_pos: indexer.tail_group_start_pos,
            k_cache,
            v_cache,
        })
    }

    fn load_ple_table(&self) -> Result<PleHostTable, ModelError> {
        let config = self.settings.config;
        let ple_idx = config
            .ple_layer_index()
            .ok_or_else(|| ModelError::Config("PLE layer index is missing".to_string()))?;
        let ngram = NgramConfig::for_layer(config, ple_idx)?;
        let embed_base = format!(
            "{}layers.{ple_idx}.ple.ple_embedding",
            config.tensor_prefix()
        );
        let ngram_size = self.dim(config.ngram_size, "ngram_size")?;
        let ngram_heads = self.dim(ngram.ngram_heads, "ngram_heads")?;
        let head_dim = self.dim(ngram.head_dim_per_ngram, "head_dim_per_ngram")?;
        self.require_shape(&format!("{embed_base}.layer_multipliers"), &[ngram_size])?;
        self.require_shape(&format!("{embed_base}.ngram_heads_offsets"), &[ngram_heads])?;
        self.require_shape(
            &format!("{embed_base}.ngram_heads_vocab_sizes"),
            &[ngram_heads],
        )?;
        let padded_rows = self.dim(ngram.padded_vocab_size, "padded_vocab_size")?;
        let table_shape = [padded_rows, head_dim];
        let shard_count = config.shard_count();
        let shard_names: Vec<String> = if shard_count <= 1 {
            vec![format!("{embed_base}.ngram_embedding.weight")]
        } else {
            if !ngram.padded_vocab_size.is_multiple_of(shard_count) {
                return Err(ModelError::Weights(
                    "padded n-gram vocab size is not divisible by shard count".to_string(),
                ));
            }
            let shard_count_u64 = self.dim(shard_count, "split_ngram_parts")?;
            let shard_rows = padded_rows / shard_count_u64;
            let mut names = Vec::with_capacity(shard_count);
            for shard in 0..shard_count {
                let name = format!("{embed_base}.ngram_embedding.shard_{shard}.weight");
                self.require_shape(&name, &[shard_rows, head_dim])?;
                names.push(name);
            }
            names
        };
        let name_refs: Vec<&str> = shard_names.iter().map(String::as_str).collect();
        let (table_bytes, table_dims) = self
            .reader
            .concat_rows_converted(&name_refs, self.settings.compute_dtype)
            .map_err(weight_error)?;
        if table_dims != table_shape {
            return Err(ModelError::Weights(format!(
                "concatenated n-gram table has shape {table_dims:?}, expected {table_shape:?}"
            )));
        }
        check_bytes_len(
            &format!("{embed_base}.ngram_embedding"),
            &table_bytes,
            &table_shape,
            self.settings.elem_size,
        )?;
        PleHostTable::from_memory(
            table_bytes,
            self.settings.compute_dtype,
            padded_rows,
            head_dim,
        )
    }

    fn load_ple(&self, base: &str, layer_idx: usize) -> Result<PleWeights, ModelError> {
        let config = self.settings.config;
        let ple_base = format!("{base}.ple");
        let ngram = NgramConfig::for_layer(config, layer_idx)?;
        let hidden = self.dim(config.hidden_size, "hidden_size")?;
        let hc_hidden = self.dim(config.hc_hidden(), "hc_hidden")?;
        let ple_embed_dim = self.dim(config.ple_embed_dim, "ple_embed_dim")?;
        let kernel = self.dim(config.ple_conv_kernel_size, "ple_conv_kernel_size")?;
        let dilation = self.dim(config.ngram_size, "ngram_size")?;
        let state_slots = self.dim(self.settings.total_state_slots, "state_slots")?;
        let history = (kernel - 1)
            .checked_mul(dilation)
            .ok_or_else(|| ModelError::Config("PLE conv history length overflows".to_string()))?;
        let key_proj = self.load_dense_prepared(
            &format!("{ple_base}.key_proj.weight"),
            &[hc_hidden, ple_embed_dim],
        )?;
        let value_proj = self.load_dense_prepared(
            &format!("{ple_base}.value_proj.weight"),
            &[hidden, ple_embed_dim],
        )?;
        let norm_key =
            self.load_effective_gamma(&format!("{ple_base}.norm_key.weight"), &[hc_hidden])?;
        let norm_query =
            self.load_effective_gamma(&format!("{ple_base}.norm_query.weight"), &[hc_hidden])?;
        let norm_conv =
            self.load_effective_gamma(&format!("{ple_base}.norm_conv.weight"), &[hc_hidden])?;
        let conv_weight = self.load_converted_buffer(
            &format!("{ple_base}.conv1d.weight"),
            &[hc_hidden, 1, kernel],
        )?;
        let conv_state = device::alloc_shape(
            self.ctx,
            &[state_slots, hc_hidden, history],
            self.settings.elem_size,
        )?;
        zero_buffer(self.ctx, self.stream, &conv_state)?;
        Ok(PleWeights {
            ngram,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
            conv_state,
        })
    }

    fn load_moe(&self, base: &str, layer_idx: usize) -> Result<MoeWeights, ModelError> {
        let config = self.settings.config;
        let mlp = format!("{base}.mlp");
        let hidden = self.dim(config.hidden_size, "hidden_size")?;
        let experts = config.num_experts;
        let intermediate = self.dim(config.moe_intermediate_size, "moe_intermediate_size")?;
        let shared = self.dim(
            config.shared_expert_intermediate_size,
            "shared_expert_intermediate_size",
        )?;
        let dense_mode = self.settings.options.dense;
        let router = self.load_dense_prepared(
            &format!("{mlp}.gate.weight"),
            &[self.dim(experts, "num_experts")?, hidden],
        )?;
        let shared_gate_name = format!("{mlp}.shared_expert.gate_proj.weight");
        let shared_up_name = format!("{mlp}.shared_expert.up_proj.weight");
        let shared_gate_up_shape = [2 * shared, hidden];
        let shared_gate_up = self.prep.load_concat_rows(
            &format!("{mlp}.shared_expert.gate_up"),
            &[&shared_gate_name, &shared_up_name],
            &shared_gate_up_shape,
            dense_mode,
        )?;
        let shared_down = self.prep.load_prepared(
            &format!("{mlp}.shared_expert.down_proj.weight"),
            &[hidden, shared],
            dense_mode,
        )?;
        let shared_gate_weight = self.prep.load_prepared(
            &format!("{mlp}.shared_expert_gate.weight"),
            &[1, hidden],
            dense_mode,
        )?;
        let expert_layout = default_expert_layout(config);
        let routed_experts = if let Some(target) = self.settings.offload {
            let experts = match expert_layout {
                ExpertLayout::PerExpert => super::offload::load_offloaded_hf_experts_per_expert(
                    config,
                    self.reader,
                    target,
                    &mlp,
                    layer_idx,
                    experts,
                    intermediate,
                    hidden,
                )?,
                ExpertLayout::Packed => super::offload::load_offloaded_hf_experts_packed(
                    self.reader,
                    target,
                    &mlp,
                    layer_idx,
                    experts,
                    intermediate,
                    hidden,
                )?,
            };
            RoutedExperts::Offloaded { experts }
        } else {
            let (gate_up, down) = match expert_layout {
                ExpertLayout::PerExpert => {
                    self.load_experts_per_expert(&mlp, layer_idx, experts, intermediate, hidden)?
                }
                ExpertLayout::Packed => {
                    self.load_experts_packed(&mlp, experts, intermediate, hidden)?
                }
            };
            RoutedExperts::Resident { gate_up, down }
        };
        Ok(MoeWeights {
            router,
            experts: routed_experts,
            shared_gate_up,
            shared_down,
            shared_gate_weight,
        })
    }

    fn load_experts_per_expert(
        &self,
        mlp: &str,
        layer_idx: usize,
        experts: usize,
        intermediate: u64,
        hidden: u64,
    ) -> Result<(Vec<PreparedWeight>, Vec<PreparedWeight>), ModelError> {
        let two_intermediate = intermediate
            .checked_mul(2)
            .ok_or_else(|| ModelError::Config("2 * moe_intermediate_size overflows".to_string()))?;
        let mut gate_up_weights = Vec::new();
        reserve_weights(&mut gate_up_weights, experts)?;
        let mut down_weights = Vec::new();
        reserve_weights(&mut down_weights, experts)?;
        let expert_mode = self.settings.options.experts;
        for expert in 0..experts {
            let (gate_name, up_name) = merge_gate_up_names(self.settings.config, layer_idx, expert);
            let shape = [two_intermediate, hidden];
            let prepared = self.prep.load_concat_rows(
                &format!("{mlp}.experts.{expert}.gate_up"),
                &[&gate_name, &up_name],
                &shape,
                expert_mode,
            )?;
            gate_up_weights.push(prepared);
            let down_name = format!("{mlp}.experts.{expert}.down_proj.weight");
            down_weights.push(self.prep.load_prepared(
                &down_name,
                &[hidden, intermediate],
                expert_mode,
            )?);
        }
        Ok((gate_up_weights, down_weights))
    }

    fn load_experts_packed(
        &self,
        mlp: &str,
        experts: usize,
        intermediate: u64,
        hidden: u64,
    ) -> Result<(Vec<PreparedWeight>, Vec<PreparedWeight>), ModelError> {
        let experts_u64 = self.dim(experts, "num_experts")?;
        let two_intermediate = intermediate
            .checked_mul(2)
            .ok_or_else(|| ModelError::Config("2 * moe_intermediate_size overflows".to_string()))?;
        let mode = self.settings.options.experts;
        let gate_up_name = format!("{mlp}.experts.gate_up_proj");
        let gate_up_shape = [experts_u64, two_intermediate, hidden];
        let down_name = format!("{mlp}.experts.down_proj");
        let down_shape = [experts_u64, hidden, intermediate];
        if let Some(pair) = super::packed_quant::load_quantized_packed_experts(
            &self.prep,
            &format!("{mlp}.experts"),
            experts,
            two_intermediate,
            hidden,
            hidden,
            intermediate,
            mode,
        )? {
            return Ok(pair);
        }
        let gate_up_weights = super::weight_prep::load_packed_experts(
            &self.prep,
            self.settings.compute_dtype,
            &gate_up_name,
            &gate_up_shape,
            experts,
            two_intermediate,
            hidden,
            mode,
        )?;
        let down_weights = super::weight_prep::load_packed_experts(
            &self.prep,
            self.settings.compute_dtype,
            &down_name,
            &down_shape,
            experts,
            hidden,
            intermediate,
            mode,
        )?;
        Ok((gate_up_weights, down_weights))
    }

    fn dim(&self, value: usize, what: &str) -> Result<u64, ModelError> {
        device::to_u64(value, what)
    }

    fn require_shape(&self, name: &str, expected: &[u64]) -> Result<(), ModelError> {
        let shape = self.reader.shape(name).map_err(weight_error)?;
        if shape != expected {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' has shape {shape:?}, expected {expected:?}"
            )));
        }
        Ok(())
    }

    fn read_converted_checked(&self, name: &str, shape: &[u64]) -> Result<Vec<u8>, ModelError> {
        self.require_shape(name, shape)?;
        let bytes = self
            .reader
            .read_converted(name, self.settings.compute_dtype)
            .map_err(weight_error)?;
        check_bytes_len(name, &bytes, shape, self.settings.elem_size)?;
        Ok(bytes)
    }

    fn load_dense_prepared(
        &self,
        name: &str,
        expected_shape: &[u64],
    ) -> Result<PreparedWeight, ModelError> {
        self.prep
            .load_prepared(name, expected_shape, self.settings.options.dense)
    }

    fn prepare_from_bytes(
        &self,
        label: &str,
        shape: &[u64],
        bytes: &[u8],
    ) -> Result<PreparedWeight, ModelError> {
        self.prep.prepare_dense_bytes(label, shape, bytes)
    }

    fn load_converted_buffer(
        &self,
        name: &str,
        source_shape: &[u64],
    ) -> Result<Buffer, ModelError> {
        let bytes = self.read_converted_checked(name, source_shape)?;
        device::upload_bytes(self.ctx, self.stream, &bytes)
    }

    fn load_f32_buffer(&self, name: &str, expected_shape: &[u64]) -> Result<Buffer, ModelError> {
        self.require_shape(name, expected_shape)?;
        let values = self.reader.read_f32(name).map_err(weight_error)?;
        let expected = device::shape_bytes(expected_shape, 1)?;
        let actual = u64::try_from(values.len())
            .map_err(|_| ModelError::Weights(format!("tensor '{name}' length exceeds u64")))?;
        if actual != expected {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' has {actual} values, expected {expected}"
            )));
        }
        let bytes = device::f32s_to_ne_bytes(&values);
        device::upload_bytes(self.ctx, self.stream, &bytes)
    }

    fn load_effective_gamma(
        &self,
        name: &str,
        expected_shape: &[u64],
    ) -> Result<Buffer, ModelError> {
        self.require_shape(name, expected_shape)?;
        let mut values = self.reader.read_f32(name).map_err(weight_error)?;
        let expected = device::shape_bytes(expected_shape, 1)?;
        let actual = u64::try_from(values.len())
            .map_err(|_| ModelError::Weights(format!("tensor '{name}' length exceeds u64")))?;
        if actual != expected {
            return Err(ModelError::Weights(format!(
                "tensor '{name}' has {actual} values, expected {expected}"
            )));
        }
        effective_gamma(&mut values);
        let bytes =
            encode_f32_values(&values, self.settings.compute_dtype).map_err(weight_error)?;
        device::upload_bytes(self.ctx, self.stream, &bytes)
    }
}

pub(super) fn select_rows(
    full: &[u8],
    rows: &[u64],
    total_rows: u64,
    row_bytes: u64,
    name: &str,
) -> Result<Vec<u8>, ModelError> {
    let row_bytes_usize = usize::try_from(row_bytes)
        .map_err(|_| ModelError::Weights(format!("row byte size for '{name}' exceeds usize")))?;
    let capacity = rows
        .len()
        .checked_mul(row_bytes_usize)
        .ok_or_else(|| ModelError::Weights(format!("selected rows for '{name}' overflow")))?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity).map_err(|_| {
        ModelError::Backend(format!("failed to reserve selected rows for '{name}'"))
    })?;
    for &row in rows {
        if row >= total_rows {
            return Err(ModelError::Weights(format!(
                "row {row} is outside tensor '{name}' with {total_rows} rows"
            )));
        }
        let start_u64 = row
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::Weights(format!("row offset for '{name}' overflows")))?;
        let start = usize::try_from(start_u64)
            .map_err(|_| ModelError::Weights(format!("row offset for '{name}' exceeds usize")))?;
        let end = start
            .checked_add(row_bytes_usize)
            .ok_or_else(|| ModelError::Weights(format!("row range for '{name}' overflows")))?;
        let chunk = full.get(start..end).ok_or_else(|| {
            ModelError::Weights(format!("row {row} lies outside tensor '{name}' bytes"))
        })?;
        out.extend_from_slice(chunk);
    }
    Ok(out)
}
