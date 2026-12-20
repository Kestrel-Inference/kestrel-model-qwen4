// SPDX-License-Identifier: Apache-2.0

//! Qwen4 `qwen4exp` GGUF weight loader: maps GGUF tensor names and fused
//! layouts to host model weights, reverses Qwen4 V-head tiling, converts
//! pre-offset norms, and prepares weights through the shared quantizing
//! preparer.

use std::sync::Arc;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_weights::{WeightReader, encode_f32_values};

use super::gguf_ple;
use super::gguf_tensor::{
    offset_row_indices, reorder_columns, reorder_rows, v_head_permutation, vhead_row_map,
};
use super::helpers::rotary_cache_values;
use super::ngram::NgramConfig;
use super::options::Qwen4WeightQuant;
use super::state::{
    AttentionWeights, DenseAttentionWeights, HcWeights, LayerWeights, LinearWeights, LoadSettings,
    PleWeights, Qwen4Weights,
};
use super::weight_prep::WeightPreparer;
use super::weights::q_proj_row_indices;
use crate::ModelError;
use crate::device::{self, to_u64 as dim_u64};
use crate::error::{backend_error, weight_error};

const F32_BYTES: u64 = 4;

pub(super) fn load_gguf_weights(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    settings: &LoadSettings<'_>,
) -> Result<Qwen4Weights, ModelError> {
    GgufLoader::new(ctx, stream, reader, settings)?.load()
}

pub(super) struct GgufLoader<'a> {
    ctx: &'a Context,
    stream: &'a Stream,
    pub(super) reader: &'a WeightReader,
    pub(super) settings: &'a LoadSettings<'a>,
    pub(super) prep: WeightPreparer<'a>,
    v_perm_value: Vec<usize>,
    v_perm_scalar: Vec<usize>,
}

impl<'a> GgufLoader<'a> {
    fn new(
        ctx: &'a Context,
        stream: &'a Stream,
        reader: &'a WeightReader,
        settings: &'a LoadSettings<'a>,
    ) -> Result<Self, ModelError> {
        let config = settings.config;
        let v_perm_value = v_head_permutation(
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_value_head_dim,
        )?;
        let v_perm_scalar = v_head_permutation(
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            1,
        )?;
        Ok(Self {
            ctx,
            stream,
            reader,
            settings,
            prep: WeightPreparer::new(ctx, reader, settings.compute_dtype),
            v_perm_value,
            v_perm_scalar,
        })
    }

    fn load(&self) -> Result<Qwen4Weights, ModelError> {
        let config = self.settings.config;
        let hidden = dim_u64(config.hidden_size, "hidden_size")?;
        let vocab = dim_u64(config.vocab_size, "vocab_size")?;
        let dense_mode = self.settings.options.dense;
        let embed = self
            .prep
            .load_prepared("token_embd.weight", &[vocab, hidden], dense_mode)?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(
                self.prep
                    .load_prepared("output.weight", &[vocab, hidden], dense_mode)?,
            )
        };
        let rotary = rotary_cache_values(
            self.settings.max_context,
            config.rotary_dim,
            config.rope_theta,
        )?;
        let cos_sin_cache =
            device::upload_bytes(self.ctx, self.stream, &device::f32s_to_ne_bytes(&rotary))?;
        let final_mixer = self.load_hc("output_hc", false)?;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(config.num_hidden_layers)
            .map_err(|_| ModelError::Backend("failed to reserve layer weights".to_string()))?;
        for layer_idx in 0..config.num_hidden_layers {
            layers.push(self.load_layer(layer_idx)?);
        }
        let ple_table = if config.ple_layer_ids.is_empty() {
            None
        } else {
            Some(Arc::new(gguf_ple::load_ple_table(self.reader, config)?))
        };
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
        let base = format!("blk.{layer_idx}");
        let attn_hc = self.load_hc(&format!("{base}.hc_attn"), true)?;
        let mlp_hc = self.load_hc(&format!("{base}.hc_ffn"), true)?;
        let attention = match config.layer_kind(layer_idx) {
            Some(super::config::Qwen4LayerKind::IndexedAttention) => {
                AttentionWeights::Indexed(self.load_attention(&base)?)
            }
            _ => AttentionWeights::Linear(self.load_linear(&base)?),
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

    fn load_hc(&self, prefix: &str, with_inject: bool) -> Result<HcWeights, ModelError> {
        let config = self.settings.config;
        let hc_hidden = dim_u64(config.hc_hidden(), "hc_hidden")?;
        let lowrank = dim_u64(config.hc_lowrank, "hc_lowrank")?;
        let hc_count = dim_u64(config.hc_count, "hc_count")?;
        let mode = self.settings.options.dense;
        let norm = self.load_norm(&format!("{prefix}_norm.weight"), &[hc_hidden])?;
        let up =
            self.prep
                .load_prepared(&format!("{prefix}_up.weight"), &[hc_hidden, lowrank], mode)?;
        let down_name = format!("{prefix}_down.weight");
        let merged_name = format!("{prefix}_down_inject.weight");
        let (down, inject) = if with_inject && self.reader.has_tensor(&merged_name) {
            let rows = lowrank
                .checked_add(hc_count)
                .ok_or_else(|| ModelError::Config("HC down+inject rows overflow".to_string()))?;
            let shape = [rows, hc_hidden];
            let down_label = format!("{merged_name}[down]");
            let inject_label = format!("{merged_name}[inject]");
            if let Some(source) =
                self.prep
                    .native_matrix_source(&merged_name, &shape, &down_label)?
            {
                let down_rows: Vec<u64> = (0..lowrank).collect();
                let inject_rows: Vec<u64> = (lowrank..rows).collect();
                let down = self
                    .prep
                    .prepare_native_rows(&source, &down_label, &down_rows)?;
                let inject = self
                    .prep
                    .prepare_native_rows(&source, &inject_label, &inject_rows)?;
                (down, Some(inject))
            } else {
                let values = self.read_f32_checked(&merged_name, &shape)?;
                let cols = usize::try_from(hc_hidden)
                    .map_err(|_| ModelError::Weights("hc_hidden exceeds usize".to_string()))?;
                let split = usize::try_from(lowrank * hc_hidden).map_err(|_| {
                    ModelError::Weights("HC split offset exceeds usize".to_string())
                })?;
                let down = self.prep.prepare_f32_values(
                    &down_label,
                    &[lowrank, hc_hidden],
                    &values[..split],
                    mode,
                )?;
                let inject_count = usize::try_from(hc_count)
                    .map_err(|_| ModelError::Weights("hc_count exceeds usize".to_string()))?;
                let inject = self.prep.prepare_f32_values(
                    &inject_label,
                    &[hc_count, hc_hidden],
                    &values[split..split + inject_count * cols],
                    mode,
                )?;
                (down, Some(inject))
            }
        } else {
            let down = self
                .prep
                .load_prepared(&down_name, &[lowrank, hc_hidden], mode)?;
            let inject = if with_inject {
                Some(self.prep.load_prepared(
                    &format!("{prefix}_inject.weight"),
                    &[hc_count, hc_hidden],
                    mode,
                )?)
            } else {
                None
            };
            (down, inject)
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
        let hidden = dim_u64(config.hidden_size, "hidden_size")?;
        let conv_dim = dim_u64(config.conv_dim(), "conv_dim")?;
        let value_dim = dim_u64(config.value_dim(), "value_dim")?;
        let key_dim = dim_u64(config.key_dim(), "key_dim")?;
        let num_v_heads = dim_u64(config.linear_num_value_heads, "linear_num_value_heads")?;
        let key_head_dim = dim_u64(config.linear_key_head_dim, "linear_key_head_dim")?;
        let value_head_dim = dim_u64(config.linear_value_head_dim, "linear_value_head_dim")?;
        let kernel = dim_u64(config.linear_conv_kernel_dim, "linear_conv_kernel_dim")?;
        let state_slots = dim_u64(self.settings.total_state_slots, "state_slots")?;
        let hidden_usize = usize::try_from(hidden)
            .map_err(|_| ModelError::Weights("hidden_size exceeds usize".to_string()))?;
        let mode = self.settings.options.dense;

        let v_offset = usize::try_from(
            key_dim
                .checked_mul(2)
                .ok_or_else(|| ModelError::Config("2*key_dim overflows".to_string()))?,
        )
        .map_err(|_| ModelError::Weights("key_dim exceeds usize".to_string()))?;
        let merged_qkv = format!("{base}.attn_qkv_gate.weight");
        let (in_proj_qkv, in_proj_z) = if self.reader.has_tensor(&merged_qkv) {
            let total_rows = conv_dim
                .checked_add(value_dim)
                .ok_or_else(|| ModelError::Config("qkv+gate rows overflow".to_string()))?;
            let shape = [total_rows, hidden];
            let qkv_label = format!("{merged_qkv}[qkv]");
            let gate_label = format!("{merged_qkv}[gate]");
            if let Some(source) = self
                .prep
                .native_matrix_source(&merged_qkv, &shape, &qkv_label)?
            {
                let qkv_rows =
                    vhead_row_map(conv_dim, v_offset, &self.v_perm_value, "qkv projection")?;
                let mut z_rows =
                    vhead_row_map(value_dim, 0, &self.v_perm_value, "gate projection")?;
                offset_row_indices(&mut z_rows, conv_dim, "gate projection")?;
                let qkv = self
                    .prep
                    .prepare_native_rows(&source, &qkv_label, &qkv_rows)?;
                let z = self
                    .prep
                    .prepare_native_rows(&source, &gate_label, &z_rows)?;
                (qkv, z)
            } else {
                let values = self.read_f32_checked(&merged_qkv, &shape)?;
                let qkv_len =
                    usize::try_from(conv_dim.checked_mul(hidden).ok_or_else(|| {
                        ModelError::Weights("qkv value count overflows".to_string())
                    })?)
                    .map_err(|_| {
                        ModelError::Weights("qkv value count exceeds usize".to_string())
                    })?;
                let mut qkv_values = values[..qkv_len].to_vec();
                let mut z_values = values[qkv_len..].to_vec();
                reorder_rows(
                    &mut qkv_values,
                    hidden_usize,
                    v_offset,
                    &self.v_perm_value,
                    "qkv projection",
                )?;
                reorder_rows(
                    &mut z_values,
                    hidden_usize,
                    0,
                    &self.v_perm_value,
                    "gate projection",
                )?;
                let qkv = self.prep.prepare_f32_values(
                    &qkv_label,
                    &[conv_dim, hidden],
                    &qkv_values,
                    mode,
                )?;
                let z = self.prep.prepare_f32_values(
                    &gate_label,
                    &[value_dim, hidden],
                    &z_values,
                    mode,
                )?;
                (qkv, z)
            }
        } else {
            let qkv_name = format!("{base}.attn_qkv.weight");
            let gate_name = format!("{base}.attn_gate.weight");
            let qkv_shape = [conv_dim, hidden];
            let gate_shape = [value_dim, hidden];
            let qkv = self.load_vhead_reordered(
                &qkv_name,
                &qkv_shape,
                v_offset,
                &self.v_perm_value,
                hidden_usize,
                mode,
            )?;
            let z = self.load_vhead_reordered(
                &gate_name,
                &gate_shape,
                0,
                &self.v_perm_value,
                hidden_usize,
                mode,
            )?;
            (qkv, z)
        };

        let ba_name = format!("{base}.ssm_beta_alpha.weight");
        let (in_proj_b, in_proj_a) = if self.reader.has_tensor(&ba_name) {
            let total_rows = num_v_heads
                .checked_mul(2)
                .ok_or_else(|| ModelError::Config("2*num_v_heads overflows".to_string()))?;
            let shape = [total_rows, hidden];
            let beta_label = format!("{ba_name}[beta]");
            let alpha_label = format!("{ba_name}[alpha]");
            if let Some(source) = self
                .prep
                .native_matrix_source(&ba_name, &shape, &beta_label)?
            {
                let beta_rows = vhead_row_map(num_v_heads, 0, &self.v_perm_scalar, "ssm beta")?;
                let mut alpha_rows =
                    vhead_row_map(num_v_heads, 0, &self.v_perm_scalar, "ssm alpha")?;
                offset_row_indices(&mut alpha_rows, num_v_heads, "ssm alpha")?;
                let beta = self
                    .prep
                    .prepare_native_rows(&source, &beta_label, &beta_rows)?;
                let alpha = self
                    .prep
                    .prepare_native_rows(&source, &alpha_label, &alpha_rows)?;
                (beta, alpha)
            } else {
                let values = self.read_f32_checked(&ba_name, &shape)?;
                let half =
                    usize::try_from(num_v_heads.checked_mul(hidden).ok_or_else(|| {
                        ModelError::Weights("beta/alpha size overflows".to_string())
                    })?)
                    .map_err(|_| {
                        ModelError::Weights("beta/alpha size exceeds usize".to_string())
                    })?;
                let mut beta_values = values[..half].to_vec();
                let mut alpha_values = values[half..].to_vec();
                reorder_rows(
                    &mut beta_values,
                    hidden_usize,
                    0,
                    &self.v_perm_scalar,
                    "ssm beta",
                )?;
                reorder_rows(
                    &mut alpha_values,
                    hidden_usize,
                    0,
                    &self.v_perm_scalar,
                    "ssm alpha",
                )?;
                let beta = self.prep.prepare_f32_values(
                    &beta_label,
                    &[num_v_heads, hidden],
                    &beta_values,
                    mode,
                )?;
                let alpha = self.prep.prepare_f32_values(
                    &alpha_label,
                    &[num_v_heads, hidden],
                    &alpha_values,
                    mode,
                )?;
                (beta, alpha)
            }
        } else {
            let beta_name = format!("{base}.ssm_beta.weight");
            let alpha_name = format!("{base}.ssm_alpha.weight");
            let shape = [num_v_heads, hidden];
            let beta = self.load_vhead_reordered(
                &beta_name,
                &shape,
                0,
                &self.v_perm_scalar,
                hidden_usize,
                mode,
            )?;
            let alpha = self.load_vhead_reordered(
                &alpha_name,
                &shape,
                0,
                &self.v_perm_scalar,
                hidden_usize,
                mode,
            )?;
            (beta, alpha)
        };

        let mut a_stored = self.read_f32_checked(&format!("{base}.ssm_a"), &[num_v_heads])?;
        reorder_rows(&mut a_stored, 1, 0, &self.v_perm_scalar, "ssm_a")?;
        let mut a_log = Vec::new();
        a_log
            .try_reserve_exact(a_stored.len())
            .map_err(|_| ModelError::Backend("failed to allocate ssm_a conversion".to_string()))?;
        for value in a_stored {
            if !value.is_finite() || value >= 0.0 {
                return Err(ModelError::Weights(format!(
                    "GGUF ssm_a contains invalid -exp(A_log) value {value}"
                )));
            }
            a_log.push((-value).ln());
        }
        let a_log_bytes = encode_f32_values(&a_log, KESTREL_DTYPE_F32).map_err(weight_error)?;
        let a_log_buffer = device::upload_bytes(self.ctx, self.stream, &a_log_bytes)?;

        let mut dt_bias = self.read_f32_checked(&format!("{base}.ssm_dt.bias"), &[num_v_heads])?;
        reorder_rows(&mut dt_bias, 1, 0, &self.v_perm_scalar, "ssm_dt.bias")?;
        let dt_bytes = encode_f32_values(&dt_bias, KESTREL_DTYPE_F32).map_err(weight_error)?;
        let dt_bias_buffer = device::upload_bytes(self.ctx, self.stream, &dt_bytes)?;

        let mut conv_weight =
            self.read_f32_checked(&format!("{base}.ssm_conv1d.weight"), &[conv_dim, kernel])?;
        let kernel_usize = usize::try_from(kernel)
            .map_err(|_| ModelError::Weights("kernel size exceeds usize".to_string()))?;
        reorder_rows(
            &mut conv_weight,
            kernel_usize,
            v_offset,
            &self.v_perm_value,
            "ssm_conv1d",
        )?;
        let conv_bytes =
            encode_f32_values(&conv_weight, self.settings.compute_dtype).map_err(weight_error)?;
        let conv_weight_buffer = device::upload_bytes(self.ctx, self.stream, &conv_bytes)?;

        let norm_weight = self.load_norm(&format!("{base}.ssm_norm.weight"), &[value_head_dim])?;
        let mut out_values =
            self.read_f32_checked(&format!("{base}.ssm_out.weight"), &[hidden, value_dim])?;
        out_values = reorder_columns(
            &out_values,
            hidden_usize,
            self.v_perm_value.len(),
            &self.v_perm_value,
            "ssm_out",
        )?;
        let out_proj = self.prep.prepare_f32_values(
            &format!("{base}.ssm_out.weight"),
            &[hidden, value_dim],
            &out_values,
            mode,
        )?;

        let history = kernel.checked_sub(1).ok_or_else(|| {
            ModelError::Config("linear_conv_kernel_dim must be positive".to_string())
        })?;
        let conv_state =
            self.alloc_zero(&[state_slots, conv_dim, history], self.settings.elem_size)?;
        let ssm_state = self.alloc_zero(
            &[state_slots, num_v_heads, key_head_dim, value_head_dim],
            F32_BYTES,
        )?;
        Ok(LinearWeights {
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv_weight: conv_weight_buffer,
            dt_bias: dt_bias_buffer,
            a_log: a_log_buffer,
            norm_weight,
            out_proj,
            conv_state,
            ssm_state,
        })
    }

    fn load_attention(&self, base: &str) -> Result<DenseAttentionWeights, ModelError> {
        let config = self.settings.config;
        let hidden = dim_u64(config.hidden_size, "hidden_size")?;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let q_rows = dim_u64(config.q_proj_rows(), "q_proj_rows")?;
        let kv_rows = dim_u64(config.kv_proj_rows(), "kv_proj_rows")?;
        let o_shape = config.o_proj_shape();
        let o_rows = dim_u64(o_shape[0], "o_proj_rows")?;
        let o_cols = dim_u64(o_shape[1], "o_proj_cols")?;
        let head_dim_u64 = dim_u64(head_dim, "head_dim")?;
        let selected_rows = dim_u64(num_heads * head_dim, "q output rows")?;
        let mode = self.settings.options.dense;

        let q_name = format!("{base}.attn_q.weight");
        let q_shape = [q_rows, hidden];
        let q_label = format!("{q_name}[q]");
        let gate_label = format!("{q_name}[gate]");
        let (q_indices, gate_indices) = q_proj_row_indices(num_heads, head_dim);
        let split_shape = [selected_rows, hidden];
        let (q_weight, gate_weight) = if let Some(source) = self
            .prep
            .native_matrix_source(&q_name, &q_shape, &q_label)?
        {
            if q_indices.len() as u64 != selected_rows || gate_indices.len() as u64 != selected_rows
            {
                return Err(ModelError::Config(
                    "q_proj row mapping does not match configured attention geometry".to_string(),
                ));
            }
            let q_weight = self
                .prep
                .prepare_native_rows(&source, &q_label, &q_indices)?;
            let gate_weight = self
                .prep
                .prepare_native_rows(&source, &gate_label, &gate_indices)?;
            (q_weight, gate_weight)
        } else {
            let q_values = self.read_f32_checked(&q_name, &q_shape)?;
            let cols = usize::try_from(hidden)
                .map_err(|_| ModelError::Weights("q columns exceed usize".to_string()))?;
            let select = |indices: &[u64]| -> Result<Vec<f32>, ModelError> {
                let mut out = Vec::new();
                out.try_reserve_exact(indices.len() * cols).map_err(|_| {
                    ModelError::Backend("failed to allocate q_proj split rows".to_string())
                })?;
                for &row in indices {
                    let start = usize::try_from(row)
                        .ok()
                        .and_then(|row| row.checked_mul(cols))
                        .ok_or_else(|| ModelError::Weights("q_proj row overflows".to_string()))?;
                    let slice = q_values.get(start..start + cols).ok_or_else(|| {
                        ModelError::Weights(format!("q_proj row {row} out of range"))
                    })?;
                    out.extend_from_slice(slice);
                }
                Ok(out)
            };
            let q_weight =
                self.prep
                    .prepare_f32_values(&q_label, &split_shape, &select(&q_indices)?, mode)?;
            let gate_weight = self.prep.prepare_f32_values(
                &gate_label,
                &split_shape,
                &select(&gate_indices)?,
                mode,
            )?;
            (q_weight, gate_weight)
        };
        let k_weight =
            self.prep
                .load_prepared(&format!("{base}.attn_k.weight"), &[kv_rows, hidden], mode)?;
        let v_weight =
            self.prep
                .load_prepared(&format!("{base}.attn_v.weight"), &[kv_rows, hidden], mode)?;
        let o_weight = self.prep.load_prepared(
            &format!("{base}.attn_output.weight"),
            &[o_rows, o_cols],
            mode,
        )?;
        let q_norm = self.load_norm(&format!("{base}.attn_q_norm.weight"), &[head_dim_u64])?;
        let k_norm = self.load_norm(&format!("{base}.attn_k_norm.weight"), &[head_dim_u64])?;

        let indexer = super::indexer::load_gguf(
            self.ctx,
            self.stream,
            self.reader,
            self.settings,
            &self.prep,
            base,
            hidden,
        )?;

        let num_kv_blocks = dim_u64(self.settings.num_kv_blocks, "num_kv_blocks")?;
        let block_size = dim_u64(self.settings.block_size, "block_size")?;
        let num_kv_heads_u64 = dim_u64(num_kv_heads, "num_kv_heads")?;
        let kv_shape = [num_kv_blocks, block_size, num_kv_heads_u64, head_dim_u64];
        let (k_cache, v_cache) = if self.settings.kv_tier_enabled {
            (None, None)
        } else {
            let k_cache = self.alloc_zero(&kv_shape, self.settings.elem_size)?;
            let v_cache = self.alloc_zero(&kv_shape, self.settings.elem_size)?;
            (Some(k_cache), Some(v_cache))
        };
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

    fn load_ple(&self, base: &str, layer_idx: usize) -> Result<PleWeights, ModelError> {
        let config = self.settings.config;
        let ple_base = format!("{base}.ple");
        let ngram = NgramConfig::for_layer(config, layer_idx)?;
        let hidden = dim_u64(config.hidden_size, "hidden_size")?;
        let hc_hidden = dim_u64(config.hc_hidden(), "hc_hidden")?;
        let ple_embed_dim = dim_u64(config.ple_embed_dim, "ple_embed_dim")?;
        let kernel = dim_u64(config.ple_conv_kernel_size, "ple_conv_kernel_size")?;
        let dilation = dim_u64(config.ngram_size, "ngram_size")?;
        let state_slots = dim_u64(self.settings.total_state_slots, "state_slots")?;
        let history = kernel
            .checked_sub(1)
            .and_then(|value| value.checked_mul(dilation))
            .ok_or_else(|| ModelError::Config("PLE conv history length overflows".to_string()))?;
        let mode = self.settings.options.dense;
        let key_proj = self.prep.load_prepared(
            &format!("{ple_base}_key.weight"),
            &[hc_hidden, ple_embed_dim],
            mode,
        )?;
        let value_proj = self.prep.load_prepared(
            &format!("{ple_base}_value.weight"),
            &[hidden, ple_embed_dim],
            mode,
        )?;
        let norm_key = self.load_norm(&format!("{ple_base}_norm_key.weight"), &[hc_hidden])?;
        let norm_query = self.load_norm(&format!("{ple_base}_norm_query.weight"), &[hc_hidden])?;
        let norm_conv = self.load_norm(&format!("{ple_base}_norm_conv.weight"), &[hc_hidden])?;
        let conv_name = format!("{ple_base}_conv1d.weight");
        let conv_values = self.read_f32_checked(&conv_name, &[hc_hidden, kernel])?;
        let conv_bytes =
            encode_f32_values(&conv_values, self.settings.compute_dtype).map_err(weight_error)?;
        let conv_weight = device::upload_bytes(self.ctx, self.stream, &conv_bytes)?;
        let conv_state =
            self.alloc_zero(&[state_slots, hc_hidden, history], self.settings.elem_size)?;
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

    fn load_vhead_reordered(
        &self,
        name: &str,
        shape: &[u64],
        row_offset: usize,
        perm: &[usize],
        hidden_usize: usize,
        mode: Qwen4WeightQuant,
    ) -> Result<PreparedWeight, ModelError> {
        if let Some(source) = self.prep.native_matrix_source(name, shape, name)? {
            let rows = vhead_row_map(shape[0], row_offset, perm, name)?;
            return self.prep.prepare_native_rows(&source, name, &rows);
        }
        let mut values = self.read_f32_checked(name, shape)?;
        reorder_rows(&mut values, hidden_usize, row_offset, perm, name)?;
        self.prep.prepare_f32_values(name, shape, &values, mode)
    }

    fn load_norm(&self, name: &str, expected_shape: &[u64]) -> Result<Buffer, ModelError> {
        let values = self.read_f32_checked(name, expected_shape)?;
        let bytes =
            encode_f32_values(&values, self.settings.compute_dtype).map_err(weight_error)?;
        device::upload_bytes(self.ctx, self.stream, &bytes)
    }

    pub(super) fn read_f32_values(&self, name: &str) -> Result<Vec<f32>, ModelError> {
        self.reader
            .read_f32(name)
            .map_err(|error| ModelError::Weights(error.to_string()))
    }

    fn read_f32_checked(&self, name: &str, expected_shape: &[u64]) -> Result<Vec<f32>, ModelError> {
        self.require_shape(name, expected_shape)?;
        self.read_f32_values(name)
    }

    fn require_shape(&self, name: &str, expected: &[u64]) -> Result<(), ModelError> {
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

    fn alloc_zero(&self, shape: &[u64], elem_size: u64) -> Result<Buffer, ModelError> {
        let buffer = device::alloc_shape(self.ctx, shape, elem_size)?;
        if !buffer.is_empty() {
            self.ctx
                .memset_bytes(self.stream, &buffer, 0, 0, buffer.len())
                .map_err(backend_error)?;
        }
        Ok(buffer)
    }
}

pub(super) fn reserve_weights(
    weights: &mut Vec<PreparedWeight>,
    capacity: usize,
) -> Result<(), ModelError> {
    weights
        .try_reserve_exact(capacity)
        .map_err(|_| ModelError::Backend("failed to reserve expert weight list".to_string()))
}
