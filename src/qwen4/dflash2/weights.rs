// SPDX-License-Identifier: Apache-2.0

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream};
use kestrel_dflash2::DraftConfig;
use kestrel_weights::WeightReader;

use super::super::options::Qwen4WeightQuant;
use super::super::weight_prep::WeightPreparer;
use super::ModelError;
use super::options::DFlash2LoadOptions;
use crate::device;
use crate::error::weight_error;

pub(super) struct ConvWeights {
    pub(super) kernel_projection: PreparedWeight,
    pub(super) base_kernel: Buffer,
}

pub(super) struct AttentionWeights {
    pub(super) q_proj: PreparedWeight,
    pub(super) k_proj: PreparedWeight,
    pub(super) v_proj: PreparedWeight,
    pub(super) o_proj: PreparedWeight,
    pub(super) q_norm: Buffer,
    pub(super) k_norm: Buffer,
}

pub(super) struct MlpWeights {
    pub(super) gate_up: PreparedWeight,
    pub(super) down_proj: PreparedWeight,
}

pub(super) struct LayerWeights {
    pub(super) input_layernorm: Buffer,
    pub(super) post_attention_layernorm: Buffer,
    pub(super) attention: AttentionWeights,
    pub(super) attention_conv: ConvWeights,
    pub(super) mlp: MlpWeights,
    pub(super) mlp_conv: ConvWeights,
}

pub(super) struct DraftWeights {
    pub(super) fc_taps: Vec<PreparedWeight>,
    pub(super) hidden_norm: Buffer,
    pub(super) norm: Buffer,
    pub(super) selector_hidden_projection: PreparedWeight,
    pub(super) predecessor_codebook: PreparedWeight,
    pub(super) successor_codebook: PreparedWeight,
    pub(super) layers: Vec<LayerWeights>,
}

pub(super) fn load(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    config: &DraftConfig,
    compute_dtype: u32,
    options: DFlash2LoadOptions,
) -> Result<DraftWeights, ModelError> {
    let prep = WeightPreparer::new(ctx, reader, compute_dtype);
    let mode = options.dense;
    let hidden = config.hidden_size;
    let taps = config.num_taps();
    let vocab = config.vocab_size;
    let rank = config.selector_rank;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let intermediate = config.intermediate_size;
    let head_dim = config.head_dim;
    let kernel = config.conv_kernel_size;
    let conv_width = 2 * kernel * config.num_conv_groups();
    let kernel_shape = [2, kernel, hidden];

    let fc_name = "fc.weight";
    let fc_shape = [hidden, taps * hidden];
    let fc_values = read_required_f32(&prep, fc_name, &fc_shape)?;
    let mut fc_taps = Vec::with_capacity(taps);
    for tap in 0..taps {
        let mut slice = Vec::new();
        slice
            .try_reserve_exact(hidden * hidden)
            .map_err(|_| ModelError::Backend("failed to allocate fc tap slice".to_string()))?;
        for row in 0..hidden {
            let start = row * taps * hidden + tap * hidden;
            slice.extend_from_slice(&fc_values[start..start + hidden]);
        }
        fc_taps.push(prep.prepare_f32_values(
            &format!("fc.weight[tap={tap}]"),
            &[hidden as u64, hidden as u64],
            &slice,
            mode,
        )?);
    }

    let hidden_norm = load_vector(ctx, stream, &prep, "hidden_norm.weight", &[hidden])?;
    let norm = load_vector(ctx, stream, &prep, "norm.weight", &[hidden])?;
    let selector_hidden_projection = load_matrix(
        &prep,
        "candidate_selector.hidden_projection.weight",
        &[rank, hidden],
        mode,
    )?;
    // Codebooks are consumed by the DFlash2-specific `dflash2_selector` op and
    // stay dense regardless of the gemm quantization policy.
    let predecessor_codebook = load_matrix(
        &prep,
        "candidate_selector.predecessor_codebook",
        &[vocab, rank],
        Qwen4WeightQuant::Dense,
    )?;
    let successor_codebook = load_matrix(
        &prep,
        "candidate_selector.successor_codebook",
        &[vocab, rank],
        Qwen4WeightQuant::Dense,
    )?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for layer_index in 0..config.num_hidden_layers {
        let prefix = format!("layers.{layer_index}");
        let input_layernorm = load_vector(
            ctx,
            stream,
            &prep,
            &format!("{prefix}.input_layernorm.weight"),
            &[hidden],
        )?;
        let post_attention_layernorm = load_vector(
            ctx,
            stream,
            &prep,
            &format!("{prefix}.post_attention_layernorm.weight"),
            &[hidden],
        )?;
        let attention = AttentionWeights {
            q_proj: load_matrix(
                &prep,
                &format!("{prefix}.self_attn.q_proj.weight"),
                &[q_dim, hidden],
                mode,
            )?,
            k_proj: load_matrix(
                &prep,
                &format!("{prefix}.self_attn.k_proj.weight"),
                &[kv_dim, hidden],
                mode,
            )?,
            v_proj: load_matrix(
                &prep,
                &format!("{prefix}.self_attn.v_proj.weight"),
                &[kv_dim, hidden],
                mode,
            )?,
            o_proj: load_matrix(
                &prep,
                &format!("{prefix}.self_attn.o_proj.weight"),
                &[hidden, q_dim],
                mode,
            )?,
            q_norm: load_vector(
                ctx,
                stream,
                &prep,
                &format!("{prefix}.self_attn.q_norm.weight"),
                &[head_dim],
            )?,
            k_norm: load_vector(
                ctx,
                stream,
                &prep,
                &format!("{prefix}.self_attn.k_norm.weight"),
                &[head_dim],
            )?,
        };
        let attention_conv = ConvWeights {
            kernel_projection: load_matrix(
                &prep,
                &format!("{prefix}.attention_conv.kernel_projection.weight"),
                &[conv_width, hidden],
                mode,
            )?,
            base_kernel: load_vector(
                ctx,
                stream,
                &prep,
                &format!("{prefix}.attention_conv.base_kernel"),
                &kernel_shape,
            )?,
        };
        let gate_name = format!("{prefix}.mlp.gate_proj.weight");
        let up_name = format!("{prefix}.mlp.up_proj.weight");
        let gate_up = prep.load_concat_rows(
            &format!("{prefix}.mlp.gate_up"),
            &[&gate_name, &up_name],
            &[2 * intermediate as u64, hidden as u64],
            mode,
        )?;
        let down_proj = load_matrix(
            &prep,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[hidden, intermediate],
            mode,
        )?;
        let mlp_conv = ConvWeights {
            kernel_projection: load_matrix(
                &prep,
                &format!("{prefix}.mlp_conv.kernel_projection.weight"),
                &[conv_width, hidden],
                mode,
            )?,
            base_kernel: load_vector(
                ctx,
                stream,
                &prep,
                &format!("{prefix}.mlp_conv.base_kernel"),
                &kernel_shape,
            )?,
        };
        layers.push(LayerWeights {
            input_layernorm,
            post_attention_layernorm,
            attention,
            attention_conv,
            mlp: MlpWeights { gate_up, down_proj },
            mlp_conv,
        });
    }
    Ok(DraftWeights {
        fc_taps,
        hidden_norm,
        norm,
        selector_hidden_projection,
        predecessor_codebook,
        successor_codebook,
        layers,
    })
}

fn load_matrix(
    prep: &WeightPreparer<'_>,
    name: &str,
    shape: &[usize],
    mode: Qwen4WeightQuant,
) -> Result<PreparedWeight, ModelError> {
    let shape_u64: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
    prep.load_prepared(name, &shape_u64, mode)
}

fn load_vector(
    ctx: &Context,
    stream: &Stream,
    prep: &WeightPreparer<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Buffer, ModelError> {
    let shape_u64: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
    prep.require_shape(name, &shape_u64)?;
    let values = prep.reader.read_f32(name).map_err(weight_error)?;
    let expected = shape.iter().product::<usize>();
    if values.len() != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' decoded {} values, expected {expected}",
            values.len()
        )));
    }
    let bytes = prep.encode_dense(&values)?;
    device::upload_bytes(ctx, stream, &bytes)
}

fn read_required_f32(
    prep: &WeightPreparer<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, ModelError> {
    let shape_u64: Vec<u64> = shape.iter().map(|&dim| dim as u64).collect();
    prep.require_shape(name, &shape_u64)?;
    let values = prep.reader.read_f32(name).map_err(weight_error)?;
    let expected = shape.iter().product::<usize>();
    if values.len() != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' decoded {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}
