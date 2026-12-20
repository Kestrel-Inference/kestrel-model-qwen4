// SPDX-License-Identifier: Apache-2.0

use kestrel_model_qwen4::Qwen4TextConfig;
use kestrel_weights::WeightReader;

use super::dense::{FixtureDenseQuant, dense_tensor, tensor_from_values};
use super::quant::FixtureQuant;
use super::writer::GgufTensor;
use super::{FixtureLayout, Geometry};

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
pub(super) fn push_moe(
    tensors: &mut Vec<GgufTensor>,
    reader: &WeightReader,
    config: &Qwen4TextConfig,
    hf_base: &str,
    gguf_base: &str,
    geo: &Geometry,
    layout: FixtureLayout,
    quant: FixtureQuant,
    dense: FixtureDenseQuant,
    reference: bool,
) -> Result<(), String> {
    let mlp = format!("{hf_base}.mlp");
    let experts = config.num_experts as u64;
    let intermediate = config.moe_intermediate_size as u64;
    let shared = config.shared_expert_intermediate_size as u64;

    let router = super::read_hf(
        reader,
        &format!("{mlp}.gate.weight"),
        &[experts, geo.hidden],
    )?;
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}.ffn_gate_inp.weight"),
        &[experts, geo.hidden],
        &router,
        reference,
    )?);
    let shared_gate_inp = super::read_hf(
        reader,
        &format!("{mlp}.shared_expert_gate.weight"),
        &[1, geo.hidden],
    )?;
    tensors.push(dense_tensor(
        dense,
        &format!("{gguf_base}.ffn_gate_inp_shexp.weight"),
        &[1, geo.hidden],
        &shared_gate_inp,
        reference,
    )?);
    for (hf_name, gguf_name, shape) in [
        (
            "shared_expert.gate_proj.weight",
            "ffn_gate_shexp.weight",
            [shared, geo.hidden],
        ),
        (
            "shared_expert.up_proj.weight",
            "ffn_up_shexp.weight",
            [shared, geo.hidden],
        ),
        (
            "shared_expert.down_proj.weight",
            "ffn_down_shexp.weight",
            [geo.hidden, shared],
        ),
    ] {
        let values = super::read_hf(reader, &format!("{mlp}.{hf_name}"), &shape)?;
        tensors.push(dense_tensor(
            dense,
            &format!("{gguf_base}.{gguf_name}"),
            &shape,
            &values,
            reference,
        )?);
    }

    let (gate_up_quant, down_quant) = match quant {
        FixtureQuant::Dense => (None, None),
        FixtureQuant::Native { gate_up, down } => (Some(gate_up), Some(down)),
    };
    let experts_usize =
        usize::try_from(experts).map_err(|_| "experts exceeds usize".to_string())?;
    let mut gate_up = Vec::new();
    let mut gate_all = Vec::new();
    let mut up_all = Vec::new();
    let mut down_all = Vec::new();
    for expert in 0..experts_usize {
        let base = format!("{mlp}.experts.{expert}");
        let gate = super::read_hf(
            reader,
            &format!("{base}.gate_proj.weight"),
            &[intermediate, geo.hidden],
        )?;
        let up = super::read_hf(
            reader,
            &format!("{base}.up_proj.weight"),
            &[intermediate, geo.hidden],
        )?;
        let down = super::read_hf(
            reader,
            &format!("{base}.down_proj.weight"),
            &[geo.hidden, intermediate],
        )?;
        if layout == FixtureLayout::Merged {
            gate_up.extend_from_slice(&gate);
            gate_up.extend_from_slice(&up);
        } else {
            gate_all.extend_from_slice(&gate);
            up_all.extend_from_slice(&up);
        }
        down_all.extend_from_slice(&down);
    }
    match layout {
        FixtureLayout::Merged => tensors.push(tensor_from_values(
            &format!("{gguf_base}.ffn_gate_up_exps.weight"),
            &[experts, 2 * intermediate, geo.hidden],
            &gate_up,
            gate_up_quant,
            reference,
        )?),
        FixtureLayout::Separate => {
            tensors.push(tensor_from_values(
                &format!("{gguf_base}.ffn_gate_exps.weight"),
                &[experts, intermediate, geo.hidden],
                &gate_all,
                gate_up_quant,
                reference,
            )?);
            tensors.push(tensor_from_values(
                &format!("{gguf_base}.ffn_up_exps.weight"),
                &[experts, intermediate, geo.hidden],
                &up_all,
                gate_up_quant,
                reference,
            )?);
        }
    }
    tensors.push(tensor_from_values(
        &format!("{gguf_base}.ffn_down_exps.weight"),
        &[experts, geo.hidden, intermediate],
        &down_all,
        down_quant,
        reference,
    )?);
    Ok(())
}
