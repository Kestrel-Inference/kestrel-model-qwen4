// SPDX-License-Identifier: Apache-2.0

//! Persistent `experts.qpack` v1 header and deterministic layout planning.
//!
//! The planner simulates the exact file-backed append sequence used by the
//! expert loaders (layer -> expert -> gate/up data, optional scales, down
//! data, optional scales) so descriptors and the expected total pack byte
//! length can be computed without reading or quantizing any routed-expert
//! weight tensor. Per-layer gate_up/down storage formats are encoded in the
//! header page.

use kestrel_quant::QuantFormat;
use kestrel_weights::{GgufQuantType, WeightReader};

use super::format::{LayerFormats, MatrixFormat};
use super::store::{MatrixLocation, OffloadedExpert, Segment};
use crate::ModelError;
use crate::error::weight_error;
use crate::qwen4::config::Qwen4TextConfig;

pub(crate) const PACK_FILE_NAME: &str = "experts.qpack";
pub(crate) const PACK_TEMP_FILE_NAME: &str = "experts.qpack.tmp";
pub(crate) const PACK_MAGIC: &[u8; 8] = b"KSTRPLK1";
pub(crate) const PACK_VERSION: u32 = 1;
pub(crate) const PACK_LAYOUT_VERSION: u32 = 1;
pub(crate) const PAGE_BYTES: u64 = 4096;
pub(crate) const PACK_HEADER_BYTES: u64 = PAGE_BYTES;

const MAGIC_RANGE: std::ops::Range<usize> = 0..8;
const VERSION_RANGE: std::ops::Range<usize> = 8..12;
const LAYOUT_VERSION_RANGE: std::ops::Range<usize> = 12..16;
const NUM_LAYERS_RANGE: std::ops::Range<usize> = 16..20;
const NUM_EXPERTS_RANGE: std::ops::Range<usize> = 20..24;
const HIDDEN_RANGE: std::ops::Range<usize> = 24..32;
const INTERMEDIATE_RANGE: std::ops::Range<usize> = 32..40;
const CANONICAL_FORMAT_RANGE: std::ops::Range<usize> = 40..42;
const RESERVED_PREFIX_RANGE: std::ops::Range<usize> = 42..44;
const FINGERPRINT_RANGE: std::ops::Range<usize> = 44..60;
const RESERVED_RANGE: std::ops::Range<usize> = 60..64;
const EXPECTED_TOTAL_RANGE: std::ops::Range<usize> = 64..72;
const LAYER_FORMATS_START: usize = 72;
const LAYER_FORMAT_ENTRY_BYTES: usize = 4;
pub(super) const HEADER_BYTES_USIZE: usize = PACK_HEADER_BYTES as usize;
const MAX_LAYER_FORMATS: usize =
    (HEADER_BYTES_USIZE - LAYER_FORMATS_START) / LAYER_FORMAT_ENTRY_BYTES;

/// Identity fields persisted in an `experts.qpack` v1 header. A pack is
/// reusable only when all of these match the current model source/config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackIdentity {
    pub canonical_format: QuantFormat,
    pub layout_version: u32,
    pub num_layers: u32,
    pub num_experts: u32,
    pub hidden: u64,
    pub intermediate: u64,
    pub layer_formats: Vec<LayerFormats>,
    pub source_fingerprint: [u8; 16],
}

impl PackIdentity {
    pub(crate) fn for_model(
        canonical_format: QuantFormat,
        config: &Qwen4TextConfig,
        reader: &WeightReader,
    ) -> Result<Self, ModelError> {
        let num_layers = u32::try_from(config.num_hidden_layers)
            .map_err(|_| ModelError::Config("num_hidden_layers exceeds u32".to_string()))?;
        let num_experts = u32::try_from(config.num_experts)
            .map_err(|_| ModelError::Config("num_experts exceeds u32".to_string()))?;
        let hidden = u64::try_from(config.hidden_size)
            .map_err(|_| ModelError::Config("hidden_size exceeds u64".to_string()))?;
        let intermediate = u64::try_from(config.moe_intermediate_size)
            .map_err(|_| ModelError::Config("moe_intermediate_size exceeds u64".to_string()))?;
        if hidden == 0 || intermediate == 0 {
            return Err(ModelError::Config(format!(
                "expert offload requires positive hidden/intermediate sizes, got hidden {hidden}, intermediate {intermediate}"
            )));
        }
        let layer_formats = layer_formats_for_model(num_layers, canonical_format, reader, config)?;
        let context = pack_context(
            canonical_format,
            PACK_LAYOUT_VERSION,
            num_layers,
            num_experts,
            hidden,
            intermediate,
            &layer_formats,
        );
        let source_fingerprint = reader
            .source_fingerprint_with_context(&context)
            .map_err(weight_error)?;
        Ok(Self {
            canonical_format,
            layout_version: PACK_LAYOUT_VERSION,
            num_layers,
            num_experts,
            hidden,
            intermediate,
            layer_formats,
            source_fingerprint,
        })
    }

    #[cfg(test)]
    pub(crate) fn placeholder(canonical_format: QuantFormat) -> Self {
        Self {
            canonical_format,
            layout_version: PACK_LAYOUT_VERSION,
            num_layers: 0,
            num_experts: 0,
            hidden: 0,
            intermediate: 0,
            layer_formats: Vec::new(),
            source_fingerprint: [0_u8; 16],
        }
    }

    /// Computes deterministic descriptors for every routed expert plus the
    /// exact total pack byte length for the file-backed append sequence.
    pub(crate) fn plan(&self) -> Result<PackPlan, ModelError> {
        let layers_count = usize::try_from(self.num_layers)
            .map_err(|_| ModelError::Weights("num_layers exceeds usize".to_string()))?;
        let experts_count = usize::try_from(self.num_experts)
            .map_err(|_| ModelError::Weights("num_experts exceeds usize".to_string()))?;
        if self.layer_formats.len() != layers_count {
            return Err(ModelError::Weights(format!(
                "expert pack has {} layer formats, expected {layers_count}",
                self.layer_formats.len()
            )));
        }
        let two_intermediate = self.intermediate.checked_mul(2).ok_or_else(|| {
            ModelError::Weights("2 * moe_intermediate_size overflows u64".to_string())
        })?;
        let mut cursor = PACK_HEADER_BYTES;
        let mut layers = Vec::new();
        layers.try_reserve_exact(layers_count).map_err(|_| {
            ModelError::Backend("failed to allocate expert pack layout layers".to_string())
        })?;
        for formats in &self.layer_formats {
            let mut experts = Vec::new();
            experts.try_reserve_exact(experts_count).map_err(|_| {
                ModelError::Backend("failed to allocate expert pack layout experts".to_string())
            })?;
            for _ in 0..experts_count {
                let gate_up =
                    plan_matrix(formats.gate_up, two_intermediate, self.hidden, &mut cursor)?;
                let down = plan_matrix(formats.down, self.hidden, self.intermediate, &mut cursor)?;
                experts.push(OffloadedExpert { gate_up, down });
            }
            layers.push(experts);
        }
        Ok(PackPlan {
            layers,
            total_bytes: cursor,
        })
    }
}

fn layer_formats_for_model(
    num_layers: u32,
    canonical_format: QuantFormat,
    reader: &WeightReader,
    config: &Qwen4TextConfig,
) -> Result<Vec<LayerFormats>, ModelError> {
    let layers_count = usize::try_from(num_layers)
        .map_err(|_| ModelError::Config("num_hidden_layers exceeds usize".to_string()))?;
    if layers_count > MAX_LAYER_FORMATS {
        return Err(ModelError::Unsupported(format!(
            "expert offload supports at most {MAX_LAYER_FORMATS} decoder layers, got {layers_count}"
        )));
    }
    let canonical_placeholder = canonical_format;
    if !reader.is_gguf() {
        if config.num_hidden_layers != layers_count {
            return Err(ModelError::Config(
                "num_hidden_layers does not match pack identity".to_string(),
            ));
        }
        return super::nvfp4::hf_layer_formats(config, reader, canonical_placeholder);
    }
    let mut formats = Vec::new();
    formats.try_reserve_exact(layers_count).map_err(|_| {
        ModelError::Backend("failed to allocate expert pack layer formats".to_string())
    })?;
    for layer_idx in 0..layers_count {
        let base = format!("blk.{layer_idx}");
        let gate_up = gguf_gate_up_format(reader, &base, canonical_format)?;
        let down_name = format!("{base}.ffn_down_exps.weight");
        let down = gguf_tensor_format(reader, &down_name, canonical_format)?;
        formats.push(LayerFormats { gate_up, down });
    }
    Ok(formats)
}

/// Returns true when any routed-expert layer is stored as NVFP4 in a
/// HuggingFace source (enables offload with default dense quant options).
pub(crate) fn has_nvfp4_routed_experts(
    config: &Qwen4TextConfig,
    reader: &WeightReader,
) -> Result<bool, ModelError> {
    if reader.is_gguf() {
        return Ok(false);
    }
    for layer_idx in 0..config.num_hidden_layers {
        let base = format!("{}layers.{layer_idx}.mlp", config.tensor_prefix());
        if super::nvfp4::packed_is_nvfp4(reader, &format!("{base}.experts.gate_up_proj"))?
            || super::nvfp4::packed_is_nvfp4(reader, &format!("{base}.experts.down_proj"))?
        {
            return Ok(true);
        }
        for expert in 0..config.num_experts {
            let expert_base = format!("{base}.experts.{expert}");
            for name in [
                format!("{expert_base}.gate_proj.weight"),
                format!("{expert_base}.up_proj.weight"),
                format!("{expert_base}.down_proj.weight"),
            ] {
                if super::nvfp4::linear_is_nvfp4(reader, &name)? {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

fn gguf_gate_up_format(
    reader: &WeightReader,
    base: &str,
    canonical_format: QuantFormat,
) -> Result<MatrixFormat, ModelError> {
    let fused = format!("{base}.ffn_gate_up_exps.weight");
    if reader.has_tensor(&fused) {
        return gguf_tensor_format(reader, &fused, canonical_format);
    }
    let gate = format!("{base}.ffn_gate_exps.weight");
    let up = format!("{base}.ffn_up_exps.weight");
    let gate_quant = gguf_quant_type(reader, &gate)?;
    let up_quant = gguf_quant_type(reader, &up)?;
    match (gate_quant, up_quant) {
        (Some(gate), Some(up)) if gate == up => Ok(MatrixFormat::Native(
            kestrel_quant::NativeQuantFormat::Gguf(gate),
        )),
        _ => Ok(MatrixFormat::Canonical(canonical_format)),
    }
}

fn gguf_tensor_format(
    reader: &WeightReader,
    name: &str,
    canonical_format: QuantFormat,
) -> Result<MatrixFormat, ModelError> {
    match gguf_quant_type(reader, name)? {
        Some(quant) => Ok(MatrixFormat::Native(
            kestrel_quant::NativeQuantFormat::Gguf(quant),
        )),
        None => Ok(MatrixFormat::Canonical(canonical_format)),
    }
}

fn gguf_quant_type(reader: &WeightReader, name: &str) -> Result<Option<GgufQuantType>, ModelError> {
    let info = reader.storage_info(name).map_err(weight_error)?;
    match info.ggml_quant_type {
        Some(quant_type) => GgufQuantType::from_ggml_type(quant_type)
            .map(Some)
            .ok_or_else(|| {
                ModelError::Unsupported(format!(
                    "GGUF tensor '{name}' uses unsupported GGML quantization type {quant_type}"
                ))
            }),
        None => Ok(None),
    }
}

fn pack_context(
    canonical_format: QuantFormat,
    layout_version: u32,
    num_layers: u32,
    num_experts: u32,
    hidden: u64,
    intermediate: u64,
    layer_formats: &[LayerFormats],
) -> Vec<u8> {
    let mut context = Vec::with_capacity(40 + layer_formats.len() * 4);
    context.extend_from_slice(
        &MatrixFormat::Canonical(canonical_format)
            .encode_code()
            .to_le_bytes(),
    );
    context.extend_from_slice(&layout_version.to_le_bytes());
    context.extend_from_slice(&num_layers.to_le_bytes());
    context.extend_from_slice(&num_experts.to_le_bytes());
    context.extend_from_slice(&hidden.to_le_bytes());
    context.extend_from_slice(&intermediate.to_le_bytes());
    for formats in layer_formats {
        context.extend_from_slice(&formats.gate_up.encode_code().to_le_bytes());
        context.extend_from_slice(&formats.down.encode_code().to_le_bytes());
    }
    context
}

/// Planned descriptors and exact expected pack byte length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackPlan {
    pub layers: Vec<Vec<OffloadedExpert>>,
    pub total_bytes: u64,
}

/// Parsed/encoded v1 pack header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackHeader {
    pub identity: PackIdentity,
    pub expected_total_bytes: u64,
}

impl PackHeader {
    pub(crate) fn new(identity: PackIdentity, expected_total_bytes: u64) -> Self {
        Self {
            identity,
            expected_total_bytes,
        }
    }

    pub(crate) fn encode(&self) -> Result<Vec<u8>, ModelError> {
        let layers_count = usize::try_from(self.identity.num_layers)
            .map_err(|_| ModelError::Weights("num_layers exceeds usize".to_string()))?;
        if self.identity.layer_formats.len() != layers_count || layers_count > MAX_LAYER_FORMATS {
            return Err(ModelError::Weights(format!(
                "expert pack header cannot encode {layers_count} layers with {} layer formats",
                self.identity.layer_formats.len()
            )));
        }
        let mut header = vec![0_u8; HEADER_BYTES_USIZE];
        header[MAGIC_RANGE].copy_from_slice(PACK_MAGIC);
        header[VERSION_RANGE].copy_from_slice(&PACK_VERSION.to_le_bytes());
        header[LAYOUT_VERSION_RANGE].copy_from_slice(&self.identity.layout_version.to_le_bytes());
        header[NUM_LAYERS_RANGE].copy_from_slice(&self.identity.num_layers.to_le_bytes());
        header[NUM_EXPERTS_RANGE].copy_from_slice(&self.identity.num_experts.to_le_bytes());
        header[HIDDEN_RANGE].copy_from_slice(&self.identity.hidden.to_le_bytes());
        header[INTERMEDIATE_RANGE].copy_from_slice(&self.identity.intermediate.to_le_bytes());
        let canonical = MatrixFormat::Canonical(self.identity.canonical_format).encode_code();
        header[CANONICAL_FORMAT_RANGE].copy_from_slice(&canonical.to_le_bytes());
        header[FINGERPRINT_RANGE].copy_from_slice(&self.identity.source_fingerprint);
        header[EXPECTED_TOTAL_RANGE].copy_from_slice(&self.expected_total_bytes.to_le_bytes());
        let mut offset = LAYER_FORMATS_START;
        for formats in &self.identity.layer_formats {
            header[offset..offset + 2]
                .copy_from_slice(&formats.gate_up.encode_code().to_le_bytes());
            header[offset + 2..offset + 4]
                .copy_from_slice(&formats.down.encode_code().to_le_bytes());
            offset += LAYER_FORMAT_ENTRY_BYTES;
        }
        Ok(header)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, ModelError> {
        if bytes.len() < HEADER_BYTES_USIZE {
            return Err(ModelError::Weights(format!(
                "expert pack header is {} bytes, expected at least {HEADER_BYTES_USIZE}",
                bytes.len()
            )));
        }
        if &bytes[MAGIC_RANGE] != PACK_MAGIC {
            return Err(ModelError::Weights(
                "expert pack magic mismatch".to_string(),
            ));
        }
        let version = read_u32(bytes, VERSION_RANGE);
        if version != PACK_VERSION {
            return Err(ModelError::Weights(format!(
                "expert pack version {version} is not supported version {PACK_VERSION}"
            )));
        }
        let layout_version = read_u32(bytes, LAYOUT_VERSION_RANGE);
        if layout_version != PACK_LAYOUT_VERSION {
            return Err(ModelError::Weights(format!(
                "expert pack layout version {layout_version} is not supported layout version {PACK_LAYOUT_VERSION}"
            )));
        }
        if bytes[RESERVED_PREFIX_RANGE].iter().any(|&byte| byte != 0)
            || bytes[RESERVED_RANGE].iter().any(|&byte| byte != 0)
        {
            return Err(ModelError::Weights(
                "expert pack header reserved bytes are non-zero".to_string(),
            ));
        }
        let canonical_format =
            match MatrixFormat::decode_code(read_u16(bytes, CANONICAL_FORMAT_RANGE))? {
                MatrixFormat::Canonical(format) => format,
                MatrixFormat::Native(_) | MatrixFormat::Nvfp4 => {
                    return Err(ModelError::Weights(
                        "expert pack canonical format field is not canonical".to_string(),
                    ));
                }
            };
        let num_layers = read_u32(bytes, NUM_LAYERS_RANGE);
        let layers_count = usize::try_from(num_layers)
            .map_err(|_| ModelError::Weights("num_layers exceeds usize".to_string()))?;
        if layers_count > MAX_LAYER_FORMATS {
            return Err(ModelError::Weights(format!(
                "expert pack has {layers_count} layers, header supports at most {MAX_LAYER_FORMATS}"
            )));
        }
        let table_end = LAYER_FORMATS_START + layers_count * LAYER_FORMAT_ENTRY_BYTES;
        if bytes[table_end..].iter().any(|&byte| byte != 0) {
            return Err(ModelError::Weights(
                "expert pack header reserved bytes are non-zero".to_string(),
            ));
        }
        let mut layer_formats = Vec::new();
        layer_formats.try_reserve_exact(layers_count).map_err(|_| {
            ModelError::Backend("failed to allocate expert pack layer formats".to_string())
        })?;
        for index in 0..layers_count {
            let offset = LAYER_FORMATS_START + index * LAYER_FORMAT_ENTRY_BYTES;
            let gate_up = MatrixFormat::decode_code(read_u16(bytes, offset..offset + 2))?;
            let down = MatrixFormat::decode_code(read_u16(bytes, offset + 2..offset + 4))?;
            layer_formats.push(LayerFormats { gate_up, down });
        }
        let mut source_fingerprint = [0_u8; 16];
        source_fingerprint.copy_from_slice(&bytes[FINGERPRINT_RANGE]);
        let identity = PackIdentity {
            canonical_format,
            layout_version,
            num_layers,
            num_experts: read_u32(bytes, NUM_EXPERTS_RANGE),
            hidden: read_u64(bytes, HIDDEN_RANGE),
            intermediate: read_u64(bytes, INTERMEDIATE_RANGE),
            layer_formats,
            source_fingerprint,
        };
        Ok(Self {
            identity,
            expected_total_bytes: read_u64(bytes, EXPECTED_TOTAL_RANGE),
        })
    }
}

fn plan_matrix(
    format: MatrixFormat,
    rows: u64,
    cols: u64,
    cursor: &mut u64,
) -> Result<MatrixLocation, ModelError> {
    let (data_len, scales_len) = format.byte_lengths(rows, cols)?;
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| ModelError::Weights(format!("expert matrix rows {rows} exceed u32")))?;
    let cols_u32 = u32::try_from(cols)
        .map_err(|_| ModelError::Weights(format!("expert matrix cols {cols} exceed u32")))?;
    let data_offset = align_up(*cursor, PAGE_BYTES)
        .ok_or_else(|| ModelError::Weights("expert store offset overflows u64".to_string()))?;
    let data_end = data_offset
        .checked_add(data_len)
        .ok_or_else(|| ModelError::Weights("expert store offset overflows u64".to_string()))?;
    *cursor = data_end;
    let scales = if scales_len == 0 {
        Segment {
            offset: data_end,
            len: 0,
        }
    } else {
        let scales_offset = align_up(data_end, PAGE_BYTES)
            .ok_or_else(|| ModelError::Weights("expert store offset overflows u64".to_string()))?;
        let scales_end = scales_offset
            .checked_add(scales_len)
            .ok_or_else(|| ModelError::Weights("expert store offset overflows u64".to_string()))?;
        *cursor = scales_end;
        Segment {
            offset: scales_offset,
            len: scales_len,
        }
    };
    Ok(MatrixLocation {
        format,
        rows: rows_u32,
        cols: cols_u32,
        data: Segment {
            offset: data_offset,
            len: data_len,
        },
        scales,
    })
}

fn align_up(offset: u64, align: u64) -> Option<u64> {
    let remainder = offset % align;
    if remainder == 0 {
        Some(offset)
    } else {
        offset.checked_add(align - remainder)
    }
}

#[allow(
    clippy::expect_used,
    reason = "The validated fixed header uses compile-time u16 field ranges"
)]
fn read_u16(bytes: &[u8], range: std::ops::Range<usize>) -> u16 {
    u16::from_le_bytes(bytes[range].try_into().expect("u16 header field"))
}

#[allow(
    clippy::expect_used,
    reason = "The validated fixed header uses compile-time u32 field ranges"
)]
fn read_u32(bytes: &[u8], range: std::ops::Range<usize>) -> u32 {
    u32::from_le_bytes(bytes[range].try_into().expect("u32 header field"))
}

#[allow(
    clippy::expect_used,
    reason = "The validated fixed header uses compile-time u64 field ranges"
)]
fn read_u64(bytes: &[u8], range: std::ops::Range<usize>) -> u64 {
    u64::from_le_bytes(bytes[range].try_into().expect("u64 header field"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_quant::NativeQuantFormat;

    fn canonical_formats(format: QuantFormat, layers: u32) -> Vec<LayerFormats> {
        vec![
            LayerFormats {
                gate_up: MatrixFormat::Canonical(format),
                down: MatrixFormat::Canonical(format),
            };
            usize::try_from(layers).expect("layers")
        ]
    }

    fn identity(
        format: QuantFormat,
        layers: u32,
        experts: u32,
        layer_formats: Vec<LayerFormats>,
    ) -> PackIdentity {
        PackIdentity {
            canonical_format: format,
            layout_version: PACK_LAYOUT_VERSION,
            num_layers: layers,
            num_experts: experts,
            hidden: 64,
            intermediate: 32,
            layer_formats,
            source_fingerprint: [7_u8; 16],
        }
    }

    #[test]
    fn header_roundtrips_and_rejects_non_current_or_corrupt_headers() {
        let id = identity(
            QuantFormat::W4Group32,
            2,
            3,
            canonical_formats(QuantFormat::W4Group32, 2),
        );
        let header = PackHeader::new(id, 123_456);
        let bytes = header.encode().expect("encode");
        assert_eq!(bytes.len(), HEADER_BYTES_USIZE);
        assert_eq!(&bytes[..8], PACK_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            PACK_VERSION
        );
        assert_eq!(
            u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            PACK_LAYOUT_VERSION
        );
        assert_eq!(PackHeader::decode(&bytes).expect("decode"), header);

        let mut mismatched = bytes.clone();
        mismatched[8..12].copy_from_slice(&2_u32.to_le_bytes());
        assert!(PackHeader::decode(&mismatched).is_err());

        let mut mismatched_layout = bytes.clone();
        mismatched_layout[12..16].copy_from_slice(&2_u32.to_le_bytes());
        assert!(PackHeader::decode(&mismatched_layout).is_err());

        let mut corrupt = bytes.clone();
        corrupt[100] = 1;
        assert!(
            PackHeader::decode(&corrupt).is_err(),
            "non-zero header padding must be rejected as corrupt"
        );

        let mut wrong_magic = bytes.clone();
        wrong_magic[0] = b'X';
        assert!(PackHeader::decode(&wrong_magic).is_err());
        assert!(PackHeader::decode(&bytes[..4095]).is_err());
    }

    #[test]
    fn header_roundtrips_mixed_native_layer_formats() {
        let formats = vec![
            LayerFormats {
                gate_up: MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q4_K)),
                down: MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q6_K)),
            },
            LayerFormats {
                gate_up: MatrixFormat::Canonical(QuantFormat::W4Group32),
                down: MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q8_0)),
            },
        ];
        let id = identity(QuantFormat::W4Group32, 2, 1, formats.clone());
        let header = PackHeader::new(id, 9000);
        let bytes = header.encode().expect("encode");
        let decoded = PackHeader::decode(&bytes).expect("decode");
        assert_eq!(decoded.identity.layer_formats, formats);
        assert_eq!(decoded, header);
    }

    #[test]
    fn plan_matches_aligned_append_sequence_and_total_length() {
        for format in [QuantFormat::W4Group32, QuantFormat::W8PerChannel] {
            let id = identity(format, 2, 3, canonical_formats(format, 2));
            let plan = id.plan().expect("plan");
            assert_eq!(plan.layers.len(), 2);
            for layer in &plan.layers {
                assert_eq!(layer.len(), 3);
                for expert in layer {
                    for location in [expert.gate_up, expert.down] {
                        assert_eq!(location.format, MatrixFormat::Canonical(format));
                        assert_eq!(location.data.offset % PAGE_BYTES, 0);
                        assert_eq!(location.scales.offset % PAGE_BYTES, 0);
                        assert!(location.data.offset >= PACK_HEADER_BYTES);
                        assert!(location.scales.offset >= location.data.end().expect("data end"));
                        assert!(location.scales.end().expect("scales end") <= plan.total_bytes);
                    }
                }
            }
            let last = plan
                .layers
                .last()
                .and_then(|layer| layer.last())
                .expect("last expert");
            assert_eq!(
                last.down.scales.end().expect("last end"),
                plan.total_bytes,
                "total length is the final scales end"
            );

            let mut cursor = PACK_HEADER_BYTES;
            let descriptor = plan.layers[0][0].gate_up;
            assert_eq!(descriptor.data.offset, cursor);
            cursor = descriptor.data.offset + descriptor.data.len;
            let scaled = cursor.div_ceil(PAGE_BYTES) * PAGE_BYTES;
            assert_eq!(descriptor.scales.offset, scaled);
        }
    }

    #[test]
    fn native_plan_omits_scale_segments_and_stays_page_aligned() {
        let formats = vec![LayerFormats {
            gate_up: MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q4_K)),
            down: MatrixFormat::Native(NativeQuantFormat::Gguf(GgufQuantType::Q6_K)),
        }];
        let mut id = identity(QuantFormat::W4Group32, 1, 1, formats);
        id.hidden = 256;
        id.intermediate = 256;
        let plan = id.plan().expect("plan");
        let expert = &plan.layers[0][0];
        assert_eq!(expert.gate_up.data.len, 512 * 144);
        assert_eq!(expert.gate_up.scales.len, 0);
        assert_eq!(
            expert.gate_up.scales.offset,
            expert.gate_up.data.offset + 512 * 144
        );
        assert_eq!(expert.down.data.len, 256 * 210);
        assert_eq!(expert.down.scales.len, 0);
        assert_eq!(expert.down.data.offset % PAGE_BYTES, 0);
        assert_eq!(
            expert.down.data.offset,
            (expert.gate_up.data.offset + expert.gate_up.data.len).div_ceil(PAGE_BYTES)
                * PAGE_BYTES
        );
        assert_eq!(plan.total_bytes, expert.down.data.offset + 256 * 210);
    }
}
