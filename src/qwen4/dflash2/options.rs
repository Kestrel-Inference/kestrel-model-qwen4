// SPDX-License-Identifier: Apache-2.0

//! Load-time storage options for DFlash2 draft weight matrices.

use super::super::options::Qwen4WeightQuant;
use crate::ModelError;

/// Environment override selecting storage for DFlash2 draft matrices that use
/// backend `gemm`: `none`/`dense`, `w8` (default), or `w4`.
pub const DENSE_QUANT_ENV: &str = "KESTREL_DFLASH2_DENSE_QUANT";

/// Storage policy for DFlash2 draft rank-2 matrices that feed `gemm`.
///
/// Norms, conv base kernels, and the selector codebooks stay dense regardless
/// of this option: the former are 1-D/3-D buffers consumed as compute-dtype
/// views, and the latter are small random-access tables consumed by the
/// `dflash2_selector` op, which has no precision benefit from quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2LoadOptions {
    pub dense: Qwen4WeightQuant,
}

impl Default for DFlash2LoadOptions {
    fn default() -> Self {
        Self {
            dense: Qwen4WeightQuant::W8PerChannel,
        }
    }
}

impl DFlash2LoadOptions {
    pub const fn new(dense: Qwen4WeightQuant) -> Self {
        Self { dense }
    }

    /// Parses a `KESTREL_DFLASH2_DENSE_QUANT` value (`none`, `w8`, `w4`).
    pub fn parse_dense(value: &str) -> Result<Qwen4WeightQuant, String> {
        Qwen4WeightQuant::parse(value)
    }

    /// Reads the draft dense quantization override from the environment.
    /// Intended to be called once during load/planning, never on a forward hot
    /// path.
    pub fn from_env() -> Result<Self, ModelError> {
        let Some(raw) = std::env::var_os(DENSE_QUANT_ENV) else {
            return Ok(Self::default());
        };
        let text = raw
            .to_str()
            .ok_or_else(|| ModelError::Config(format!("{DENSE_QUANT_ENV} is not valid UTF-8")))?;
        let dense = Self::parse_dense(text)
            .map_err(|message| ModelError::Config(format!("{DENSE_QUANT_ENV}: {message}")))?;
        Ok(Self { dense })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_w8_and_parser_accepts_documented_values() {
        assert_eq!(
            DFlash2LoadOptions::default().dense,
            Qwen4WeightQuant::W8PerChannel
        );
        assert_eq!(
            DFlash2LoadOptions::parse_dense("none").expect("none"),
            Qwen4WeightQuant::Dense
        );
        assert_eq!(
            DFlash2LoadOptions::parse_dense("w8").expect("w8"),
            Qwen4WeightQuant::W8PerChannel
        );
        assert_eq!(
            DFlash2LoadOptions::parse_dense("W4").expect("w4"),
            Qwen4WeightQuant::W4Group32
        );
        assert!(DFlash2LoadOptions::parse_dense("fp8").is_err());
    }
}
