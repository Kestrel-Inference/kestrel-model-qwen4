// SPDX-License-Identifier: Apache-2.0

//! Weight quantization options for loading a Qwen4 model.

use kestrel_weights::WeightReader;

use crate::ModelError;

const DENSE_QUANT_ENV: &str = "KESTREL_DENSE_QUANT";
const EXPERT_QUANT_ENV: &str = "KESTREL_EXPERT_QUANT";

fn env_quant_value(name: &'static str) -> Result<Option<String>, ModelError> {
    let Some(raw) = std::env::var_os(name) else {
        return Ok(None);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| ModelError::Config(format!("{name} is not valid UTF-8")))?;
    Ok(Some(text.to_string()))
}

/// Storage format chosen for prepared weight matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4WeightQuant {
    /// Compute dtype (F32/F16/BF16) dense storage.
    #[default]
    Dense,
    /// Canonical ABI INT4 group-32 symmetric block-scaled storage.
    W4Group32,
    /// Canonical ABI INT8 per-channel symmetric storage.
    W8PerChannel,
}

impl Qwen4WeightQuant {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "dense" | "off" => Ok(Self::Dense),
            "w4" | "int4" | "group32" => Ok(Self::W4Group32),
            "w8" | "int8" | "per_channel" => Ok(Self::W8PerChannel),
            other => Err(format!(
                "unknown Qwen4 weight quantization '{other}' (expected none, w4, or w8)"
            )),
        }
    }
}

/// Quantization policy for dense projections vs routed expert matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Qwen4LoadOptions {
    pub dense: Qwen4WeightQuant,
    pub experts: Qwen4WeightQuant,
}

impl Qwen4LoadOptions {
    pub const fn dense_default() -> Self {
        Self {
            dense: Qwen4WeightQuant::W8PerChannel,
            experts: Qwen4WeightQuant::W4Group32,
        }
    }

    pub fn for_reader(reader: &WeightReader) -> Self {
        if reader.is_gguf() {
            Self::dense_default()
        } else {
            Self::default()
        }
    }

    /// Applies `KESTREL_DENSE_QUANT` / `KESTREL_EXPERT_QUANT` overrides when
    /// set. Intended to be called once during model loading, never on a hot
    /// path.
    pub fn with_env_overrides(self) -> Result<Self, ModelError> {
        let dense = env_quant_value(DENSE_QUANT_ENV)?;
        let experts = env_quant_value(EXPERT_QUANT_ENV)?;
        self.apply_quant_overrides(dense.as_deref(), experts.as_deref())
    }

    fn apply_quant_overrides(
        mut self,
        dense: Option<&str>,
        experts: Option<&str>,
    ) -> Result<Self, ModelError> {
        if let Some(value) = dense {
            self.dense = Qwen4WeightQuant::parse(value).map_err(ModelError::Config)?;
        }
        if let Some(value) = experts {
            self.experts = Qwen4WeightQuant::parse(value).map_err(ModelError::Config)?;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_recognizes_supported_names() {
        assert_eq!(
            Qwen4WeightQuant::parse("none").unwrap(),
            Qwen4WeightQuant::Dense
        );
        assert_eq!(
            Qwen4WeightQuant::parse(" W4 ").unwrap(),
            Qwen4WeightQuant::W4Group32
        );
        assert_eq!(
            Qwen4WeightQuant::parse("int8").unwrap(),
            Qwen4WeightQuant::W8PerChannel
        );
        assert!(Qwen4WeightQuant::parse("fp8").is_err());
    }

    #[test]
    fn env_names_are_model_neutral() {
        assert_eq!(DENSE_QUANT_ENV, "KESTREL_DENSE_QUANT");
        assert_eq!(EXPERT_QUANT_ENV, "KESTREL_EXPERT_QUANT");
    }

    #[test]
    fn apply_quant_overrides_parses_values_and_reports_errors() {
        let overridden = Qwen4LoadOptions::default()
            .apply_quant_overrides(Some("w8"), Some("W4"))
            .expect("valid overrides");
        assert_eq!(overridden.dense, Qwen4WeightQuant::W8PerChannel);
        assert_eq!(overridden.experts, Qwen4WeightQuant::W4Group32);

        let unchanged = Qwen4LoadOptions::dense_default()
            .apply_quant_overrides(None, None)
            .expect("unset overrides");
        assert_eq!(unchanged, Qwen4LoadOptions::dense_default());

        let error = Qwen4LoadOptions::default()
            .apply_quant_overrides(Some("fp8"), None)
            .expect_err("invalid override must fail");
        assert!(matches!(error, ModelError::Config(_)));
    }
}
