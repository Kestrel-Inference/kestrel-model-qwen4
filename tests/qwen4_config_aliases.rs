// SPDX-License-Identifier: Apache-2.0

use kestrel_model_qwen4::qwen4::{ModelError, Qwen4TextConfig};
use serde_json::{Value, json};

const MINI_CONFIG: &str = include_str!("fixtures/qwen4_mini_config.json");

fn mini_value() -> Value {
    serde_json::from_str(MINI_CONFIG).expect("mini fixture JSON")
}

fn parse(value: &Value) -> Result<Qwen4TextConfig, ModelError> {
    Qwen4TextConfig::from_json_str(&value.to_string())
}

fn assert_unsupported(result: Result<Qwen4TextConfig, ModelError>) {
    assert!(
        matches!(result, Err(ModelError::Unsupported(_))),
        "expected unsupported error, got {result:?}"
    );
}

#[test]
fn accepts_qwen35_qwen38_flashnext_quasar_aliases_and_rejects_unknown() {
    let mut nested_text = mini_value();
    nested_text["model_type"] = json!("qwen3_5_moe_text");
    nested_text
        .as_object_mut()
        .expect("object")
        .remove("architectures");
    let nested = json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": nested_text,
    });
    let cfg = parse(&nested).expect("nested qwen3_5_moe alias");
    assert!(cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.language_model.");
    assert_eq!(cfg.vocab_size, 6400);

    for (arch, model_type, text_model_type) in [
        (
            "Qwen3_8ForConditionalGeneration",
            "qwen3_8_exp",
            "qwen3_8_exp_text",
        ),
        (
            "Qwen3_8FlashNextForConditionalGeneration",
            "qwen3_8_flash_next",
            "qwen3_8_flash_next_text",
        ),
        (
            "Qwen3_8QuasarForConditionalGeneration",
            "qwen3_8_quasar",
            "qwen3_8_quasar_text",
        ),
        ("QuasarForConditionalGeneration", "quasar", "quasar_text"),
    ] {
        let mut text = mini_value();
        text["model_type"] = json!(text_model_type);
        text.as_object_mut()
            .expect("object")
            .remove("architectures");
        let wrapped = json!({
            "architectures": [arch],
            "model_type": model_type,
            "text_config": text,
        });
        let cfg = parse(&wrapped).expect("nested alias config");
        assert!(cfg.nested);
        assert_eq!(cfg.vocab_size, 6400);
    }

    let mut flat = mini_value();
    flat["model_type"] = json!("qwen3_8_text");
    flat["architectures"] = json!(["Qwen3_8ForCausalLM"]);
    let cfg = parse(&flat).expect("flat qwen3_8_text alias");
    assert!(!cfg.nested);
    assert_eq!(cfg.tensor_prefix(), "model.");

    let mut bad_arch = mini_value();
    bad_arch["architectures"] = json!(["Qwen3_8VisionForConditionalGeneration"]);
    assert_unsupported(parse(&bad_arch));

    let mut bad_type = mini_value();
    bad_type["model_type"] = json!("qwen3_8_vision");
    assert_unsupported(parse(&bad_type));

    let mut bad_nested_inner = json!({
        "architectures": ["Qwen3_8ForConditionalGeneration"],
        "model_type": "qwen3_8",
        "text_config": mini_value(),
    });
    bad_nested_inner["text_config"]["model_type"] = json!("qwen3_8_vision_text");
    assert_unsupported(parse(&bad_nested_inner));
}
