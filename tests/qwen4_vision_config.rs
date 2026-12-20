// SPDX-License-Identifier: Apache-2.0

use kestrel_model_qwen4::qwen4::{ModelError, Qwen4TextConfig};
use serde_json::{Value, json};

fn official_value() -> Value {
    serde_json::from_str(include_str!("fixtures/qwen38_official_config.json"))
        .expect("official fixture JSON")
}

fn assert_unsupported(result: Result<Qwen4TextConfig, ModelError>) {
    assert!(
        matches!(result, Err(ModelError::Unsupported(_))),
        "expected Unsupported, got {result:?}"
    );
}

fn assert_config_error(result: Result<Qwen4TextConfig, ModelError>) {
    assert!(
        matches!(result, Err(ModelError::Config(_))),
        "expected Config error, got {result:?}"
    );
}

fn parse(value: &Value) -> Result<Qwen4TextConfig, ModelError> {
    Qwen4TextConfig::from_json_str(&value.to_string())
}

#[test]
fn official_qwen38_config_parses_vision_and_mrope_fields() {
    let config = parse(&official_value()).expect("parse official config");
    assert_eq!(config.rotary_dim, 64);
    assert_eq!(config.mrope_section, [11, 11, 10]);
    assert!(config.mrope_interleaved);
    assert_eq!(config.vision_start_token_id, 248_053);
    assert_eq!(config.vision_end_token_id, 248_054);
    assert_eq!(config.image_token_id, 248_056);
    assert_eq!(config.video_token_id, 248_057);
    let vision = config.vision.expect("vision config");
    assert_eq!(vision.depth, 27);
    assert_eq!(vision.hidden_size, 1_152);
    assert_eq!(vision.intermediate_size, 4_304);
    assert_eq!(vision.num_heads, 16);
    assert_eq!(vision.head_dim, 72);
    assert_eq!(vision.patch_size, 16);
    assert_eq!(vision.temporal_patch_size, 2);
    assert_eq!(vision.merge_size, 2);
    assert_eq!(vision.num_position_embeddings, 2_304);
    assert_eq!(vision.position_side, 48);
    assert_eq!(vision.out_hidden_size, 2_560);
    assert_eq!(vision.in_channels, 3);
    assert_eq!(vision.patch_dim(), 1_536);
    assert_eq!(vision.merged_dim(), 4_608);
    assert_eq!(vision.min_pixels, 64 * 32 * 32);
    assert_eq!(vision.max_pixels, 1280 * 32 * 32);
}

#[test]
fn text_only_config_without_vision_config_stays_text_only() {
    let mut value = official_value();
    value
        .as_object_mut()
        .expect("object")
        .remove("vision_config");
    let config = parse(&value).expect("parse text-only config");
    assert!(config.vision.is_none());
}

#[test]
fn malformed_vision_config_fields_are_rejected() {
    let mut deepstack = official_value();
    deepstack["vision_config"]["deepstack_visual_indexes"] = json!([1]);
    assert_unsupported(parse(&deepstack));

    let mut act = official_value();
    act["vision_config"]["hidden_act"] = json!("gelu");
    assert_unsupported(parse(&act));

    let mut channels = official_value();
    channels["vision_config"]["in_channels"] = json!(4);
    assert_unsupported(parse(&channels));

    let mut out_hidden = official_value();
    out_hidden["vision_config"]["out_hidden_size"] = json!(4096);
    assert_config_error(parse(&out_hidden));

    let mut not_square = official_value();
    not_square["vision_config"]["num_position_embeddings"] = json!(1000);
    assert_config_error(parse(&not_square));

    let mut missing_depth = official_value();
    missing_depth["vision_config"]
        .as_object_mut()
        .expect("vision object")
        .remove("depth");
    assert_config_error(parse(&missing_depth));

    // Unknown-only vision metadata objects keep legacy configs parseable.
    let mut unrelated = official_value();
    unrelated["vision_config"] = json!({"anything": [1, 2, 3]});
    assert!(
        parse(&unrelated)
            .expect("ignore unrelated")
            .vision
            .is_none()
    );
}

#[test]
fn malformed_mrope_parameters_are_rejected() {
    let mut wrong_sum = official_value();
    wrong_sum["text_config"]["rope_parameters"]["mrope_section"] = json!([10, 10, 10]);
    assert_config_error(parse(&wrong_sum));

    let mut negative = official_value();
    negative["text_config"]["rope_parameters"]["mrope_section"] = json!([-1, 16, 17]);
    assert_config_error(parse(&negative));

    let mut bad_interleaved = official_value();
    bad_interleaved["text_config"]["rope_parameters"]["mrope_interleaved"] = json!("yes");
    assert_config_error(parse(&bad_interleaved));

    let mut float_section = official_value();
    float_section["text_config"]["rope_parameters"]["mrope_section"] = json!([1.5, 1, 1]);
    assert_config_error(parse(&float_section));
}
