// SPDX-License-Identifier: Apache-2.0

use kestrel_chat::tokenizer::test_fixture::TestModelDir;
use serde_json::json;

use super::test_support::{official_thinking_qwen4_dir, thinking_qwen4_dir};
use super::uses_qwen4_protocol;

#[test]
fn uses_qwen4_protocol_detects_configs_and_official_tiktoken_dirs() {
    assert!(uses_qwen4_protocol(thinking_qwen4_dir().path()));
    assert!(uses_qwen4_protocol(official_thinking_qwen4_dir().path()));
    assert!(!uses_qwen4_protocol(TestModelDir::with_tokenizer().path()));

    for config in [
        json!({"model_type": "qwen4_moe_text"}),
        json!({"model_type": "qwen4_moe"}),
        json!({"model_type": "qwen4_exp_text"}),
        json!({"model_type": "qwen4_exp"}),
        json!({"text_config": {"model_type": "qwen4_moe_text"}}),
        json!({"text_config": {"model_type": "qwen4_exp_text"}}),
        json!({"text_config": {"architectures": ["Qwen4MoeForConditionalGeneration"]}}),
        json!({"text_config": {"architectures": ["Qwen4ExpForConditionalGeneration"]}}),
    ] {
        let dir = TestModelDir::empty();
        dir.write_json("config.json", &config);
        assert!(uses_qwen4_protocol(dir.path()), "config: {config}");
    }

    let dir = TestModelDir::empty();
    dir.write_raw("tiktoken.model", "dummy\n");
    dir.write_json(
        "tokenizer_config.json",
        &json!({"tokenizer_class": "Qwen4Tokenizer", "pretokenize_regex": "."}),
    );
    assert!(uses_qwen4_protocol(dir.path()));

    let dir = TestModelDir::empty();
    dir.write_raw("tiktoken.model", "dummy\n");
    dir.write_json(
        "tokenizer_config.json",
        &json!({"tokenizer_class": "OtherTokenizer", "pretokenize_regex": "."}),
    );
    assert!(!uses_qwen4_protocol(dir.path()));
}
