// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use kestrel_backend::ModelPackage;
use kestrel_chat::tokenizer::test_fixture::{
    ANSWER_ID, DOUBLE_NEWLINE_ID, EOS_TOKEN_ID, PLAN_ID, THINK_CLOSE_ID, TestModelDir,
};
use kestrel_model_protocol::{ModelProtocol, OutputEvent, OutputParserOptions, ParserMode};
use serde_json::json;

fn package_path() -> Option<PathBuf> {
    std::env::var_os("KESTREL_MODEL_PACKAGE_PATH").map(PathBuf::from)
}

fn write_model_dir() -> TestModelDir {
    let directory = TestModelDir::with_thinking_tokenizer();
    directory.write_json(
        "config.json",
        &json!({
            "model_type": "qwen4_moe_text",
            "architectures": ["Qwen4MoeForCausalLM"],
            "eos_token_id": EOS_TOKEN_ID,
            "vocab_size": 14,
            "max_position_embeddings": 256
        }),
    );
    directory
}

fn load_protocol(package: &Path, model_dir: &Path) -> kestrel_backend::PackageProtocol {
    let package = ModelPackage::load(package).expect("load Qwen4 model package");
    package
        .create_protocol(model_dir, Some(&json!({})))
        .expect("create Qwen4 model protocol")
}

#[test]
fn model_package_protocol_roundtrips_tokenizer_chat_and_parser_over_abi() {
    let Some(package_path) = package_path() else {
        eprintln!("skipping model package protocol e2e: KESTREL_MODEL_PACKAGE_PATH is not set");
        return;
    };
    let directory = write_model_dir();
    let protocol = load_protocol(&package_path, directory.path());

    let info = protocol.info().expect("model info");
    assert_eq!(info.model_family, "qwen4_moe_text");
    assert_eq!(info.architecture, "Qwen4MoeForCausalLM");
    assert!(info.stop_token_ids.contains(&EOS_TOKEN_ID));
    assert!(info.capabilities.iter().any(|item| item == "chat"));
    assert!(info.capabilities.iter().any(|item| item == "tools"));

    let tokens = protocol.tokenize("hello", false).expect("tokenize");
    assert_eq!(tokens, vec![9]);
    let text = protocol.detokenize(&[9, 10], true).expect("detokenize");
    assert_eq!(text, "helloworld");

    let request = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "thinking_token_budget": 4
    });
    let rendered = protocol
        .chat_render(request.as_object().expect("request object"))
        .expect("chat render");
    assert!(!rendered.tokens.is_empty());
    assert!(rendered.open_thinking);
    assert_eq!(rendered.thinking_budget_max, Some(4));
    assert_eq!(rendered.thinking_close_token_id, Some(THINK_CLOSE_ID));

    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: rendered.open_thinking,
        request: Some(request.as_object().expect("request object").clone()),
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create output parser");
    let parsed = parser
        .push(
            &[
                PLAN_ID,
                THINK_CLOSE_ID,
                DOUBLE_NEWLINE_ID,
                ANSWER_ID,
                EOS_TOKEN_ID,
            ],
            true,
        )
        .expect("parse output");
    assert!(!parsed.stopped);
    assert!(!parsed.has_tool_calls);
    assert_eq!(
        parsed.events,
        vec![
            OutputEvent::Reasoning {
                text: "plan".to_string()
            },
            OutputEvent::Content {
                text: "answer".to_string()
            },
        ]
    );
}
