// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use super::{
    ParsedToolCall, Qwen4StreamDetector, decode_value, detect_and_parse, parse_calls, schema_type,
};

#[test]
fn integer_arguments_do_not_saturate_at_the_signed_boundary() {
    let integer = json!({"type": "integer"});
    let parse = |raw| decode_value(raw, Some(&integer));
    assert_eq!(parse("-9223372036854775808.0"), json!(i64::MIN));
    assert_eq!(
        parse("9223372036854775808.0"),
        json!("9223372036854775808.0")
    );
    assert_eq!(parse("9223372036854775808"), json!(1_u64 << 63));
    assert_eq!(parse("1.5"), json!("1.5"));
}

fn argument<'a>(call: &'a ParsedToolCall, key: &str) -> Option<&'a Value> {
    call.arguments
        .iter()
        .find(|(candidate, _)| candidate == key)
        .map(|(_, value)| value)
}

fn lookup_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "q": {"type": "string"},
                        "n": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "flag": {"type": "boolean"},
                        "meta": {"type": "object"},
                        "items": {"type": "array"},
                        "nothing": {"type": "null"},
                        "bad": {"type": "integer"}
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {"name": "other", "parameters": {"properties": {"x": {"type": "string"}}}}
        }),
    ]
}

#[test]
fn malformed_incomplete_crlf_and_literal_think() {
    let tools = lookup_tools();
    let plain = detect_and_parse("literal <think> text", &[]).expect("plain text");
    assert_eq!(plain.normal_text, "literal <think> text");
    assert!(plain.calls.is_empty());

    let incomplete =
        detect_and_parse("<tool_call>\n<function=f>\n<parameter=a>\n1", &tools).expect("inc");
    assert_eq!(incomplete.normal_text, "");
    assert!(incomplete.calls.is_empty());

    let empty_name = detect_and_parse(
        "<tool_call>\n<function=   >\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
        &tools,
    )
    .expect("empty name");
    assert_eq!(empty_name.normal_text, "");
    assert!(empty_name.calls.is_empty());

    let crlf = detect_and_parse(
        concat!(
            "<tool_call>\r\n<function= lookup >\r\n",
            "<parameter=q>\r\n75001\r\n</parameter>\r\n",
            "<parameter=n>\r\n7\r\n</parameter>\r\n",
            "<parameter=q>\r\n8\r\n</parameter>\r\n",
            "</function>\r\n</tool_call>"
        ),
        &tools,
    )
    .expect("crlf");
    assert_eq!(crlf.calls.len(), 1);
    let call = &crlf.calls[0];
    assert_eq!(call.name, "lookup");
    assert_eq!(call.arguments.len(), 2);
    assert_eq!(argument(call, "q"), Some(&json!("8")));
    assert_eq!(argument(call, "n"), Some(&json!(7)));
    assert_eq!(call.arguments_json(), r#"{"q": "8", "n": 7}"#);

    let missing_param = parse_calls(
        "<tool_call>\n<function=f>\n<parameter=x>\nno newline</function>\n</tool_call>",
        &[],
    )
    .expect("missing parameter terminator");
    assert_eq!(missing_param.len(), 1);
    assert_eq!(missing_param[0].name, "f");
    assert!(missing_param[0].arguments.is_empty());
}

#[test]
fn streaming_detector_handles_split_tags_and_partial_suffix() {
    let mut detector = Qwen4StreamDetector::new(lookup_tools());
    let mut normal = String::new();
    let mut calls = Vec::new();
    for chunk in [
        "hi <to",
        "ol_call>\n<function=lo",
        "okup>\n<parameter=q>\n7",
        "5001\n</parameter>\n",
        "</function>\n</tool_call> tail",
    ] {
        let out = detector.parse_increment(chunk).expect("increment");
        normal.push_str(&out.normal_text);
        calls.extend(out.calls);
    }
    let fin = detector.finish().expect("finish");
    normal.push_str(&fin.normal_text);
    calls.extend(fin.calls);
    assert_eq!(normal, "hi ");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "lookup");
    assert_eq!(calls[0].arguments_json(), r#"{"q": "75001"}"#);

    let mut detector = Qwen4StreamDetector::new(lookup_tools());
    let mut calls = Vec::new();
    for chunk in [
        "<tool_call>\n<function=other>\n<parameter=x>\nA\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=other>\n<parameter=x>\nB\n</parameter>\n</function>\n</tool_call>",
    ] {
        let out = detector
            .parse_increment(chunk)
            .expect("second call increment");
        calls.extend(out.calls);
    }
    calls.extend(detector.finish().expect("finish second").calls);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].arguments_json(), r#"{"x": "A"}"#);
    assert_eq!(calls[1].arguments_json(), r#"{"x": "B"}"#);

    let mut detector = Qwen4StreamDetector::new(Vec::new());
    let first = detector
        .parse_increment("abc<tool")
        .expect("partial suffix");
    assert_eq!(first.normal_text, "abc");
    let fin = detector.finish().expect("flush suffix");
    assert_eq!(fin.normal_text, "<tool");

    let mut detector = Qwen4StreamDetector::new(Vec::new());
    let first = detector
        .parse_increment("pre<tool_call>\n<function=x>")
        .expect("incomplete call");
    assert_eq!(first.normal_text, "pre");
    let fin = detector.finish().expect("incomplete finish");
    assert!(fin.normal_text.is_empty());
    assert!(fin.calls.is_empty());
    let again = detector.finish().expect("idempotent finish");
    assert!(again.normal_text.is_empty());
}

#[test]
fn schema_type_inference_and_decode_value_conversions() {
    assert_eq!(
        schema_type(Some(&json!({"type": "INTEGER"}))).as_deref(),
        Some("integer")
    );
    assert_eq!(
        schema_type(Some(&json!({"type": ["null", "String"]}))).as_deref(),
        Some("string")
    );
    assert_eq!(
        schema_type(Some(
            &json!({"anyOf": [{"type": "null"}, {"type": "number"}]})
        ))
        .as_deref(),
        Some("number")
    );
    assert_eq!(
        schema_type(Some(&json!({"properties": {}}))).as_deref(),
        Some("object")
    );
    assert_eq!(
        schema_type(Some(&json!({"items": {}}))).as_deref(),
        Some("array")
    );
    assert_eq!(
        schema_type(Some(&json!({"enum": ["a", "b"]}))).as_deref(),
        Some("string")
    );
    assert_eq!(
        schema_type(Some(&json!({"enum": [true, false]}))).as_deref(),
        Some("boolean")
    );
    assert_eq!(
        schema_type(Some(&json!({"enum": [1, 2]}))).as_deref(),
        Some("integer")
    );
    assert_eq!(
        schema_type(Some(&json!({"enum": [1, 2.5]}))).as_deref(),
        Some("number")
    );
    assert_eq!(
        schema_type(Some(&json!({"enum": [null]}))).as_deref(),
        Some("null")
    );
    assert_eq!(schema_type(None), None);

    assert_eq!(
        decode_value("75001", Some(&json!({"type": "string"}))),
        json!("75001")
    );
    assert_eq!(
        decode_value("75001", Some(&json!({"type": "integer"}))),
        json!(75001)
    );
    assert_eq!(
        decode_value("2.0", Some(&json!({"type": "integer"}))),
        json!(2)
    );
    assert_eq!(
        decode_value("2.5", Some(&json!({"type": "number"}))),
        json!(2.5)
    );
    assert_eq!(
        decode_value("true", Some(&json!({"type": "boolean"}))),
        json!(true)
    );
    assert_eq!(
        decode_value(r#"{"a": 1}"#, Some(&json!({"type": "object"}))),
        json!({"a": 1})
    );
    assert_eq!(
        decode_value("[1]", Some(&json!({"type": "array"}))),
        json!([1])
    );
    assert_eq!(
        decode_value("null", Some(&json!({"type": "null"}))),
        Value::Null
    );
    assert_eq!(decode_value("75001", None), json!("75001"));
    assert_eq!(
        decode_value("abc", Some(&json!({"type": "integer"}))),
        json!("abc")
    );
    assert_eq!(
        decode_value("true", Some(&json!({"type": "integer"}))),
        json!("true")
    );
    assert_eq!(
        decode_value("\"x\"", Some(&json!({"type": "number"}))),
        json!("\"x\"")
    );
    assert_eq!(
        decode_value("1", Some(&json!({"type": "object"}))),
        json!("1")
    );
    assert_eq!(
        decode_value("1", Some(&json!({"type": "array"}))),
        json!("1")
    );
    assert_eq!(
        decode_value("1", Some(&json!({"type": "null"}))),
        json!("1")
    );
}

#[test]
fn parses_single_and_multiple_calls_with_schema_types() {
    let text = concat!(
        "call: <tool_call>\n<function=lookup>\n",
        "<parameter=q>\n75001\n</parameter>\n",
        "<parameter=n>\n75001\n</parameter>\n",
        "<parameter=ratio>\n2.5\n</parameter>\n",
        "<parameter=flag>\ntrue\n</parameter>\n",
        "<parameter=meta>\n{\"a\": 1}\n</parameter>\n",
        "<parameter=items>\n[1, 2]\n</parameter>\n",
        "<parameter=nothing>\nnull\n</parameter>\n",
        "<parameter=bad>\nnot-a-number\n</parameter>\n",
        "<parameter=untyped>\n75001\n</parameter>\n",
        "</function>\n</tool_call>",
        "<tool_call>\n<function=other>\n<parameter=x>\nhello\n</parameter>\n</function>\n</tool_call>"
    );
    let detected = detect_and_parse(text, &lookup_tools()).expect("detect and parse");
    assert_eq!(detected.normal_text, "call: ");
    assert_eq!(detected.calls.len(), 2);
    let lookup = &detected.calls[0];
    assert_eq!(lookup.name, "lookup");
    assert_eq!(argument(lookup, "q"), Some(&json!("75001")));
    assert_eq!(argument(lookup, "n"), Some(&json!(75001)));
    assert_eq!(argument(lookup, "ratio"), Some(&json!(2.5)));
    assert_eq!(argument(lookup, "flag"), Some(&json!(true)));
    assert_eq!(argument(lookup, "meta"), Some(&json!({"a": 1})));
    assert_eq!(argument(lookup, "items"), Some(&json!([1, 2])));
    assert_eq!(argument(lookup, "nothing"), Some(&Value::Null));
    assert_eq!(argument(lookup, "bad"), Some(&json!("not-a-number")));
    assert_eq!(argument(lookup, "untyped"), Some(&json!("75001")));
    assert!(
        lookup
            .arguments_json()
            .starts_with(r#"{"q": "75001", "n": 75001, "ratio": 2.5, "flag": true"#)
    );
    let second = &detected.calls[1];
    assert_eq!(second.name, "other");
    assert_eq!(second.arguments_json(), r#"{"x": "hello"}"#);
    let call = second.clone().into_openai_call(1);
    assert_eq!(call.id, "call_1");
    assert_eq!(call.kind, "function");
    assert_eq!(call.function.name, "other");
    assert_eq!(call.function.arguments, r#"{"x": "hello"}"#);
}

#[test]
fn streaming_detector_keeps_buffer_bounded_for_long_text() {
    let mut detector = Qwen4StreamDetector::new(Vec::new());
    let mut normal = String::new();
    for _ in 0..64 {
        let out = detector.parse_increment("hello world ").expect("increment");
        normal.push_str(&out.normal_text);
    }
    let finish = detector.finish().expect("finish");
    normal.push_str(&finish.normal_text);
    assert_eq!(normal, "hello world ".repeat(64));
    assert!(
        detector.buffer.len() < 32,
        "stream detector buffer should stay bounded, got {} bytes",
        detector.buffer.len()
    );
}
