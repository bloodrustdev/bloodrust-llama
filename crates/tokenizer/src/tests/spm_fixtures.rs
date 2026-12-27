use gguf::{GgufBuilder, GgufFile, GgufValueType, MetadataValue};

use crate::byte_encoding::byte_hex_token;
use crate::Tokenizer;

fn spm_builder(tokens: Vec<String>, scores: Vec<f32>, types: Vec<i32>) -> GgufBuilder {
    let mut tokens = tokens;
    let mut scores = scores;
    let mut types = types;
    for b in 0_u8..=255 {
        tokens.push(byte_hex_token(b));
        scores.push(-100.0);
        types.push(6);
    }
    GgufBuilder::new()
        .meta(
            "tokenizer.ggml.model",
            MetadataValue::String("llama".to_string()),
        )
        .meta(
            "tokenizer.ggml.tokens",
            MetadataValue::Array {
                element_type: GgufValueType::String,
                elements: tokens.into_iter().map(MetadataValue::String).collect(),
            },
        )
        .meta(
            "tokenizer.ggml.scores",
            MetadataValue::Array {
                element_type: GgufValueType::F32,
                elements: scores.into_iter().map(MetadataValue::F32).collect(),
            },
        )
        .meta(
            "tokenizer.ggml.token_type",
            MetadataValue::Array {
                element_type: GgufValueType::I32,
                elements: types.into_iter().map(MetadataValue::I32).collect(),
            },
        )
        .meta("tokenizer.ggml.bos_token_id", MetadataValue::U32(1))
        .meta("tokenizer.ggml.eos_token_id", MetadataValue::U32(2))
        .meta("tokenizer.ggml.add_bos_token", MetadataValue::Bool(false))
}

fn hello_world_tokens() -> (Vec<String>, Vec<f32>) {
    let sp = '\u{2581}';
    let tokens = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        format!("{sp}h"),
        format!("{sp}he"),
        format!("{sp}hel"),
        format!("{sp}hell"),
        format!("{sp}hello"),
        format!("{sp}w"),
        format!("{sp}wo"),
        format!("{sp}wor"),
        format!("{sp}worl"),
        format!("{sp}world"),
        "o".to_string(),
        "d".to_string(),
        "l".to_string(),
    ];
    let scores = vec![
        0.0, 0.0, 0.0, -50.0, -49.0, -48.0, -47.0, 0.0, -50.0, -49.0, -48.0, -47.0, 0.0, -60.0,
        -60.0, -60.0,
    ];
    (tokens, scores)
}

#[test]
fn spm_encode_decode_roundtrip() {
    let (tokens, scores) = hello_world_tokens();
    let types = vec![2, 3, 3];
    let mut types = types;
    types.extend(std::iter::repeat(1).take(tokens.len() - 3));
    let bytes = spm_builder(tokens, scores, types).build();
    let model = GgufFile::from_bytes(&bytes).expect("parse fixture");
    let tok = Tokenizer::from_gguf_view(&model).expect("load tokenizer");

    let hello_id = tok
        .config()
        .lookup(&format!("{}hello", '\u{2581}'))
        .unwrap();
    let world_id = tok
        .config()
        .lookup(&format!("{}world", '\u{2581}'))
        .unwrap();

    let ids = tok.encode("hello", false).expect("encode");
    assert_eq!(ids, vec![hello_id]);
    assert_eq!(tok.decode(&ids).expect("decode"), " hello");

    let ids = tok.encode("world", false).expect("encode");
    assert_eq!(ids, vec![world_id]);
    assert_eq!(tok.decode(&ids).expect("decode"), " world");
}

#[test]
fn spm_add_bos() {
    let sp = '\u{2581}';
    let tokens = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        format!("{sp}h"),
        format!("{sp}hi"),
        "i".to_string(),
    ];
    let scores = vec![0.0, 0.0, 0.0, -1.0, -0.5, -2.0];
    let types = vec![2, 3, 3, 1, 1, 1];
    let bytes = spm_builder(tokens, scores, types).build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let hi_id = tok.config().lookup(&format!("{sp}hi")).unwrap();
    let ids = tok.encode("hi", true).unwrap();
    assert_eq!(ids, vec![1, hi_id]);
}

#[test]
fn spm_empty_input() {
    let tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    let scores = vec![0.0, 0.0, 0.0];
    let types = vec![2, 3, 3];
    let bytes = spm_builder(tokens, scores, types).build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let ids = tok.encode("", false).unwrap();
    assert!(ids.is_empty());
}

#[test]
fn spm_byte_fallback_utf8() {
    let tokens = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        format!("{}x", '\u{2581}'),
    ];
    let scores = vec![0.0, 0.0, 0.0, -1.0];
    let types = vec![2, 3, 3, 1];
    let bytes = spm_builder(tokens, scores, types)
        .meta("tokenizer.ggml.add_prefix", MetadataValue::Bool(false))
        .build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let snowman = "\u{2603}";
    let ids = tok.encode(snowman, false).unwrap();
    assert_eq!(ids.len(), 3);
    assert_eq!(tok.decode(&ids).unwrap(), snowman);
}
