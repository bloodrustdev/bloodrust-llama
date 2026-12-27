use gguf::{GgufBuilder, GgufFile, GgufValueType, MetadataValue};

use crate::byte_encoding::byte_hex_token;
use crate::Tokenizer;

fn tinyllama_like_spm() -> GgufBuilder {
    let sp = '\u{2581}';
    let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    let mut scores = vec![0.0, 0.0, 0.0];
    let mut types = vec![2_i32, 3, 3];

    fn place(
        tokens: &mut Vec<String>,
        scores: &mut Vec<f32>,
        types: &mut Vec<i32>,
        id: usize,
        text: String,
        score: f32,
    ) {
        if tokens.len() <= id {
            tokens.resize(id + 1, "<pad>".to_string());
            scores.resize(id + 1, -10.0);
            types.resize(id + 1, 1);
        }
        tokens[id] = text;
        scores[id] = score;
        types[id] = 1;
    }

    // TinyLlama-style scores: longer pieces win over the single-byte-space token (259).
    place(
        &mut tokens,
        &mut scores,
        &mut types,
        259,
        format!("{sp}"),
        -5.0,
    );
    place(
        &mut tokens,
        &mut scores,
        &mut types,
        1678,
        format!("{sp}{sp}"),
        -4.5,
    );
    place(
        &mut tokens,
        &mut scores,
        &mut types,
        25369,
        format!("{sp}{sp}leading"),
        -1.0,
    );
    place(
        &mut tokens,
        &mut scores,
        &mut types,
        8162,
        format!("{sp}spaces"),
        -1.0,
    );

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
        .meta("tokenizer.ggml.add_space_prefix", MetadataValue::Bool(true))
        .meta(
            "tokenizer.ggml.metaspace_prepend_scheme",
            MetadataValue::String("first".to_string()),
        )
}

#[test]
fn spm_leading_spaces_matches_llama_cpp() {
    let bytes = tinyllama_like_spm().build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let ids = tok.encode("  leading spaces", false).unwrap();
    assert_ne!(
        ids[0], 259,
        "regression: llama.cpp uses merged ▁▁ (id 1678), not a lone ▁ token"
    );
}
