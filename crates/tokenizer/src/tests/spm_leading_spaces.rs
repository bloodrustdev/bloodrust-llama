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
        -2.0,
    );
    place(
        &mut tokens,
        &mut scores,
        &mut types,
        1678,
        format!("{sp}{sp}"),
        -3.0,
    );
    place(
        &mut tokens,
        &mut scores,
        &mut types,
        268,
        format!("{sp}{sp}{sp}"),
        -2.75,
    );
    fn add_spm_prefixes(
        tokens: &mut Vec<String>,
        scores: &mut Vec<f32>,
        types: &mut Vec<i32>,
        sp: char,
        word: &str,
        final_id: Option<usize>,
        final_score: f32,
    ) {
        for i in 1..=word.chars().count() {
            let piece: String = std::iter::once(sp).chain(word.chars().take(i)).collect();
            let score = if i == word.chars().count() {
                final_score
            } else {
                -8.0 + (i - 1) as f32 * 0.4
            };
            if let Some(id) = final_id.filter(|_| i == word.chars().count()) {
                if tokens.len() <= id {
                    tokens.resize(id + 1, "<pad>".to_string());
                    scores.resize(id + 1, -10.0);
                    types.resize(id + 1, 1);
                }
                tokens[id] = piece;
                scores[id] = score;
                types[id] = 1;
            } else {
                tokens.push(piece);
                scores.push(score);
                types.push(1);
            }
        }
    }

    add_spm_prefixes(
        &mut tokens,
        &mut scores,
        &mut types,
        sp,
        "leading",
        Some(25369),
        0.0,
    );
    add_spm_prefixes(
        &mut tokens,
        &mut scores,
        &mut types,
        sp,
        "spaces",
        Some(8162),
        0.0,
    );
    place(
        &mut tokens,
        &mut scores,
        &mut types,
        3681,
        format!("{sp}Paris"),
        -0.5,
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
            MetadataValue::String("never".to_string()),
        )
}

#[test]
fn spm_leading_spaces_matches_llama_cpp() {
    let bytes = tinyllama_like_spm().build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    assert_eq!(
        tok.encode(" leading spaces", false).unwrap(),
        vec![259, 25369, 8162]
    );
    assert_eq!(
        tok.encode("  leading spaces", false).unwrap(),
        vec![1678, 25369, 8162]
    );
    assert_eq!(
        tok.encode("   leading spaces", false).unwrap(),
        vec![268, 25369, 8162]
    );
}

#[test]
fn spm_decode_preserves_token_leading_space() {
    let bytes = tinyllama_like_spm().build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    assert_eq!(tok.decode(&[3681]).unwrap(), " Paris");
}
