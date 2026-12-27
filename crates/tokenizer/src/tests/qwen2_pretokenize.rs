use gguf::{GgufBuilder, GgufFile, GgufValueType, MetadataValue};

use crate::bpe::pretokenize_bpe_test;
use crate::byte_encoding::gpt2_byte_maps;
use crate::vocab::BpePretokenizer;
use crate::Tokenizer;

fn qwen2_vocab_builder() -> GgufBuilder {
    let (b2c, _) = gpt2_byte_maps();
    let mut tokens = vec!["<|endoftext|>".to_string()];
    for b in 0_u8..=255 {
        tokens.push(b2c.get(&b).unwrap().to_string());
    }
    while tokens.len() <= 9625 {
        tokens.push(format!("tok{}", tokens.len()));
    }
    for (id, piece) in [
        (785_u32, "The"),
        (6722, "Ġcapital"),
        (315, "Ġof"),
        (9625, "ĠFrance"),
        (374, "Ġis"),
    ] {
        if tokens.len() <= id as usize {
            tokens.resize(id as usize + 1, format!("pad{}", id));
        }
        tokens[id as usize] = piece.to_string();
    }

    GgufBuilder::new()
        .meta(
            "tokenizer.ggml.model",
            MetadataValue::String("gpt2".to_string()),
        )
        .meta(
            "tokenizer.ggml.pre",
            MetadataValue::String("qwen2".to_string()),
        )
        .meta(
            "tokenizer.ggml.tokens",
            MetadataValue::Array {
                element_type: GgufValueType::String,
                elements: tokens
                    .iter()
                    .map(|s| MetadataValue::String(s.clone()))
                    .collect(),
            },
        )
        .meta(
            "tokenizer.ggml.merges",
            MetadataValue::Array {
                element_type: GgufValueType::String,
                elements: vec![],
            },
        )
}

#[test]
fn qwen2_pretokenizer_splits() {
    let words = pretokenize_bpe_test("The capital of France is", BpePretokenizer::Qwen2, false);
    assert_eq!(
        words,
        vec![
            "The".to_string(),
            " capital".to_string(),
            " of".to_string(),
            " France".to_string(),
            " is".to_string(),
        ]
    );
    let words = pretokenize_bpe_test("don't stop", BpePretokenizer::Qwen2, false);
    assert_eq!(
        words,
        vec!["don".to_string(), "'t".to_string(), " stop".to_string()]
    );
}

#[test]
fn qwen2_encode_ids_whole_vocab() {
    let bytes = qwen2_vocab_builder()
        .meta("tokenizer.ggml.add_bos_token", MetadataValue::Bool(false))
        .build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let ids = tok.encode("The capital of France is", false).unwrap();
    assert_eq!(ids, vec![785, 6722, 315, 9625, 374]);
}
