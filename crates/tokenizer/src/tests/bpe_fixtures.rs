use gguf::{GgufBuilder, GgufFile, GgufValueType, MetadataValue};

use crate::byte_encoding::gpt2_byte_maps;
use crate::Tokenizer;

fn bpe_builder(pre: &str, extra_tokens: &[&str], merges: &[&str], types: Vec<i32>) -> GgufBuilder {
    let (b2c, _) = gpt2_byte_maps();
    let mut tokens = vec!["<|endoftext|>".to_string()];
    for b in 0_u8..=255 {
        tokens.push(b2c.get(&b).unwrap().to_string());
    }
    for t in extra_tokens {
        tokens.push((*t).to_string());
    }

    let mut builder = GgufBuilder::new()
        .meta(
            "tokenizer.ggml.model",
            MetadataValue::String("gpt2".to_string()),
        )
        .meta("tokenizer.ggml.pre", MetadataValue::String(pre.to_string()))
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
                elements: merges
                    .iter()
                    .map(|s| MetadataValue::String(s.to_string()))
                    .collect(),
            },
        );

    if types.is_empty() {
        let normal = (0..tokens.len()).map(|_| MetadataValue::I32(1)).collect();
        builder = builder.meta(
            "tokenizer.ggml.token_type",
            MetadataValue::Array {
                element_type: GgufValueType::I32,
                elements: normal,
            },
        );
    } else {
        builder = builder.meta(
            "tokenizer.ggml.token_type",
            MetadataValue::Array {
                element_type: GgufValueType::I32,
                elements: types.into_iter().map(MetadataValue::I32).collect(),
            },
        );
    }
    builder
}

#[test]
fn bpe_whole_word_ignore_merges() {
    let hello_id = 257_u32;
    let bytes = bpe_builder("llama3", &["hello"], &[], vec![])
        .meta("tokenizer.ggml.bos_token_id", MetadataValue::U32(0))
        .build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let ids = tok.encode("hello", false).unwrap();
    assert_eq!(ids, vec![hello_id]);
    assert_eq!(tok.decode(&ids).unwrap(), "hello");
}

#[test]
fn bpe_byte_fallback_unknown_chars() {
    let (b2c, _) = gpt2_byte_maps();
    let z_piece = b2c.get(&b'z').unwrap().to_string();
    let bytes = bpe_builder("default", &[], &[], vec![]).build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let ids = tok.encode("z", false).unwrap();
    let z_id = tok.config().lookup(&z_piece).unwrap();
    assert_eq!(ids, vec![z_id]);
    assert_eq!(tok.decode(&ids).unwrap(), "z");
}

#[test]
fn bpe_merge_table_applies() {
    let (b2c, _) = gpt2_byte_maps();
    let h_piece = b2c.get(&b'h').unwrap().to_string();
    let e_piece = b2c.get(&b'e').unwrap().to_string();
    let he_token = format!("{h_piece}{e_piece}");
    let merge = format!("{h_piece} {e_piece}");
    let bytes = bpe_builder("default", &[he_token.as_str()], &[merge.as_str()], vec![]).build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let ids = tok.encode("he", false).unwrap();
    let merged_id = tok.config().lookup(&he_token).unwrap();
    assert_eq!(ids, vec![merged_id]);
    assert_ne!(merged_id, tok.config().lookup(&h_piece).unwrap());
    assert_eq!(tok.decode(&ids).unwrap(), "he");
}

#[test]
fn bpe_multibyte_utf8_roundtrip() {
    let bytes = bpe_builder("default", &[], &[], vec![]).build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let text = "caf\u{00e9}";
    let ids = tok.encode(text, false).unwrap();
    assert!(!ids.is_empty());
    assert_eq!(tok.decode(&ids).unwrap(), text);
}

#[test]
fn decode_unknown_control_skipped() {
    let bytes = bpe_builder("llama3", &["hello"], &[], vec![])
        .meta(
            "tokenizer.ggml.token_type",
            MetadataValue::Array {
                element_type: GgufValueType::I32,
                elements: (0..258)
                    .map(|i| {
                        if i == 0 {
                            MetadataValue::I32(3)
                        } else {
                            MetadataValue::I32(1)
                        }
                    })
                    .collect(),
            },
        )
        .build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();
    let hello_id = tok.config().lookup("hello").unwrap();
    let text = tok.decode(&[0, hello_id]).unwrap();
    assert_eq!(text, "hello");
}
