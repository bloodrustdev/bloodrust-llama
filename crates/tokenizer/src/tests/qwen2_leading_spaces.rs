use gguf::{GgufBuilder, GgufFile, GgufValueType, MetadataValue};

use crate::byte_encoding::gpt2_byte_maps;
use crate::Tokenizer;

fn qwen2_vocab_with_leading_tokens() -> GgufBuilder {
    let (b2c, _) = gpt2_byte_maps();
    let mut tokens = vec!["<|endoftext|>".to_string()];
    for b in 0_u8..=255 {
        tokens.push(b2c.get(&b).unwrap().to_string());
    }
    while tokens.len() <= 12621 {
        tokens.push(format!("pad{}", tokens.len()));
    }
    let sp = *b2c.get(&b' ').unwrap();
    let a_piece = crate::byte_encoding::byte_to_gpt2_piece(b'a', &b2c);
    tokens[1 + b'a' as usize] = format!("pad_byte_{a_piece}");
    for (id, piece) in [
        (64_u32, a_piece),
        (220, sp.to_string()),
        (256, format!("{sp}{sp}")),
        (293, format!("{sp}b")),
        (6388, format!("{sp}leading")),
        (12621, format!("{sp}spaces")),
    ] {
        tokens[id as usize] = piece;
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
                elements: tokens.into_iter().map(MetadataValue::String).collect(),
            },
        )
        .meta(
            "tokenizer.ggml.merges",
            MetadataValue::Array {
                element_type: GgufValueType::String,
                elements: vec![],
            },
        )
        .meta("tokenizer.ggml.add_bos_token", MetadataValue::Bool(false))
}

#[test]
fn qwen2_leading_spaces_token_ids_match_llama_cpp() {
    let bytes = qwen2_vocab_with_leading_tokens().build();
    let model = GgufFile::from_bytes(&bytes).unwrap();
    let tok = Tokenizer::from_gguf_view(&model).unwrap();

    assert_eq!(
        tok.encode("  leading spaces", false).unwrap(),
        vec![220, 6388, 12621]
    );
    assert_eq!(
        tok.encode("   leading spaces", false).unwrap(),
        vec![256, 6388, 12621]
    );
    assert_eq!(tok.encode("a  b", false).unwrap(), vec![64, 220, 293]);
}
