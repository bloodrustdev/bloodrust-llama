use std::collections::HashMap;

use gguf::{GgufValueType, MetadataMap, MetadataValue};

use crate::byte_encoding::{byte_hex_token, gpt2_byte_maps};
use crate::error::{Result, TokenizerError};

/// Matches `llama.cpp` `LLAMA_TOKEN_TYPE_*` values in GGUF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum TokenType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl TokenType {
    fn from_raw(raw: i32) -> Self {
        match raw {
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => TokenType::Normal,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TokenData {
    pub text: String,
    pub score: f32,
    pub ty: TokenType,
}

#[derive(Clone, Debug)]
pub enum TokenizerKind {
    Spm,
    Bpe(BpeOptions),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BpePretokenizer {
    Gpt2,
    Qwen2,
    NewlineEscaped,
}

#[derive(Clone, Debug)]
pub struct BpeOptions {
    pub merge_ranks: HashMap<(String, String), usize>,
    pub ignore_merges: bool,
    pub byte_encode: bool,
    pub escape_whitespaces: bool,
    pub pretokenizer: BpePretokenizer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaspacePrependScheme {
    Never,
    First,
    Always,
}

#[derive(Clone, Debug)]
pub struct TokenizerConfig {
    pub kind: TokenizerKind,
    pub tokens: Vec<TokenData>,
    pub text_to_id: HashMap<String, u32>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub add_space_prefix: bool,
    pub metaspace_prepend: MetaspacePrependScheme,
    pub byte_to_gpt2: HashMap<u8, char>,
    pub gpt2_char_to_byte: HashMap<char, u8>,
}

impl TokenizerConfig {
    pub fn from_metadata(metadata: &MetadataMap) -> Result<Self> {
        let model = metadata
            .get_str("tokenizer.ggml.model")
            .map_err(|_| TokenizerError::Metadata("missing tokenizer.ggml.model"))?
            .to_string();

        let tokens = read_string_array(metadata, "tokenizer.ggml.tokens")?;
        let n = tokens.len();
        if n == 0 {
            return Err(TokenizerError::Metadata("empty tokenizer.ggml.tokens"));
        }

        let scores = read_f32_array(metadata, "tokenizer.ggml.scores");
        let token_types = read_i32_array(metadata, "tokenizer.ggml.token_type");

        let mut entries = Vec::with_capacity(n);
        let mut text_to_id = HashMap::with_capacity(n);
        for (i, text) in tokens.into_iter().enumerate() {
            let score = scores
                .as_ref()
                .and_then(|s| s.get(i))
                .copied()
                .unwrap_or(0.0);
            let ty = token_types
                .as_ref()
                .and_then(|t| t.get(i))
                .map(|&v| TokenType::from_raw(v))
                .unwrap_or(TokenType::Normal);
            text_to_id.insert(text.clone(), i as u32);
            entries.push(TokenData { text, score, ty });
        }

        let pre = metadata
            .get("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let (kind, mut bos_id, mut eos_id) = match model.as_str() {
            "llama" => (TokenizerKind::Spm, Some(1_u32), Some(2_u32)),
            "gpt2" | "qwen2" | "gemma4" | "whitespace" | "hybriddna" => {
                let merges =
                    read_string_array(metadata, "tokenizer.ggml.merges").unwrap_or_default();
                let merge_ranks = parse_merges(&merges);
                let mut bpe = bpe_options_for_pre(pre, merge_ranks);
                if model == "gemma4" {
                    bpe.escape_whitespaces = true;
                    bpe.byte_encode = false;
                }
                (TokenizerKind::Bpe(bpe), Some(11), Some(11))
            }
            other => return Err(TokenizerError::UnsupportedModel(other.to_string())),
        };

        bos_id = optional_u32(metadata, "tokenizer.ggml.bos_token_id").or(bos_id);
        eos_id = optional_u32(metadata, "tokenizer.ggml.eos_token_id").or(eos_id);
        let default_add_bos = matches!(kind, TokenizerKind::Spm);
        let add_bos = optional_bool(metadata, "tokenizer.ggml.add_bos_token", default_add_bos);
        let add_eos = optional_bool(metadata, "tokenizer.ggml.add_eos_token", false);

        let default_space_prefix = matches!(kind, TokenizerKind::Spm);
        let add_space_prefix = optional_bool(
            metadata,
            "tokenizer.ggml.add_space_prefix",
            optional_bool(metadata, "tokenizer.ggml.add_prefix", default_space_prefix),
        );

        let metaspace_prepend = metadata
            .get_str("tokenizer.ggml.metaspace_prepend_scheme")
            .ok()
            .map(|s| match s {
                "never" => MetaspacePrependScheme::Never,
                "first" => MetaspacePrependScheme::First,
                "always" => MetaspacePrependScheme::Always,
                _ => MetaspacePrependScheme::First,
            })
            .unwrap_or(MetaspacePrependScheme::First);

        let (byte_to_gpt2, gpt2_char_to_byte) = gpt2_byte_maps();

        Ok(Self {
            kind,
            tokens: entries,
            text_to_id,
            bos_id,
            eos_id,
            add_bos,
            add_eos,
            add_space_prefix,
            metaspace_prepend,
            byte_to_gpt2,
            gpt2_char_to_byte,
        })
    }

    pub fn id_to_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|t| t.text.as_str())
    }

    pub fn lookup(&self, text: &str) -> Option<u32> {
        self.text_to_id.get(text).copied()
    }

    pub fn byte_to_token(&self, byte: u8) -> Option<u32> {
        match &self.kind {
            TokenizerKind::Spm => self
                .lookup(&byte_hex_token(byte))
                .or_else(|| self.lookup(&String::from(byte as char))),
            TokenizerKind::Bpe(bpe) => {
                if bpe.byte_encode {
                    let piece = self
                        .byte_to_gpt2
                        .get(&byte)
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| byte_hex_token(byte));
                    self.lookup(&piece)
                } else {
                    self.lookup(&byte_hex_token(byte))
                }
            }
        }
    }
}

fn bpe_options_for_pre(pre: &str, merge_ranks: HashMap<(String, String), usize>) -> BpeOptions {
    let (ignore_merges, byte_encode, escape_whitespaces, pretokenizer) = match pre {
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
        | "jina-v5-nano" | "lfm2" => (true, true, false, BpePretokenizer::Gpt2),
        "qwen2" => (false, true, false, BpePretokenizer::Qwen2),
        "gemma4" | "mmbert" | "sarvam-moe" | "domyn-small" => {
            (false, false, true, BpePretokenizer::NewlineEscaped)
        }
        "whitespace" | "soprano" => (false, false, false, BpePretokenizer::Gpt2),
        "minicpm5" => (true, true, false, BpePretokenizer::Gpt2),
        _ => (false, true, false, BpePretokenizer::Gpt2),
    };
    BpeOptions {
        merge_ranks,
        ignore_merges,
        byte_encode,
        escape_whitespaces,
        pretokenizer,
    }
}

fn parse_merges(merges: &[String]) -> HashMap<(String, String), usize> {
    let mut ranks = HashMap::new();
    for (rank, line) in merges.iter().enumerate() {
        if let Some((left, right)) = line.split_once(' ') {
            ranks.insert((left.to_string(), right.to_string()), rank);
        }
    }
    ranks
}

fn read_string_array(metadata: &MetadataMap, key: &str) -> Result<Vec<String>> {
    let value = metadata
        .get(key)
        .ok_or(TokenizerError::Metadata("missing tokenizer array"))?;
    let (el_ty, elements) = value
        .as_array()
        .ok_or(TokenizerError::Metadata("expected string array"))?;
    if *el_ty != GgufValueType::String {
        return Err(TokenizerError::Metadata("expected string array"));
    }
    let mut out = Vec::with_capacity(elements.len());
    for el in elements {
        let s = el
            .as_str()
            .ok_or(TokenizerError::Metadata("expected string"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn read_f32_array(metadata: &MetadataMap, key: &str) -> Option<Vec<f32>> {
    let value = metadata.get(key)?;
    let (el_ty, elements) = value.as_array()?;
    if *el_ty != GgufValueType::F32 {
        return None;
    }
    Some(
        elements
            .iter()
            .filter_map(|v| match v {
                MetadataValue::F32(f) => Some(*f),
                _ => None,
            })
            .collect(),
    )
}

fn read_i32_array(metadata: &MetadataMap, key: &str) -> Option<Vec<i32>> {
    let value = metadata.get(key)?;
    let (el_ty, elements) = value.as_array()?;
    if *el_ty != GgufValueType::I32 {
        return None;
    }
    Some(
        elements
            .iter()
            .filter_map(|v| match v {
                MetadataValue::I32(n) => Some(*n),
                _ => None,
            })
            .collect(),
    )
}

fn optional_u32(metadata: &MetadataMap, key: &str) -> Option<u32> {
    metadata.get(key).and_then(|v| v.as_u32())
}

fn optional_bool(metadata: &MetadataMap, key: &str, default: bool) -> bool {
    metadata
        .get(key)
        .and_then(|v| match v {
            MetadataValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(default)
}
