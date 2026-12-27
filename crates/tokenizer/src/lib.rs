//! GGUF-backed BPE and SentencePiece tokenizers for bloodrust-llama.
//!
//! Vocabulary and merge tables are read from GGUF metadata via the zero-copy
//! `gguf` loader. Encoding and decoding follow the same rules as llama.cpp.

mod bpe;
mod byte_encoding;
mod error;
mod spm;
mod vocab;

#[cfg(test)]
mod tests;

pub use error::{Result, TokenizerError};
pub use vocab::{TokenData, TokenizerConfig, TokenizerKind};

use byte_encoding::{decode_gpt2_bytes, parse_byte_hex_token, unescape_whitespace, ESCAPE_SPACE};
use gguf::{GgufFile, GgufFileView, MetadataMap};
use vocab::TokenType;

/// Loaded tokenizer backed by GGUF tokenizer metadata.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    config: TokenizerConfig,
}

impl Tokenizer {
    /// Build a tokenizer from an opened GGUF file.
    pub fn from_gguf(model: &GgufFile) -> Result<Self> {
        Self::from_metadata(&model.metadata)
    }

    /// Build a tokenizer from a parsed in-memory GGUF view (unit tests).
    pub fn from_gguf_view(view: &GgufFileView<'_>) -> Result<Self> {
        Self::from_metadata(&view.metadata)
    }

    /// Build a tokenizer from a metadata map.
    pub fn from_metadata(metadata: &MetadataMap) -> Result<Self> {
        Ok(Self {
            config: TokenizerConfig::from_metadata(metadata)?,
        })
    }

    pub fn config(&self) -> &TokenizerConfig {
        &self.config
    }

    /// Tokenize `text`, optionally prepending the BOS token when `add_bos` is true and the model defines one.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        let mut ids = match &self.config.kind {
            TokenizerKind::Spm => {
                spm::encode_spm(&self.config, text, self.config.add_space_prefix)?
            }
            TokenizerKind::Bpe(_) => bpe::encode_bpe(&self.config, text)?,
        };
        if add_bos {
            if let Some(bos) = self.config.bos_id {
                ids.insert(0, bos);
            }
        }
        Ok(ids)
    }

    /// Decode token ids to UTF-8 text (control tokens are omitted).
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut out = Vec::new();
        let mut strip_leading_space = self.config.add_space_prefix;
        for &id in ids {
            let Some(entry) = self.config.tokens.get(id as usize) else {
                return Err(TokenizerError::InvalidTokenId(id));
            };
            match entry.ty {
                TokenType::Control | TokenType::Unknown => continue,
                TokenType::Byte => {
                    let byte = byte_piece_to_byte(
                        &entry.text,
                        &self.config.kind,
                        &self.config.gpt2_char_to_byte,
                    )?;
                    out.push(byte);
                    strip_leading_space = false;
                }
                TokenType::Normal | TokenType::UserDefined => {
                    let mut piece = entry.text.clone();
                    match &self.config.kind {
                        TokenizerKind::Spm => {
                            if strip_leading_space && piece.starts_with(ESCAPE_SPACE) {
                                piece = piece.trim_start_matches(ESCAPE_SPACE).to_string();
                            }
                            unescape_whitespace(&mut piece);
                            out.extend_from_slice(piece.as_bytes());
                        }
                        TokenizerKind::Bpe(bpe) => {
                            if bpe.escape_whitespaces {
                                unescape_whitespace(&mut piece);
                                out.extend_from_slice(piece.as_bytes());
                            } else {
                                out.extend(decode_gpt2_bytes(
                                    &piece,
                                    &self.config.gpt2_char_to_byte,
                                ));
                            }
                        }
                    }
                    strip_leading_space = false;
                }
                TokenType::Unused => {}
            }
        }
        String::from_utf8(out)
            .map_err(|_| TokenizerError::Metadata("decoded bytes are not valid UTF-8"))
    }
}

fn byte_piece_to_byte(
    text: &str,
    kind: &TokenizerKind,
    gpt2_char_to_byte: &std::collections::HashMap<char, u8>,
) -> Result<u8> {
    if let Some(b) = parse_byte_hex_token(text) {
        return Ok(b);
    }
    if let TokenizerKind::Bpe(bpe) = kind {
        if bpe.byte_encode {
            if let Some(ch) = text.chars().next() {
                if let Some(&b) = gpt2_char_to_byte.get(&ch) {
                    return Ok(b);
                }
            }
        }
    }
    text.as_bytes()
        .first()
        .copied()
        .ok_or(TokenizerError::Metadata("empty byte piece"))
}
