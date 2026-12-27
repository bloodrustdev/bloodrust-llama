use thiserror::Error;

use gguf::GgufError;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("GGUF loader: {0}")]
    Gguf(#[from] GgufError),

    #[error("unsupported tokenizer model `{0}`")]
    UnsupportedModel(String),

    #[error("tokenizer metadata: {0}")]
    Metadata(&'static str),

    #[error("invalid token id {0}")]
    InvalidTokenId(u32),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;
