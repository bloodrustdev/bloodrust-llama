use thiserror::Error;

use crate::ggml_type::GgmlType;
use crate::value::GgufValueType;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("failed to open GGUF file: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid magic (expected GGUF)")]
    BadMagic,

    #[error("unsupported GGUF version {version} (supported: 2 and 3)")]
    UnsupportedVersion { version: u32 },

    #[error("endianness mismatch (GGUF version looks byte-swapped)")]
    EndiannessMismatch,

    #[error("truncated input while reading {context}")]
    Truncated { context: &'static str },

    #[error("invalid offset {offset} while reading {context}")]
    InvalidOffset {
        context: &'static str,
        offset: usize,
    },

    #[error("string length {length} exceeds file bounds")]
    StringTooLong { length: u64 },

    #[error("invalid UTF-8 in string")]
    InvalidUtf8,

    #[error("key must not be empty")]
    EmptyKey,

    #[error("key or tensor name must not contain NUL bytes")]
    NulInName,

    #[error("duplicate metadata key `{0}`")]
    DuplicateKey(String),

    #[error("duplicate tensor name `{0}`")]
    DuplicateTensor(String),

    #[error("unknown GGUF value type {0}")]
    UnknownValueType(u32),

    #[error("array element count {count} is too large")]
    ArrayTooLarge { count: u64 },

    #[error("invalid `general.alignment` value {0} (must be a power of two)")]
    BadAlignment(u32),

    #[error("metadata key `general.alignment` must be UINT32")]
    AlignmentWrongType,

    #[error("tensor `{name}` has too many dimensions ({n_dims} > {max})")]
    TooManyDims { name: String, n_dims: u32, max: u32 },

    #[error("tensor `{name}` dimension {dim} is negative ({value})")]
    NegativeDim { name: String, dim: u32, value: i64 },

    #[error("tensor `{name}` element count overflows")]
    ElementOverflow { name: String },

    #[error("unsupported or removed GGML type {raw}")]
    UnsupportedGgmlType { raw: i32 },

    #[error("tensor `{name}` row size {ne0} is not divisible by block size {block_size}")]
    RowNotBlockAligned {
        name: String,
        ne0: i64,
        block_size: i64,
    },

    #[error("tensor `{name}` byte size overflows")]
    TensorByteOverflow { name: String },

    #[error("tensor `{name}` offset {offset} does not match expected {expected}")]
    TensorOffsetMismatch {
        name: String,
        offset: u64,
        expected: u64,
    },

    #[error(
        "tensor `{name}` data extends past end of file (need {need} bytes at offset {offset})"
    )]
    TensorOutOfBounds {
        name: String,
        offset: u64,
        need: u64,
    },

    #[error("tensor data section size overflows")]
    DataSectionOverflow,

    #[error("file size {file_len} is smaller than tensor data section (need {need})")]
    FileTooSmall { file_len: u64, need: u64 },

    #[error("metadata lookup: key not found `{0}`")]
    KeyNotFound(String),

    #[error("metadata `{key}` has type {actual:?}, expected {expected:?}")]
    TypeMismatch {
        key: String,
        expected: GgufValueType,
        actual: GgufValueType,
    },

    #[error("tensor `{name}` has type {ty:?}")]
    TensorType { name: String, ty: GgmlType },
}

pub type Result<T> = std::result::Result<T, GgufError>;
