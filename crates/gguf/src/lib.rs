//! Zero-copy GGUF v2/v3 loader used by bloodrust-llama.
//!
//! Files are memory-mapped read-only; tensor payloads are exposed as byte slices
//! aligned per `general.alignment` (default 32 bytes).

mod error;
mod fixture;
mod ggml_type;
mod model;
mod reader;
mod tensor;
mod value;

#[cfg(test)]
mod tests;

pub use error::{GgufError, Result};
pub use fixture::{GgufBuilder, TensorSpec};
pub use ggml_type::{nelements, GgmlType, GGML_MAX_DIMS};
pub use model::{
    compute_stats, GgufFile, GgufFileView, ModelStats, TypeStats, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
};
pub use tensor::TensorInfo;
pub use value::{GgufValueType, MetadataMap, MetadataValue};
