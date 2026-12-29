//! Llama and Qwen3 inference engine: forward pass, KV cache, and sampling.

#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;

mod config;
mod error;
mod forward;
mod generate;
mod matvec;
mod matvec_tile;
mod model;
mod sampler;
mod scratch;
mod thread_pool;
mod weights;

pub use config::{Architecture, ModelConfig};
pub use error::{EngineError, Result};
pub use forward::{EngineOptions, InferenceEngine};
pub use generate::{default_engine_options, GenerateConfig, GenerationOutcome, GenerationStats};
pub use model::Model;
pub use sampler::{Sampler, SamplerConfig};
pub use weights::{LayerWeights, ModelWeights, WeightMatrix};

#[cfg(test)]
mod tests;

#[cfg(target_os = "macos")]
mod metal;
