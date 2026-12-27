use std::path::Path;

use gguf::GgufFile;

use crate::config::ModelConfig;
use crate::error::Result;
use crate::forward::{EngineOptions, InferenceEngine};
use crate::weights::ModelWeights;

pub struct Model {
    pub gguf: GgufFile,
    pub config: ModelConfig,
}

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        let config = ModelConfig::from_metadata(&gguf.metadata)?;
        Ok(Self { gguf, config })
    }

    pub fn weights(&self) -> Result<ModelWeights<'_>> {
        ModelWeights::load(&self.gguf, &self.config)
    }

    pub fn engine(&self, opts: EngineOptions) -> Result<InferenceEngine<'_>> {
        let weights = self.weights()?;
        Ok(InferenceEngine::new(self.config.clone(), weights, opts))
    }
}
