use gguf::{GgufError, MetadataMap, MetadataValue};

use crate::error::{EngineError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen3,
    Qwen3Moe,
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: Architecture,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub block_count: u32,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub value_head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub context_length: usize,
    pub vocab_size: usize,
    pub neox_rope: bool,
    pub qk_norm: bool,
    pub eos_token_id: Option<u32>,
    pub bos_token_id: Option<u32>,
}

impl ModelConfig {
    pub fn from_metadata(md: &MetadataMap) -> Result<Self> {
        let arch_str = md
            .architecture()
            .ok_or(EngineError::InvalidConfig("missing general.architecture"))?;
        let arch = match arch_str {
            "llama" => Architecture::Llama,
            "qwen3" => Architecture::Qwen3,
            "qwen3moe" => Architecture::Qwen3Moe,
            other => return Err(EngineError::UnsupportedArch(other.to_string())),
        };
        let prefix = arch_str;
        let block_count = md_get_u32(md, &format!("{prefix}.block_count"))?;
        let embedding_length = md_get_usize(md, &format!("{prefix}.embedding_length"))?;
        let expert_count = optional_usize(md, &format!("{prefix}.expert_count")).unwrap_or(0);
        let expert_used_count =
            optional_usize(md, &format!("{prefix}.expert_used_count")).unwrap_or(0);
        if matches!(arch, Architecture::Qwen3Moe)
            && (expert_count == 0 || expert_used_count == 0 || expert_used_count > expert_count)
        {
            return Err(EngineError::InvalidConfig("invalid MoE expert counts"));
        }
        let feed_forward_length = if matches!(arch, Architecture::Qwen3Moe) {
            md_get_usize(md, &format!("{prefix}.expert_feed_forward_length"))?
        } else {
            md_get_usize(md, &format!("{prefix}.feed_forward_length"))?
        };
        let head_count = md_get_usize(md, &format!("{prefix}.attention.head_count"))?;
        let head_count_kv = md_get_usize(md, &format!("{prefix}.attention.head_count_kv"))?;
        if head_count == 0 {
            return Err(EngineError::InvalidConfig("head_count is zero"));
        }
        let head_dim = match optional_usize(md, &format!("{prefix}.attention.key_length")) {
            Some(d) => d,
            None => {
                if embedding_length % head_count != 0 {
                    return Err(EngineError::InvalidConfig(
                        "head_count vs embedding_length (missing key_length)",
                    ));
                }
                embedding_length / head_count
            }
        };
        let value_head_dim =
            optional_usize(md, &format!("{prefix}.attention.value_length")).unwrap_or(head_dim);
        let rms_norm_eps = md_get_f32(md, &format!("{prefix}.attention.layer_norm_rms_epsilon"))?;
        let rope_freq_base = md_get_f32(md, &format!("{prefix}.rope.freq_base"))?;
        let context_length = md
            .context_length()
            .map(|v| v as usize)
            .unwrap_or(2048)
            .max(1);
        let vocab_size = md
            .vocab_size()
            .map(|v| v as usize)
            .unwrap_or(embedding_length);
        let neox_rope = matches!(arch, Architecture::Qwen3 | Architecture::Qwen3Moe);
        let qk_norm = matches!(arch, Architecture::Qwen3 | Architecture::Qwen3Moe);
        let eos_token_id = md
            .get("tokenizer.ggml.eos_token_id")
            .and_then(metadata_as_u32);
        let bos_token_id = md
            .get("tokenizer.ggml.bos_token_id")
            .and_then(metadata_as_u32);
        Ok(Self {
            arch,
            expert_count,
            expert_used_count,
            block_count,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            value_head_dim,
            rms_norm_eps,
            rope_freq_base,
            context_length,
            vocab_size,
            neox_rope,
            qk_norm,
            eos_token_id,
            bos_token_id,
        })
    }
}

fn md_get_u32(md: &MetadataMap, key: &str) -> Result<u32> {
    md.get_u32(key).map_err(EngineError::Gguf)
}

fn md_get_usize(md: &MetadataMap, key: &str) -> Result<usize> {
    let v = md_get_u32(md, key)?;
    usize::try_from(v).map_err(|_| EngineError::InvalidConfig("metadata value too large"))
}

fn optional_usize(md: &MetadataMap, key: &str) -> Option<usize> {
    md.get_u32(key).ok().and_then(|v| usize::try_from(v).ok())
}

fn md_get_f32(md: &MetadataMap, key: &str) -> Result<f32> {
    let v = md
        .get(key)
        .ok_or_else(|| EngineError::Gguf(GgufError::KeyNotFound(key.to_string())))?;
    match v {
        MetadataValue::F32(x) => Ok(*x),
        MetadataValue::F64(x) => Ok(*x as f32),
        _ => Err(EngineError::Gguf(GgufError::TypeMismatch {
            key: key.to_string(),
            expected: gguf::GgufValueType::F32,
            actual: v.value_type(),
        })),
    }
}

fn metadata_as_u32(v: &MetadataValue) -> Option<u32> {
    match v {
        MetadataValue::U32(x) => Some(*x),
        MetadataValue::I32(x) if *x >= 0 => Some(*x as u32),
        _ => None,
    }
}

#[cfg(test)]
mod moe_tests {
    use super::*;
    #[test]
    fn moe_uses_expert_width_and_validates_active_count() {
        let bytes = crate::fixtures::qwen3_f32_fixture();
        let view = gguf::GgufFileView::parse(&bytes).unwrap();
        let mut md = MetadataMap::new();
        for (key, value) in view.metadata.iter() {
            md.insert(key.replace("qwen3.", "qwen3moe."), value.clone());
        }
        md.insert(
            "general.architecture".into(),
            MetadataValue::String("qwen3moe".into()),
        );
        md.insert("qwen3moe.expert_count".into(), MetadataValue::U32(128));
        md.insert("qwen3moe.expert_used_count".into(), MetadataValue::U32(8));
        md.insert(
            "qwen3moe.expert_feed_forward_length".into(),
            MetadataValue::U32(768),
        );
        let cfg = ModelConfig::from_metadata(&md).unwrap();
        assert_eq!(cfg.arch, Architecture::Qwen3Moe);
        assert_eq!(cfg.feed_forward_length, 768);
        assert!(cfg.neox_rope && cfg.qk_norm);
        md.insert("qwen3moe.expert_used_count".into(), MetadataValue::U32(129));
        assert!(ModelConfig::from_metadata(&md).is_err());
    }
}
