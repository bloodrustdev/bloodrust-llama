use gguf::{GgufFile, GgufFileView, TensorInfo};

use crate::config::ModelConfig;
use crate::error::{EngineError, Result};

#[derive(Clone, Copy, Debug)]
pub struct WeightMatrix<'a> {
    pub(crate) ty: gguf::GgmlType,
    pub(crate) data: &'a [u8],
    pub(crate) ncols: usize,
    pub(crate) nrows: usize,
}

impl<'a> WeightMatrix<'a> {
    pub fn ggml_type(&self) -> gguf::GgmlType {
        self.ty
    }

    pub fn f32_weights(&self) -> Option<&'a [f32]> {
        if self.ty != gguf::GgmlType::F32 {
            return None;
        }
        Some(crate::matvec::bytes_as_f32(self.data))
    }

    pub(crate) fn from_tensor(info: &TensorInfo, data: &'a [u8]) -> Result<Self> {
        if info.n_dims < 1 || info.n_dims > 3 {
            return Err(EngineError::BadTensorShape {
                name: info.name.clone(),
                detail: format!("expected rank 1, 2 or 3, got {}", info.n_dims),
            });
        }
        if info.n_dims == 3 && !info.name.ends_with("_exps.weight") {
            return Err(EngineError::InvalidConfig(
                "rank-three tensor is not an expert bank",
            ));
        }
        let ncols = info.dims[0] as usize;
        let nrows = if info.n_dims == 1 {
            1
        } else {
            (info.dims[1] as usize)
                .checked_mul(if info.n_dims == 3 {
                    info.dims[2] as usize
                } else {
                    1
                })
                .ok_or(EngineError::InvalidConfig("tensor dimension overflow"))?
        };
        if data.len() != info.nbytes as usize {
            return Err(EngineError::BadTensorShape {
                name: info.name.clone(),
                detail: "byte length mismatch".into(),
            });
        }
        Ok(WeightMatrix {
            ty: info.ty,
            data,
            ncols,
            nrows,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LayerWeights<'a> {
    pub attn_norm: WeightMatrix<'a>,
    pub attn_q: WeightMatrix<'a>,
    pub attn_k: WeightMatrix<'a>,
    pub attn_v: WeightMatrix<'a>,
    pub attn_q_norm: Option<WeightMatrix<'a>>,
    pub attn_k_norm: Option<WeightMatrix<'a>>,
    pub attn_output: WeightMatrix<'a>,
    pub ffn_norm: WeightMatrix<'a>,
    pub router: Option<WeightMatrix<'a>>,
    pub ffn_gate: WeightMatrix<'a>,
    pub ffn_up: WeightMatrix<'a>,
    pub ffn_down: WeightMatrix<'a>,
}

#[derive(Debug)]
pub struct ModelWeights<'a> {
    pub token_embd: WeightMatrix<'a>,
    pub layers: Vec<LayerWeights<'a>>,
    pub output_norm: WeightMatrix<'a>,
    pub output: WeightMatrix<'a>,
    pub tied_embeddings: bool,
}

fn lookup_gguf<'a>(file: &'a GgufFile, name: &str) -> Result<WeightMatrix<'a>> {
    let info = file
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let data = file.tensor_data_info(info)?;
    WeightMatrix::from_tensor(info, data)
}

fn lookup_view<'data>(file: &GgufFileView<'data>, name: &str) -> Result<WeightMatrix<'data>> {
    let info = file
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
    let data = file.tensor_data(info)?;
    WeightMatrix::from_tensor(info, data)
}

impl<'a> ModelWeights<'a> {
    pub fn load(file: &'a GgufFile, config: &ModelConfig) -> Result<Self> {
        load_weights(
            |name| lookup_gguf(file, name),
            config,
            file.tensors.iter().find(|t| t.name == "token_embd.weight"),
        )
    }

    pub fn load_view<'data>(
        file: &GgufFileView<'data>,
        config: &ModelConfig,
    ) -> Result<ModelWeights<'data>> {
        load_weights(
            |name| lookup_view(file, name),
            config,
            file.tensors.iter().find(|t| t.name == "token_embd.weight"),
        )
    }
}

fn load_weights<'data, F>(
    mut lookup: F,
    config: &ModelConfig,
    te_info: Option<&TensorInfo>,
) -> Result<ModelWeights<'data>>
where
    F: FnMut(&str) -> Result<WeightMatrix<'data>>,
{
    let token_embd = lookup("token_embd.weight")?;
    let te_info = te_info.ok_or_else(|| EngineError::MissingTensor("token_embd.weight".into()))?;

    let mut layers = Vec::with_capacity(config.block_count as usize);
    for i in 0..config.block_count {
        let prefix = format!("blk.{i}");
        let attn_norm = lookup(&format!("{prefix}.attn_norm.weight"))?;
        let attn_q = lookup(&format!("{prefix}.attn_q.weight"))?;
        let attn_k = lookup(&format!("{prefix}.attn_k.weight"))?;
        let attn_v = lookup(&format!("{prefix}.attn_v.weight"))?;
        let attn_output = lookup(&format!("{prefix}.attn_output.weight"))?;
        let ffn_norm = lookup(&format!("{prefix}.ffn_norm.weight"))?;
        let moe = matches!(config.arch, crate::Architecture::Qwen3Moe);
        let suffix = if moe { "_exps" } else { "" };
        let ffn_gate = lookup(&format!("{prefix}.ffn_gate{suffix}.weight"))?;
        let ffn_up = lookup(&format!("{prefix}.ffn_up{suffix}.weight"))?;
        let ffn_down = lookup(&format!("{prefix}.ffn_down{suffix}.weight"))?;
        let router = if moe {
            Some(lookup(&format!("{prefix}.ffn_gate_inp.weight"))?)
        } else {
            None
        };
        if let Some(router) = router {
            let n = config.expert_count;
            if router.nrows != n
                || router.ncols != config.embedding_length
                || ffn_gate.nrows != n * config.feed_forward_length
                || ffn_gate.ncols != config.embedding_length
                || ffn_up.nrows != ffn_gate.nrows
                || ffn_up.ncols != ffn_gate.ncols
                || ffn_down.nrows != n * config.embedding_length
                || ffn_down.ncols != config.feed_forward_length
            {
                return Err(EngineError::InvalidConfig("MoE tensor dimension mismatch"));
            }
        }

        let attn_q_norm = if config.qk_norm {
            let name = format!("{prefix}.attn_q_norm.weight");
            match lookup(&name) {
                Ok(w) => Some(w),
                Err(EngineError::MissingTensor(_)) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let attn_k_norm = if config.qk_norm {
            let name = format!("{prefix}.attn_k_norm.weight");
            match lookup(&name) {
                Ok(w) => Some(w),
                Err(EngineError::MissingTensor(_)) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };

        layers.push(LayerWeights {
            attn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_q_norm,
            attn_k_norm,
            attn_output,
            ffn_norm,
            router,
            ffn_gate,
            ffn_up,
            ffn_down,
        });
    }

    let output_norm = lookup("output_norm.weight")?;
    let (tied, output) = match lookup("output.weight") {
        Ok(w) => (false, w),
        Err(EngineError::MissingTensor(_)) => {
            let data = token_embd.data;
            (true, WeightMatrix::from_tensor(te_info, data)?)
        }
        Err(e) => return Err(e),
    };

    Ok(ModelWeights {
        token_embd,
        layers,
        output_norm,
        output,
        tied_embeddings: tied,
    })
}

impl<'a> WeightMatrix<'a> {
    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn expert(&self, index: usize, count: usize) -> Result<Self> {
        if count == 0 || index >= count || self.nrows % count != 0 || self.data.len() % count != 0 {
            return Err(EngineError::InvalidConfig("invalid expert tensor slice"));
        }
        let bytes = self.data.len() / count;
        Ok(Self {
            ty: self.ty,
            data: &self.data[index * bytes..(index + 1) * bytes],
            ncols: self.ncols,
            nrows: self.nrows / count,
        })
    }
}

#[cfg(test)]
mod expert_tests {
    use super::*;
    #[test]
    fn expert_views_keep_row_and_byte_boundaries() {
        let data = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let bank = WeightMatrix {
            ty: gguf::GgmlType::F32,
            data: &data,
            ncols: 1,
            nrows: 4,
        };
        let first = bank.expert(0, 2).unwrap();
        let second = bank.expert(1, 2).unwrap();
        assert_eq!(first.data, &data[..8]);
        assert_eq!(second.data, &data[8..]);
        assert_eq!(first.nrows, 2);
        assert_eq!(second.ncols, 1);
        assert!(bank.expert(2, 2).is_err());
        assert!(bank.expert(0, 0).is_err());
        assert!(bank.expert(0, 3).is_err());
    }
}
