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
        if info.n_dims < 1 || info.n_dims > 2 {
            return Err(EngineError::BadTensorShape {
                name: info.name.clone(),
                detail: format!("expected rank 1 or 2, got {}", info.n_dims),
            });
        }
        let ncols = info.dims[0] as usize;
        let nrows = if info.n_dims == 1 {
            1
        } else {
            info.dims[1] as usize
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
        let ffn_gate = lookup(&format!("{prefix}.ffn_gate.weight"))?;
        let ffn_up = lookup(&format!("{prefix}.ffn_up.weight"))?;
        let ffn_down = lookup(&format!("{prefix}.ffn_down.weight"))?;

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
