use crate::error::{GgufError, Result};
use crate::ggml_type::{nelements, GgmlType, GGML_MAX_DIMS};

/// Tensor descriptor from the GGUF header (data is a zero-copy slice into the mmap).
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: [i64; GGML_MAX_DIMS],
    pub n_dims: u32,
    pub ty: GgmlType,
    /// Offset relative to the start of the tensor data blob.
    pub offset: u64,
    pub nbytes: u64,
    pub n_elements: i64,
}

impl TensorInfo {
    pub fn shape_str(&self) -> String {
        let parts: Vec<String> = self.dims[..self.n_dims as usize]
            .iter()
            .map(|d| d.to_string())
            .collect();
        parts.join("x")
    }

    pub(crate) fn from_parts(
        name: String,
        n_dims: u32,
        dims: [i64; GGML_MAX_DIMS],
        ty: GgmlType,
        offset: u64,
    ) -> Result<Self> {
        if n_dims as usize > GGML_MAX_DIMS {
            return Err(GgufError::TooManyDims {
                name,
                n_dims,
                max: GGML_MAX_DIMS as u32,
            });
        }
        for (i, &d) in dims.iter().enumerate().take(n_dims as usize) {
            if d < 0 {
                return Err(GgufError::NegativeDim {
                    name: name.clone(),
                    dim: i as u32,
                    value: d,
                });
            }
        }
        let n_elements =
            nelements(dims).map_err(|_| GgufError::ElementOverflow { name: name.clone() })?;
        if dims[0] % ty.block_size() != 0 {
            return Err(GgufError::RowNotBlockAligned {
                name: name.clone(),
                ne0: dims[0],
                block_size: ty.block_size(),
            });
        }
        let nbytes = ty
            .nbytes(dims)
            .map_err(|_| GgufError::TensorByteOverflow { name: name.clone() })?;
        Ok(Self {
            name,
            dims,
            n_dims,
            ty,
            offset,
            nbytes,
            n_elements,
        })
    }
}
