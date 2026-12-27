//! GGML tensor element types mirrored from llama.cpp `enum ggml_type`.

use crate::error::{GgufError, Result};

/// Maximum tensor rank used by GGUF / GGML.
pub const GGML_MAX_DIMS: usize = 4;

/// Block size and per-block byte size for each supported GGML quantization type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8E4m3 = 43,
}

#[derive(Clone, Copy, Debug)]
struct TypeTraits {
    name: &'static str,
    block_size: i64,
    type_size: usize,
}

impl GgmlType {
    pub fn try_from_raw(raw: i32) -> Result<Self> {
        let ty = match raw {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2_K,
            11 => GgmlType::Q3_K,
            12 => GgmlType::Q4_K,
            13 => GgmlType::Q5_K,
            14 => GgmlType::Q6_K,
            15 => GgmlType::Q8_K,
            16 => GgmlType::Iq2Xxs,
            17 => GgmlType::Iq2Xs,
            18 => GgmlType::Iq3Xxs,
            19 => GgmlType::Iq1S,
            20 => GgmlType::Iq4Nl,
            21 => GgmlType::Iq3S,
            22 => GgmlType::Iq2S,
            23 => GgmlType::Iq4Xs,
            24 => GgmlType::I8,
            25 => GgmlType::I16,
            26 => GgmlType::I32,
            27 => GgmlType::I64,
            28 => GgmlType::F64,
            29 => GgmlType::Iq1M,
            30 => GgmlType::Bf16,
            34 => GgmlType::Tq1_0,
            35 => GgmlType::Tq2_0,
            39 => GgmlType::Mxfp4,
            40 => GgmlType::Nvfp4,
            41 => GgmlType::Q1_0,
            42 => GgmlType::Q2_0,
            43 => GgmlType::F8E4m3,
            _ => {
                return Err(GgufError::UnsupportedGgmlType { raw });
            }
        };
        let t = ty.traits();
        if t.block_size == 0 || t.type_size == 0 {
            return Err(GgufError::UnsupportedGgmlType { raw });
        }
        Ok(ty)
    }

    pub fn name(self) -> &'static str {
        self.traits().name
    }

    pub fn block_size(self) -> i64 {
        self.traits().block_size
    }

    pub fn type_size(self) -> usize {
        self.traits().type_size
    }

    pub fn is_quantized(self) -> bool {
        matches!(
            self,
            GgmlType::Q4_0
                | GgmlType::Q4_1
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q8_0
                | GgmlType::Q8_1
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::Q8_K
                | GgmlType::Iq2Xxs
                | GgmlType::Iq2Xs
                | GgmlType::Iq3Xxs
                | GgmlType::Iq1S
                | GgmlType::Iq4Nl
                | GgmlType::Iq3S
                | GgmlType::Iq2S
                | GgmlType::Iq4Xs
                | GgmlType::Iq1M
                | GgmlType::Tq1_0
                | GgmlType::Tq2_0
                | GgmlType::Mxfp4
                | GgmlType::Nvfp4
                | GgmlType::Q1_0
                | GgmlType::Q2_0
        )
    }

    fn traits(self) -> TypeTraits {
        // Sizes mirror ggml-common.h static_asserts in llama.cpp (ggml_half = 2 bytes).
        match self {
            GgmlType::I8 => TypeTraits {
                name: "i8",
                block_size: 1,
                type_size: 1,
            },
            GgmlType::I16 => TypeTraits {
                name: "i16",
                block_size: 1,
                type_size: 2,
            },
            GgmlType::I32 => TypeTraits {
                name: "i32",
                block_size: 1,
                type_size: 4,
            },
            GgmlType::I64 => TypeTraits {
                name: "i64",
                block_size: 1,
                type_size: 8,
            },
            GgmlType::F32 => TypeTraits {
                name: "f32",
                block_size: 1,
                type_size: 4,
            },
            GgmlType::F64 => TypeTraits {
                name: "f64",
                block_size: 1,
                type_size: 8,
            },
            GgmlType::F16 => TypeTraits {
                name: "f16",
                block_size: 1,
                type_size: 2,
            },
            GgmlType::Bf16 => TypeTraits {
                name: "bf16",
                block_size: 1,
                type_size: 2,
            },
            GgmlType::F8E4m3 => TypeTraits {
                name: "f8_e4m3",
                block_size: 1,
                type_size: 1,
            },
            GgmlType::Q1_0 => TypeTraits {
                name: "q1_0",
                block_size: 128,
                type_size: 18,
            },
            GgmlType::Q2_0 => TypeTraits {
                name: "q2_0",
                block_size: 64,
                type_size: 18,
            },
            GgmlType::Q4_0 => TypeTraits {
                name: "q4_0",
                block_size: 32,
                type_size: 18,
            },
            GgmlType::Q4_1 => TypeTraits {
                name: "q4_1",
                block_size: 32,
                type_size: 20,
            },
            GgmlType::Mxfp4 => TypeTraits {
                name: "mxfp4",
                block_size: 32,
                type_size: 17,
            },
            GgmlType::Nvfp4 => TypeTraits {
                name: "nvfp4",
                block_size: 64,
                type_size: 36,
            },
            GgmlType::Q5_0 => TypeTraits {
                name: "q5_0",
                block_size: 32,
                type_size: 22,
            },
            GgmlType::Q5_1 => TypeTraits {
                name: "q5_1",
                block_size: 32,
                type_size: 24,
            },
            GgmlType::Q8_0 => TypeTraits {
                name: "q8_0",
                block_size: 32,
                type_size: 34,
            },
            GgmlType::Q8_1 => TypeTraits {
                name: "q8_1",
                block_size: 32,
                type_size: 36,
            },
            GgmlType::Q2_K => TypeTraits {
                name: "q2_K",
                block_size: 256,
                type_size: 84,
            },
            GgmlType::Q3_K => TypeTraits {
                name: "q3_K",
                block_size: 256,
                type_size: 110,
            },
            GgmlType::Q4_K => TypeTraits {
                name: "q4_K",
                block_size: 256,
                type_size: 144,
            },
            GgmlType::Q5_K => TypeTraits {
                name: "q5_K",
                block_size: 256,
                type_size: 176,
            },
            GgmlType::Q6_K => TypeTraits {
                name: "q6_K",
                block_size: 256,
                type_size: 210,
            },
            GgmlType::Q8_K => TypeTraits {
                name: "q8_K",
                block_size: 256,
                type_size: 292,
            },
            GgmlType::Iq2Xxs => TypeTraits {
                name: "iq2_xxs",
                block_size: 256,
                type_size: 66,
            },
            GgmlType::Iq2Xs => TypeTraits {
                name: "iq2_xs",
                block_size: 256,
                type_size: 74,
            },
            GgmlType::Iq2S => TypeTraits {
                name: "iq2_s",
                block_size: 256,
                type_size: 82,
            },
            GgmlType::Iq3Xxs => TypeTraits {
                name: "iq3_xxs",
                block_size: 256,
                type_size: 98,
            },
            GgmlType::Iq3S => TypeTraits {
                name: "iq3_s",
                block_size: 256,
                type_size: 110,
            },
            GgmlType::Iq1S => TypeTraits {
                name: "iq1_s",
                block_size: 256,
                type_size: 50,
            },
            GgmlType::Iq1M => TypeTraits {
                name: "iq1_m",
                block_size: 256,
                type_size: 56,
            },
            GgmlType::Iq4Nl => TypeTraits {
                name: "iq4_nl",
                block_size: 32,
                type_size: 18,
            },
            GgmlType::Iq4Xs => TypeTraits {
                name: "iq4_xs",
                block_size: 256,
                type_size: 136,
            },
            GgmlType::Tq1_0 => TypeTraits {
                name: "tq1_0",
                block_size: 256,
                type_size: 54,
            },
            GgmlType::Tq2_0 => TypeTraits {
                name: "tq2_0",
                block_size: 256,
                type_size: 66,
            },
        }
    }

    /// Byte size of tensor data for the given shape (product of `ne` must fit in `i64`).
    pub fn nbytes(self, ne: [i64; GGML_MAX_DIMS]) -> Result<u64> {
        let elements = nelements(ne)?;
        let block = self.block_size();
        let type_size = self.type_size();
        if block == 0 {
            return Err(GgufError::UnsupportedGgmlType { raw: self as i32 });
        }
        if ne[0] % block != 0 {
            return Err(GgufError::RowNotBlockAligned {
                name: String::new(),
                ne0: ne[0],
                block_size: block,
            });
        }
        let blocks = elements
            .checked_div(block)
            .ok_or(GgufError::TensorByteOverflow {
                name: String::new(),
            })?;
        let nbytes =
            (blocks as u64)
                .checked_mul(type_size as u64)
                .ok_or(GgufError::TensorByteOverflow {
                    name: String::new(),
                })?;
        Ok(nbytes)
    }
}

/// Total element count for a GGML tensor shape (dims stored in GGUF order).
pub fn nelements(ne: [i64; GGML_MAX_DIMS]) -> Result<i64> {
    let mut count = 1_i64;
    for &n in &ne {
        if n < 0 {
            return Err(GgufError::NegativeDim {
                name: String::new(),
                dim: 0,
                value: n,
            });
        }
        count = count.checked_mul(n).ok_or(GgufError::ElementOverflow {
            name: String::new(),
        })?;
    }
    Ok(count)
}

/// Pad `n` up to a multiple of `alignment` (alignment must be a power of two).
pub fn pad(n: u64, alignment: u64) -> Result<u64> {
    if alignment == 0 || alignment & (alignment - 1) != 0 {
        return Err(GgufError::BadAlignment(alignment as u32));
    }
    let mask = alignment - 1;
    n.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(GgufError::DataSectionOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_nbytes() {
        let ne = [32, 4, 1, 1];
        assert_eq!(GgmlType::Q4_0.nbytes(ne).unwrap(), 18 * 4);
    }
}
