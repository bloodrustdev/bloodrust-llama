//! CPU quantized kernels, transformer primitives, and KV cache for bloodrust-llama.

pub mod blocks;
pub mod dequant;
pub mod dispatch;
pub mod fp16;
pub mod kv_cache;
pub mod q8_k;
pub mod quantize;
pub mod scalar;
pub mod simd;
pub mod transform;

#[cfg(feature = "blood-kernels")]
pub mod ffi;

pub use blocks::{
    BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, K_SCALE_SIZE, QK4_0, QK8_0, QK_K,
};
pub use dequant::{dequant_q4_0, dequant_q4_k, dequant_q6_k, dequant_q8_0, get_scale_min_k4};
pub use dispatch::{
    matvec_bf16, matvec_f16, matvec_f32, matvec_q4_0, matvec_q4_k, matvec_q6_k, matvec_q8_0,
    vec_dot_f32, vec_dot_q4_0_f32, vec_dot_q4_0_q8_0, vec_dot_q4_k_f32, vec_dot_q4_k_q8_k,
    vec_dot_q6_k_f32, vec_dot_q6_k_q8_k, vec_dot_q8_0_f32,
};
pub use kv_cache::KvCache;
pub use q8_k::quantize_row_q8_k;
pub use quantize::quantize_row_q8_0;
pub use transform::{
    grouped_query_attention_step, grouped_query_attention_step_kv_f16, rmsnorm, rope_inplace, silu,
    softmax_inplace, swiglu_inplace,
};

#[cfg(feature = "blood-kernels")]
pub use ffi::{blood_hooks, register_blood_hooks, BloodKernelHooks};
