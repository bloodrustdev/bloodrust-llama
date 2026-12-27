//! Runtime SIMD dispatch.

use crate::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K};
use crate::dequant::vec_dot_f32 as vec_dot_f32_scalar;
use crate::scalar;

#[inline]
fn x86_simd_ready() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_f32(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 for this engine target.
        return unsafe { crate::simd::neon::vec_dot_f32(a, b) };
    }
    vec_dot_f32_scalar(a, b)
}

pub fn vec_dot_q4_0_q8_0(a: &BlockQ4_0, b: &BlockQ8_0) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_0_q8_0(a, b) };
    }
    scalar::vec_dot_q4_0_q8_0(a, b)
}

pub fn vec_dot_q4_0_f32(b: &BlockQ4_0, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_0_f32(b, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 for this engine target.
        return unsafe { crate::simd::neon::vec_dot_q4_0_f32(b, x) };
    }
    scalar::vec_dot_q4_0_f32(b, x)
}

pub fn vec_dot_q8_0_f32(b: &BlockQ8_0, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q8_0_f32(b, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 for this engine target.
        return unsafe { crate::simd::neon::vec_dot_q8_0_f32(b, x) };
    }
    scalar::vec_dot_q8_0_f32(b, x)
}

pub fn vec_dot_q4_k_f32(b: &BlockQ4_K, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_k_f32(b, x) };
    }
    scalar::vec_dot_q4_k_f32_fused(b, x)
}

pub fn vec_dot_q4_k_q8_k(a: &BlockQ4_K, b: &BlockQ8_K) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_k_q8_k(a, b) };
    }
    crate::q8_k::vec_dot_q4_k_q8_k(a, b)
}

pub fn vec_dot_q6_k_q8_k(a: &BlockQ6_K, b: &BlockQ8_K) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q6_k_q8_k(a, b) };
    }
    crate::q8_k::vec_dot_q6_k_q8_k(a, b)
}

pub fn vec_dot_q6_k_f32(b: &BlockQ6_K, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return crate::simd::x86::vec_dot_q6_k_f32_simd(b, x);
    }
    scalar::vec_dot_q6_k_f32(b, x)
}

pub fn matvec_q4_0(rows: &[BlockQ4_0], x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(rows.len(), out.len());
    for (o, row) in out.iter_mut().zip(rows) {
        *o = vec_dot_q4_0_f32(row, x);
    }
}

pub fn matvec_q8_0(rows: &[BlockQ8_0], x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(rows.len(), out.len());
    for (o, row) in out.iter_mut().zip(rows) {
        *o = vec_dot_q8_0_f32(row, x);
    }
}

pub fn matvec_q4_k(rows: &[BlockQ4_K], x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(rows.len(), out.len());
    for (o, row) in out.iter_mut().zip(rows) {
        *o = vec_dot_q4_k_f32(row, x);
    }
}

pub fn matvec_q6_k(rows: &[BlockQ6_K], x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(rows.len(), out.len());
    for (o, row) in out.iter_mut().zip(rows) {
        *o = vec_dot_q6_k_f32(row, x);
    }
}

pub fn matvec_f32(matrix: &[f32], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(matrix.len(), nrows * ncols);
    for r in 0..nrows {
        let row = &matrix[r * ncols..(r + 1) * ncols];
        out[r] = vec_dot_f32(row, x);
    }
}

pub fn matvec_f16(matrix: &[u16], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    scalar::matvec_f16(matrix, nrows, ncols, x, out);
}

pub fn matvec_bf16(matrix: &[u16], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    scalar::matvec_bf16(matrix, nrows, ncols, x, out);
}
