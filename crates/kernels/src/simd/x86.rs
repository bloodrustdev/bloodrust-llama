//! AVX2+FMA SIMD kernels (x86_64).
#![allow(unused_unsafe)]

use crate::blocks::{BlockQ4_0, BlockQ8_0, QK4_0, QK8_0};
use crate::fp16::f16_to_f32;

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled on this thread.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    use core::arch::x86_64::*;
    // SAFETY: Intrinsics require the target features enabled on this function.
    let mut sum = unsafe { _mm256_setzero_ps() };
    let mut i = 0usize;
    let n = a.len();
    while i + 8 <= n {
        // SAFETY: i + 8 <= n, pointers aligned to f32.
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        sum = unsafe { _mm256_fmadd_ps(va, vb, sum) };
        i += 8;
    }
    let mut tmp = [0.0_f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), sum) };
    let mut acc = tmp.iter().sum::<f32>();
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled on this thread.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q4_0_f32(b: &BlockQ4_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK4_0);
    let d = f16_to_f32(b.d);
    use core::arch::x86_64::*;
    let mut acc = unsafe { _mm256_setzero_ps() };
    let mut j = 0usize;
    while j < 16 {
        let mut wx = [0.0_f32; 8];
        let mut xx = [0.0_f32; 8];
        for k in 0..4 {
            let q = b.qs[j + k];
            wx[2 * k] = (q & 0x0f) as f32 - 8.0;
            wx[2 * k + 1] = (q >> 4) as f32 - 8.0;
            let base = 2 * (j + k);
            xx[2 * k] = x[base];
            xx[2 * k + 1] = x[base + 1];
        }
        let vw = unsafe { _mm256_loadu_ps(wx.as_ptr()) };
        let vx = unsafe { _mm256_loadu_ps(xx.as_ptr()) };
        acc = unsafe { _mm256_fmadd_ps(vw, vx, acc) };
        j += 4;
    }
    let mut tmp = [0.0_f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };
    tmp.iter().sum::<f32>() * d
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled on this thread.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q8_0_f32(b: &BlockQ8_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK8_0);
    let d = f16_to_f32(b.d);
    use core::arch::x86_64::*;
    let mut acc = unsafe { _mm256_setzero_ps() };
    let qs = b.qs.as_ptr();
    let mut i = 0usize;
    while i < QK8_0 {
        let mut floats = [0.0_f32; 8];
        for (k, slot) in floats.iter_mut().enumerate() {
            // SAFETY: i + k < QK8_0.
            *slot = unsafe { *qs.add(i + k) as f32 };
        }
        let vq = unsafe { _mm256_loadu_ps(floats.as_ptr()) };
        let vx = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        acc = unsafe { _mm256_fmadd_ps(vq, vx, acc) };
        i += 8;
    }
    let mut tmp = [0.0_f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };
    tmp.iter().sum::<f32>() * d
}
