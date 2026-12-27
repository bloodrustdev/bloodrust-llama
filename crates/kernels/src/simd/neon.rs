//! AArch64 NEON helpers.
#![allow(unused_unsafe)]

use crate::blocks::{BlockQ4_0, BlockQ8_0, QK4_0, QK8_0};
use crate::fp16::f16_to_f32;

/// # Safety
/// Caller must ensure NEON is available on this thread.
#[target_feature(enable = "neon")]
pub unsafe fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    let mut sum = unsafe { vdupq_n_f32(0.0) };
    let mut i = 0usize;
    let n = a.len();
    while i + 4 <= n {
        let va = unsafe { vld1q_f32(a.as_ptr().add(i)) };
        let vb = unsafe { vld1q_f32(b.as_ptr().add(i)) };
        sum = unsafe { vfmaq_f32(sum, va, vb) };
        i += 4;
    }
    let mut acc = unsafe { vaddvq_f32(sum) };
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

/// # Safety
/// Caller must ensure NEON is available on this thread.
#[target_feature(enable = "neon")]
pub unsafe fn vec_dot_q4_0_f32(b: &BlockQ4_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK4_0);
    let d = f16_to_f32(b.d);
    let mut acc = 0.0_f32;
    for j in 0..16 {
        let q = b.qs[j];
        let v0 = (q & 0x0f) as f32 - 8.0;
        let v1 = (q >> 4) as f32 - 8.0;
        acc += v0 * x[2 * j] + v1 * x[2 * j + 1];
    }
    acc * d
}

/// # Safety
/// Caller must ensure NEON is available on this thread.
#[target_feature(enable = "neon")]
pub unsafe fn vec_dot_q8_0_f32(b: &BlockQ8_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK8_0);
    let d = f16_to_f32(b.d);
    use core::arch::aarch64::*;
    let mut acc = unsafe { vdupq_n_f32(0.0) };
    let qs = b.qs.as_ptr();
    let mut i = 0usize;
    while i < QK8_0 {
        let mut floats = [0.0_f32; 4];
        for (k, slot) in floats.iter_mut().enumerate() {
            // SAFETY: i + k < QK8_0.
            *slot = unsafe { *qs.add(i + k) as f32 };
        }
        let vq = unsafe { vld1q_f32(floats.as_ptr()) };
        let vx = unsafe { vld1q_f32(x.as_ptr().add(i)) };
        acc = unsafe { vfmaq_f32(acc, vq, vx) };
        i += 4;
    }
    unsafe { vaddvq_f32(acc) }
    *d
}
