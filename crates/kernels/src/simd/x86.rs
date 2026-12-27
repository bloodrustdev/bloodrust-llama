//! AVX2+FMA SIMD kernels (x86_64).
#![allow(unused_unsafe)]

use crate::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, QK4_0, QK8_0, QK_K};
use crate::dequant::get_scale_min_k4;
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

/// Integer AVX2 `vec_dot_q4_0_q8_0` (widened i16 `madd`, matches scalar oracle).
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled on this thread.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q4_0_q8_0(a: &BlockQ4_0, b: &BlockQ8_0) -> f32 {
    let d_a = f16_to_f32(a.d);
    let d_b = f16_to_f32(b.d);
    use core::arch::x86_64::*;
    let mut isum = 0_i32;
    for j in (0..16).step_by(8) {
        let mut q4 = [0_i16; 16];
        for k in 0..8 {
            let q = a.qs[j + k];
            q4[k] = (q & 0x0f) as i16 - 8;
            q4[k + 8] = (q >> 4) as i16 - 8;
        }
        let mut q8 = [0_i16; 16];
        for k in 0..8 {
            q8[k] = b.qs[j + k] as i16;
            q8[k + 8] = b.qs[j + k + 16] as i16;
        }
        let vq4 = _mm256_loadu_si256(q4.as_ptr() as *const __m256i);
        let vq8 = _mm256_loadu_si256(q8.as_ptr() as *const __m256i);
        let prod = _mm256_madd_epi16(vq4, vq8);
        let mut tmp = [0_i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, prod);
        for t in &tmp {
            isum += *t;
        }
    }
    (isum as f32) * d_a * d_b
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
            wx[k] = (q & 0x0f) as f32 - 8.0;
            wx[k + 4] = (q >> 4) as f32 - 8.0;
            let idx = j + k;
            xx[k] = x[idx];
            xx[k + 4] = x[idx + 16];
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

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled on this thread.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q4_k_f32(b: &BlockQ4_K, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK_K);
    let d = f16_to_f32(b.d);
    let dmin = f16_to_f32(b.dmin);
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut q = b.qs.as_slice();
    let mut is = 0usize;
    for _ in 0..4 {
        let (sc0, m0) = get_scale_min_k4(is, &b.scales);
        let (sc1, m1) = get_scale_min_k4(is + 1, &b.scales);
        let d1 = d * sc0 as f32;
        let m1v = dmin * m0 as f32;
        let d2 = d * sc1 as f32;
        let m2v = dmin * m1 as f32;
        for l in (0..32).step_by(8) {
            core::arch::x86_64::_mm_prefetch(
                q.as_ptr().add(32) as *const i8,
                core::arch::x86_64::_MM_HINT_T0,
            );
            let mut wl = [0.0_f32; 8];
            let mut wr = [0.0_f32; 8];
            let mut xl = [0.0_f32; 8];
            let mut xr = [0.0_f32; 8];
            for k in 0..8 {
                let qb = q[l + k];
                wl[k] = d1 * (qb & 0x0f) as f32 - m1v;
                wr[k] = d2 * (qb >> 4) as f32 - m2v;
                let base = is * 32;
                xl[k] = x[base + l + k];
                xr[k] = x[base + l + k + 32];
            }
            let vw_l = _mm256_loadu_ps(wl.as_ptr());
            let vw_r = _mm256_loadu_ps(wr.as_ptr());
            let vx_l = _mm256_loadu_ps(xl.as_ptr());
            let vx_r = _mm256_loadu_ps(xr.as_ptr());
            acc = _mm256_fmadd_ps(vw_l, vx_l, acc);
            acc = _mm256_fmadd_ps(vw_r, vx_r, acc);
        }
        q = &q[32..];
        is += 2;
    }
    let mut tmp = [0.0_f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    tmp.iter().sum::<f32>()
}

/// AVX2 Q6_K dot: vectorized decode + FMA on four quarter lanes per `l`.
pub fn vec_dot_q6_k_f32_simd(b: &BlockQ6_K, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK_K);
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return crate::scalar::vec_dot_q6_k_f32(b, x);
    }
    // SAFETY: CPU features checked above.
    unsafe { vec_dot_q6_k_f32_avx2(b, x) }
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled on this thread.
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6_k_f32_avx2(b: &BlockQ6_K, x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let d = f16_to_f32(b.d);
    let mut acc = 0.0_f32;
    let mut ql_off = 0usize;
    let mut qh_off = 0usize;
    let mut sc_off = 0usize;
    for slice in 0..2 {
        let base_x = slice * 128;
        let ql = &b.ql[ql_off..ql_off + 64];
        let qh = &b.qh[qh_off..qh_off + 32];
        let sc = &b.scales[sc_off..sc_off + 8];
        for l in (0..32).step_by(8) {
            let mut t = [0.0_f32; 8];
            for (k, slot) in t.iter_mut().enumerate() {
                let lidx = l + k;
                let is = lidx / 16;
                let s = [
                    d * sc[is] as f32,
                    d * sc[is + 2] as f32,
                    d * sc[is + 4] as f32,
                    d * sc[is + 6] as f32,
                ];
                let q = [
                    crate::scalar::q6_q(ql[lidx], qh[lidx], 0) as f32,
                    crate::scalar::q6_q(ql[lidx + 32], qh[lidx], 2) as f32,
                    crate::scalar::q6_q(ql[lidx], qh[lidx], 4) as f32,
                    crate::scalar::q6_q(ql[lidx + 32], qh[lidx], 6) as f32,
                ];
                let xv = [
                    x[base_x + lidx],
                    x[base_x + lidx + 32],
                    x[base_x + lidx + 64],
                    x[base_x + lidx + 96],
                ];
                let vx = _mm_loadu_ps(xv.as_ptr());
                let vq = _mm_loadu_ps(q.as_ptr());
                let vs = _mm_loadu_ps(s.as_ptr());
                let prod = _mm_mul_ps(_mm_mul_ps(vq, vs), vx);
                let mut lane = [0.0_f32; 4];
                _mm_storeu_ps(lane.as_mut_ptr(), prod);
                *slot = lane[0] + lane[1] + lane[2] + lane[3];
            }
            for v in &t {
                acc += *v;
            }
        }
        ql_off += 64;
        qh_off += 32;
        sc_off += 8;
    }
    acc
}

#[cfg(test)]
mod simd_tests {
    use super::*;
    use crate::blocks::{BlockQ4_K, BlockQ6_K};
    use crate::scalar::{vec_dot_q4_k_f32_fused, vec_dot_q6_k_f32};

    #[test]
    fn q4_k_simd_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let b = BlockQ4_K {
            d: crate::fp16::f32_to_f16(0.02),
            dmin: crate::fp16::f32_to_f16(0.01),
            scales: [10, 20, 30, 40, 15, 25, 35, 45, 5, 6, 7, 8],
            qs: [0x12; QK_K / 2],
        };
        let x: Vec<f32> = (0..QK_K).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let scalar = vec_dot_q4_k_f32_fused(&b, &x);
        // SAFETY: features checked above.
        let simd = unsafe { vec_dot_q4_k_f32(&b, &x) };
        assert!((scalar - simd).abs() < 1e-4, "scalar={scalar} simd={simd}");
    }

    #[test]
    fn q6_k_simd_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let b = BlockQ6_K {
            ql: [0x34; QK_K / 2],
            qh: [0x55; QK_K / 4],
            scales: [2; QK_K / 16],
            d: crate::fp16::f32_to_f16(0.125),
        };
        let x: Vec<f32> = (0..QK_K).map(|i| ((i % 17) as f32) * 0.02).collect();
        let scalar = vec_dot_q6_k_f32(&b, &x);
        // SAFETY: features checked above.
        let simd = vec_dot_q6_k_f32_simd(&b, &x);
        assert!((scalar - simd).abs() < 1e-4, "scalar={scalar} simd={simd}");
    }
}
