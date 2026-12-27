//! AVX2+FMA SIMD kernels (x86_64).
#![allow(unused_unsafe)]

use crate::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, QK4_0, QK8_0, QK_K};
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
    let mask = _mm_set1_epi8(0x0f);
    let mut sum_q8 = 0_i32;
    for &q in &b.qs {
        sum_q8 += q as i32;
    }
    debug_assert_eq!(a.qs.len(), 16);
    debug_assert_eq!(b.qs.len(), QK8_0);
    let v = _mm_loadu_si128(a.qs.as_ptr() as *const __m128i);
    let lo = _mm_and_si128(v, mask);
    let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    let qy0 = _mm_loadu_si128(b.qs.as_ptr() as *const __m128i);
    let qy1 = _mm_loadu_si128(b.qs.as_ptr().add(16) as *const __m128i);
    let sum0 = _mm_maddubs_epi16(lo, qy0);
    let sum1 = _mm_maddubs_epi16(hi, qy1);
    let sum16 = _mm_add_epi16(sum0, sum1);
    let sum32 = _mm_madd_epi16(sum16, _mm_set1_epi16(1));
    let mut isum = _mm_extract_epi32(sum32, 0)
        + _mm_extract_epi32(sum32, 1)
        + _mm_extract_epi32(sum32, 2)
        + _mm_extract_epi32(sum32, 3);
    isum -= 8 * sum_q8;
    (isum as f32) * d_a * d_b
}

/// # Safety
/// Caller must ensure `avx2` is enabled on this thread.
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q4_k_q8_k(a: &BlockQ4_K, b: &BlockQ8_K) -> f32 {
    unsafe { vec_dot_q4_k_q8_k_avx2(a, b) }
}

/// # Safety
/// Caller must ensure `avx2` is enabled on this thread.
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q4_k_q8_k_avx2(a: &BlockQ4_K, b: &BlockQ8_K) -> f32 {
    use core::arch::x86_64::*;
    let (scales, mins) = crate::q8_k::unpack_q4_k_scale_bytes(&a.scales);

    let mut aux8 = [0_i8; QK_K];
    let mut q4 = &a.qs[..];
    let mut a_off = 0usize;
    for _ in 0..QK_K / 64 {
        for l in 0..32 {
            aux8[a_off + l] = (q4[l] & 0x0f) as i8;
        }
        a_off += 32;
        for l in 0..32 {
            aux8[a_off + l] = (q4[l] >> 4) as i8;
        }
        a_off += 32;
        q4 = &q4[32..];
    }

    let mut sumi = 0_i32;
    for j in 0..QK_K / 16 {
        sumi += b.bsums[j] as i32 * mins[j / 2] as i32;
    }

    let mut q8 = &b.qs[..];
    let mut a_ptr = 0usize;
    let mut acc = _mm256_setzero_si256();
    for scale in &scales {
        let scale = *scale as i32;
        let scalev = _mm256_set1_epi32(scale);
        for _ in 0..4 {
            let b0 = _mm_loadl_epi64(q8.as_ptr() as *const __m128i);
            let a0 = _mm_loadl_epi64(aux8.as_ptr().add(a_ptr) as *const __m128i);
            let q8v = _mm256_cvtepi8_epi32(b0);
            let auxv = _mm256_cvtepi8_epi32(a0);
            let prod = _mm256_mullo_epi32(_mm256_mullo_epi32(q8v, auxv), scalev);
            acc = _mm256_add_epi32(acc, prod);
            q8 = &q8[8..];
            a_ptr += 8;
        }
    }
    let mut tmp = [0_i32; 8];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
    let isum: i32 = tmp.iter().sum();

    let d = f16_to_f32(a.d) * b.d;
    let dmin = f16_to_f32(a.dmin) * b.d;
    d * isum as f32 - dmin * sumi as f32
}

/// # Safety
/// Caller must ensure `avx2` is enabled on this thread.
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q6_k_q8_k(a: &BlockQ6_K, b: &BlockQ8_K) -> f32 {
    use core::arch::x86_64::*;
    let mut aux8 = [0_i8; QK_K];
    let mut q4 = &a.ql[..];
    let mut qh = &a.qh[..];
    let mut a_off = 0usize;
    for _ in 0..(QK_K / 128) {
        for l in 0..32 {
            aux8[a_off + l] = (((q4[l] & 0x0f) as i32) | ((qh[l] as i32 & 3) << 4)) as i8 - 32;
            aux8[a_off + l + 32] =
                (((q4[l + 32] & 0x0f) as i32) | (((qh[l] >> 2) & 3) as i32) << 4) as i8 - 32;
            aux8[a_off + l + 64] =
                (((q4[l] >> 4) as i32) | (((qh[l] >> 4) & 3) as i32) << 4) as i8 - 32;
            aux8[a_off + l + 96] =
                (((q4[l + 32] >> 4) as i32) | (((qh[l] >> 6) & 3) as i32) << 4) as i8 - 32;
        }
        a_off += 128;
        q4 = &q4[64..];
        qh = &qh[32..];
    }

    let mut q8 = &b.qs[..];
    let mut a_ptr = 0usize;
    let mut acc = _mm256_setzero_si256();
    for scale in &a.scales {
        let scale = *scale as i32;
        let scalev = _mm256_set1_epi32(scale);
        for _ in 0..2 {
            let b0 = _mm_loadl_epi64(q8.as_ptr() as *const __m128i);
            let a0 = _mm_loadl_epi64(aux8.as_ptr().add(a_ptr) as *const __m128i);
            let q8v = _mm256_cvtepi8_epi32(b0);
            let auxv = _mm256_cvtepi8_epi32(a0);
            let prod = _mm256_mullo_epi32(_mm256_mullo_epi32(q8v, auxv), scalev);
            acc = _mm256_add_epi32(acc, prod);
            q8 = &q8[8..];
            a_ptr += 8;
        }
    }
    let mut tmp = [0_i32; 8];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
    let isum: i32 = tmp.iter().sum();
    let d = f16_to_f32(a.d) * b.d;
    d * isum as f32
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
