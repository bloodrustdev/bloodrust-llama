//! AVX2 / AVX-VNNI quantized dots matching ggml `vec_dot_q4_0_q8_0`,
//! `vec_dot_q4_K_q8_K`, and `vec_dot_q6_K_q8_K`.
#![allow(unused_unsafe)]
#![allow(clippy::needless_range_loop)]

use crate::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, QK8_0, QK_K};
use crate::fp16::f32_to_f16;

#[inline]
#[target_feature(enable = "f16c")]
unsafe fn f16(h: u16) -> f32 {
    use core::arch::x86_64::*;
    let v = _mm_cvtph_ps(_mm_cvtsi32_si128(h as i32));
    _mm_cvtss_f32(v)
}
use crate::q8_k::unpack_q4_k_scale_bytes;

/// AVX-VNNI `vpdpbusd` via inline asm so the kernel builds on Rust 1.81+.
///
/// # Safety
/// Caller must ensure AVX2 and AVX-VNNI are available on this CPU.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dpbusd_epi32(
    acc: core::arch::x86_64::__m256i,
    a: core::arch::x86_64::__m256i,
    b: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    let mut out = acc;
    // SAFETY: VNNI `vpdpbusd` is available; operands are YMM registers.
    unsafe {
        core::arch::asm!(
            "{{vex}} vpdpbusd {out}, {a}, {b}",
            out = inout(ymm_reg) out,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack)
        );
    }
    out
}

#[inline]
fn k4_shuffle_mask(i: usize) -> [u8; 32] {
    let lo = (2 * i) as u8;
    let hi = lo + 1;
    let mut m = [0_u8; 32];
    for k in 0..16 {
        m[2 * k] = lo;
        m[2 * k + 1] = hi;
    }
    m
}

#[inline]
fn q6_shuffle_mask(i: usize) -> [u8; 16] {
    let a = (2 * i) as u8;
    let b = a + 1;
    let mut m = [0_u8; 16];
    for k in 0..8 {
        m[k] = a;
        m[k + 8] = b;
    }
    m
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn hsum_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn bytes_from_nibbles_32(qs: *const u8) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees 16 readable bytes at `qs`.
    let tmp = unsafe { _mm_loadu_si128(qs as *const __m128i) };
    let bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    _mm256_and_si256(bytes, _mm256_set1_epi8(0x0f))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn mul_sum_i8_pairs_float_avx2(
    x: core::arch::x86_64::__m256i,
    y: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    let dot = _mm256_maddubs_epi16(ax, sy);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(dot, _mm256_set1_epi16(1)))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn mul_sum_i8_pairs_float_vnni(
    x: core::arch::x86_64::__m256i,
    y: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    // SAFETY: caller only reaches this path when AVX-VNNI is present.
    _mm256_cvtepi32_ps(unsafe { dpbusd_epi32(_mm256_setzero_si256(), ax, sy) })
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn scale_shuffle_k4(
    scales: core::arch::x86_64::__m256i,
    i: usize,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let mask_bytes = k4_shuffle_mask(i);
    // SAFETY: mask is 32 bytes.
    let mask = unsafe { _mm256_loadu_si256(mask_bytes.as_ptr() as *const __m256i) };
    _mm256_shuffle_epi8(scales, mask)
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q4_0_q8_0(a: &BlockQ4_0, b: &BlockQ8_0) -> f32 {
    vec_dot_q4_0_q8_0_row(core::slice::from_ref(a), core::slice::from_ref(b), false)
}

/// # Safety
/// Caller must ensure `avx2`, `fma`, and AVX-VNNI are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q4_0_q8_0_vnni(a: &BlockQ4_0, b: &BlockQ8_0) -> f32 {
    vec_dot_q4_0_q8_0_row_vnni(core::slice::from_ref(a), core::slice::from_ref(b))
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q4_0_q8_0_row(w: &[BlockQ4_0], x: &[BlockQ8_0], vnni: bool) -> f32 {
    if vnni {
        // SAFETY: caller only sets `vnni` when AVX-VNNI is present.
        unsafe { vec_dot_q4_0_q8_0_row_vnni(w, x) }
    } else {
        vec_dot_q4_0_q8_0_row_avx2(w, x)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_0_q8_0_row_avx2(w: &[BlockQ4_0], x: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let off = _mm256_set1_epi8(8);
    let nb = w.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    for ib in 0..nb {
        if ib + 1 < nb {
            _mm_prefetch(wp.add(ib + 1) as *const i8, _MM_HINT_T0);
            _mm_prefetch(xp.add(ib + 1) as *const i8, _MM_HINT_T0);
        }
        // SAFETY: ib < nb and both slices have length nb.
        let wb = unsafe { &*wp.add(ib) };
        let xb = unsafe { &*xp.add(ib) };
        let d = _mm256_set1_ps(f16(wb.d) * f16(xb.d));
        // SAFETY: `qs` is 16 packed bytes inside `BlockQ4_0`.
        let mut qx = unsafe { bytes_from_nibbles_32(wb.qs.as_ptr()) };
        qx = _mm256_sub_epi8(qx, off);
        // SAFETY: `qs` is 32 signed bytes inside `BlockQ8_0`.
        let qy = unsafe { _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i) };
        acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_avx2(qx, qy), acc);
    }
    hsum_ps(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_0_q8_0_row_vnni(w: &[BlockQ4_0], x: &[BlockQ8_0]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let off = _mm256_set1_epi8(8);
    let nb = w.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    for ib in 0..nb {
        if ib + 1 < nb {
            _mm_prefetch(wp.add(ib + 1) as *const i8, _MM_HINT_T0);
            _mm_prefetch(xp.add(ib + 1) as *const i8, _MM_HINT_T0);
        }
        // SAFETY: ib < nb and both slices have length nb.
        let wb = unsafe { &*wp.add(ib) };
        let xb = unsafe { &*xp.add(ib) };
        let d = _mm256_set1_ps(f16(wb.d) * f16(xb.d));
        // SAFETY: `qs` is 16 packed bytes inside `BlockQ4_0`.
        let mut qx = unsafe { bytes_from_nibbles_32(wb.qs.as_ptr()) };
        qx = _mm256_sub_epi8(qx, off);
        // SAFETY: `qs` is 32 signed bytes inside `BlockQ8_0`.
        let qy = unsafe { _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i) };
        acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_vnni(qx, qy), acc);
    }
    hsum_ps(acc)
}

/// Full Q4_0 GEMV over a contiguous row range.
///
/// # Safety
/// Caller must ensure `avx2`, `fma`, and `f16c` are enabled. `vnni` requires AVX-VNNI.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_q4_0_q8_0(
    weights: &[BlockQ4_0],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_0],
    out: &mut [f32],
    vnni: bool,
) {
    debug_assert_eq!(weights.len(), nrows * bpr);
    debug_assert_eq!(x.len(), bpr);
    debug_assert_eq!(out.len(), nrows);
    if vnni {
        gemv_q4_0_q8_0_vnni_all(weights, nrows, bpr, x, out);
    } else {
        gemv_q4_0_q8_0_avx2_all(weights, nrows, bpr, x, out);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q4_0_q8_0_vnni_all(
    weights: &[BlockQ4_0],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_0],
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let mut r = 0usize;
    while r + 4 <= nrows {
        let mut acc = [_mm256_setzero_ps(); 4];
        let off = _mm256_set1_epi8(8);
        for ib in 0..bpr {
            // SAFETY: ib < bpr.
            let xb = unsafe { x.get_unchecked(ib) };
            // SAFETY: `qs` is 32 bytes.
            let qy = unsafe { _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i) };
            let dy = f16(xb.d);
            for k in 0..4 {
                // SAFETY: row r+k and block ib are in range.
                let wb = unsafe { weights.get_unchecked((r + k) * bpr + ib) };
                let d = _mm256_set1_ps(f16(wb.d) * dy);
                // SAFETY: `qs` is 16 packed bytes.
                let tmp = unsafe { _mm_loadu_si128(wb.qs.as_ptr() as *const __m128i) };
                let bytes = _mm256_and_si256(
                    _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp),
                    _mm256_set1_epi8(0x0f),
                );
                let qx = _mm256_sub_epi8(bytes, off);
                acc[k] = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_vnni(qx, qy), acc[k]);
            }
        }
        for k in 0..4 {
            out[r + k] = hsum_ps(acc[k]);
        }
        r += 4;
    }
    while r < nrows {
        out[r] = vec_dot_q4_0_q8_0_row_vnni(&weights[r * bpr..(r + 1) * bpr], x);
        r += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q4_0_q8_0_avx2_all(
    weights: &[BlockQ4_0],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_0],
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let wp = weights.as_ptr();
    let xp = x.as_ptr();
    let off = _mm256_set1_epi8(8);
    let mut r = 0usize;
    while r + 4 <= nrows {
        let mut acc = [_mm256_setzero_ps(); 4];
        for ib in 0..bpr {
            if ib + 1 < bpr {
                for k in 0..4 {
                    _mm_prefetch(wp.add((r + k) * bpr + ib + 1) as *const i8, _MM_HINT_T0);
                }
            }
            // SAFETY: ib < bpr.
            let xb = unsafe { &*xp.add(ib) };
            // SAFETY: `qs` is 32 bytes.
            let qy = unsafe { _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i) };
            let dy = f16(xb.d);
            for k in 0..4 {
                // SAFETY: row r+k and block ib are in range.
                let wb = unsafe { &*wp.add((r + k) * bpr + ib) };
                let d = _mm256_set1_ps(f16(wb.d) * dy);
                // SAFETY: `qs` is 16 packed bytes.
                let mut qx = unsafe { bytes_from_nibbles_32(wb.qs.as_ptr()) };
                qx = _mm256_sub_epi8(qx, off);
                acc[k] = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_avx2(qx, qy), acc[k]);
            }
        }
        for k in 0..4 {
            out[r + k] = hsum_ps(acc[k]);
        }
        r += 4;
    }
    while r < nrows {
        // SAFETY: remaining row is in range.
        let row = unsafe { std::slice::from_raw_parts(wp.add(r * bpr), bpr) };
        out[r] = vec_dot_q4_0_q8_0_row_avx2(row, x);
        r += 1;
    }
}

/// Four Q4_0 rows sharing one Q8_0 activation vector.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled. `vnni` requires AVX-VNNI.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_q4_0_q8_0_rows4(
    rows: [&[BlockQ4_0]; 4],
    x: &[BlockQ8_0],
    out: &mut [f32; 4],
    vnni: bool,
) {
    if vnni {
        // SAFETY: caller only sets `vnni` when AVX-VNNI is present.
        unsafe { gemv_q4_0_q8_0_rows4_vnni(rows, x, out) };
    } else {
        gemv_q4_0_q8_0_rows4_avx2(rows, x, out);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q4_0_q8_0_rows4_avx2(rows: [&[BlockQ4_0]; 4], x: &[BlockQ8_0], out: &mut [f32; 4]) {
    use core::arch::x86_64::*;
    let nb = x.len();
    debug_assert!(rows.iter().all(|r| r.len() == nb));
    let mut acc = [_mm256_setzero_ps(); 4];
    let off = _mm256_set1_epi8(8);
    let rp = [
        rows[0].as_ptr(),
        rows[1].as_ptr(),
        rows[2].as_ptr(),
        rows[3].as_ptr(),
    ];
    let xp = x.as_ptr();
    for ib in 0..nb {
        if ib + 1 < nb {
            for ptr in rp {
                _mm_prefetch(ptr.add(ib + 1) as *const i8, _MM_HINT_T0);
            }
        }
        // SAFETY: ib < nb; activation slice length is nb.
        let xb = unsafe { &*xp.add(ib) };
        // SAFETY: `qs` is 32 signed bytes inside `BlockQ8_0`.
        let qy = unsafe { _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i) };
        let dy = f16(xb.d);
        for r in 0..4 {
            // SAFETY: each row slice has length nb.
            let wb = unsafe { &*rp[r].add(ib) };
            let d = _mm256_set1_ps(f16(wb.d) * dy);
            // SAFETY: `qs` is 16 packed bytes inside `BlockQ4_0`.
            let mut qx = unsafe { bytes_from_nibbles_32(wb.qs.as_ptr()) };
            qx = _mm256_sub_epi8(qx, off);
            acc[r] = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_avx2(qx, qy), acc[r]);
        }
    }
    for r in 0..4 {
        out[r] = hsum_ps(acc[r]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemv_q4_0_q8_0_rows4_vnni(rows: [&[BlockQ4_0]; 4], x: &[BlockQ8_0], out: &mut [f32; 4]) {
    use core::arch::x86_64::*;
    let nb = x.len();
    debug_assert!(rows.iter().all(|r| r.len() == nb));
    let mut acc = [_mm256_setzero_ps(); 4];
    let off = _mm256_set1_epi8(8);
    let rp = [
        rows[0].as_ptr(),
        rows[1].as_ptr(),
        rows[2].as_ptr(),
        rows[3].as_ptr(),
    ];
    let xp = x.as_ptr();
    for ib in 0..nb {
        if ib + 1 < nb {
            for ptr in rp {
                _mm_prefetch(ptr.add(ib + 1) as *const i8, _MM_HINT_T0);
            }
        }
        // SAFETY: ib < nb; activation slice length is nb.
        let xb = unsafe { &*xp.add(ib) };
        // SAFETY: `qs` is 32 signed bytes inside `BlockQ8_0`.
        let qy = unsafe { _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i) };
        let dy = f16(xb.d);
        for r in 0..4 {
            // SAFETY: each row slice has length nb.
            let wb = unsafe { &*rp[r].add(ib) };
            let d = _mm256_set1_ps(f16(wb.d) * dy);
            // SAFETY: `qs` is 16 packed bytes inside `BlockQ4_0`.
            let mut qx = unsafe { bytes_from_nibbles_32(wb.qs.as_ptr()) };
            qx = _mm256_sub_epi8(qx, off);
            acc[r] = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_vnni(qx, qy), acc[r]);
        }
    }
    for r in 0..4 {
        out[r] = hsum_ps(acc[r]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4_k_block_acc(
    w: &BlockQ4_K,
    x: &BlockQ8_K,
    acc: &mut core::arch::x86_64::__m256,
    acc_m: &mut core::arch::x86_64::__m128,
    q8_cache: Option<&[core::arch::x86_64::__m256i; 8]>,
    vnni: bool,
) {
    use core::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(0x0f);
    let d = x.d * f16(w.d);
    let dmin = -x.d * f16(w.dmin);
    let (scales_u8, mins_u8) = unpack_q4_k_scale_bytes(&w.scales);

    let mut scale_i16 = [0_i16; 16];
    for k in 0..8 {
        scale_i16[k] = scales_u8[k] as i16;
        scale_i16[k + 8] = mins_u8[k] as i16;
    }
    // SAFETY: 16 i16 values fill one YMM register.
    let mins_and_scales = unsafe { _mm256_loadu_si256(scale_i16.as_ptr() as *const __m256i) };
    // SAFETY: `bsums` is 16 i16 values.
    let q8sums = unsafe { _mm256_loadu_si256(x.bsums.as_ptr() as *const __m256i) };
    let q8s = _mm_hadd_epi16(
        _mm256_extracti128_si256(q8sums, 0),
        _mm256_extracti128_si256(q8sums, 1),
    );
    let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), *acc_m);

    let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    let scales = _mm256_set_m128i(sc128, sc128);

    let mut q4 = w.qs.as_ptr();
    let mut q8 = x.qs.as_ptr();
    let mut sumi = _mm256_setzero_si256();
    for j in 0..QK_K / 64 {
        let scale_l = scale_shuffle_k4(scales, 2 * j);
        let scale_h = scale_shuffle_k4(scales, 2 * j + 1);
        // SAFETY: 32 packed nibble bytes remain in this 64-weight group.
        let q4bits = unsafe { _mm256_loadu_si256(q4 as *const __m256i) };
        q4 = q4.add(32);
        let q4l = _mm256_and_si256(q4bits, m4);
        let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
        let q8l = if let Some(cache) = q8_cache {
            cache[2 * j]
        } else {
            // SAFETY: 32 Q8 bytes for the low nibble group.
            unsafe { _mm256_loadu_si256(q8 as *const __m256i) }
        };
        q8 = q8.add(32);
        let p16l = if vnni {
            // SAFETY: caller only sets vnni when AVX-VNNI VEX is available.
            let p = unsafe { dpbusd_epi32(_mm256_setzero_si256(), q4l, q8l) };
            _mm256_mullo_epi32(p, _mm256_set1_epi32(scales_u8[2 * j] as i32))
        } else {
            let mut p = _mm256_maddubs_epi16(q4l, q8l);
            p = _mm256_madd_epi16(scale_l, p);
            p
        };
        let q8h = if let Some(cache) = q8_cache {
            cache[2 * j + 1]
        } else {
            // SAFETY: 32 Q8 bytes for the high nibble group.
            unsafe { _mm256_loadu_si256(q8 as *const __m256i) }
        };
        q8 = q8.add(32);
        let p16h = if vnni {
            // SAFETY: caller only sets vnni when AVX-VNNI VEX is available.
            let p = unsafe { dpbusd_epi32(_mm256_setzero_si256(), q4h, q8h) };
            _mm256_mullo_epi32(p, _mm256_set1_epi32(scales_u8[2 * j + 1] as i32))
        } else {
            let mut p = _mm256_maddubs_epi16(q4h, q8h);
            p = _mm256_madd_epi16(scale_h, p);
            p
        };
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q4_k_q8_k(a: &BlockQ4_K, b: &BlockQ8_K) -> f32 {
    vec_dot_q4_k_q8_k_row(core::slice::from_ref(a), core::slice::from_ref(b), false)
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q4_k_q8_k_row(w: &[BlockQ4_K], x: &[BlockQ8_K], vnni: bool) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for i in 0..w.len() {
        if i + 1 < w.len() {
            _mm_prefetch(w.as_ptr().add(i + 1) as *const i8, _MM_HINT_T0);
            _mm_prefetch(x.as_ptr().add(i + 1) as *const i8, _MM_HINT_T0);
        }
        q4_k_block_acc(&w[i], &x[i], &mut acc, &mut acc_m, None, vnni);
    }
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    hsum_ps(acc) + _mm_cvtss_f32(acc_m)
}

/// Full Q4_K GEMV over a contiguous row range.
///
/// # Safety
/// Caller must ensure `avx2`, `fma`, and `f16c` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_q4_k_q8_k(
    weights: &[BlockQ4_K],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_K],
    out: &mut [f32],
    vnni: bool,
) {
    debug_assert_eq!(weights.len(), nrows * bpr);
    debug_assert_eq!(x.len(), bpr);
    debug_assert_eq!(out.len(), nrows);
    let mut r = 0usize;
    while r + 4 <= nrows {
        let mut chunk = [0.0_f32; 4];
        gemv_q4_k_q8_k_rows4(
            [
                &weights[r * bpr..(r + 1) * bpr],
                &weights[(r + 1) * bpr..(r + 2) * bpr],
                &weights[(r + 2) * bpr..(r + 3) * bpr],
                &weights[(r + 3) * bpr..(r + 4) * bpr],
            ],
            x,
            &mut chunk,
            vnni,
        );
        out[r..r + 4].copy_from_slice(&chunk);
        r += 4;
    }
    while r < nrows {
        out[r] = vec_dot_q4_k_q8_k_row(&weights[r * bpr..(r + 1) * bpr], x, vnni);
        r += 1;
    }
}

/// Four Q4_K rows sharing one Q8_K activation vector.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_q4_k_q8_k_rows4(
    rows: [&[BlockQ4_K]; 4],
    x: &[BlockQ8_K],
    out: &mut [f32; 4],
    vnni: bool,
) {
    use core::arch::x86_64::*;
    debug_assert!(rows.iter().all(|r| r.len() == x.len()));
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut acc_m = [_mm_setzero_ps(); 4];
    for i in 0..x.len() {
        if i + 1 < x.len() {
            for row in rows {
                _mm_prefetch(row.as_ptr().add(i + 1) as *const i8, _MM_HINT_T0);
            }
        }
        let mut q8_cache = [_mm256_setzero_si256(); 8];
        for (k, slot) in q8_cache.iter_mut().enumerate() {
            // SAFETY: Q8_K holds 256 bytes, loaded as 8 YMM registers.
            *slot = unsafe { _mm256_loadu_si256(x[i].qs.as_ptr().add(k * 32) as *const __m256i) };
        }
        for r in 0..4 {
            q4_k_block_acc(
                &rows[r][i],
                &x[i],
                &mut acc[r],
                &mut acc_m[r],
                Some(&q8_cache),
                vnni,
            );
        }
    }
    for r in 0..4 {
        let mut m = acc_m[r];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        out[r] = hsum_ps(acc[r]) + _mm_cvtss_f32(m);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q6_k_block_sumi(
    w: &BlockQ6_K,
    q8_ptr: *const i8,
    q8_cache: Option<&[core::arch::x86_64::__m256i; 8]>,
    vnni: bool,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let mut ql = w.ql.as_ptr();
    let mut qh = w.qh.as_ptr();
    let mut q8 = q8_ptr;
    // SAFETY: `scales` is 16 i8 values.
    let scales = unsafe { _mm_loadu_si128(w.scales.as_ptr() as *const __m128i) };
    let mut sumi = _mm256_setzero_si256();
    let mut is = 0usize;
    let mut cache_i = 0usize;
    for _j in 0..QK_K / 128 {
        // SAFETY: 64 ql bytes and 32 qh bytes remain in this 128-weight slice.
        let q4bits1 = unsafe { _mm256_loadu_si256(ql as *const __m256i) };
        ql = ql.add(32);
        let q4bits2 = unsafe { _mm256_loadu_si256(ql as *const __m256i) };
        ql = ql.add(32);
        let q4bits_h = unsafe { _mm256_loadu_si256(qh as *const __m256i) };
        qh = qh.add(32);

        let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
        let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)), 2);
        let q4h_2 = _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
        let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64)), 2);

        let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
        let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
        let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
        let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

        let load_q8 = |idx: usize, ptr: *const i8| -> __m256i {
            match q8_cache {
                Some(cache) => cache[idx],
                None => {
                    // SAFETY: 32 Q8 bytes remain in this slice.
                    unsafe { _mm256_loadu_si256(ptr as *const __m256i) }
                }
            }
        };
        let q8_0 = load_q8(cache_i, q8);
        q8 = q8.add(32);
        let q8_1 = load_q8(cache_i + 1, q8);
        q8 = q8.add(32);
        let q8_2 = load_q8(cache_i + 2, q8);
        q8 = q8.add(32);
        let q8_3 = load_q8(cache_i + 3, q8);
        q8 = q8.add(32);
        cache_i += 4;

        let (p16_0, p16_1, p16_2, p16_3) = if vnni {
            // VNNI sums 4 products per i32 lane. Each 32-byte chunk uses two
            // signed Q6 scales: lanes 0-3 for the first 16 weights, 4-7 for the rest.
            let scale_pair = |a: i8, b: i8| {
                _mm256_set_epi32(
                    b as i32, b as i32, b as i32, b as i32, a as i32, a as i32, a as i32, a as i32,
                )
            };
            // SAFETY: caller only sets vnni when AVX-VNNI VEX is available.
            let p0 = unsafe { dpbusd_epi32(_mm256_setzero_si256(), q4_0, q8_0) };
            let p1 = unsafe { dpbusd_epi32(_mm256_setzero_si256(), q4_1, q8_1) };
            let p2 = unsafe { dpbusd_epi32(_mm256_setzero_si256(), q4_2, q8_2) };
            let p3 = unsafe { dpbusd_epi32(_mm256_setzero_si256(), q4_3, q8_3) };
            let s0 = scale_pair(w.scales[is], w.scales[is + 1]);
            let s1 = scale_pair(w.scales[is + 2], w.scales[is + 3]);
            let s2 = scale_pair(w.scales[is + 4], w.scales[is + 5]);
            let s3 = scale_pair(w.scales[is + 6], w.scales[is + 7]);
            is += 8;
            (
                _mm256_mullo_epi32(p0, s0),
                _mm256_mullo_epi32(p1, s1),
                _mm256_mullo_epi32(p2, s2),
                _mm256_mullo_epi32(p3, s3),
            )
        } else {
            let p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let m0 = q6_shuffle_mask(is);
            let m1 = q6_shuffle_mask(is + 1);
            let m2 = q6_shuffle_mask(is + 2);
            let m3s = q6_shuffle_mask(is + 3);
            // SAFETY: masks are 16 bytes.
            let scale_0 =
                unsafe { _mm_shuffle_epi8(scales, _mm_loadu_si128(m0.as_ptr() as *const __m128i)) };
            let scale_1 =
                unsafe { _mm_shuffle_epi8(scales, _mm_loadu_si128(m1.as_ptr() as *const __m128i)) };
            let scale_2 =
                unsafe { _mm_shuffle_epi8(scales, _mm_loadu_si128(m2.as_ptr() as *const __m128i)) };
            let scale_3 = unsafe {
                _mm_shuffle_epi8(scales, _mm_loadu_si128(m3s.as_ptr() as *const __m128i))
            };
            is += 4;

            (
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0),
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1),
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2),
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3),
            )
        };

        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
    }
    sumi
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q6_k_q8_k(a: &BlockQ6_K, b: &BlockQ8_K) -> f32 {
    vec_dot_q6_k_q8_k_row(core::slice::from_ref(a), core::slice::from_ref(b), false)
}

/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn vec_dot_q6_k_q8_k_row(w: &[BlockQ6_K], x: &[BlockQ8_K], vnni: bool) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for i in 0..w.len() {
        if i + 1 < w.len() {
            _mm_prefetch(w.as_ptr().add(i + 1) as *const i8, _MM_HINT_T0);
            _mm_prefetch(x.as_ptr().add(i + 1) as *const i8, _MM_HINT_T0);
        }
        let d = x[i].d * f16(w[i].d);
        // SAFETY: `bsums` is 16 i16 values; `scales` is 16 i8 values.
        let q8sums = unsafe { _mm256_loadu_si256(x[i].bsums.as_ptr() as *const __m256i) };
        let scales = unsafe { _mm_loadu_si128(w[i].scales.as_ptr() as *const __m128i) };
        let q8sclsub =
            _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales)), 5);
        let sumi = _mm256_sub_epi32(
            q6_k_block_sumi(&w[i], x[i].qs.as_ptr(), None, vnni),
            q8sclsub,
        );
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps(acc)
}

/// Full Q6_K GEMV over a contiguous row range.
///
/// # Safety
/// Caller must ensure `avx2`, `fma`, and `f16c` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_q6_k_q8_k(
    weights: &[BlockQ6_K],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_K],
    out: &mut [f32],
    vnni: bool,
) {
    debug_assert_eq!(weights.len(), nrows * bpr);
    debug_assert_eq!(x.len(), bpr);
    debug_assert_eq!(out.len(), nrows);
    let mut r = 0usize;
    while r + 4 <= nrows {
        let mut chunk = [0.0_f32; 4];
        gemv_q6_k_q8_k_rows4(
            [
                &weights[r * bpr..(r + 1) * bpr],
                &weights[(r + 1) * bpr..(r + 2) * bpr],
                &weights[(r + 2) * bpr..(r + 3) * bpr],
                &weights[(r + 3) * bpr..(r + 4) * bpr],
            ],
            x,
            &mut chunk,
            vnni,
        );
        out[r..r + 4].copy_from_slice(&chunk);
        r += 4;
    }
    while r < nrows {
        out[r] = vec_dot_q6_k_q8_k_row(&weights[r * bpr..(r + 1) * bpr], x, vnni);
        r += 1;
    }
}

/// Four Q6_K rows sharing one Q8_K activation vector.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are enabled.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_q6_k_q8_k_rows4(
    rows: [&[BlockQ6_K]; 4],
    x: &[BlockQ8_K],
    out: &mut [f32; 4],
    vnni: bool,
) {
    use core::arch::x86_64::*;
    debug_assert!(rows.iter().all(|r| r.len() == x.len()));
    let mut acc = [_mm256_setzero_ps(); 4];
    for i in 0..x.len() {
        if i + 1 < x.len() {
            for row in rows {
                _mm_prefetch(row.as_ptr().add(i + 1) as *const i8, _MM_HINT_T0);
            }
        }
        let mut q8_cache = [_mm256_setzero_si256(); 8];
        for (k, slot) in q8_cache.iter_mut().enumerate() {
            // SAFETY: Q8_K holds 256 bytes, loaded as 8 YMM registers.
            *slot = unsafe { _mm256_loadu_si256(x[i].qs.as_ptr().add(k * 32) as *const __m256i) };
        }
        // SAFETY: `bsums` is 16 i16 values.
        let q8sums = unsafe { _mm256_loadu_si256(x[i].bsums.as_ptr() as *const __m256i) };
        for r in 0..4 {
            let d = x[i].d * f16(rows[r][i].d);
            // SAFETY: `scales` is 16 i8 values.
            let scales = unsafe { _mm_loadu_si128(rows[r][i].scales.as_ptr() as *const __m128i) };
            let q8sclsub =
                _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales)), 5);
            let sumi = _mm256_sub_epi32(
                q6_k_block_sumi(&rows[r][i], x[i].qs.as_ptr(), Some(&q8_cache), vnni),
                q8sclsub,
            );
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for r in 0..4 {
        out[r] = hsum_ps(acc[r]);
    }
}

/// AVX2 Q8_0 activation quantization matching ggml rounding.
///
/// # Safety
/// Caller must ensure `avx2` is enabled.
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn quantize_row_q8_0(x: &[f32], blocks: &mut [BlockQ8_0]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(blocks.len() * QK8_0, x.len());
    let sign_mask = _mm256_set1_ps(-0.0);
    for (bi, block) in blocks.iter_mut().enumerate() {
        let off = bi * QK8_0;
        // SAFETY: each block covers 32 f32 values.
        let v0 = unsafe { _mm256_loadu_ps(x.as_ptr().add(off)) };
        let v1 = unsafe { _mm256_loadu_ps(x.as_ptr().add(off + 8)) };
        let v2 = unsafe { _mm256_loadu_ps(x.as_ptr().add(off + 16)) };
        let v3 = unsafe { _mm256_loadu_ps(x.as_ptr().add(off + 24)) };
        let m = _mm256_max_ps(
            _mm256_max_ps(
                _mm256_andnot_ps(sign_mask, v0),
                _mm256_andnot_ps(sign_mask, v1),
            ),
            _mm256_max_ps(
                _mm256_andnot_ps(sign_mask, v2),
                _mm256_andnot_ps(sign_mask, v3),
            ),
        );
        let mut tmp = [0.0_f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), m);
        let mut amax = tmp[0];
        for &v in &tmp[1..] {
            amax = amax.max(v);
        }
        let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let id = 1.0 / d;
        block.d = f32_to_f16(d);
        let vid = _mm256_set1_ps(id);
        for k in 0..QK8_0 {
            let q = (x[off + k] * id).round().clamp(-127.0, 127.0) as i8;
            block.qs[k] = q;
        }
        let _ = vid;
    }
}
