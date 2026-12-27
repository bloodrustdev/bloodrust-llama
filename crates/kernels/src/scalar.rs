//! Scalar reference kernels (test oracle).

use crate::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, QK4_0, QK8_0, QK_K};
use crate::dequant::{
    dequant_q4_k, get_scale_min_k4, vec_dot_bf16_row, vec_dot_f16_row, vec_dot_f32,
};
use crate::fp16::f16_to_f32;

#[inline]
pub fn vec_dot_q4_0_q8_0(a: &BlockQ4_0, b: &BlockQ8_0) -> f32 {
    let d_a = f16_to_f32(a.d);
    let d_b = f16_to_f32(b.d);
    let mut sum = 0_i32;
    for j in 0..16 {
        let q = a.qs[j];
        let v0 = (q & 0x0f) as i32 - 8;
        let v1 = (q >> 4) as i32 - 8;
        sum += v0 * b.qs[j] as i32;
        sum += v1 * b.qs[j + 16] as i32;
    }
    (sum as f32) * d_a * d_b
}

#[inline]
pub fn vec_dot_q4_0_f32(b: &BlockQ4_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK4_0);
    let d = f16_to_f32(b.d);
    let mut acc = 0.0_f32;
    for j in 0..16 {
        let q = b.qs[j];
        let v0 = (q & 0x0f) as f32 - 8.0;
        let v1 = (q >> 4) as f32 - 8.0;
        acc += v0 * x[j] + v1 * x[j + 16];
    }
    acc * d
}

#[inline]
pub fn vec_dot_q8_0_f32(b: &BlockQ8_0, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK8_0);
    let d = f16_to_f32(b.d);
    let mut acc = 0.0_f32;
    for (j, &q) in b.qs.iter().enumerate().take(QK8_0) {
        acc += q as f32 * x[j];
    }
    acc * d
}

#[inline]
pub fn vec_dot_q4_k_f32(b: &BlockQ4_K, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK_K);
    let mut tmp = [0.0_f32; QK_K];
    dequant_q4_k(b, &mut tmp);
    vec_dot_f32(&tmp, x)
}

#[inline]
pub fn vec_dot_q6_k_f32(b: &BlockQ6_K, x: &[f32]) -> f32 {
    debug_assert!(x.len() >= QK_K);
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
        for l in 0..32 {
            let is = l / 16;
            let q1 = q6_q(ql[l], qh[l], 0);
            let q2 = q6_q(ql[l + 32], qh[l], 2);
            let q3 = q6_q(ql[l], qh[l], 4);
            let q4 = q6_q(ql[l + 32], qh[l], 6);
            acc += d * sc[is] as f32 * q1 as f32 * x[base_x + l];
            acc += d * sc[is + 2] as f32 * q2 as f32 * x[base_x + l + 32];
            acc += d * sc[is + 4] as f32 * q3 as f32 * x[base_x + l + 64];
            acc += d * sc[is + 6] as f32 * q4 as f32 * x[base_x + l + 96];
        }
        ql_off += 64;
        qh_off += 32;
        sc_off += 8;
    }
    acc
}

#[inline]
pub fn q6_q(ql: u8, qh: u8, shift: u32) -> i32 {
    let lo = (if shift >= 4 { ql >> 4 } else { ql & 0x0f }) as i32;
    let hi = ((qh >> shift) & 3) as i32;
    (lo | (hi << 4)) - 32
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
    debug_assert_eq!(x.len(), ncols);
    debug_assert_eq!(out.len(), nrows);
    for r in 0..nrows {
        let row = &matrix[r * ncols..(r + 1) * ncols];
        out[r] = vec_dot_f32(row, x);
    }
}

pub fn matvec_f16(matrix: &[u16], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(matrix.len(), nrows * ncols);
    for r in 0..nrows {
        let row = &matrix[r * ncols..(r + 1) * ncols];
        out[r] = vec_dot_f16_row(row, x);
    }
}

pub fn matvec_bf16(matrix: &[u16], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(matrix.len(), nrows * ncols);
    for r in 0..nrows {
        let row = &matrix[r * ncols..(r + 1) * ncols];
        out[r] = vec_dot_bf16_row(row, x);
    }
}

/// Fused Q4_K dot without full block dequant buffer (reference).
pub fn vec_dot_q4_k_f32_fused(b: &BlockQ4_K, x: &[f32]) -> f32 {
    let d = f16_to_f32(b.d);
    let dmin = f16_to_f32(b.dmin);
    let mut acc = 0.0_f32;
    let mut q = b.qs.as_slice();
    let mut is = 0usize;
    for _ in 0..4 {
        let (sc0, m0) = get_scale_min_k4(is, &b.scales);
        let (sc1, m1) = get_scale_min_k4(is + 1, &b.scales);
        let d1 = d * sc0 as f32;
        let m1v = dmin * m0 as f32;
        let d2 = d * sc1 as f32;
        let m2v = dmin * m1 as f32;
        for l in 0..32 {
            acc += (d1 * (q[l] & 0x0f) as f32 - m1v) * x[is * 32 + l];
            acc += (d2 * (q[l] >> 4) as f32 - m2v) * x[is * 32 + l + 32];
        }
        q = &q[32..];
        is += 2;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::dequant_q4_0;

    #[test]
    fn q4_k_fused_matches_dequant() {
        let b = BlockQ4_K {
            d: crate::fp16::f32_to_f16(0.02),
            dmin: crate::fp16::f32_to_f16(0.01),
            scales: [10, 20, 30, 40, 15, 25, 35, 45, 5, 6, 7, 8],
            qs: [0x12; QK_K / 2],
        };
        let x: Vec<f32> = (0..QK_K).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let a = vec_dot_q4_k_f32(&b, &x);
        let b_v = vec_dot_q4_k_f32_fused(&b, &x);
        assert!((a - b_v).abs() < 1e-6);
    }

    #[test]
    fn q4_0_matches_dequant_dot() {
        let block = BlockQ4_0 {
            d: crate::fp16::f32_to_f16(-0.125),
            qs: [
                0x89_u8, 0xab, 0xcd, 0xef, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11,
                0x22, 0x33, 0x44,
            ],
        };
        let x: [f32; QK4_0] = core::array::from_fn(|i| i as f32 * 0.1);
        let mut w = [0.0_f32; QK4_0];
        dequant_q4_0(&block, &mut w);
        let direct = vec_dot_f32(&w, &x);
        let fused = vec_dot_q4_0_f32(&block, &x);
        assert!((direct - fused).abs() < 1e-6);
    }
}
