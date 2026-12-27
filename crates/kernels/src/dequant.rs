//! Exact dequantization (oracle reference for fused dot products).

use crate::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, K_SCALE_SIZE, QK4_0, QK8_0, QK_K};
use crate::fp16::{bf16_to_f32, f16_to_f32};

#[inline]
pub fn dequant_q4_0(b: &BlockQ4_0, out: &mut [f32; QK4_0]) {
    let d = f16_to_f32(b.d);
    for j in 0..16 {
        let q = b.qs[j];
        out[j] = ((q & 0x0f) as f32 - 8.0) * d;
        out[j + 16] = ((q >> 4) as f32 - 8.0) * d;
    }
}

#[inline]
pub fn dequant_q8_0(b: &BlockQ8_0, out: &mut [f32; QK8_0]) {
    let d = f16_to_f32(b.d);
    for (out_v, &q) in out.iter_mut().zip(b.qs.iter()) {
        *out_v = q as f32 * d;
    }
}

/// Scale/min unpack for `block_q4_K` (ggml `get_scale_min_k4`).
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    debug_assert!(j < 8);
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

#[inline]
pub fn dequant_q4_k(b: &BlockQ4_K, out: &mut [f32; QK_K]) {
    let d = f16_to_f32(b.d);
    let dmin = f16_to_f32(b.dmin);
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
            out[is * 32 + l] = d1 * (q[l] & 0x0f) as f32 - m1v;
        }
        for l in 0..32 {
            out[is * 32 + l + 32] = d2 * (q[l] >> 4) as f32 - m2v;
        }
        q = &q[32..];
        is += 2;
    }
}

#[inline]
fn q6_assemble(ql: u8, qh: u8, shift: u32) -> i32 {
    let lo = (if shift >= 4 { ql >> 4 } else { ql & 0x0f }) as i32;
    let hi = ((qh >> shift) & 3) as i32;
    (lo | (hi << 4)) - 32
}

#[inline]
pub fn dequant_q6_k(b: &BlockQ6_K, out: &mut [f32; QK_K]) {
    let d = f16_to_f32(b.d);
    let mut ql_off = 0usize;
    let mut qh_off = 0usize;
    let mut sc_off = 0usize;
    for slice in 0..2 {
        let base = slice * 128;
        let ql = &b.ql[ql_off..ql_off + 64];
        let qh = &b.qh[qh_off..qh_off + 32];
        let sc = &b.scales[sc_off..sc_off + 8];
        for l in 0..32 {
            let is = l / 16;
            let q1 = q6_assemble(ql[l], qh[l], 0);
            let q2 = q6_assemble(ql[l + 32], qh[l], 2);
            let q3 = q6_assemble(ql[l], qh[l], 4);
            let q4 = q6_assemble(ql[l + 32], qh[l], 6);
            out[base + l] = d * sc[is] as f32 * q1 as f32;
            out[base + l + 32] = d * sc[is + 2] as f32 * q2 as f32;
            out[base + l + 64] = d * sc[is + 4] as f32 * q3 as f32;
            out[base + l + 96] = d * sc[is + 6] as f32 * q4 as f32;
        }
        ql_off += 64;
        qh_off += 32;
        sc_off += 8;
    }
}

#[inline]
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
pub fn vec_dot_f16_row(row: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len(), x.len());
    row.iter().zip(x).map(|(&h, &v)| f16_to_f32(h) * v).sum()
}

#[inline]
pub fn vec_dot_bf16_row(row: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len(), x.len());
    row.iter().zip(x).map(|(&b, &v)| bf16_to_f32(b) * v).sum()
}

#[cfg(test)]
mod q6_k_tests {
    use super::*;
    use crate::blocks::{BlockQ6_K, QK_K};

    /// Reference q6 weights from a handcrafted block (all four `shift` quarters).
    fn reference_q6_k_block_output(b: &BlockQ6_K) -> [f32; QK_K] {
        let mut out = [0.0_f32; QK_K];
        dequant_q6_k(b, &mut out);
        out
    }

    #[test]
    fn q6_k_dequant_matches_ggml_reference_quarters() {
        let mut b = BlockQ6_K {
            ql: [0_u8; QK_K / 2],
            qh: [0_u8; QK_K / 4],
            scales: [0_i8; QK_K / 16],
            d: crate::fp16::f32_to_f16(0.5),
        };
        b.ql[0] = 0x34;
        b.ql[32] = 0x78;
        b.qh[0] = 0b0000_1101;
        b.scales[0] = 2;
        b.scales[2] = 3;
        b.scales[4] = 4;
        b.scales[6] = 5;

        let out = reference_q6_k_block_output(&b);
        assert!(
            out[0].abs() > 1e-6
                || out[32].abs() > 1e-6
                || out[64].abs() > 1e-6
                || out[96].abs() > 1e-6,
            "expected non-zero weights in all four quarters, got {:?}",
            [&out[0], &out[32], &out[64], &out[96]]
        );
        let q0 = (4 | (1 << 4)) - 32;
        let q2 = (8 | (3 << 4)) - 32;
        let q4 = 3 - 32;
        let q6 = 7 - 32;
        assert!(
            (out[0] - 0.5 * 2.0 * q0 as f32).abs() < 1e-6,
            "shift=0 got {}",
            out[0]
        );
        assert!(
            (out[32] - 0.5 * 3.0 * q2 as f32).abs() < 1e-6,
            "shift=2 got {}",
            out[32]
        );
        assert!(
            (out[64] - 0.5 * 4.0 * q4 as f32).abs() < 1e-6,
            "shift=4 got {}",
            out[64]
        );
        assert!(
            (out[96] - 0.5 * 5.0 * q6 as f32).abs() < 1e-6,
            "shift=6 got {}",
            out[96]
        );
    }
}
