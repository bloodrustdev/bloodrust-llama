//! Q8_K activation quantization and Q4_K/Q6_K × Q8_K dots (ggml oracle math).

use crate::blocks::{BlockQ4_K, BlockQ6_K, BlockQ8_K, QK_K};
use crate::fp16::f16_to_f32;

const KMASK1: u32 = 0x3f3f3f3f;
const KMASK2: u32 = 0x0f0f0f0f;
const KMASK3: u32 = 0x03030303;

/// Quantize `x[..n]` into `blocks` (`n` divisible by `QK_K`).
pub fn quantize_row_q8_k(x: &[f32], blocks: &mut [BlockQ8_K]) {
    let nblocks = blocks.len();
    debug_assert_eq!(nblocks * QK_K, x.len());
    for (bi, block) in blocks.iter_mut().enumerate() {
        let off = bi * QK_K;
        quantize_block_q8_k(&x[off..off + QK_K], block);
    }
}

pub fn quantize_block_q8_k(slice: &[f32], block: &mut BlockQ8_K) {
    debug_assert_eq!(slice.len(), QK_K);
    let mut amax = 0.0_f32;
    let mut max = 0.0_f32;
    for &v in slice {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax == 0.0 {
        block.d = 0.0;
        block.qs = [0; QK_K];
        block.bsums = [0; QK_K / 16];
        return;
    }
    let iscale = -127.0 / max;
    for (q, &v) in block.qs.iter_mut().zip(slice) {
        *q = (iscale * v).round().clamp(-127.0, 127.0) as i8;
    }
    for j in 0..QK_K / 16 {
        let mut sum = 0_i16;
        for ii in 0..16 {
            sum += block.qs[j * 16 + ii] as i16;
        }
        block.bsums[j] = sum;
    }
    block.d = 1.0 / iscale;
}

pub(crate) fn unpack_q4_k_scale_bytes(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut utmp = [0_u32; 4];
    utmp[0..3]
        .copy_from_slice(unsafe { core::slice::from_raw_parts(scales.as_ptr() as *const u32, 3) });
    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux;
    utmp[0] &= KMASK1;
    // SAFETY: ggml aliases `scales` at `&utmp[0]` and `mins` at `&utmp[2]` (8 bytes each).
    let sc_ptr = utmp.as_ptr() as *const u8;
    let mn_ptr = utmp[2..].as_ptr() as *const u8;
    let mut scales_out = [0_u8; 8];
    let mut mins_out = [0_u8; 8];
    scales_out.copy_from_slice(unsafe { core::slice::from_raw_parts(sc_ptr, 8) });
    mins_out.copy_from_slice(unsafe { core::slice::from_raw_parts(mn_ptr, 8) });
    (scales_out, mins_out)
}

/// Scalar ggml `ggml_vec_dot_q4_K_q8_K_generic`.
pub fn vec_dot_q4_k_q8_k(a: &BlockQ4_K, b: &BlockQ8_K) -> f32 {
    let (scales, mins) = unpack_q4_k_scale_bytes(&a.scales);
    let mut q4 = &a.qs[..];
    let mut q8 = &b.qs[..];

    let mut aux8 = [0_i8; QK_K];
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

    let mut aux32 = [0_i32; 8];
    let mut a_ptr = 0usize;
    for scale in &scales {
        let scale = *scale as i32;
        for _chunk in 0..4 {
            for l in 0..8 {
                aux32[l] += scale * (q8[l] as i32) * (aux8[a_ptr + l] as i32);
            }
            q8 = &q8[8..];
            a_ptr += 8;
        }
    }

    let d = f16_to_f32(a.d) * b.d;
    let dmin = f16_to_f32(a.dmin) * b.d;
    let mut sumf = 0.0_f32;
    for &v in &aux32 {
        sumf += d * v as f32;
    }
    sumf -= dmin * sumi as f32;
    sumf
}

/// Scalar ggml `ggml_vec_dot_q6_K_q8_K_generic`.
pub fn vec_dot_q6_k_q8_k(a: &BlockQ6_K, b: &BlockQ8_K) -> f32 {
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
    let mut aux32 = [0_i32; 8];
    let mut a_ptr = 0usize;
    for scale in &a.scales {
        let scale = *scale as i32;
        for _ in 0..2 {
            for l in 0..8 {
                aux32[l] += scale * (q8[l] as i32) * (aux8[a_ptr + l] as i32);
            }
            q8 = &q8[8..];
            a_ptr += 8;
        }
    }

    let d = f16_to_f32(a.d) * b.d;
    let mut sumf = 0.0_f32;
    for &v in &aux32 {
        sumf += d * v as f32;
    }
    sumf
}
