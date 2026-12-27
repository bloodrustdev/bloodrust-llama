//! Activation quantization (oracle layout matches ggml `quantize_row_q8_0`).

use crate::blocks::{BlockQ8_0, QK8_0};
use crate::fp16::f32_to_f16;

/// Quantize `x[..n]` into `blocks` (ceil(n / QK8_0) blocks). Extra tail lanes are zeroed.
pub fn quantize_row_q8_0(x: &[f32], blocks: &mut [BlockQ8_0]) {
    let nblocks = blocks.len();
    debug_assert!(nblocks * QK8_0 >= x.len());
    #[cfg(target_arch = "x86_64")]
    if nblocks * QK8_0 == x.len()
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 checked above and the row length is an exact block multiple.
        unsafe { crate::simd::x86_quant::quantize_row_q8_0(x, blocks) };
        return;
    }
    for (bi, block) in blocks.iter_mut().enumerate().take(nblocks) {
        let off = bi * QK8_0;
        let end = (off + QK8_0).min(x.len());
        let slice = if off < x.len() { &x[off..end] } else { &[] };
        quantize_block_q8_0(slice, block);
        for q in block.qs.iter_mut().take(QK8_0).skip(slice.len()) {
            *q = 0;
        }
    }
}

#[inline]
pub fn quantize_block_q8_0(slice: &[f32], block: &mut BlockQ8_0) {
    let mut amax = 0.0_f32;
    for &v in slice {
        amax = amax.max(v.abs());
    }
    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let id = 1.0 / d;
    block.d = f32_to_f16(d);
    for (q, &v) in block.qs.iter_mut().zip(slice) {
        *q = (v * id).round().clamp(-127.0, 127.0) as i8;
    }
}
