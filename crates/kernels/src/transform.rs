//! Transformer math primitives (zero-allocation hot paths).

/// RMSNorm: `out[i] = x[i] / rms * weight[i]`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(weight.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if simd_math_ready() && x.len() >= 8 {
        // SAFETY: AVX2+FMA checked above.
        unsafe { rmsnorm_avx2(out, x, weight, eps) };
        return;
    }
    rmsnorm_scalar(out, x, weight, eps);
}

fn rmsnorm_scalar(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let mut sum = 0.0_f32;
    for &v in x {
        sum += v * v;
    }
    let rms = (sum / x.len() as f32 + eps).sqrt();
    let inv = 1.0 / rms;
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_avx2(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    use core::arch::x86_64::*;
    let n = x.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        acc = _mm256_fmadd_ps(v, v, acc);
        i += 8;
    }
    let mut tmp = [0.0_f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut sum = tmp.iter().sum::<f32>();
    while i < n {
        sum += x[i] * x[i];
        i += 1;
    }
    let inv = 1.0 / (sum / n as f32 + eps).sqrt();
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        let vx = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        let vw = unsafe { _mm256_loadu_ps(weight.as_ptr().add(i)) };
        let o = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw);
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), o) };
        i += 8;
    }
    while i < n {
        out[i] = x[i] * inv * weight[i];
        i += 1;
    }
}

/// `out[i] += x[i]` residual add.
pub fn add_inplace(out: &mut [f32], x: &[f32]) {
    debug_assert_eq!(out.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if simd_math_ready() && out.len() >= 8 {
        // SAFETY: AVX2+FMA checked above.
        unsafe { add_inplace_avx2(out, x) };
        return;
    }
    for (o, &v) in out.iter_mut().zip(x) {
        *o += v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_inplace_avx2(out: &mut [f32], x: &[f32]) {
    use core::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        let a = unsafe { _mm256_loadu_ps(out.as_ptr().add(i)) };
        let b = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(a, b)) };
        i += 8;
    }
    while i < n {
        out[i] += x[i];
        i += 1;
    }
}

/// `out[i] += w * v[i]`.
pub fn axpy_inplace(out: &mut [f32], w: f32, v: &[f32]) {
    debug_assert_eq!(out.len(), v.len());
    #[cfg(target_arch = "x86_64")]
    if simd_math_ready() && out.len() >= 8 {
        // SAFETY: AVX2+FMA checked above.
        unsafe { axpy_inplace_avx2(out, w, v) };
        return;
    }
    for (o, &vi) in out.iter_mut().zip(v) {
        *o += w * vi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_inplace_avx2(out: &mut [f32], w: f32, v: &[f32]) {
    use core::arch::x86_64::*;
    let n = out.len();
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n.
        let a = unsafe { _mm256_loadu_ps(out.as_ptr().add(i)) };
        let b = unsafe { _mm256_loadu_ps(v.as_ptr().add(i)) };
        unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_fmadd_ps(vw, b, a)) };
        i += 8;
    }
    while i < n {
        out[i] += w * v[i];
        i += 1;
    }
}

/// SiLU activation.
#[inline]
pub fn silu(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd_math_ready() {
        return simd_silu(x);
    }
    x / (1.0 + (-x).exp())
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn simd_math_ready() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn simd_silu(x: f32) -> f32 {
    use crate::simd::exp::exp_scalar;
    x / (1.0 + exp_scalar(-x))
}

/// SwiGLU in-place: `gate[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if simd_math_ready() && gate.len() >= 8 {
        // SAFETY: AVX2+FMA checked above.
        unsafe { swiglu_inplace_avx2(gate, up) };
        return;
    }
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_inplace_avx2(gate: &mut [f32], up: &[f32]) {
    use crate::simd::exp::exp_f32x8::exp_ps;
    use core::arch::x86_64::*;
    let mut i = 0usize;
    let n = gate.len();
    let one = _mm256_set1_ps(1.0);
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.as_ptr().add(i));
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        let e = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
        let silu = _mm256_div_ps(g, _mm256_add_ps(one, e));
        let out = _mm256_mul_ps(silu, u);
        _mm256_storeu_ps(gate.as_mut_ptr().add(i), out);
        i += 8;
    }
    while i < n {
        gate[i] = silu(gate[i]) * up[i];
        i += 1;
    }
}

/// Stable softmax in-place.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd_math_ready() && x.len() >= 8 {
        // SAFETY: AVX2+FMA checked above.
        unsafe { softmax_inplace_avx2(x) };
        return;
    }
    softmax_inplace_scalar(x);
}

#[inline]
fn softmax_inplace_scalar(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_inplace_avx2(x: &mut [f32]) {
    use crate::simd::exp::exp_f32x8::exp_ps;
    use core::arch::x86_64::*;
    let n = x.len();
    let mut max = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        max = _mm256_max_ps(max, v);
        i += 8;
    }
    let mut tmp = [0.0_f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), max);
    let mut max_s = tmp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    while i < n {
        max_s = max_s.max(x[i]);
        i += 1;
    }
    let vmax = _mm256_set1_ps(max_s);
    let mut sum = 0.0_f32;
    i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let e = exp_ps(_mm256_sub_ps(v, vmax));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), e);
        _mm256_storeu_ps(tmp.as_mut_ptr(), e);
        sum += tmp.iter().sum::<f32>();
        i += 8;
    }
    while i < n {
        let e = crate::simd::exp::exp_scalar(x[i] - max_s);
        x[i] = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    let vinv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(v, vinv));
        i += 8;
    }
    while i < n {
        x[i] *= inv;
        i += 1;
    }
}

/// Rotary position embedding in-place on `q` and `k`.
///
/// `neox_style == false`: Llama interleaved pairs `(i, i + head_dim/2)`.
/// `neox_style == true`: GPT-NeoX / Qwen split-half layout.
#[allow(clippy::too_many_arguments)]
pub fn rope_inplace(
    q: &mut [f32],
    k: &mut [f32],
    pos: usize,
    head_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    freq_base: f32,
    neox_style: bool,
) {
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(k.len(), n_kv_heads * head_dim);
    apply_rope_buffer(q, pos, head_dim, n_heads, freq_base, neox_style);
    apply_rope_buffer(k, pos, head_dim, n_kv_heads, freq_base, neox_style);
}

fn apply_rope_buffer(
    buf: &mut [f32],
    pos: usize,
    head_dim: usize,
    n_heads: usize,
    freq_base: f32,
    neox_style: bool,
) {
    let half = head_dim / 2;
    let mut denom = [0.0_f32; 256];
    debug_assert!(half <= denom.len());
    for (i, slot) in denom.iter_mut().enumerate().take(half) {
        *slot = freq_base.powf((2 * i) as f32 / head_dim as f32);
    }
    for h in 0..n_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        if neox_style {
            for (i, &d) in denom.iter().enumerate().take(half) {
                let theta = pos as f32 / d;
                let (sin, cos) = theta.sin_cos();
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * cos - x1 * sin;
                head[i + half] = x0 * sin + x1 * cos;
            }
        } else {
            for (i, &d) in denom.iter().enumerate().take(half) {
                let theta = pos as f32 / d;
                let (sin, cos) = theta.sin_cos();
                let i0 = 2 * i;
                let i1 = 2 * i + 1;
                let x0 = head[i0];
                let x1 = head[i1];
                head[i0] = x0 * cos - x1 * sin;
                head[i1] = x0 * sin + x1 * cos;
            }
        }
    }
}

/// Single-token GQA decode attention step.
///
/// `q` has shape `[n_heads, head_dim]`. KV cache rows are `[seq_len, n_kv_heads, head_dim]`
/// for positions `0..=pos` (inclusive). `attn_scratch` must hold at least `pos + 1` floats
/// (reused per head; no heap allocation).
#[allow(clippy::too_many_arguments)]
pub fn grouped_query_attention_step(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    attn_scratch: &mut [f32],
) {
    let seq_len = pos + 1;
    debug_assert_eq!(q.len(), n_heads * head_dim);
    debug_assert_eq!(out.len(), n_heads * head_dim);
    debug_assert!(k_cache.len() >= seq_len * n_kv_heads * head_dim);
    debug_assert_eq!(k_cache.len(), v_cache.len());
    debug_assert!(attn_scratch.len() >= seq_len);
    let n_rep = n_heads / n_kv_heads;
    debug_assert_eq!(n_heads % n_kv_heads, 0);

    let scores = &mut attn_scratch[..seq_len];
    for h in 0..n_heads {
        let kv_h = h / n_rep;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        for (t, score) in scores.iter_mut().enumerate().take(seq_len) {
            let k_off = (t * n_kv_heads + kv_h) * head_dim;
            let k_vec = &k_cache[k_off..k_off + head_dim];
            *score = scale * crate::dispatch::vec_dot_f32(q_head, k_vec);
        }
        softmax_inplace(scores);
        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0);
        for (t, &w) in scores.iter().enumerate().take(seq_len) {
            let v_off = (t * n_kv_heads + kv_h) * head_dim;
            let v_vec = &v_cache[v_off..v_off + head_dim];
            axpy_inplace(out_head, w, v_vec);
        }
    }
}

/// GQA step with FP16 KV storage (dequant on the fly).
#[allow(clippy::too_many_arguments)]
pub fn grouped_query_attention_step_kv_f16(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    pos: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    attn_scratch: &mut [f32],
) {
    let seq_len = pos + 1;
    debug_assert!(attn_scratch.len() >= seq_len);
    let scores = &mut attn_scratch[..seq_len];
    let n_rep = n_heads / n_kv_heads;
    for h in 0..n_heads {
        let kv_h = h / n_rep;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        for (t, score) in scores.iter_mut().enumerate().take(seq_len) {
            let k_off = (t * n_kv_heads + kv_h) * head_dim;
            *score = scale * dot_q_f16_cache(q_head, &k_cache[k_off..k_off + head_dim]);
        }
        softmax_inplace(scores);
        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0);
        for (t, &w) in scores.iter().enumerate().take(seq_len) {
            let v_off = (t * n_kv_heads + kv_h) * head_dim;
            for i in 0..head_dim {
                out_head[i] += w * crate::fp16::f16_to_f32(v_cache[v_off + i]);
            }
        }
    }
}

#[inline]
fn dot_q_f16_cache(q: &[f32], k_f16: &[u16]) -> f32 {
    q.iter()
        .zip(k_f16)
        .map(|(&qv, &kv)| qv * crate::fp16::f16_to_f32(kv))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_reference() {
        let x = [1.0_f32, 2.0, 3.0];
        let w = [1.0, 1.0, 1.0];
        let eps = 1e-5;
        let mut out = [0.0; 3];
        rmsnorm(&mut out, &x, &w, eps);
        let rms = ((1.0 + 4.0 + 9.0) / 3.0 + eps).sqrt();
        for i in 0..3 {
            assert!((out[i] - x[i] / rms).abs() < 1e-5);
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0_f32, 2.0, 3.0];
        softmax_inplace(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
    }
}
