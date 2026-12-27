use kernels::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, QK4_0, QK8_0, QK_K};
use kernels::dequant::{dequant_q4_0, dequant_q4_k, dequant_q6_k, dequant_q8_0, vec_dot_f32};
use kernels::dispatch::{
    matvec_q4_0, vec_dot_f32 as vec_dot_f32_disp, vec_dot_q4_0_f32, vec_dot_q4_0_q8_0,
    vec_dot_q4_k_f32, vec_dot_q4_k_q8_k, vec_dot_q6_k_f32, vec_dot_q6_k_q8_k, vec_dot_q8_0_f32,
};
use kernels::fp16::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use kernels::kv_cache::KvCache;
use kernels::q8_k::{self, quantize_row_q8_k};
use kernels::quantize::quantize_block_q8_0;
use kernels::scalar::{self, matvec_bf16, matvec_f16, matvec_f32, matvec_q4_k, matvec_q6_k};
use kernels::transform::{
    grouped_query_attention_step, grouped_query_attention_step_kv_f16, rmsnorm, rope_inplace, silu,
    softmax_inplace, swiglu_inplace,
};

const EPS_PARITY: f32 = 1e-4;

fn max_abs_err(a: f32, b: f32) -> f32 {
    (a - b).abs()
}

fn quantize_q4_0_block(weights: &[f32; QK4_0]) -> BlockQ4_0 {
    let mut max = 0.0_f32;
    for &w in weights {
        max = max.max(w.abs());
    }
    let d = if max > 0.0 { -max / 8.0 } else { 1.0 };
    let id = 1.0 / d;
    let mut qs = [0_u8; 16];
    for j in 0..16 {
        let q0 = (weights[j] * id + 8.5).round().clamp(0.0, 15.0) as u8;
        let q1 = (weights[j + 16] * id + 8.5).round().clamp(0.0, 15.0) as u8;
        qs[j] = q0 | (q1 << 4);
    }
    BlockQ4_0 {
        d: f32_to_f16(d),
        qs,
    }
}

fn quantize_q8_0_block(weights: &[f32; QK8_0]) -> BlockQ8_0 {
    let mut amax = 0.0_f32;
    for &w in weights {
        amax = amax.max(w.abs());
    }
    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let mut qs = [0_i8; QK8_0];
    for (i, w) in weights.iter().enumerate() {
        qs[i] = (w / d).round().clamp(-127.0, 127.0) as i8;
    }
    BlockQ8_0 {
        d: f32_to_f16(d),
        qs,
    }
}

#[test]
fn simd_scalar_parity_q4_0_random() {
    let mut rng = 0xC0FFEE_u64;
    for _ in 0..64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut w = [0.0_f32; QK4_0];
        let mut x = [0.0_f32; QK4_0];
        for i in 0..QK4_0 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            w[i] = ((rng >> 32) as i32 as f32) / 2147483648.0;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            x[i] = ((rng >> 32) as i32 as f32) / 2147483648.0;
        }
        let b = quantize_q4_0_block(&w);
        let scalar = scalar::vec_dot_q4_0_f32(&b, &x);
        let simd = vec_dot_q4_0_f32(&b, &x);
        assert!(
            max_abs_err(scalar, simd) < EPS_PARITY,
            "scalar={scalar} simd={simd}"
        );
    }
}

#[test]
fn simd_scalar_parity_q8_0_edge_lengths() {
    let lengths = [7usize, 31, 32, 33];
    for &len in &lengths {
        let mut x = vec![0.0_f32; len];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 - 3.0) * 0.25;
        }
        if len >= QK8_0 {
            let mut w = [0.0_f32; QK8_0];
            w.copy_from_slice(&x[..QK8_0]);
            let b = quantize_q8_0_block(&w);
            let scalar = scalar::vec_dot_q8_0_f32(&b, &w);
            let simd = vec_dot_q8_0_f32(&b, &w);
            assert!(max_abs_err(scalar, simd) < EPS_PARITY);
        }
        let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.1).collect();
        let b_vec: Vec<f32> = (0..len).map(|i| (len - i) as f32 * 0.02).collect();
        let scalar = vec_dot_f32(&a, &b_vec);
        let simd = vec_dot_f32_disp(&a, &b_vec);
        assert!(max_abs_err(scalar, simd) < EPS_PARITY);
    }
}

#[test]
fn simd_scalar_parity_q4_0_q8_0() {
    let w: [f32; QK4_0] = core::array::from_fn(|i| (i as f32 - 12.0) * 0.07);
    let x: [f32; QK4_0] = core::array::from_fn(|i| (i as f32) * 0.11 - 2.0);
    let b = quantize_q4_0_block(&w);
    let mut qb = BlockQ8_0 {
        d: 0,
        qs: [0; QK8_0],
    };
    quantize_block_q8_0(&x, &mut qb);
    let scalar = scalar::vec_dot_q4_0_q8_0(&b, &qb);
    let simd = vec_dot_q4_0_q8_0(&b, &qb);
    assert!(
        max_abs_err(scalar, simd) < 1e-5,
        "scalar={scalar} simd={simd}"
    );
}

#[test]
fn q4_0_q8_0_matches_f32_dot() {
    let w: [f32; QK4_0] = core::array::from_fn(|i| (i as f32 - 12.0) * 0.07);
    let x: [f32; QK4_0] = core::array::from_fn(|i| (i as f32) * 0.11 - 2.0);
    let b = quantize_q4_0_block(&w);
    let mut qb = BlockQ8_0 {
        d: 0,
        qs: [0; QK8_0],
    };
    quantize_block_q8_0(&x, &mut qb);
    let f32_dot = vec_dot_q4_0_f32(&b, &x);
    let q_dot = vec_dot_q4_0_q8_0(&b, &qb);
    assert!((f32_dot - q_dot).abs() < 1e-1, "{f32_dot} vs {q_dot}");
}

#[test]
fn negative_scale_q4_0_parity() {
    let b = BlockQ4_0 {
        d: f32_to_f16(-0.5),
        qs: [0xFF; 16],
    };
    let x = [1.0_f32; QK4_0];
    let scalar = scalar::vec_dot_q4_0_f32(&b, &x);
    let simd = vec_dot_q4_0_f32(&b, &x);
    assert!(max_abs_err(scalar, simd) < EPS_PARITY);
}

#[test]
fn q4_k_q6_k_dequant_matvec_parity() {
    let b4 = BlockQ4_K {
        d: f32_to_f16(0.02),
        dmin: f32_to_f16(0.01),
        scales: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        qs: core::array::from_fn(|i| (i % 256) as u8),
    };
    let b6 = BlockQ6_K {
        ql: core::array::from_fn(|i| ((i * 3) % 256) as u8),
        qh: core::array::from_fn(|i| ((i * 5) % 256) as u8),
        scales: core::array::from_fn(|i| ((i as i32 - 8) as i8).clamp(-127, 127)),
        d: f32_to_f16(0.03),
    };
    let x: Vec<f32> = (0..QK_K).map(|i| (i as f32 * 0.013).sin()).collect();
    let mut w4 = [0.0_f32; QK_K];
    dequant_q4_k(&b4, &mut w4);
    let fused = scalar::vec_dot_q4_k_f32_fused(&b4, &x);
    let dequant_dot = vec_dot_f32(&w4, &x);
    assert!(max_abs_err(fused, dequant_dot) < EPS_PARITY);

    let mut w6 = [0.0_f32; QK_K];
    dequant_q6_k(&b6, &mut w6);
    let v6_scalar = scalar::vec_dot_q6_k_f32(&b6, &x);
    assert!(max_abs_err(v6_scalar, vec_dot_f32(&w6, &x)) < EPS_PARITY);
    let v6 = vec_dot_q6_k_f32(&b6, &x);
    assert!(max_abs_err(v6_scalar, v6) < EPS_PARITY);
    let simd_q4 = vec_dot_q4_k_f32(&b4, &x);
    assert!(max_abs_err(fused, simd_q4) < EPS_PARITY);

    let mut out = [0.0_f32; 1];
    matvec_q4_k(&[b4], &x, &mut out);
    assert!(max_abs_err(out[0], fused) < EPS_PARITY);
    matvec_q6_k(&[b6], &x, &mut out);
    assert!(max_abs_err(out[0], v6) < EPS_PARITY);
}

#[test]
fn q4_k_q6_k_q8_k_dot_matches_scalar() {
    let b4 = BlockQ4_K {
        d: f32_to_f16(0.02),
        dmin: f32_to_f16(0.01),
        scales: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        qs: core::array::from_fn(|i| (i % 256) as u8),
    };
    let b6 = BlockQ6_K {
        ql: core::array::from_fn(|i| ((i * 3) % 256) as u8),
        qh: core::array::from_fn(|i| ((i * 5) % 256) as u8),
        scales: core::array::from_fn(|i| ((i as i32 - 8) as i8).clamp(-127, 127)),
        d: f32_to_f16(0.03),
    };
    let x: Vec<f32> = (0..QK_K).map(|i| (i as f32 * 0.013).sin()).collect();
    let mut qb = BlockQ8_K {
        d: 0.0,
        qs: [0; QK_K],
        bsums: [0; QK_K / 16],
    };
    quantize_row_q8_k(&x, std::slice::from_mut(&mut qb));

    let q4_scalar = q8_k::vec_dot_q4_k_q8_k(&b4, &qb);
    let q4_simd = vec_dot_q4_k_q8_k(&b4, &qb);
    assert!(
        max_abs_err(q4_scalar, q4_simd) < 1e-4,
        "q4_K q8_K scalar={q4_scalar} simd={q4_simd}"
    );
    let fused = scalar::vec_dot_q4_k_f32_fused(&b4, &x);
    assert!(
        max_abs_err(q4_scalar, fused) < 0.15,
        "{q4_scalar} vs {fused}"
    );

    let q6_scalar = q8_k::vec_dot_q6_k_q8_k(&b6, &qb);
    let q6_simd = vec_dot_q6_k_q8_k(&b6, &qb);
    assert!(
        max_abs_err(q6_scalar, q6_simd) < 1e-4,
        "q6_K q8_K scalar={q6_scalar} simd={q6_simd}"
    );
}

#[test]
fn f16_bf16_matvec_matches_reference() {
    let ncols = 11;
    let nrows = 3;
    let matrix_f16: Vec<u16> = (0..nrows * ncols)
        .map(|i| f32_to_f16(i as f32 * 0.05))
        .collect();
    let matrix_bf16: Vec<u16> = (0..nrows * ncols)
        .map(|i| f32_to_bf16(i as f32 * 0.05))
        .collect();
    let x: Vec<f32> = (0..ncols).map(|i| (i as f32).cos()).collect();
    let mut out = vec![0.0_f32; nrows];
    matvec_f16(&matrix_f16, nrows, ncols, &x, &mut out);
    let flat_f32: Vec<f32> = matrix_f16.iter().map(|h| f16_to_f32(*h)).collect();
    let mut ref_out = vec![0.0_f32; nrows];
    matvec_f32(&flat_f32, nrows, ncols, &x, &mut ref_out);
    for i in 0..nrows {
        assert!(max_abs_err(out[i], ref_out[i]) < 1e-3);
    }
    matvec_bf16(&matrix_bf16, nrows, ncols, &x, &mut out);
    let flat_bf32: Vec<f32> = matrix_bf16.iter().map(|b| bf16_to_f32(*b)).collect();
    matvec_f32(&flat_bf32, nrows, ncols, &x, &mut ref_out);
    for i in 0..nrows {
        assert!(max_abs_err(out[i], ref_out[i]) < 1e-2);
    }
}

#[test]
fn transformer_primitives_reference() {
    let x = [1.0_f32, -2.0, 3.0, 4.0];
    let w = [0.5_f32, 1.5, 1.0, 2.0];
    let mut out = [0.0; 4];
    rmsnorm(&mut out, &x, &w, 1e-5);
    let rms = ((1.0_f32 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-5).sqrt();
    for i in 0..4 {
        assert!((out[i] - x[i] / rms * w[i]).abs() < 1e-5);
    }

    let gate = [1.0_f32, -1.0, 0.0];
    let up = [2.0_f32, 3.0, 4.0];
    let mut g = gate;
    swiglu_inplace(&mut g, &up);
    for i in 0..3 {
        assert!((g[i] - silu(gate[i]) * up[i]).abs() < 1e-5);
    }

    let mut sm = [1000.0_f32, 1001.0, 1000.5];
    softmax_inplace(&mut sm);
    let e0 = 1.0_f32;
    let e1 = (1.0_f32).exp();
    let e2 = (0.5_f32).exp();
    let sum = e0 + e1 + e2;
    assert!((sm[0] - e0 / sum).abs() < 1e-5);
}

#[test]
fn rope_interleaved_and_neox() {
    let head_dim = 8;
    let n_heads = 1;
    let n_kv = 1;
    let freq = 10000.0;
    let mut q = [1.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let mut k = q;
    rope_inplace(&mut q, &mut k, 2, head_dim, n_heads, n_kv, freq, false);
    let theta = 2.0_f32 / freq.powf(0.0 / head_dim as f32);
    let (sin, cos) = theta.sin_cos();
    let x0 = 1.0_f32;
    let x1 = 0.0_f32;
    let e0 = x0 * cos - x1 * sin;
    let e1 = x0 * sin + x1 * cos;
    assert!((q[0] - e0).abs() < 1e-5);
    assert!((q[1] - e1).abs() < 1e-5);

    let mut q2 = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut k2 = q2;
    rope_inplace(&mut q2, &mut k2, 1, head_dim, n_heads, n_kv, freq, true);
    let theta = 1.0 / freq.powf(0.0 / head_dim as f32);
    let (sin, cos) = theta.sin_cos();
    let a = q2[0];
    let b = q2[4];
    assert!((a - (1.0 * cos - 5.0 * sin)).abs() < 1e-4);
    assert!((b - (1.0 * sin + 5.0 * cos)).abs() < 1e-4);
}

#[test]
fn kv_cache_and_gqa_attention() {
    let n_layers = 1;
    let n_kv_heads = 2;
    let head_dim = 4;
    let n_heads = 4;
    const CAPACITY: usize = 8;
    let mut cache = KvCache::new(n_layers, n_kv_heads, head_dim, CAPACITY, true);

    let k_t0 = [1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let v_t0 = [1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    cache.write_layer_kv_f32(0, &k_t0, &v_t0);
    cache.advance_token();

    let scale = 1.0 / (head_dim as f32).sqrt();
    let q = [
        1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    ];
    let mut out = [0.0_f32; 16];
    let mut scratch = [0.0_f32; CAPACITY];
    let k_sl = cache.layer_k_f16(0);
    let v_sl = cache.layer_v_f16(0);
    grouped_query_attention_step_kv_f16(
        &mut out,
        &q,
        k_sl,
        v_sl,
        0,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        &mut scratch,
    );
    let mut k_f32 = vec![0.0_f32; cache.len() * n_kv_heads * head_dim];
    let mut v_f32 = k_f32.clone();
    cache.layer_k_f32_scratch(0, &mut k_f32);
    cache.layer_v_f32_scratch(0, &mut v_f32);
    let mut out_ref = [0.0_f32; 16];
    grouped_query_attention_step(
        &mut out_ref,
        &q,
        &k_f32,
        &v_f32,
        0,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        &mut scratch,
    );
    for i in 0..16 {
        assert!(max_abs_err(out[i], out_ref[i]) < 1e-3, "i={i}");
    }

    cache.adopt_prefix(1, 10);
    assert_eq!(cache.next_pos(), 11);
}

#[test]
fn matvec_q4_0_rows() {
    let w0 = quantize_q4_0_block(&core::array::from_fn(|i| i as f32 * 0.03));
    let w1 = quantize_q4_0_block(&core::array::from_fn(|i| (i as f32 - 10.0) * 0.02));
    let x: [f32; QK4_0] = core::array::from_fn(|i| (i as f32).sin());
    let mut out = [0.0_f32; 2];
    matvec_q4_0(&[w0, w1], &x, &mut out);
    let mut a0 = [0.0_f32; QK4_0];
    let mut a1 = [0.0_f32; QK4_0];
    dequant_q4_0(&w0, &mut a0);
    dequant_q4_0(&w1, &mut a1);
    assert!((out[0] - vec_dot_f32(&a0, &x)).abs() < 1e-3);
    assert!((out[1] - vec_dot_f32(&a1, &x)).abs() < 1e-3);
}

#[test]
fn q8_0_dequant_roundtrip_error_bounded() {
    let weights = core::array::from_fn(|i| ((i as f32) - 15.5) * 0.08);
    let b = quantize_q8_0_block(&weights);
    let mut out = [0.0_f32; QK8_0];
    dequant_q8_0(&b, &mut out);
    for i in 0..QK8_0 {
        assert!((out[i] - weights[i]).abs() < 0.2);
    }
}
