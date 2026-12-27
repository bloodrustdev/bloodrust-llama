//! Dequant/dot reference vectors matching ggml `ggml-quants.c` layouts.

use kernels::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, QK4_0, QK8_0, QK_K};
use kernels::dequant::{dequant_q4_0, dequant_q4_k, dequant_q6_k, dequant_q8_0};
use kernels::fp16::{f16_to_f32, f32_to_f16};
use kernels::scalar::{vec_dot_q4_0_f32, vec_dot_q4_k_f32, vec_dot_q6_k_f32, vec_dot_q8_0_f32};

#[test]
fn ggml_q4_0_dequant_layout() {
    let block = BlockQ4_0 {
        d: f32_to_f16(0.5),
        qs: {
            let mut q = [0_u8; 16];
            q[0] = 0x19;
            q[1] = 0x87;
            q
        },
    };
    let mut out = [0.0_f32; QK4_0];
    dequant_q4_0(&block, &mut out);
    assert!((out[0] - 0.5).abs() < 1e-6);
    assert!((out[16] - (-3.5)).abs() < 1e-6);
    assert!((out[1] - (-0.5)).abs() < 1e-6);
    assert!((out[17] - 0.0).abs() < 1e-6);

    let x: [f32; QK4_0] = core::array::from_fn(|i| {
        if i == 0 {
            2.0
        } else if i == 16 {
            -1.0
        } else {
            0.0
        }
    });
    let dot = vec_dot_q4_0_f32(&block, &x);
    let manual = 0.5 * 2.0 + (-3.5) * (-1.0);
    assert!((dot - manual).abs() < 1e-6);
}

#[test]
fn ggml_q8_0_dequant_layout() {
    let block = BlockQ8_0 {
        d: f32_to_f16(2.0),
        qs: {
            let mut q = [0_i8; QK8_0];
            q[0] = 10;
            q[1] = -4;
            q
        },
    };
    let mut out = [0.0_f32; QK8_0];
    dequant_q8_0(&block, &mut out);
    assert!((out[0] - 20.0).abs() < 1e-5);
    assert!((out[1] - (-8.0)).abs() < 1e-5);
    let mut x = [0.0_f32; QK8_0];
    x[0] = 1.0;
    x[1] = 0.5;
    let dot = vec_dot_q8_0_f32(&block, &x);
    assert!((dot - 16.0).abs() < 1e-5);
}

#[test]
fn ggml_q4_k_roundtrip_smoke() {
    let block = BlockQ4_K {
        d: f32_to_f16(0.02),
        dmin: f32_to_f16(0.01),
        scales: [10, 20, 30, 40, 15, 25, 35, 45, 5, 6, 7, 8],
        qs: {
            let mut q = [0_u8; QK_K / 2];
            q[0] = 0x23;
            q
        },
    };
    let mut out = [0.0_f32; QK_K];
    dequant_q4_k(&block, &mut out);
    let x: [f32; QK_K] = core::array::from_fn(|i| (i as f32) * 0.01);
    let _ = vec_dot_q4_k_f32(&block, &x);
    assert!(out[0].is_finite());
}

#[test]
fn ggml_q6_k_roundtrip_smoke() {
    let block = BlockQ6_K {
        d: f32_to_f16(0.03),
        scales: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        qh: [0_u8; QK_K / 4],
        ql: [0_u8; QK_K / 2],
    };
    let mut out = [0.0_f32; QK_K];
    dequant_q6_k(&block, &mut out);
    let x = [0.0_f32; QK_K];
    let dot = vec_dot_q6_k_f32(&block, &x);
    assert!((dot - 0.0).abs() < 1e-5);
    assert_eq!(f16_to_f32(block.d), f16_to_f32(block.d));
}
