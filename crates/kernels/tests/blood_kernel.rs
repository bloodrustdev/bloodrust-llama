#![cfg(feature = "blood-kernels")]

use core::ffi::c_void;
use kernels::blocks::{BlockQ4_0, QK4_0};
use kernels::dispatch::matvec_q4_0;
use kernels::ffi::{register_blood_hooks, BloodKernelHooks};
use kernels::fp16::f32_to_f16;
use kernels::scalar::matvec_q4_0 as scalar_matvec_q4_0;

extern "C" {
    fn bloodrust_q4_0_matvec(
        nrows: usize,
        ncols: usize,
        weight_blocks: *const c_void,
        x: *const f32,
        y: *mut f32,
    ) -> i32;
}

#[test]
fn blood_q4_0_matvec_matches_rust_oracle() {
    let rows: Vec<BlockQ4_0> = (0..3)
        .map(|i| BlockQ4_0 {
            d: f32_to_f16(0.02 + (i as f32) * 0.01),
            qs: [0x34_u8 | ((i * 3) as u8); 16],
        })
        .collect();
    let x: Vec<f32> = (0..QK4_0).map(|i| (i as f32) * 0.05 - 1.0).collect();
    let mut rust_out = vec![0.0_f32; rows.len()];
    scalar_matvec_q4_0(&rows, &x, &mut rust_out);
    let mut blood_out = vec![0.0_f32; rows.len()];
    // SAFETY: GGUF layout matches `BlockQ4_0`.
    let rc = unsafe {
        bloodrust_q4_0_matvec(
            rows.len(),
            QK4_0,
            rows.as_ptr() as *const c_void,
            x.as_ptr(),
            blood_out.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0);
    for (r, b) in rust_out.iter().zip(&blood_out) {
        assert!((r - b).abs() < 1e-5, "rust={r} blood={b}");
    }

    let hook = BloodKernelHooks {
        q4_0_matvec: Some(bloodrust_q4_0_matvec),
        q4_k_matvec: None,
    };
    register_blood_hooks(hook);
    let mut hooked = vec![0.0_f32; rows.len()];
    let hooks = kernels::blood_hooks();
    let f = hooks.q4_0_matvec.expect("hook set");
    let rc2 = unsafe {
        f(
            rows.len(),
            QK4_0,
            rows.as_ptr() as *const c_void,
            x.as_ptr(),
            hooked.as_mut_ptr(),
        )
    };
    assert_eq!(rc2, 0);
    for (a, b) in hooked.iter().zip(&blood_out) {
        assert!((a - b).abs() < 1e-6);
    }
    let mut disp = vec![0.0_f32; rows.len()];
    matvec_q4_0(&rows, &x, &mut disp);
    for (a, b) in disp.iter().zip(&rust_out) {
        assert!((a - b).abs() < 1e-5);
    }
}
