//! C-ABI hook signatures for optional Blood hot kernels (`blood-kernels` feature).

use core::ffi::c_void;
use std::sync::OnceLock;

/// Matches future `bloodrust_q4_0_matvec` linkage: `y = W @ x` with Q4_0 rows.
pub type BloodrustQ4_0MatvecFn = unsafe extern "C" fn(
    nrows: usize,
    ncols: usize,
    weight_blocks: *const c_void,
    x: *const f32,
    y: *mut f32,
) -> i32;

/// Matches future `bloodrust_q4_k_matvec` linkage.
pub type BloodrustQ4_KMatvecFn = unsafe extern "C" fn(
    nrows: usize,
    weight_blocks: *const c_void,
    x: *const f32,
    y: *mut f32,
) -> i32;

/// Resolved Blood kernel slots (Rust oracle remains authoritative in tests).
#[derive(Clone, Copy)]
pub struct BloodKernelHooks {
    pub q4_0_matvec: Option<BloodrustQ4_0MatvecFn>,
    pub q4_k_matvec: Option<BloodrustQ4_KMatvecFn>,
}

impl BloodKernelHooks {
    pub const fn empty() -> Self {
        Self {
            q4_0_matvec: None,
            q4_k_matvec: None,
        }
    }
}

static BLOOD_HOOKS: OnceLock<BloodKernelHooks> = OnceLock::new();

/// Register Blood kernel function pointers (call once at startup when linking Blood).
pub fn register_blood_hooks(hooks: BloodKernelHooks) {
    let _ = BLOOD_HOOKS.set(hooks);
}

/// Current hook table snapshot.
pub fn blood_hooks() -> BloodKernelHooks {
    *BLOOD_HOOKS.get_or_init(|| BloodKernelHooks::empty())
}

/// `extern "C"` symbol names exported for the Blood linker.
#[cfg(feature = "blood-kernels")]
mod abi_exports {
    use super::{BloodrustQ4_0MatvecFn, BloodrustQ4_KMatvecFn};

    #[used]
    static BLOODRUST_Q4_0_MATVEC_SYM: &str = "bloodrust_q4_0_matvec";

    #[used]
    static BLOODRUST_Q4_K_MATVEC_SYM: &str = "bloodrust_q4_k_matvec";

    #[allow(dead_code)]
    pub type ExportedQ4_0Matvec = BloodrustQ4_0MatvecFn;

    #[allow(dead_code)]
    pub type ExportedQ4_KMatvec = BloodrustQ4_KMatvecFn;
}
