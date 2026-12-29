//! Runtime SIMD dispatch.

use crate::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K};
#[cfg(not(target_arch = "aarch64"))]
use crate::dequant::vec_dot_f32 as vec_dot_f32_scalar;
use crate::scalar;

#[cfg(target_arch = "x86_64")]
fn cached_flag(slot: &std::sync::atomic::AtomicU8, detect: fn() -> bool) -> bool {
    use std::sync::atomic::Ordering;
    match slot.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = detect();
            slot.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn x86_simd_ready() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::AtomicU8;
        static SIMD: AtomicU8 = AtomicU8::new(0);
        cached_flag(&SIMD, || {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn x86_vnni_ready() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::atomic::AtomicU8;
        static VNNI: AtomicU8 = AtomicU8::new(0);
        x86_simd_ready() && cached_flag(&VNNI, cpu_has_avxvnni)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn cpu_has_avxvnni() -> bool {
    // CPUID.(EAX=7,ECX=1):EAX[4] is AVX-VNNI.
    // SAFETY: CPUID is available on all x86_64 CPUs this engine targets.
    // Newer rustc marks `__cpuid_count` safe; keep the block for 1.81.
    #[allow(unused_unsafe)]
    let leaf = unsafe { core::arch::x86_64::__cpuid_count(7, 1) };
    leaf.eax & (1 << 4) != 0
}

pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_f32(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 for this engine target.
        unsafe { crate::simd::neon::vec_dot_f32(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    vec_dot_f32_scalar(a, b)
}

pub fn vec_dot_q4_0_q8_0(a: &BlockQ4_0, b: &BlockQ8_0) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_vnni_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86_quant::vec_dot_q4_0_q8_0_vnni(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_0_q8_0(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 for this engine target.
        unsafe { crate::simd::neon::vec_dot_q4_0_q8_0(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::vec_dot_q4_0_q8_0(a, b)
}

/// Full-row Q4_0 x Q8_0 GEMV for one weight row.
pub fn dot_row_q4_0_q8_0(w: &[BlockQ4_0], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86_quant::vec_dot_q4_0_q8_0_row(w, x, x86_vnni_ready()) };
    }
    let mut acc = 0.0_f32;
    for (b, xb) in w.iter().zip(x) {
        acc += vec_dot_q4_0_q8_0(b, xb);
    }
    acc
}

/// Contiguous Q4_0 GEMV for `nrows` rows.
pub fn gemv_q4_0_q8_0(
    weights: &[BlockQ4_0],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_0],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        unsafe {
            crate::simd::x86_quant::gemv_q4_0_q8_0(weights, nrows, bpr, x, out, x86_vnni_ready());
        }
        return;
    }
    for r in 0..nrows {
        out[r] = dot_row_q4_0_q8_0(&weights[r * bpr..(r + 1) * bpr], x);
    }
}

/// Four-row Q4_0 GEMV sharing the quantized activation vector.
pub fn gemv_q4_0_q8_0_rows4(rows: [&[BlockQ4_0]; 4], x: &[BlockQ8_0], out: &mut [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        unsafe {
            crate::simd::x86_quant::gemv_q4_0_q8_0_rows4(rows, x, out, x86_vnni_ready());
        }
        return;
    }
    for r in 0..4 {
        out[r] = dot_row_q4_0_q8_0(rows[r], x);
    }
}

pub fn vec_dot_q4_0_f32(b: &BlockQ4_0, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_0_f32(b, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 for this engine target.
        unsafe { crate::simd::neon::vec_dot_q4_0_f32(b, x) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::vec_dot_q4_0_f32(b, x)
}

pub fn vec_dot_q8_0_f32(b: &BlockQ8_0, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q8_0_f32(b, x) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 for this engine target.
        unsafe { crate::simd::neon::vec_dot_q8_0_f32(b, x) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar::vec_dot_q8_0_f32(b, x)
}

pub fn vec_dot_q4_k_f32(b: &BlockQ4_K, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_k_f32(b, x) };
    }
    scalar::vec_dot_q4_k_f32_fused(b, x)
}

pub fn vec_dot_q4_k_q8_k(a: &BlockQ4_K, b: &BlockQ8_K) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q4_k_q8_k(a, b) };
    }
    crate::q8_k::vec_dot_q4_k_q8_k(a, b)
}

pub fn vec_dot_q6_k_q8_k(a: &BlockQ6_K, b: &BlockQ8_K) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86::vec_dot_q6_k_q8_k(a, b) };
    }
    crate::q8_k::vec_dot_q6_k_q8_k(a, b)
}

pub fn dot_row_q4_k_q8_k(w: &[BlockQ4_K], x: &[BlockQ8_K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86_quant::vec_dot_q4_k_q8_k_row(w, x, x86_vnni_ready()) };
    }
    let mut acc = 0.0_f32;
    for (b, xb) in w.iter().zip(x) {
        acc += vec_dot_q4_k_q8_k(b, xb);
    }
    acc
}

pub fn dot_row_q6_k_q8_k(w: &[BlockQ6_K], x: &[BlockQ8_K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return unsafe { crate::simd::x86_quant::vec_dot_q6_k_q8_k_row(w, x, x86_vnni_ready()) };
    }
    let mut acc = 0.0_f32;
    for (b, xb) in w.iter().zip(x) {
        acc += vec_dot_q6_k_q8_k(b, xb);
    }
    acc
}

pub fn gemv_q4_k_q8_k(
    weights: &[BlockQ4_K],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_K],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        unsafe {
            crate::simd::x86_quant::gemv_q4_k_q8_k(weights, nrows, bpr, x, out, x86_vnni_ready());
        }
        return;
    }
    for r in 0..nrows {
        out[r] = dot_row_q4_k_q8_k(&weights[r * bpr..(r + 1) * bpr], x);
    }
}

pub fn gemv_q6_k_q8_k(
    weights: &[BlockQ6_K],
    nrows: usize,
    bpr: usize,
    x: &[BlockQ8_K],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        unsafe {
            crate::simd::x86_quant::gemv_q6_k_q8_k(weights, nrows, bpr, x, out, x86_vnni_ready());
        }
        return;
    }
    for r in 0..nrows {
        out[r] = dot_row_q6_k_q8_k(&weights[r * bpr..(r + 1) * bpr], x);
    }
}

pub fn gemv_q4_k_q8_k_rows4(rows: [&[BlockQ4_K]; 4], x: &[BlockQ8_K], out: &mut [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        unsafe {
            crate::simd::x86_quant::gemv_q4_k_q8_k_rows4(rows, x, out, x86_vnni_ready());
        }
        return;
    }
    for r in 0..4 {
        out[r] = dot_row_q4_k_q8_k(rows[r], x);
    }
}

pub fn gemv_q6_k_q8_k_rows4(rows: [&[BlockQ6_K]; 4], x: &[BlockQ8_K], out: &mut [f32; 4]) {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        unsafe {
            crate::simd::x86_quant::gemv_q6_k_q8_k_rows4(rows, x, out, x86_vnni_ready());
        }
        return;
    }
    for r in 0..4 {
        out[r] = dot_row_q6_k_q8_k(rows[r], x);
    }
}

pub fn vec_dot_q6_k_f32(b: &BlockQ6_K, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86_simd_ready() {
        // SAFETY: CPU features checked above.
        return crate::simd::x86::vec_dot_q6_k_f32_simd(b, x);
    }
    scalar::vec_dot_q6_k_f32(b, x)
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
    for r in 0..nrows {
        let row = &matrix[r * ncols..(r + 1) * ncols];
        out[r] = vec_dot_f32(row, x);
    }
}

pub fn matvec_f16(matrix: &[u16], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    scalar::matvec_f16(matrix, nrows, ncols, x, out);
}

pub fn matvec_bf16(matrix: &[u16], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    scalar::matvec_bf16(matrix, nrows, ncols, x, out);
}
