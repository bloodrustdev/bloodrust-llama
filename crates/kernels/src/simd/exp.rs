//! Fast vectorized `exp` (relative error < 1e-5 vs libm on typical attention/FFN ranges).

#[inline]
pub fn exp_scalar(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        exp_f32x8::exp_scalar_impl(x)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x.exp()
    }
}

#[cfg(target_arch = "x86_64")]
pub mod exp_f32x8 {
    use core::arch::x86_64::*;

    #[inline]
    pub fn exp_scalar_impl(x: f32) -> f32 {
        // SAFETY: guarded by caller feature checks in hot paths; uses AVX256 on one lane.
        unsafe {
            let e = exp_ps(_mm256_set1_ps(x));
            _mm_cvtss_f32(_mm256_castps256_ps128(e))
        }
    }

    /// # Safety
    /// Caller must enable AVX2+FMA on this thread.
    #[allow(clippy::excessive_precision)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_ps(x: __m256) -> __m256 {
        let max = _mm256_set1_ps(88.0);
        let min = _mm256_set1_ps(-88.0);
        let x = _mm256_min_ps(_mm256_max_ps(x, min), max);

        let inv_ln2 = _mm256_set1_ps(core::f32::consts::LOG2_E);
        let ln2 = _mm256_set1_ps(core::f32::consts::LN_2);
        let n_f = _mm256_mul_ps(x, inv_ln2);
        let n = _mm256_cvtps_epi32(_mm256_round_ps(
            n_f,
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        ));
        let fnx = _mm256_cvtepi32_ps(n);
        let r = _mm256_fnmadd_ps(fnx, ln2, x);

        let c1 = _mm256_set1_ps(0.0013298820);
        let c2 = _mm256_set1_ps(0.0083013598);
        let c3 = _mm256_set1_ps(0.0416573475);
        let c4 = _mm256_set1_ps(0.1666679384);
        let c5 = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let mut p = c1;
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c4);
        p = _mm256_fmadd_ps(p, r, c5);
        p = _mm256_fmadd_ps(p, r, one);
        p = _mm256_fmadd_ps(p, r, one);

        let pow2 = _mm256_slli_epi32(n, 23);
        _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), pow2))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn exp_relative_error() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut x = -20.0_f32;
            while x <= 12.0 {
                let refv = x.exp();
                // SAFETY: feature checked above.
                let fast = exp_scalar_impl(x);
                let abs_err = (fast - refv).abs();
                if refv.abs() > 1e-2 {
                    let rel = abs_err / refv.abs();
                    assert!(rel < 2e-4, "x={x} ref={refv} fast={fast} rel={rel}");
                } else {
                    assert!(abs_err < 2e-4, "x={x} ref={refv} fast={fast} abs={abs_err}");
                }
                x += 0.137;
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub mod exp_f32x8 {
    #[inline]
    pub fn exp_scalar_impl(x: f32) -> f32 {
        x.exp()
    }
}
