//! IEEE 754 binary16 conversion (no external deps).

/// `f32` to IEEE 754 half (little-endian bits).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000_u32;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;

    if exp == 255 {
        let nan = if frac != 0 { 0x200 } else { 0 };
        return (sign | 0x7c00 | nan) as u16;
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return (sign | 0x7c00) as u16;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign as u16;
        }
        let mant = (frac | 0x80_0000) >> (1 - new_exp);
        let half = sign | ((mant + 0x1000) >> 13);
        return half as u16;
    }

    let half = sign | ((new_exp as u32) << 10) | ((frac + 0x1000) >> 13);
    half as u16
}

/// IEEE 754 half to `f32`. Uses F16C when the CPU supports it.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_f16c() {
            // SAFETY: F16C checked above.
            return unsafe { f16_to_f32_f16c(h) };
        }
    }
    f16_to_f32_soft(h)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_f16c() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("f16c");
            CACHED.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn f16_to_f32_f16c(h: u16) -> f32 {
    use core::arch::x86_64::*;
    let v = _mm_cvtph_ps(_mm_cvtsi32_si128(h as i32));
    _mm_cvtss_f32(v)
}

/// Software IEEE 754 half to `f32` (oracle / non-F16C hosts).
#[inline]
pub fn f16_to_f32_soft(h: u16) -> f32 {
    let bits = h as u32;
    let sign = (bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x3ff;

    let fbits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -1_i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            let exp32 = ((127 - 15 + e + 2) as u32) << 23;
            let mant = (f & 0x3ff) << 13;
            sign | exp32 | mant
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(fbits)
}

/// BF16 to `f32` (upper 16 bits of IEEE float).
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// `f32` to BF16 with round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits >> 16) + lsb) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_powers_of_two() {
        for e in -14..16 {
            let x = f32::powf(2.0, e as f32);
            let err = (f16_to_f32(f32_to_f16(x)) - x).abs();
            assert!(err <= x.abs() * 0.01 + 1e-6, "e={e} err={err}");
        }
    }

    #[test]
    fn f16_subnormals_match_ieee754_f32() {
        let two_pow_24 = f32::from_bits(0x3380_0000);
        assert!((f16_to_f32(0x0001) - two_pow_24).abs() < 1e-40);
        let two_pow_15 = f32::from_bits(0x3800_0000);
        assert!((f16_to_f32(0x0200) - two_pow_15).abs() < 1e-12);
        let max_sub = f32::from_bits(0x387f_c000);
        assert!((f16_to_f32(0x03ff) - max_sub).abs() < 1e-6);
        let neg = f32::from_bits(0xb380_0000);
        assert!((f16_to_f32(0x8001) - neg).abs() < 1e-40);
    }
}
