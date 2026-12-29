use crate::{weights::WeightMatrix, EngineError, Result};
use std::{collections::HashMap, ffi::c_void};
// SAFETY: declarations match the owned Objective-C bridge and its C ABI.
extern "C" {
    fn br_metal_new(bytes: *const u8, length: usize) -> *mut c_void;
    fn br_metal_free(c: *mut c_void);
    fn br_metal_weight(c: *mut c_void, data: *const u8, len: usize) -> *mut c_void;
    fn br_metal_release(b: *mut c_void);
    fn br_metal_mv(
        c: *mut c_void,
        w: *mut c_void,
        x: *const f32,
        y: *mut f32,
        cols: u32,
        rows: u32,
        ty: u32,
    ) -> i32;
}
pub(crate) struct Metal {
    context: *mut c_void,
    weights: HashMap<usize, *mut c_void>,
}
impl Metal {
    pub fn new() -> Result<Self> {
        let bytes = include_bytes!(env!("BR_METALLIB"));
        // SAFETY: shader bytes are static; returned context is owned.
        let context = unsafe { br_metal_new(bytes.as_ptr(), bytes.len()) };
        if context.is_null() {
            return Err(EngineError::InvalidConfig(
                "Metal device or shader unavailable",
            ));
        }
        Ok(Self {
            context,
            weights: HashMap::new(),
        })
    }
    pub fn matvec(&mut self, w: &WeightMatrix<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != w.ncols || y.len() != w.nrows {
            return Err(EngineError::InvalidConfig(
                "Metal matrix dimension mismatch",
            ));
        }
        let b = self.prepare(w)?;
        // SAFETY: validated slices match prepared matrix; execution completes synchronously.
        let ok = unsafe {
            br_metal_mv(
                self.context,
                b,
                x.as_ptr(),
                y.as_mut_ptr(),
                w.ncols as u32,
                w.nrows as u32,
                w.ty as u32,
            )
        };
        if ok == 0 {
            return Err(EngineError::InvalidConfig("Metal command failed"));
        }
        Ok(())
    }
    pub fn prepare(&mut self, w: &WeightMatrix<'_>) -> Result<*mut c_void> {
        if w.ncols > u32::MAX as usize
            || w.nrows > u32::MAX as usize
            || w.ncols == 0
            || w.nrows == 0
            || !matches!(
                w.ty,
                gguf::GgmlType::F32
                    | gguf::GgmlType::F16
                    | gguf::GgmlType::Q4_K
                    | gguf::GgmlType::Q6_K
            )
        {
            return Err(EngineError::InvalidConfig("unsupported Metal matrix"));
        }
        let (block, bytes) = match w.ty {
            gguf::GgmlType::F32 => (1, 4),
            gguf::GgmlType::F16 => (1, 2),
            gguf::GgmlType::Q4_K => (256, 144),
            _ => (256, 210),
        };
        if w.ncols % block != 0
            || w.ncols
                .checked_div(block)
                .and_then(|n| n.checked_mul(bytes))
                .and_then(|n| n.checked_mul(w.nrows))
                != Some(w.data.len())
        {
            return Err(EngineError::InvalidConfig("invalid Metal matrix payload"));
        }
        let b = self
            .weights
            .entry(w.data.as_ptr() as usize)
            .or_insert_with(|| {
                // SAFETY: bridge copies live tensor bytes into an owned buffer.
                unsafe { br_metal_weight(self.context, w.data.as_ptr(), w.data.len()) }
            });
        if b.is_null() {
            return Err(EngineError::InvalidConfig("Metal weight allocation failed"));
        }
        Ok(*b)
    }
}
impl Drop for Metal {
    fn drop(&mut self) {
        // SAFETY: each retained buffer and context is released exactly once.
        unsafe {
            for b in self.weights.values() {
                br_metal_release(*b);
            }
            br_metal_free(self.context);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a Metal device; run explicitly on macOS"]
    fn quantized_gpu_matches_dequantized_reference() {
        let mut metal = Metal::new().expect("Metal device");
        for (ty, size) in [(gguf::GgmlType::Q4_K, 144), (gguf::GgmlType::Q6_K, 210)] {
            let mut data = vec![0_u8; size * 4];
            for (i, b) in data.iter_mut().enumerate() {
                *b = (i * 37 + 11) as u8;
            }
            for row in 0..4 {
                let offset = row * size + if size == 144 { 0 } else { 208 };
                data[offset..offset + 2]
                    .copy_from_slice(&kernels::fp16::f32_to_f16(0.125).to_le_bytes());
                if size == 144 {
                    data[offset + 2..offset + 4]
                        .copy_from_slice(&kernels::fp16::f32_to_f16(0.0625).to_le_bytes());
                }
            }
            let w = WeightMatrix {
                ty,
                data: &data,
                ncols: 512,
                nrows: 2,
            };
            let x: Vec<f32> = (0..512).map(|i| (i as f32 * 0.13).sin()).collect();
            let mut actual = [0.; 2];
            metal.matvec(&w, &x, &mut actual).unwrap();
            for (row, actual) in actual.iter().enumerate() {
                let mut values = [0.; 512];
                w.row_to_f32(row, &mut values);
                let expected: f32 = values.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!(
                    (actual - expected).abs() < 0.002,
                    "{ty:?} row {row}: {actual} != {expected}"
                );
            }
            metal.weights.drain().for_each(|(_, b)| {
                // SAFETY: draining transfers each owned buffer exactly once.
                unsafe { br_metal_release(b) }
            });
        }
    }
}

// SAFETY: declaration matches bridge; lengths are float element counts.
extern "C" {
    fn br_metal_transform(
        c: *mut c_void,
        a: *const f32,
        na: usize,
        b: *const f32,
        nb: usize,
        v: *const f32,
        nv: usize,
        out: *mut f32,
        n: usize,
        p: *const u32,
        f: *const f32,
    ) -> i32;
}
impl Metal {
    fn transform(
        &mut self,
        a: &[f32],
        b: &[f32],
        v: &[f32],
        out: &mut [f32],
        p: [u32; 6],
        f: f32,
    ) -> Result<()> {
        if out.is_empty()
            || [a.len(), b.len(), v.len(), out.len()]
                .iter()
                .any(|&n| n > u32::MAX as usize)
        {
            return Err(EngineError::InvalidConfig("invalid Metal transform length"));
        }
        // SAFETY: slices live through synchronous execution; callers validate kernel dimensions.
        let ok = unsafe {
            br_metal_transform(
                self.context,
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                v.as_ptr(),
                v.len(),
                out.as_mut_ptr(),
                out.len(),
                p.as_ptr(),
                &f,
            )
        };
        if ok == 0 {
            return Err(EngineError::InvalidConfig("Metal transform failed"));
        }
        Ok(())
    }
    pub fn rmsnorm(&mut self, out: &mut [f32], x: &[f32], w: &[f32], eps: f32) -> Result<()> {
        if out.len() != x.len() {
            return Err(EngineError::InvalidConfig("Metal dimension mismatch"));
        }
        if w.len() != x.len() {
            return Err(EngineError::InvalidConfig("Metal norm dimension mismatch"));
        }
        self.transform(x, w, &[0.], out, [0, x.len() as u32, 0, 0, 0, 0], eps)
    }
    pub fn add(&mut self, out: &mut [f32], x: &[f32]) -> Result<()> {
        if out.len() != x.len() {
            return Err(EngineError::InvalidConfig("Metal dimension mismatch"));
        }
        let a = out.to_vec();
        self.transform(&a, x, &[0.], out, [1, x.len() as u32, 0, 0, 0, 0], 0.)
    }
    pub fn swiglu(&mut self, gate: &mut [f32], up: &[f32]) -> Result<()> {
        if gate.len() != up.len() {
            return Err(EngineError::InvalidConfig("Metal gate dimension mismatch"));
        }
        let a = gate.to_vec();
        self.transform(&a, up, &[0.], gate, [2, up.len() as u32, 0, 0, 0, 0], 0.)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &mut self,
        q: &mut [f32],
        k: &mut [f32],
        pos: usize,
        dim: usize,
        nh: usize,
        nkv: usize,
        base: f32,
        neox: bool,
    ) -> Result<()> {
        if dim == 0
            || dim % 2 != 0
            || nkv == 0
            || nh == 0
            || pos > u32::MAX as usize
            || dim.checked_mul(nh) != Some(q.len())
            || dim.checked_mul(nkv) != Some(k.len())
        {
            return Err(EngineError::InvalidConfig("invalid Metal RoPE dimensions"));
        }
        for out in [q, k] {
            let a = out.to_vec();
            self.transform(
                &a,
                &[0.],
                &[0.],
                out,
                [3, a.len() as u32, dim as u32, pos as u32, neox as u32, 0],
                base,
            )?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq: usize,
        nh: usize,
        nkv: usize,
        dim: usize,
        scale: f32,
    ) -> Result<()> {
        if dim == 0
            || nkv == 0
            || nh == 0
            || nh % nkv != 0
            || seq == 0
            || nh.checked_mul(dim) != Some(out.len())
            || q.len() != out.len()
            || seq.checked_mul(nkv).and_then(|n| n.checked_mul(dim)) != Some(k.len())
            || v.len() != k.len()
        {
            return Err(EngineError::InvalidConfig(
                "invalid Metal attention dimensions",
            ));
        }
        self.transform(
            q,
            k,
            v,
            out,
            [
                4,
                q.len() as u32,
                dim as u32,
                seq as u32,
                nh as u32,
                nkv as u32,
            ],
            scale,
        )
    }
}
// SAFETY: declaration matches bridge and takes a live owned context.
extern "C" {
    fn br_metal_allocated(c: *mut c_void) -> usize;
}
impl Metal {
    pub fn allocated_bytes(&self) -> usize {
        // SAFETY: context remains alive for self's lifetime.
        unsafe { br_metal_allocated(self.context) }
    }
    pub fn rmsnorm_heads(
        &mut self,
        out: &mut [f32],
        x: &[f32],
        w: &[f32],
        eps: f32,
        dim: usize,
    ) -> Result<()> {
        if out.len() != x.len() {
            return Err(EngineError::InvalidConfig("Metal dimension mismatch"));
        }
        if dim == 0 || w.len() != dim || x.len() % dim != 0 {
            return Err(EngineError::InvalidConfig(
                "invalid Metal head norm dimensions",
            ));
        }
        self.transform(
            x,
            w,
            &[0.],
            out,
            [5, x.len() as u32, dim as u32, 0, 0, 0],
            eps,
        )
    }
}

#[cfg(test)]
mod transform_tests {
    use super::*;
    use kernels::transform;
    fn close(a: &[f32], b: &[f32]) {
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
    }
    #[test]
    #[ignore = "requires a Metal device; run explicitly on macOS"]
    fn gpu_transforms_match_cpu() {
        let mut m = Metal::new().unwrap();
        let x: Vec<f32> = (0..16).map(|i| (i as f32 - 8.) / 4.).collect();
        let w = vec![0.7; 16];
        let mut actual = vec![0.; 16];
        let mut expected = actual.clone();
        m.rmsnorm(&mut actual, &x, &w, 1e-6).unwrap();
        transform::rmsnorm(&mut expected, &x, &w, 1e-6);
        close(&actual, &expected);
        m.rmsnorm_heads(&mut actual, &x, &w[..4], 1e-6, 4).unwrap();
        for (o, a) in expected.chunks_mut(4).zip(x.chunks(4)) {
            transform::rmsnorm(o, a, &w[..4], 1e-6);
        }
        close(&actual, &expected);
        actual = x.clone();
        expected = x.clone();
        m.add(&mut actual, &w).unwrap();
        transform::add_inplace(&mut expected, &w);
        close(&actual, &expected);
        m.swiglu(&mut actual, &w).unwrap();
        transform::swiglu_inplace(&mut expected, &w);
        close(&actual, &expected);
        for neox in [false, true] {
            let mut q = x.clone();
            let mut k = x[..8].to_vec();
            let mut eq = q.clone();
            let mut ek = k.clone();
            m.rope(&mut q, &mut k, 3, 4, 4, 2, 10000., neox).unwrap();
            transform::rope_inplace(&mut eq, &mut ek, 3, 4, 4, 2, 10000., neox);
            close(&q, &eq);
            close(&k, &ek);
        }
        let k: Vec<f32> = (0..24).map(|i| (i as f32 * 0.17).cos()).collect();
        let v: Vec<f32> = (0..24).map(|i| (i as f32 * 0.11).sin()).collect();
        m.attention(&mut actual, &x, &k, &v, 3, 4, 2, 4, 0.5)
            .unwrap();
        transform::grouped_query_attention_step(
            &mut expected,
            &x,
            &k,
            &v,
            2,
            4,
            2,
            4,
            0.5,
            &mut [0.; 3],
        );
        close(&actual, &expected);
    }
}
#[cfg(test)]
mod wide_tests {
    use super::*;
    #[test]
    #[ignore = "requires Metal device"]
    fn wide_attention_and_norm() {
        let mut m = Metal::new().unwrap();
        let q: Vec<f32> = (0..512).map(|i| (i as f32 * 0.13).sin()).collect();
        let k: Vec<f32> = (0..768).map(|i| (i as f32 * 0.17).cos()).collect();
        let v: Vec<f32> = (0..768).map(|i| (i as f32 * 0.11).sin()).collect();
        let mut a = vec![0.; 512];
        let mut b = a.clone();
        m.attention(&mut a, &q, &k, &v, 3, 4, 2, 128, 0.08838835)
            .unwrap();
        kernels::transform::grouped_query_attention_step(
            &mut b,
            &q,
            &k,
            &v,
            2,
            4,
            2,
            128,
            0.08838835,
            &mut [0.; 3],
        );
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
        m.rmsnorm_heads(&mut a, &q, &[0.7; 128], 1e-6, 128).unwrap();
        for (b, q) in b.chunks_mut(128).zip(q.chunks(128)) {
            kernels::transform::rmsnorm(b, q, &[0.7; 128], 1e-6);
        }
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
    }
}

impl Metal {
    pub fn route(&mut self, logits: &[f32], weights: &mut [f32], used: usize) -> Result<()> {
        if logits.len() > 128
            || logits.len() != weights.len()
            || used == 0
            || used > logits.len()
            || logits.iter().any(|v| !v.is_finite())
        {
            return Err(EngineError::InvalidConfig("invalid MoE router input"));
        }
        self.transform(
            logits,
            &[0.],
            &[0.],
            weights,
            [6, logits.len() as u32, used as u32, 0, 0, 0],
            0.,
        )
    }
    pub fn weighted_add(&mut self, out: &mut [f32], x: &[f32], weight: f32) -> Result<()> {
        if out.len() != x.len() {
            return Err(EngineError::InvalidConfig("MoE accumulation dimensions"));
        }
        let a = out.to_vec();
        self.transform(&a, x, &[0.], out, [7, x.len() as u32, 0, 0, 0, 0], weight)
    }
}
#[cfg(test)]
mod routing_tests {
    use super::*;
    #[test]
    #[ignore = "requires a Metal device"]
    fn router_top_k_normalizes_and_breaks_ties_by_index() {
        let mut m = Metal::new().unwrap();
        let mut out = [0.; 4];
        m.route(&[1., 3., 3., -4.], &mut out, 2).unwrap();
        assert_eq!(out, [0., 0.5, 0.5, 0.]);
        m.route(&[1., 3., 3., -4.], &mut out, 1).unwrap();
        assert_eq!(out, [0., 1., 0., 0.]);
        m.route(&[1000., 999., -1000., 0.], &mut out, 2).unwrap();
        assert!((out[0] - 0.7310586).abs() < 1e-6);
        assert!((out.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert!(m.route(&[f32::NAN, 0., 0., 0.], &mut out, 2).is_err());
        m.route(&[-0., 0., -1., -2.], &mut out, 1).unwrap();
        assert_eq!(out, [1., 0., 0., 0.]);
        let mut sum = [1., 2., 3.];
        m.weighted_add(&mut sum, &[2., 4., 6.], 0.25).unwrap();
        assert_eq!(sum, [1.5, 3., 4.5]);
    }
}
