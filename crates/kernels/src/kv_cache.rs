//! Prefix-friendly KV cache with optional FP16 storage.

use crate::fp16::{f16_to_f32, f32_to_f16};

enum KvStorage {
    F16 { k: Vec<u16>, v: Vec<u16> },
    F32 { k: Vec<f32>, v: Vec<f32> },
}

/// Per-layer K/V cache slabs. Capacity is fixed at construction; decode appends in-place.
pub struct KvCache {
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    slab_len: usize,
    storage: KvStorage,
    len: usize,
    base_pos: usize,
}

impl KvCache {
    pub fn new(
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        store_f16: bool,
    ) -> Self {
        let slab_len = capacity * n_kv_heads * head_dim;
        let total = n_layers * slab_len;
        let storage = if store_f16 {
            KvStorage::F16 {
                k: vec![0_u16; total],
                v: vec![0_u16; total],
            }
        } else {
            KvStorage::F32 {
                k: vec![0.0_f32; total],
                v: vec![0.0_f32; total],
            }
        };
        Self {
            n_layers,
            n_kv_heads,
            head_dim,
            capacity,
            slab_len,
            storage,
            len: 0,
            base_pos: 0,
        }
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn base_pos(&self) -> usize {
        self.base_pos
    }

    pub fn is_f16(&self) -> bool {
        matches!(self.storage, KvStorage::F16 { .. })
    }

    pub fn adopt_prefix(&mut self, prefix_len: usize, base_pos: usize) {
        debug_assert!(prefix_len <= self.capacity);
        self.len = prefix_len;
        self.base_pos = base_pos;
    }

    pub fn next_pos(&self) -> usize {
        self.base_pos + self.len
    }

    fn layer_offset(&self, layer: usize, pos: usize) -> usize {
        debug_assert!(layer < self.n_layers);
        debug_assert!(pos < self.capacity);
        layer * self.slab_len + pos * self.n_kv_heads * self.head_dim
    }

    /// Write K/V for the current token at `layer` (call `advance_token` after all layers).
    pub fn write_layer_kv_f32(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let hd = self.n_kv_heads * self.head_dim;
        debug_assert_eq!(k.len(), hd);
        debug_assert_eq!(v.len(), hd);
        assert!(self.len < self.capacity, "KvCache capacity exceeded");
        let off = self.layer_offset(layer, self.len);
        match &mut self.storage {
            KvStorage::F16 { k: ks, v: vs } => {
                for i in 0..hd {
                    ks[off + i] = f32_to_f16(k[i]);
                    vs[off + i] = f32_to_f16(v[i]);
                }
            }
            KvStorage::F32 { k: ks, v: vs } => {
                ks[off..off + hd].copy_from_slice(k);
                vs[off..off + hd].copy_from_slice(v);
            }
        }
    }

    pub fn advance_token(&mut self) {
        self.len += 1;
    }

    pub fn layer_k_f32_scratch(&self, layer: usize, out: &mut [f32]) {
        let hd = self.len * self.n_kv_heads * self.head_dim;
        debug_assert_eq!(out.len(), hd);
        let off = self.layer_offset(layer, 0);
        match &self.storage {
            KvStorage::F16 { k, .. } => {
                for i in 0..hd {
                    out[i] = f16_to_f32(k[off + i]);
                }
            }
            KvStorage::F32 { k, .. } => {
                out.copy_from_slice(&k[off..off + hd]);
            }
        }
    }

    pub fn layer_v_f32_scratch(&self, layer: usize, out: &mut [f32]) {
        let hd = self.len * self.n_kv_heads * self.head_dim;
        debug_assert_eq!(out.len(), hd);
        let off = self.layer_offset(layer, 0);
        match &self.storage {
            KvStorage::F16 { v, .. } => {
                for i in 0..hd {
                    out[i] = f16_to_f32(v[off + i]);
                }
            }
            KvStorage::F32 { v, .. } => {
                out.copy_from_slice(&v[off..off + hd]);
            }
        }
    }

    pub fn layer_k_f16(&self, layer: usize) -> &[u16] {
        let off = self.layer_offset(layer, 0);
        let hd = self.len * self.n_kv_heads * self.head_dim;
        match &self.storage {
            KvStorage::F16 { k, .. } => &k[off..off + hd],
            KvStorage::F32 { .. } => {
                panic!("layer_k_f16 requires F16 storage");
            }
        }
    }

    pub fn layer_v_f16(&self, layer: usize) -> &[u16] {
        let off = self.layer_offset(layer, 0);
        let hd = self.len * self.n_kv_heads * self.head_dim;
        match &self.storage {
            KvStorage::F16 { v, .. } => &v[off..off + hd],
            KvStorage::F32 { .. } => {
                panic!("layer_v_f16 requires F16 storage");
            }
        }
    }

    pub fn layer_k_f32(&self, layer: usize) -> &[f32] {
        self.layer_k_f32_npos(layer, self.len)
    }

    pub fn layer_v_f32(&self, layer: usize) -> &[f32] {
        self.layer_v_f32_npos(layer, self.len)
    }

    /// K rows for positions `[0, npos)` after the current token has been written at `len`.
    pub fn layer_k_f32_npos(&self, layer: usize, npos: usize) -> &[f32] {
        debug_assert!(npos <= self.capacity);
        let off = self.layer_offset(layer, 0);
        let hd = npos * self.n_kv_heads * self.head_dim;
        match &self.storage {
            KvStorage::F32 { k, .. } => &k[off..off + hd],
            KvStorage::F16 { .. } => {
                panic!("layer_k_f32 requires F32 storage");
            }
        }
    }

    pub fn layer_v_f32_npos(&self, layer: usize, npos: usize) -> &[f32] {
        debug_assert!(npos <= self.capacity);
        let off = self.layer_offset(layer, 0);
        let hd = npos * self.n_kv_heads * self.head_dim;
        match &self.storage {
            KvStorage::F32 { v, .. } => &v[off..off + hd],
            KvStorage::F16 { .. } => {
                panic!("layer_v_f32 requires F32 storage");
            }
        }
    }

    pub fn layer_k_f16_npos(&self, layer: usize, npos: usize) -> &[u16] {
        debug_assert!(npos <= self.capacity);
        let off = self.layer_offset(layer, 0);
        let hd = npos * self.n_kv_heads * self.head_dim;
        match &self.storage {
            KvStorage::F16 { k, .. } => &k[off..off + hd],
            KvStorage::F32 { .. } => {
                panic!("layer_k_f16 requires F16 storage");
            }
        }
    }

    pub fn layer_v_f16_npos(&self, layer: usize, npos: usize) -> &[u16] {
        debug_assert!(npos <= self.capacity);
        let off = self.layer_offset(layer, 0);
        let hd = npos * self.n_kv_heads * self.head_dim;
        match &self.storage {
            KvStorage::F16 { v, .. } => &v[off..off + hd],
            KvStorage::F32 { .. } => {
                panic!("layer_v_f16 requires F16 storage");
            }
        }
    }
}
