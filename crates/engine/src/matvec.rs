//! Multi-threaded matrix-vector products over borrowed quantized weights.

use gguf::GgmlType;
use kernels::blocks::{BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, QK4_0, QK8_0, QK_K};
use kernels::dispatch::{
    matvec_bf16, matvec_f16, matvec_f32, vec_dot_q4_0_f32, vec_dot_q4_0_q8_0, vec_dot_q4_k_f32,
    vec_dot_q4_k_q8_k, vec_dot_q6_k_f32, vec_dot_q6_k_q8_k, vec_dot_q8_0_f32,
};
use kernels::q8_k::quantize_row_q8_k;
use kernels::quantize::quantize_row_q8_0;

use crate::error::{EngineError, Result};
use crate::matvec_tile::{matvec_rows4, matvec_rows4_q4_q8};
use crate::thread_pool::MatvecThreadPool;
use crate::weights::WeightMatrix;

pub fn matvec_parallel(
    pool: &MatvecThreadPool,
    matrix: &WeightMatrix<'_>,
    x: &[f32],
    x_q8: &mut [BlockQ8_0],
    x_q8_k: &mut [BlockQ8_K],
    out: &mut [f32],
    threads: usize,
) -> Result<()> {
    if x.len() != matrix.ncols {
        return Err(EngineError::InvalidConfig(
            "matvec: vector length does not match matrix columns",
        ));
    }
    if out.len() != matrix.nrows {
        return Err(EngineError::InvalidConfig(
            "matvec: output length does not match matrix rows",
        ));
    }
    match matrix.ty {
        GgmlType::Q4_0 => {
            let nblocks = matrix.ncols / QK4_0;
            if x_q8.len() < nblocks {
                return Err(EngineError::InvalidConfig("matvec: x_q8 scratch too small"));
            }
            quantize_row_q8_0(x, &mut x_q8[..nblocks]);
            pool.parallel_matvec_q4_q8(matrix, &x_q8[..nblocks], out, matrix.nrows, threads);
        }
        GgmlType::Q4_K | GgmlType::Q6_K => {
            let nblocks = matrix.ncols / QK_K;
            if x_q8_k.len() < nblocks {
                return Err(EngineError::InvalidConfig(
                    "matvec: x_q8_k scratch too small",
                ));
            }
            quantize_row_q8_k(x, &mut x_q8_k[..nblocks]);
            pool.parallel_matvec_k_q8(matrix, &x_q8_k[..nblocks], out, matrix.nrows, threads);
        }
        _ => pool.parallel_matvec(matrix, x, out, matrix.nrows, threads),
    }
    Ok(())
}

impl WeightMatrix<'_> {
    pub fn matvec_serial(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.ncols || out.len() != self.nrows {
            return Err(EngineError::InvalidConfig(
                "matvec_serial dimension mismatch",
            ));
        }
        self.matvec_rows(x, 0, self.nrows, out);
        Ok(())
    }

    pub fn matvec_rows(&self, x: &[f32], row_start: usize, row_end: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(out.len(), row_end - row_start);
        let mut r = row_start;
        let mut local = 0usize;
        while r + 4 <= row_end {
            let mut chunk = [0.0_f32; 4];
            matvec_rows4(self, x, r, &mut chunk);
            out[local..local + 4].copy_from_slice(&chunk);
            r += 4;
            local += 4;
        }
        if r >= row_end {
            return;
        }
        self.matvec_rows_tail(x, r, row_end, &mut out[local..]);
    }

    fn matvec_rows_tail(&self, x: &[f32], row_start: usize, row_end: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(out.len(), row_end - row_start);
        match self.ty {
            GgmlType::F32 => {
                let matrix = bytes_as_f32(self.data);
                for (local, r) in (row_start..row_end).enumerate() {
                    let row = &matrix[r * self.ncols..(r + 1) * self.ncols];
                    out[local] = kernels::dispatch::vec_dot_f32(row, x);
                }
            }
            GgmlType::F16 => {
                let matrix = bytes_as_u16(self.data);
                for (local, r) in (row_start..row_end).enumerate() {
                    let off = r * self.ncols;
                    matvec_f16(
                        &matrix[off..off + self.ncols],
                        1,
                        self.ncols,
                        x,
                        &mut out[local..local + 1],
                    );
                }
            }
            GgmlType::Bf16 => {
                let matrix = bytes_as_u16(self.data);
                for (local, r) in (row_start..row_end).enumerate() {
                    let off = r * self.ncols;
                    matvec_bf16(
                        &matrix[off..off + self.ncols],
                        1,
                        self.ncols,
                        x,
                        &mut out[local..local + 1],
                    );
                }
            }
            GgmlType::Q4_0 => {
                let blocks_per_row = self.ncols / QK4_0;
                let blocks = bytes_as_blocks_q4_0(self.data);
                for (local, r) in (row_start..row_end).enumerate() {
                    let row_blocks = &blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
                    out[local] = dot_row_q4_0(row_blocks, x);
                }
            }
            GgmlType::Q8_0 => {
                let blocks_per_row = self.ncols / QK8_0;
                let blocks = bytes_as_blocks_q8_0(self.data);
                for (local, r) in (row_start..row_end).enumerate() {
                    let row_blocks = &blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
                    out[local] = dot_row_q8_0(row_blocks, x);
                }
            }
            GgmlType::Q4_K => {
                let blocks_per_row = self.ncols / QK_K;
                let blocks = bytes_as_blocks_q4_k(self.data);
                for (local, r) in (row_start..row_end).enumerate() {
                    let row_blocks = &blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
                    out[local] = dot_row_q4_k(row_blocks, x);
                }
            }
            GgmlType::Q6_K => {
                let blocks_per_row = self.ncols / QK_K;
                let blocks = bytes_as_blocks_q6_k(self.data);
                for (local, r) in (row_start..row_end).enumerate() {
                    let row_blocks = &blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
                    out[local] = dot_row_q6_k(row_blocks, x);
                }
            }
            other => {
                let _ = (x, row_start, row_end, out, other);
                panic!("unsupported weight type in matvec: {other:?}");
            }
        }
    }

    /// Copy row `index` (vocab / output row) into `out` as f32.
    pub fn row_to_f32(&self, index: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.ncols);
        debug_assert!(index < self.nrows);
        match self.ty {
            GgmlType::F32 => {
                let matrix = bytes_as_f32(self.data);
                let row = &matrix[index * self.ncols..(index + 1) * self.ncols];
                out.copy_from_slice(row);
            }
            GgmlType::F16 => {
                let matrix = bytes_as_u16(self.data);
                let row = &matrix[index * self.ncols..(index + 1) * self.ncols];
                for (o, &w) in out.iter_mut().zip(row) {
                    *o = kernels::fp16::f16_to_f32(w);
                }
            }
            GgmlType::Bf16 => {
                let matrix = bytes_as_u16(self.data);
                let row = &matrix[index * self.ncols..(index + 1) * self.ncols];
                for (o, &w) in out.iter_mut().zip(row) {
                    *o = kernels::fp16::bf16_to_f32(w);
                }
            }
            GgmlType::Q4_0 => {
                let blocks_per_row = self.ncols / QK4_0;
                let blocks = bytes_as_blocks_q4_0(self.data);
                let row_blocks = &blocks[index * blocks_per_row..(index + 1) * blocks_per_row];
                for (bi, block) in row_blocks.iter().enumerate() {
                    let mut tmp = [0.0_f32; QK4_0];
                    kernels::dequant::dequant_q4_0(block, &mut tmp);
                    let off = bi * QK4_0;
                    out[off..off + QK4_0].copy_from_slice(&tmp);
                }
            }
            GgmlType::Q8_0 => {
                let blocks_per_row = self.ncols / QK8_0;
                let blocks = bytes_as_blocks_q8_0(self.data);
                let row_blocks = &blocks[index * blocks_per_row..(index + 1) * blocks_per_row];
                for (bi, block) in row_blocks.iter().enumerate() {
                    let mut tmp = [0.0_f32; QK8_0];
                    kernels::dequant::dequant_q8_0(block, &mut tmp);
                    let off = bi * QK8_0;
                    out[off..off + QK8_0].copy_from_slice(&tmp);
                }
            }
            GgmlType::Q4_K => {
                let blocks_per_row = self.ncols / QK_K;
                let blocks = bytes_as_blocks_q4_k(self.data);
                let row_blocks = &blocks[index * blocks_per_row..(index + 1) * blocks_per_row];
                for (bi, block) in row_blocks.iter().enumerate() {
                    let mut tmp = [0.0_f32; QK_K];
                    kernels::dequant::dequant_q4_k(block, &mut tmp);
                    let off = bi * QK_K;
                    out[off..off + QK_K].copy_from_slice(&tmp);
                }
            }
            GgmlType::Q6_K => {
                let blocks_per_row = self.ncols / QK_K;
                let blocks = bytes_as_blocks_q6_k(self.data);
                let row_blocks = &blocks[index * blocks_per_row..(index + 1) * blocks_per_row];
                for (bi, block) in row_blocks.iter().enumerate() {
                    let mut tmp = [0.0_f32; QK_K];
                    kernels::dequant::dequant_q6_k(block, &mut tmp);
                    let off = bi * QK_K;
                    out[off..off + QK_K].copy_from_slice(&tmp);
                }
            }
            other => {
                panic!("row_to_f32 unsupported type: {other:?}");
            }
        }
    }

    pub fn copy_norm_weights(&self, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.ncols);
        debug_assert_eq!(self.nrows, 1);
        self.row_to_f32(0, out);
    }
}

pub fn embed_row(matrix: &WeightMatrix<'_>, token_id: u32, out: &mut [f32]) {
    matrix.row_to_f32(token_id as usize, out);
}

pub(crate) fn bytes_as_f32(data: &[u8]) -> &[f32] {
    debug_assert_eq!(data.len() % 4, 0);
    // SAFETY: GGUF f32 tensor bytes are suitably aligned for u8 slice transmutation per row access.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const f32, data.len() / 4) }
}

pub(crate) fn bytes_as_u16(data: &[u8]) -> &[u16] {
    debug_assert_eq!(data.len() % 2, 0);
    // SAFETY: GGUF f16/bf16 tensor bytes are read as u16 lanes.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u16, data.len() / 2) }
}

pub(crate) fn bytes_as_blocks_q4_0(data: &[u8]) -> &[BlockQ4_0] {
    let n = data.len() / std::mem::size_of::<BlockQ4_0>();
    // SAFETY: GGUF Q4_0 payload matches `BlockQ4_0` layout.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const BlockQ4_0, n) }
}

pub(crate) fn bytes_as_blocks_q8_0(data: &[u8]) -> &[BlockQ8_0] {
    let n = data.len() / std::mem::size_of::<BlockQ8_0>();
    // SAFETY: GGUF Q8_0 payload matches `BlockQ8_0` layout.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const BlockQ8_0, n) }
}

pub(crate) fn bytes_as_blocks_q4_k(data: &[u8]) -> &[BlockQ4_K] {
    let n = data.len() / std::mem::size_of::<BlockQ4_K>();
    // SAFETY: GGUF Q4_K payload matches `BlockQ4_K` layout.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const BlockQ4_K, n) }
}

fn dot_row_q4_0(blocks: &[BlockQ4_0], x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (i, b) in blocks.iter().enumerate() {
        let off = i * QK4_0;
        acc += vec_dot_q4_0_f32(b, &x[off..off + QK4_0]);
    }
    acc
}

impl WeightMatrix<'_> {
    pub fn matvec_rows_q4_q8(
        &self,
        x_q8: &[BlockQ8_0],
        row_start: usize,
        row_end: usize,
        out: &mut [f32],
    ) {
        debug_assert_eq!(self.ty, GgmlType::Q4_0);
        let blocks_per_row = self.ncols / QK4_0;
        debug_assert_eq!(x_q8.len(), blocks_per_row);
        let mut r = row_start;
        let mut local = 0usize;
        while r + 4 <= row_end {
            let mut chunk = [0.0_f32; 4];
            matvec_rows4_q4_q8(self, x_q8, r, &mut chunk);
            out[local..local + 4].copy_from_slice(&chunk);
            r += 4;
            local += 4;
        }
        let blocks = bytes_as_blocks_q4_0(self.data);
        for r in r..row_end {
            let row_blocks = &blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
            out[local] = dot_row_q4_0_q8(row_blocks, x_q8);
            local += 1;
        }
    }

    pub fn matvec_rows_k_q8(
        &self,
        x_q8: &[BlockQ8_K],
        row_start: usize,
        row_end: usize,
        out: &mut [f32],
    ) {
        debug_assert!(matches!(self.ty, GgmlType::Q4_K | GgmlType::Q6_K));
        let blocks_per_row = self.ncols / QK_K;
        debug_assert_eq!(x_q8.len(), blocks_per_row);
        let mut r = row_start;
        let mut local = 0usize;
        while r + 4 <= row_end {
            let mut chunk = [0.0_f32; 4];
            crate::matvec_tile::matvec_rows4_k_q8(self, x_q8, r, &mut chunk);
            out[local..local + 4].copy_from_slice(&chunk);
            r += 4;
            local += 4;
        }
        for r in r..row_end {
            out[local] = match self.ty {
                GgmlType::Q4_K => {
                    let blocks = bytes_as_blocks_q4_k(self.data);
                    let row_blocks = &blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
                    dot_row_q4_k_q8(row_blocks, x_q8)
                }
                GgmlType::Q6_K => {
                    let blocks = bytes_as_blocks_q6_k(self.data);
                    let row_blocks = &blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
                    dot_row_q6_k_q8(row_blocks, x_q8)
                }
                other => panic!("matvec_rows_k_q8 unexpected type: {other:?}"),
            };
            local += 1;
        }
    }
}

fn dot_row_q4_0_q8(blocks: &[BlockQ4_0], x_q8: &[BlockQ8_0]) -> f32 {
    let mut acc = 0.0_f32;
    for (b, xb) in blocks.iter().zip(x_q8) {
        acc += vec_dot_q4_0_q8_0(b, xb);
    }
    acc
}

fn dot_row_q8_0(blocks: &[BlockQ8_0], x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (i, b) in blocks.iter().enumerate() {
        let off = i * QK8_0;
        acc += vec_dot_q8_0_f32(b, &x[off..off + QK8_0]);
    }
    acc
}

fn dot_row_q4_k(blocks: &[BlockQ4_K], x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (i, b) in blocks.iter().enumerate() {
        let off = i * QK_K;
        acc += vec_dot_q4_k_f32(b, &x[off..off + QK_K]);
    }
    acc
}

fn dot_row_q4_k_q8(blocks: &[BlockQ4_K], x_q8: &[BlockQ8_K]) -> f32 {
    let mut acc = 0.0_f32;
    for (b, xb) in blocks.iter().zip(x_q8) {
        acc += vec_dot_q4_k_q8_k(b, xb);
    }
    acc
}

fn dot_row_q6_k_q8(blocks: &[BlockQ6_K], x_q8: &[BlockQ8_K]) -> f32 {
    let mut acc = 0.0_f32;
    for (b, xb) in blocks.iter().zip(x_q8) {
        acc += vec_dot_q6_k_q8_k(b, xb);
    }
    acc
}

fn dot_row_q6_k(blocks: &[BlockQ6_K], x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (i, b) in blocks.iter().enumerate() {
        let off = i * QK_K;
        acc += vec_dot_q6_k_f32(b, &x[off..off + QK_K]);
    }
    acc
}

pub(crate) fn bytes_as_blocks_q6_k(data: &[u8]) -> &[BlockQ6_K] {
    let n = data.len() / std::mem::size_of::<BlockQ6_K>();
    // SAFETY: GGUF Q6_K payload matches `BlockQ6_K` layout.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const BlockQ6_K, n) }
}

#[allow(dead_code)]
fn matvec_f32_full(matrix: &[f32], nrows: usize, ncols: usize, x: &[f32], out: &mut [f32]) {
    matvec_f32(matrix, nrows, ncols, x, out);
}
