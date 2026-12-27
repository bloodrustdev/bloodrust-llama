//! Four-row cache-tiled matvec (one pass over activation blocks).

use gguf::GgmlType;
use kernels::blocks::{BlockQ8_0, BlockQ8_K, QK4_0, QK8_0, QK_K};
use kernels::dispatch::{
    vec_dot_f32, vec_dot_q4_0_f32, vec_dot_q4_0_q8_0, vec_dot_q4_k_f32, vec_dot_q4_k_q8_k,
    vec_dot_q6_k_f32, vec_dot_q6_k_q8_k, vec_dot_q8_0_f32,
};
use kernels::fp16::{bf16_to_f32, f16_to_f32};

use crate::matvec::{
    bytes_as_blocks_q4_0, bytes_as_blocks_q4_k, bytes_as_blocks_q6_k, bytes_as_blocks_q8_0,
    bytes_as_f32, bytes_as_u16,
};
use crate::weights::WeightMatrix;

pub fn matvec_rows4(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    debug_assert_eq!(x.len(), matrix.ncols);
    debug_assert!(row + 4 <= matrix.nrows);
    match matrix.ty {
        GgmlType::F32 => dot4_f32(matrix, x, row, out),
        GgmlType::F16 => dot4_f16(matrix, x, row, out),
        GgmlType::Bf16 => dot4_bf16(matrix, x, row, out),
        GgmlType::Q4_0 => dot4_q4_0(matrix, x, row, out),
        GgmlType::Q8_0 => dot4_q8_0(matrix, x, row, out),
        GgmlType::Q4_K => dot4_q4_k(matrix, x, row, out),
        GgmlType::Q6_K => dot4_q6_k(matrix, x, row, out),
        other => panic!("unsupported weight type in matvec_rows4: {other:?}"),
    }
}

pub fn matvec_rows4_q4_q8(
    matrix: &WeightMatrix<'_>,
    x_q8: &[BlockQ8_0],
    row: usize,
    out: &mut [f32; 4],
) {
    debug_assert_eq!(matrix.ty, GgmlType::Q4_0);
    let blocks_per_row = matrix.ncols / QK4_0;
    debug_assert_eq!(x_q8.len(), blocks_per_row);
    let blocks = bytes_as_blocks_q4_0(matrix.data);
    let base = row * blocks_per_row;
    let mut bi = 0usize;
    while bi + 2 <= blocks_per_row {
        let xb0 = &x_q8[bi];
        let xb1 = &x_q8[bi + 1];
        for (oi, o) in out.iter_mut().enumerate().take(4) {
            let row_base = base + oi * blocks_per_row;
            *o += vec_dot_q4_0_q8_0(&blocks[row_base + bi], xb0);
            *o += vec_dot_q4_0_q8_0(&blocks[row_base + bi + 1], xb1);
        }
        bi += 2;
    }
    while bi < blocks_per_row {
        let xb = &x_q8[bi];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += vec_dot_q4_0_q8_0(&blocks[base + oi * blocks_per_row + bi], xb);
        }
        bi += 1;
    }
}

pub fn matvec_rows4_k_q8(
    matrix: &WeightMatrix<'_>,
    x_q8: &[BlockQ8_K],
    row: usize,
    out: &mut [f32; 4],
) {
    let blocks_per_row = matrix.ncols / QK_K;
    debug_assert_eq!(x_q8.len(), blocks_per_row);
    for bi in 0..blocks_per_row {
        let xb = &x_q8[bi];
        match matrix.ty {
            GgmlType::Q4_K => {
                let blocks = bytes_as_blocks_q4_k(matrix.data);
                for (oi, o) in out.iter_mut().enumerate() {
                    *o += vec_dot_q4_k_q8_k(&blocks[(row + oi) * blocks_per_row + bi], xb);
                }
            }
            GgmlType::Q6_K => {
                let blocks = bytes_as_blocks_q6_k(matrix.data);
                for (oi, o) in out.iter_mut().enumerate() {
                    *o += vec_dot_q6_k_q8_k(&blocks[(row + oi) * blocks_per_row + bi], xb);
                }
            }
            other => panic!("matvec_rows4_k_q8 bad type {other:?}"),
        }
    }
}

fn dot4_f32(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    let ncols = matrix.ncols;
    let m = bytes_as_f32(matrix.data);
    let mut i = 0usize;
    while i + 8 <= ncols {
        let mut xv = [0.0_f32; 8];
        xv.copy_from_slice(&x[i..i + 8]);
        for (oi, o) in out.iter_mut().enumerate() {
            let row_ptr = &m[(row + oi) * ncols + i..(row + oi) * ncols + i + 8];
            *o += vec_dot_f32(row_ptr, &xv);
        }
        i += 8;
    }
    while i < ncols {
        let xv = x[i];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += m[(row + oi) * ncols + i] * xv;
        }
        i += 1;
    }
}

fn dot4_f16(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    let ncols = matrix.ncols;
    let m = bytes_as_u16(matrix.data);
    for i in 0..ncols {
        let xv = x[i];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += f16_to_f32(m[(row + oi) * ncols + i]) * xv;
        }
    }
}

fn dot4_bf16(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    let ncols = matrix.ncols;
    let m = bytes_as_u16(matrix.data);
    for i in 0..ncols {
        let xv = x[i];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += bf16_to_f32(m[(row + oi) * ncols + i]) * xv;
        }
    }
}

fn dot4_q4_0(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    let blocks_per_row = matrix.ncols / QK4_0;
    let blocks = bytes_as_blocks_q4_0(matrix.data);
    let base = row * blocks_per_row;
    for bi in 0..blocks_per_row {
        let off = bi * QK4_0;
        let xs = &x[off..off + QK4_0];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += vec_dot_q4_0_f32(&blocks[base + oi * blocks_per_row + bi], xs);
        }
    }
}

fn dot4_q8_0(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    let blocks_per_row = matrix.ncols / QK8_0;
    let blocks = bytes_as_blocks_q8_0(matrix.data);
    let base = row * blocks_per_row;
    for bi in 0..blocks_per_row {
        let off = bi * QK8_0;
        let xs = &x[off..off + QK8_0];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += vec_dot_q8_0_f32(&blocks[base + oi * blocks_per_row + bi], xs);
        }
    }
}

fn dot4_q4_k(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    let blocks_per_row = matrix.ncols / QK_K;
    let blocks = bytes_as_blocks_q4_k(matrix.data);
    let base = row * blocks_per_row;
    for bi in 0..blocks_per_row {
        let off = bi * QK_K;
        let xs = &x[off..off + QK_K];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += vec_dot_q4_k_f32(&blocks[base + oi * blocks_per_row + bi], xs);
        }
    }
}

fn dot4_q6_k(matrix: &WeightMatrix<'_>, x: &[f32], row: usize, out: &mut [f32; 4]) {
    let blocks_per_row = matrix.ncols / QK_K;
    let blocks = bytes_as_blocks_q6_k(matrix.data);
    let base = row * blocks_per_row;
    for bi in 0..blocks_per_row {
        let off = bi * QK_K;
        let xs = &x[off..off + QK_K];
        for (oi, o) in out.iter_mut().enumerate() {
            *o += vec_dot_q6_k_f32(&blocks[base + oi * blocks_per_row + bi], xs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernels::blocks::BlockQ4_0;
    use kernels::fp16::f32_to_f16;

    #[test]
    fn four_row_tile_matches_serial_q4_0() {
        let blocks_per_row = 2usize;
        let row_blocks: Vec<BlockQ4_0> = (0..4 * blocks_per_row)
            .map(|i| BlockQ4_0 {
                d: f32_to_f16(0.01 + (i as f32) * 0.002),
                qs: [((i % 17) as u8) | 0x20; 16],
            })
            .collect();
        let bytes = unsafe {
            std::slice::from_raw_parts(row_blocks.as_ptr() as *const u8, row_blocks.len() * 18)
        };
        let matrix = WeightMatrix {
            data: bytes,
            nrows: 4,
            ncols: blocks_per_row * QK4_0,
            ty: GgmlType::Q4_0,
        };
        let x: Vec<f32> = (0..matrix.ncols).map(|i| (i as f32) * 0.03).collect();
        let mut tiled = [0.0_f32; 4];
        matvec_rows4(&matrix, &x, 0, &mut tiled);
        for (r, &t) in tiled.iter().enumerate() {
            let mut serial = 0.0_f32;
            let bl = bytes_as_blocks_q4_0(matrix.data);
            for bi in 0..blocks_per_row {
                let off = bi * QK4_0;
                serial += vec_dot_q4_0_f32(&bl[r * blocks_per_row + bi], &x[off..off + QK4_0]);
            }
            assert!(
                (t - serial).abs() < 1e-4,
                "row {r}: tiled={t} serial={serial}"
            );
        }
    }
}
