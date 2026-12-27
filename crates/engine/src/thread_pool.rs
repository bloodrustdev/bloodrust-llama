//! Persistent worker threads for parallel matvec (avoids per-call `thread::scope` spawn).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use kernels::blocks::BlockQ8_0;

use crate::weights::WeightMatrix;

const SPIN_ITERS: u32 = 4096;

struct JobSlots {
    generation: u64,
    threads: usize,
    nrows: usize,
    chunk: usize,
    matrix: usize,
    x_ptr: usize,
    x_len: usize,
    x_q8_ptr: usize,
    x_q8_len: usize,
    job_kind: u8,
    out_ptr: usize,
}

/// `0` = f32 activations, `1` = Q4_0×Q8_0, `2` = Q4_K/Q6_K×Q8_K.
const JOB_F32: u8 = 0;
const JOB_Q4_Q8: u8 = 1;
const JOB_K_Q8: u8 = 2;

struct PoolInner {
    work_gen: AtomicU64,
    workers_done: AtomicUsize,
    jobs: Mutex<JobSlots>,
    idle_mutex: Mutex<()>,
    work_cv: Condvar,
    completion_mutex: Mutex<()>,
    done_cv: Condvar,
    next_chunk: AtomicUsize,
    shutdown: AtomicUsize,
}

impl PoolInner {
    /// Reset chunk counter and publish `generation` so workers cannot miss `work_cv` wakeups.
    fn publish_work(&self, generation: u64) {
        self.workers_done.store(0, Ordering::Release);
        self.next_chunk.store(0, Ordering::Release);
        let guard = self.idle_mutex.lock().expect("idle mutex");
        self.work_gen.store(generation, Ordering::Release);
        self.work_cv.notify_all();
        drop(guard);
    }

    fn notify_shutdown(&self) {
        self.shutdown.store(1, Ordering::Release);
        let guard = self.idle_mutex.lock().expect("idle mutex");
        self.work_cv.notify_all();
        drop(guard);
    }

    fn worker_finished(&self) {
        self.workers_done.fetch_add(1, Ordering::AcqRel);
        let guard = self.completion_mutex.lock().expect("completion mutex");
        drop(guard);
        self.done_cv.notify_one();
    }
}

pub struct MatvecThreadPool {
    inner: Arc<PoolInner>,
    _workers: Vec<JoinHandle<()>>,
}

impl MatvecThreadPool {
    pub fn new(n_workers: usize) -> Self {
        let n_workers = n_workers.max(1);
        let inner = Arc::new(PoolInner {
            work_gen: AtomicU64::new(0),
            workers_done: AtomicUsize::new(0),
            jobs: Mutex::new(JobSlots {
                generation: 0,
                threads: 0,
                nrows: 0,
                chunk: 0,
                matrix: 0,
                x_ptr: 0,
                x_len: 0,
                x_q8_ptr: 0,
                x_q8_len: 0,
                job_kind: JOB_F32,
                out_ptr: 0,
            }),
            idle_mutex: Mutex::new(()),
            work_cv: Condvar::new(),
            completion_mutex: Mutex::new(()),
            done_cv: Condvar::new(),
            next_chunk: AtomicUsize::new(0),
            shutdown: AtomicUsize::new(0),
        });

        let mut handles = Vec::with_capacity(n_workers.saturating_sub(1));
        for worker_id in 0..n_workers.saturating_sub(1) {
            let inner = Arc::clone(&inner);
            handles.push(thread::spawn(move || worker_main(inner, worker_id)));
        }

        Self {
            inner,
            _workers: handles,
        }
    }

    pub fn parallel_matvec_q4_q8(
        &self,
        matrix: &WeightMatrix<'_>,
        x_q8: &[BlockQ8_0],
        out: &mut [f32],
        nrows: usize,
        threads: usize,
    ) {
        self.parallel_matvec_kind(
            matrix,
            0,
            0,
            x_q8.as_ptr() as usize,
            x_q8.len(),
            JOB_Q4_Q8,
            out,
            nrows,
            threads,
        );
    }

    pub fn parallel_matvec_k_q8(
        &self,
        matrix: &WeightMatrix<'_>,
        x_q8: &[kernels::blocks::BlockQ8_K],
        out: &mut [f32],
        nrows: usize,
        threads: usize,
    ) {
        self.parallel_matvec_kind(
            matrix,
            0,
            0,
            x_q8.as_ptr() as usize,
            x_q8.len(),
            JOB_K_Q8,
            out,
            nrows,
            threads,
        );
    }

    pub fn parallel_matvec(
        &self,
        matrix: &WeightMatrix<'_>,
        x: &[f32],
        out: &mut [f32],
        nrows: usize,
        threads: usize,
    ) {
        self.parallel_matvec_kind(
            matrix,
            x.as_ptr() as usize,
            x.len(),
            0,
            0,
            JOB_F32,
            out,
            nrows,
            threads,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn parallel_matvec_kind(
        &self,
        matrix: &WeightMatrix<'_>,
        x_ptr: usize,
        x_len: usize,
        x_q8_ptr: usize,
        x_q8_len: usize,
        job_kind: u8,
        out: &mut [f32],
        nrows: usize,
        threads: usize,
    ) {
        debug_assert_eq!(out.len(), nrows);
        if threads <= 1 || nrows < threads * 4 {
            match job_kind {
                JOB_Q4_Q8 => {
                    let x_q8 = unsafe {
                        std::slice::from_raw_parts(x_q8_ptr as *const BlockQ8_0, x_q8_len)
                    };
                    matrix.matvec_rows_q4_q8(x_q8, 0, nrows, out);
                }
                JOB_K_Q8 => {
                    let x_q8 = unsafe {
                        std::slice::from_raw_parts(
                            x_q8_ptr as *const kernels::blocks::BlockQ8_K,
                            x_q8_len,
                        )
                    };
                    matrix.matvec_rows_k_q8(x_q8, 0, nrows, out);
                }
                _ => matrix.matvec_rows(
                    unsafe { std::slice::from_raw_parts(x_ptr as *const f32, x_len) },
                    0,
                    nrows,
                    out,
                ),
            }
            return;
        }

        let threads = threads.min(nrows);
        let chunk = nrows.div_ceil(threads);
        let generation = {
            let mut jobs = self.inner.jobs.lock().expect("pool jobs");
            jobs.generation = jobs.generation.wrapping_add(1);
            jobs.threads = threads;
            jobs.nrows = nrows;
            jobs.chunk = chunk;
            jobs.matrix = matrix as *const WeightMatrix<'_> as usize;
            jobs.x_ptr = x_ptr;
            jobs.x_len = x_len;
            jobs.x_q8_ptr = x_q8_ptr;
            jobs.x_q8_len = x_q8_len;
            jobs.job_kind = job_kind;
            jobs.out_ptr = out.as_mut_ptr() as usize;
            jobs.generation
        };

        self.inner.publish_work(generation);

        execute_chunks(
            &self.inner,
            matrix,
            x_ptr,
            x_len,
            x_q8_ptr,
            x_q8_len,
            job_kind,
            out,
            nrows,
            chunk,
        );

        let worker_count = threads.saturating_sub(1);
        while self.inner.workers_done.load(Ordering::Acquire) < worker_count {
            let mut guard = self
                .inner
                .completion_mutex
                .lock()
                .expect("completion mutex");
            while self.inner.workers_done.load(Ordering::Acquire) < worker_count {
                guard = self.inner.done_cv.wait(guard).expect("pool done wait");
            }
        }
    }
}

impl Drop for MatvecThreadPool {
    fn drop(&mut self) {
        self.inner.notify_shutdown();
    }
}

fn worker_main(inner: Arc<PoolInner>, worker_id: usize) {
    let mut seen_gen = 0_u64;
    loop {
        if inner.shutdown.load(Ordering::Acquire) != 0 {
            return;
        }

        let mut spins = 0_u32;
        loop {
            let gen = inner.work_gen.load(Ordering::Acquire);
            if inner.shutdown.load(Ordering::Acquire) != 0 {
                return;
            }
            if gen != 0 && gen != seen_gen {
                break;
            }
            if spins < SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let mut guard = inner.idle_mutex.lock().expect("idle mutex");
            loop {
                let gen = inner.work_gen.load(Ordering::Acquire);
                if inner.shutdown.load(Ordering::Acquire) != 0 {
                    return;
                }
                if gen != 0 && gen != seen_gen {
                    break;
                }
                guard = inner.work_cv.wait(guard).expect("pool work wait");
            }
            break;
        }

        let job = {
            let jobs = inner.jobs.lock().expect("pool jobs");
            let generation = inner.work_gen.load(Ordering::Acquire);
            if jobs.generation != generation {
                continue;
            }
            jobs.clone_fields()
        };

        if worker_id >= job.threads.saturating_sub(1) {
            seen_gen = job.generation;
            continue;
        }

        // SAFETY: coordinator blocks until workers_done before returning or publishing a new job.
        let matrix = unsafe { &*(job.matrix as *const WeightMatrix<'_>) };
        let out = unsafe { std::slice::from_raw_parts_mut(job.out_ptr as *mut f32, job.nrows) };

        execute_chunks(
            &inner,
            matrix,
            job.x_ptr,
            job.x_len,
            job.x_q8_ptr,
            job.x_q8_len,
            job.job_kind,
            out,
            job.nrows,
            job.chunk,
        );

        inner.worker_finished();
        seen_gen = job.generation;
    }
}

impl JobSlots {
    fn clone_fields(&self) -> Self {
        Self {
            generation: self.generation,
            threads: self.threads,
            nrows: self.nrows,
            chunk: self.chunk,
            matrix: self.matrix,
            x_ptr: self.x_ptr,
            x_len: self.x_len,
            x_q8_ptr: self.x_q8_ptr,
            x_q8_len: self.x_q8_len,
            job_kind: self.job_kind,
            out_ptr: self.out_ptr,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_chunks(
    inner: &PoolInner,
    matrix: &WeightMatrix<'_>,
    x_ptr: usize,
    x_len: usize,
    x_q8_ptr: usize,
    x_q8_len: usize,
    job_kind: u8,
    out: &mut [f32],
    nrows: usize,
    chunk: usize,
) {
    loop {
        let t = inner.next_chunk.fetch_add(1, Ordering::AcqRel);
        let r0 = t * chunk;
        if r0 >= nrows {
            break;
        }
        let r1 = (r0 + chunk).min(nrows);
        match job_kind {
            JOB_Q4_Q8 => {
                let x_q8 =
                    unsafe { std::slice::from_raw_parts(x_q8_ptr as *const BlockQ8_0, x_q8_len) };
                matrix.matvec_rows_q4_q8(x_q8, r0, r1, &mut out[r0..r1]);
            }
            JOB_K_Q8 => {
                let x_q8 = unsafe {
                    std::slice::from_raw_parts(
                        x_q8_ptr as *const kernels::blocks::BlockQ8_K,
                        x_q8_len,
                    )
                };
                matrix.matvec_rows_k_q8(x_q8, r0, r1, &mut out[r0..r1]);
            }
            _ => {
                let x = unsafe { std::slice::from_raw_parts(x_ptr as *const f32, x_len) };
                matrix.matvec_rows(x, r0, r1, &mut out[r0..r1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use gguf::GgmlType;
    use kernels::blocks::{
        BlockQ4_0, BlockQ4_K, BlockQ6_K, BlockQ8_0, BlockQ8_K, QK4_0, QK8_0, QK_K,
    };
    use kernels::fp16::f32_to_f16;
    use kernels::q8_k::quantize_row_q8_k;
    use kernels::quantize::quantize_row_q8_0;

    use super::*;

    /// Per `run_stress` call; a hang must panic before this elapses (keeps CI alive).
    const STRESS_TIMEOUT: Duration = Duration::from_secs(20);

    fn stress_iters(nrows: usize, iters_default: usize) -> usize {
        if nrows >= 3072 {
            40
        } else if nrows >= 1024 {
            120
        } else {
            iters_default
        }
    }

    fn synth_q4_0(ncols: usize, nrows: usize) -> (Vec<u8>, Vec<f32>) {
        let blocks_per_row = ncols / QK4_0;
        let mut data = vec![0_u8; nrows * blocks_per_row * std::mem::size_of::<BlockQ4_0>()];
        for i in 0..nrows * blocks_per_row {
            let b = BlockQ4_0 {
                d: f32_to_f16(0.01 + (i % 17) as f32 * 0.001),
                qs: core::array::from_fn(|j| ((i + j) % 255) as u8),
            };
            let off = i * std::mem::size_of::<BlockQ4_0>();
            // SAFETY: `BlockQ4_0` is plain data with no padding requirements beyond copy.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&b as *const BlockQ4_0).cast::<u8>(),
                    data.as_mut_ptr().add(off),
                    std::mem::size_of::<BlockQ4_0>(),
                );
            }
        }
        let x: Vec<f32> = (0..ncols).map(|i| (i as f32 * 0.003).sin()).collect();
        (data, x)
    }

    fn synth_q4_k(ncols: usize, nrows: usize) -> (Vec<u8>, Vec<f32>) {
        let blocks_per_row = ncols / QK_K;
        let mut data = vec![0_u8; nrows * blocks_per_row * std::mem::size_of::<BlockQ4_K>()];
        for i in 0..nrows * blocks_per_row {
            let b = BlockQ4_K {
                d: f32_to_f16(0.02),
                dmin: f32_to_f16(0.01),
                scales: core::array::from_fn(|j| (1 + (i + j) % 12) as u8),
                qs: core::array::from_fn(|j| ((i * 3 + j) % 256) as u8),
            };
            let off = i * std::mem::size_of::<BlockQ4_K>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&b as *const BlockQ4_K).cast::<u8>(),
                    data.as_mut_ptr().add(off),
                    std::mem::size_of::<BlockQ4_K>(),
                );
            }
        }
        let x: Vec<f32> = (0..ncols).map(|i| (i as f32 * 0.002).cos()).collect();
        (data, x)
    }

    fn synth_q6_k(ncols: usize, nrows: usize) -> (Vec<u8>, Vec<f32>) {
        let blocks_per_row = ncols / QK_K;
        let mut data = vec![0_u8; nrows * blocks_per_row * std::mem::size_of::<BlockQ6_K>()];
        for i in 0..nrows * blocks_per_row {
            let b = BlockQ6_K {
                ql: core::array::from_fn(|j| ((i + j) % 256) as u8),
                qh: core::array::from_fn(|j| ((i + j * 2) % 256) as u8),
                scales: core::array::from_fn(|j| ((j as i32 + i as i32) % 17 - 8) as i8),
                d: f32_to_f16(0.03),
            };
            let off = i * std::mem::size_of::<BlockQ6_K>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&b as *const BlockQ6_K).cast::<u8>(),
                    data.as_mut_ptr().add(off),
                    std::mem::size_of::<BlockQ6_K>(),
                );
            }
        }
        let x: Vec<f32> = (0..ncols).map(|i| (i as f32 * 0.0017).sin()).collect();
        (data, x)
    }

    fn run_stress(
        pool_threads: usize,
        matvec_threads: usize,
        ty: GgmlType,
        ncols: usize,
        nrows: usize,
        iters: usize,
    ) {
        let pool = MatvecThreadPool::new(pool_threads);
        let (data, x) = match ty {
            GgmlType::Q4_0 => synth_q4_0(ncols, nrows),
            GgmlType::Q4_K => synth_q4_k(ncols, nrows),
            GgmlType::Q6_K => synth_q6_k(ncols, nrows),
            _ => panic!("unsupported stress type"),
        };
        let matrix = WeightMatrix {
            ty,
            data: &data,
            ncols,
            nrows,
        };
        let mut out = vec![0.0_f32; nrows];
        let nblocks_q8_0 = ncols / QK8_0;
        let mut x_q8_0 = vec![
            BlockQ8_0 {
                d: 0,
                qs: [0; QK8_0]
            };
            nblocks_q8_0.max(1)
        ];
        let nblocks_q8_k = ncols / QK_K;
        let mut x_q8_k = vec![
            BlockQ8_K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; QK_K / 16],
            };
            nblocks_q8_k.max(1)
        ];

        let start = Instant::now();
        for i in 0..iters {
            assert!(
                start.elapsed() < STRESS_TIMEOUT,
                "thread pool hung: iter={i}/{iters} pool={pool_threads} matvec_threads={matvec_threads} ty={ty:?} shape={nrows}x{ncols} (limit {:?})",
                STRESS_TIMEOUT
            );
            out.fill(0.0);
            match ty {
                GgmlType::Q4_0 => {
                    quantize_row_q8_0(&x, &mut x_q8_0[..nblocks_q8_0]);
                    pool.parallel_matvec_q4_q8(
                        &matrix,
                        &x_q8_0[..nblocks_q8_0],
                        &mut out,
                        nrows,
                        matvec_threads,
                    );
                }
                GgmlType::Q4_K | GgmlType::Q6_K => {
                    quantize_row_q8_k(&x, &mut x_q8_k[..nblocks_q8_k]);
                    pool.parallel_matvec_k_q8(
                        &matrix,
                        &x_q8_k[..nblocks_q8_k],
                        &mut out,
                        nrows,
                        matvec_threads,
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    /// Qwen3-0.6B-ish matvec shapes (hidden 1024, FFN 3072).
    const QWEN_DIMS: &[(usize, usize)] =
        &[(1024, 1), (1024, 7), (1024, 96), (1024, 1024), (1024, 3072)];

    const THREAD_COUNTS: &[usize] = &[4, 8, 16, 24, 32];

    fn stress_matrix(iters_base: usize) {
        let dims: &[(usize, usize)] = if cfg!(debug_assertions) {
            &[(1024, 7), (1024, 96), (1024, 3072)]
        } else {
            QWEN_DIMS
        };
        for &(ncols, nrows) in dims {
            for &pool_t in THREAD_COUNTS {
                if pool_t < 4 {
                    continue;
                }
                for &ty in &[GgmlType::Q4_0, GgmlType::Q4_K, GgmlType::Q6_K] {
                    let mut iters = stress_iters(nrows, iters_base);
                    if cfg!(debug_assertions) {
                        iters = (iters / 8).max(12);
                    }
                    run_stress(pool_t, pool_t, ty, ncols, nrows, iters);
                    if nrows >= 128 && pool_t >= 8 {
                        run_stress(pool_t, pool_t / 2, ty, ncols, nrows, (iters / 2).max(8));
                    }
                }
            }
        }
    }

    #[test]
    fn thread_pool_high_thread_stress_no_deadlock() {
        stress_matrix(800);
    }

    #[test]
    fn thread_pool_stress_full() {
        let base = if cfg!(debug_assertions) { 400 } else { 2_000 };
        stress_matrix(base);
    }
}
