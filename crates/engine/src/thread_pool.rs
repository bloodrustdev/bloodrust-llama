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
    workers_done: usize,
}

/// `0` = f32 activations, `1` = Q4_0×Q8_0, `2` = Q4_K/Q6_K×Q8_K.
const JOB_F32: u8 = 0;
const JOB_Q4_Q8: u8 = 1;
const JOB_K_Q8: u8 = 2;

struct PoolInner {
    work_gen: AtomicU64,
    jobs: Mutex<JobSlots>,
    work_cv: Condvar,
    done_cv: Condvar,
    next_chunk: AtomicUsize,
    shutdown: AtomicUsize,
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
                workers_done: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            next_chunk: AtomicUsize::new(0),
            shutdown: AtomicUsize::new(0),
        });

        let mut handles = Vec::with_capacity(n_workers.saturating_sub(1));
        for _ in 1..n_workers {
            let inner = Arc::clone(&inner);
            handles.push(thread::spawn(move || worker_main(inner)));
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
            jobs.workers_done = 0;
            jobs.generation
        };

        self.inner.work_gen.store(generation, Ordering::Release);
        self.inner.next_chunk.store(0, Ordering::Release);
        self.inner.work_cv.notify_all();

        execute_chunks(
            &self.inner,
            generation,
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

        let mut jobs = self.inner.jobs.lock().expect("pool jobs");
        let worker_count = threads.saturating_sub(1);
        while jobs.workers_done < worker_count {
            jobs = self.inner.done_cv.wait(jobs).expect("pool done wait");
        }
    }
}

impl Drop for MatvecThreadPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(1, Ordering::Release);
        self.inner.work_cv.notify_all();
    }
}

fn worker_main(inner: Arc<PoolInner>) {
    let mut seen_gen = 0_u64;
    loop {
        if inner.shutdown.load(Ordering::Acquire) != 0 {
            return;
        }
        let mut spins = 0_u32;
        while inner.work_gen.load(Ordering::Acquire) == seen_gen
            || inner.work_gen.load(Ordering::Acquire) == 0
        {
            if inner.shutdown.load(Ordering::Acquire) != 0 {
                return;
            }
            if spins < SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let mut jobs = inner.jobs.lock().expect("pool jobs");
            while inner.work_gen.load(Ordering::Acquire) == seen_gen
                || inner.work_gen.load(Ordering::Acquire) == 0
            {
                if inner.shutdown.load(Ordering::Acquire) != 0 {
                    return;
                }
                jobs = inner.work_cv.wait(jobs).expect("pool work wait");
            }
            break;
        }

        let generation = inner.work_gen.load(Ordering::Acquire);
        let job = {
            let jobs = inner.jobs.lock().expect("pool jobs");
            if jobs.generation != generation {
                continue;
            }
            jobs.clone_fields()
        };

        // SAFETY: coordinator holds `out` and blocks until workers_done before returning.
        let matrix = unsafe { &*(job.matrix as *const WeightMatrix<'_>) };
        let out = unsafe { std::slice::from_raw_parts_mut(job.out_ptr as *mut f32, job.nrows) };

        execute_chunks(
            &inner,
            job.generation,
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

        let mut jobs = inner.jobs.lock().expect("pool jobs");
        if jobs.generation == job.generation {
            jobs.workers_done += 1;
            inner.done_cv.notify_one();
        }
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
            workers_done: self.workers_done,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_chunks(
    inner: &PoolInner,
    generation: u64,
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
        if inner.work_gen.load(Ordering::Acquire) != generation {
            return;
        }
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
