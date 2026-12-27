//! Persistent worker threads for parallel matvec (avoids per-call `thread::scope` spawn).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use kernels::blocks::BlockQ8_0;

use crate::weights::WeightMatrix;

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
    out_ptr: usize,
    workers_done: usize,
}

struct PoolInner {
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
        debug_assert_eq!(out.len(), nrows);
        debug_assert_eq!(x_q8.len(), matrix.ncols / kernels::blocks::QK4_0);

        if threads <= 1 || nrows < threads * 4 {
            matrix.matvec_rows_q4_q8(x_q8, 0, nrows, out);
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
            jobs.x_ptr = 0;
            jobs.x_len = 0;
            jobs.x_q8_ptr = x_q8.as_ptr() as usize;
            jobs.x_q8_len = x_q8.len();
            jobs.out_ptr = out.as_mut_ptr() as usize;
            jobs.workers_done = 0;
            jobs.generation
        };

        self.inner.next_chunk.store(0, Ordering::Release);
        self.inner.work_cv.notify_all();

        execute_chunks_q4_q8(&self.inner, generation, matrix, x_q8, out, nrows, chunk);

        let mut jobs = self.inner.jobs.lock().expect("pool jobs");
        let worker_count = threads.saturating_sub(1);
        while jobs.workers_done < worker_count {
            jobs = self.inner.done_cv.wait(jobs).expect("pool done wait");
        }
    }

    pub fn parallel_matvec(
        &self,
        matrix: &WeightMatrix<'_>,
        x: &[f32],
        out: &mut [f32],
        nrows: usize,
        threads: usize,
    ) {
        debug_assert_eq!(out.len(), nrows);
        debug_assert_eq!(x.len(), matrix.ncols);

        if threads <= 1 || nrows < threads * 4 {
            matrix.matvec_rows(x, 0, nrows, out);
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
            jobs.x_ptr = x.as_ptr() as usize;
            jobs.x_len = x.len();
            jobs.x_q8_ptr = 0;
            jobs.x_q8_len = 0;
            jobs.out_ptr = out.as_mut_ptr() as usize;
            jobs.workers_done = 0;
            jobs.generation
        };

        self.inner.next_chunk.store(0, Ordering::Release);
        self.inner.work_cv.notify_all();

        execute_chunks_f32(&self.inner, generation, matrix, x, out, nrows, chunk);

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
        let job = {
            let mut jobs = inner.jobs.lock().expect("pool jobs");
            let mut spins = 0_u32;
            while jobs.generation == 0 || jobs.generation == seen_gen {
                if inner.shutdown.load(Ordering::Acquire) != 0 {
                    return;
                }
                if spins < 4096 {
                    spins += 1;
                    std::hint::spin_loop();
                    if let Ok(guard) = inner.jobs.try_lock() {
                        jobs = guard;
                        continue;
                    }
                    continue;
                }
                jobs = inner.work_cv.wait(jobs).expect("pool work wait");
            }
            jobs.clone_fields()
        };

        // SAFETY: coordinator holds `out` and blocks until workers_done before returning.
        let matrix = unsafe { &*(job.matrix as *const WeightMatrix<'_>) };
        let out = unsafe { std::slice::from_raw_parts_mut(job.out_ptr as *mut f32, job.nrows) };

        if job.x_q8_ptr != 0 {
            let x_q8 = unsafe {
                std::slice::from_raw_parts(job.x_q8_ptr as *const BlockQ8_0, job.x_q8_len)
            };
            execute_chunks_q4_q8(
                &inner,
                job.generation,
                matrix,
                x_q8,
                out,
                job.nrows,
                job.chunk,
            );
        } else {
            let x = unsafe { std::slice::from_raw_parts(job.x_ptr as *const f32, job.x_len) };
            execute_chunks_f32(&inner, job.generation, matrix, x, out, job.nrows, job.chunk);
        }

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
            out_ptr: self.out_ptr,
            workers_done: self.workers_done,
        }
    }
}

fn execute_chunks_f32(
    inner: &PoolInner,
    generation: u64,
    matrix: &WeightMatrix<'_>,
    x: &[f32],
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
        matrix.matvec_rows(x, r0, r1, &mut out[r0..r1]);
        let jobs = inner.jobs.lock().expect("pool jobs");
        if jobs.generation != generation {
            return;
        }
    }
}

fn execute_chunks_q4_q8(
    inner: &PoolInner,
    generation: u64,
    matrix: &WeightMatrix<'_>,
    x_q8: &[BlockQ8_0],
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
        matrix.matvec_rows_q4_q8(x_q8, r0, r1, &mut out[r0..r1]);
        let jobs = inner.jobs.lock().expect("pool jobs");
        if jobs.generation != generation {
            return;
        }
    }
}
