//! Benchmark receipt, binary honesty checks, and llama.cpp parity harness.

pub mod binary_honesty;
pub mod binary_size;
pub mod memory;
pub mod mock_engine;
pub mod parity;
pub mod receipt;
pub mod runner;
pub mod stats;

pub use binary_honesty::{verify_binary_honesty, BinaryHonestyReport};
pub use parity::{run_parity_suite, ParityReport};
pub use receipt::{format_markdown_table, Receipt};
pub use runner::{run_bench, BenchConfig, BenchReport};
