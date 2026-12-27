use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use engine::{default_engine_options, GenerateConfig, Model, SamplerConfig};
use gguf::GgufFile;
use tokenizer::Tokenizer;

use crate::binary_honesty::verify_binary_honesty;
use crate::binary_size::measure_disk_footprint;
use crate::memory::current_peak_rss;
use crate::mock_engine::simulate_prefill_decode;
use crate::parity::FIXTURES;
use crate::receipt::{format_markdown_table, Receipt};
use crate::stats::summarize;

/// Benchmark harness configuration.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub executable: PathBuf,
    pub runs: usize,
    pub warmup: usize,
    pub logit_tolerance: f32,
    pub model_path: Option<PathBuf>,
    pub llama_bin: Option<PathBuf>,
    pub threads: Option<usize>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            executable: PathBuf::from("target/release/bloodrust-llama"),
            runs: 5,
            warmup: 1,
            logit_tolerance: 1e-5,
            model_path: None,
            llama_bin: None,
            threads: None,
        }
    }
}

/// Output of `run_bench`.
#[derive(Debug, Clone)]
pub struct BenchReport {
    pub receipt: Receipt,
    pub json: String,
    pub markdown: String,
}

/// Run parity, honesty checks, and timed mock inference for the receipt.
pub fn run_bench(config: &BenchConfig) -> BenchReport {
    let honesty = verify_binary_honesty(&config.executable);
    let binary_sizes = measure_disk_footprint(&config.executable);
    let parity = crate::parity::run_parity_suite_with_llama(
        config.logit_tolerance,
        config.model_path.as_deref(),
        config.llama_bin.as_deref(),
    );

    let mut cold_samples = Vec::new();
    let mut prefill_samples = Vec::new();
    let mut decode_samples = Vec::new();

    let fx = &FIXTURES[0];
    let (prefill_label, decode_label) = if config.model_path.is_some() {
        ("measured", "measured")
    } else {
        ("mock", "mock")
    };

    let bench_prompt = crate::parity::PARITY_BENCH_PROMPT;
    let bench_decode = crate::parity::PARITY_DECODE_TOKENS;

    if let Some(ref model) = config.model_path {
        for _ in 0..config.warmup {
            let _ = measured_timed_iteration(
                model,
                bench_prompt,
                fx.seed,
                bench_decode,
                config.threads,
            );
        }
        for _ in 0..config.runs {
            let sample = measured_timed_iteration(
                model,
                bench_prompt,
                fx.seed,
                bench_decode,
                config.threads,
            );
            cold_samples.push(sample.cold_start_ms);
            prefill_samples.push(sample.prefill_tok_s);
            decode_samples.push(sample.decode_tok_s);
        }
    } else {
        for _ in 0..config.warmup {
            let _ = mock_timed_iteration(
                &config.executable,
                fx.prompt,
                fx.seed,
                fx.prefill_tokens,
                fx.decode_tokens,
            );
        }
        for _ in 0..config.runs {
            let sample = mock_timed_iteration(
                &config.executable,
                fx.prompt,
                fx.seed,
                fx.prefill_tokens,
                fx.decode_tokens,
            );
            cold_samples.push(sample.cold_start_ms);
            prefill_samples.push(sample.prefill_tok_s);
            decode_samples.push(sample.decode_tok_s);
        }
    }

    let peak = current_peak_rss().unwrap_or(crate::memory::PeakRss {
        kilobytes: 0,
        label: "inferred",
    });

    let receipt = Receipt {
        binary_sizes,
        peak_rss_kb: peak.kilobytes,
        peak_rss_label: peak.label,
        cold_start_ms: summarize(&cold_samples),
        prefill_tok_s: summarize(&prefill_samples),
        decode_tok_s: summarize(&decode_samples),
        runs: config.runs,
        cold_start_label: "measured",
        prefill_tok_s_label: prefill_label,
        decode_tok_s_label: decode_label,
        honesty,
        parity,
    };

    let json = receipt.to_json_pretty();
    let markdown = format_markdown_table(&receipt);
    BenchReport {
        receipt,
        json,
        markdown,
    }
}

struct IterationSample {
    cold_start_ms: f64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
}

fn mock_timed_iteration(
    executable: &Path,
    prompt: &str,
    seed: u64,
    prefill_n: usize,
    decode_n: usize,
) -> IterationSample {
    let cold_start_ms = measure_cold_start_ms(executable);

    let t_prefill = Instant::now();
    let (prefill, decode) = simulate_prefill_decode(prompt, seed, prefill_n, decode_n);
    let prefill_secs = t_prefill.elapsed().as_secs_f64().max(1e-9);

    let t_decode = Instant::now();
    let _ = simulate_prefill_decode(prompt, seed, prefill_n, decode_n).1;
    let decode_secs = t_decode.elapsed().as_secs_f64().max(1e-9);

    IterationSample {
        cold_start_ms,
        prefill_tok_s: prefill.len() as f64 / prefill_secs,
        decode_tok_s: decode.len() as f64 / decode_secs,
    }
}

fn measured_timed_iteration(
    model_path: &Path,
    prompt_text: &str,
    seed: u64,
    decode_n: usize,
    threads: Option<usize>,
) -> IterationSample {
    let cold_start_ms = measure_model_cold_start_ms(model_path);
    let stats = run_engine_bench(model_path, prompt_text, seed, decode_n, threads);
    IterationSample {
        cold_start_ms,
        prefill_tok_s: stats.prefill_tok_s,
        decode_tok_s: stats.decode_tok_s,
    }
}

fn measure_model_cold_start_ms(model_path: &Path) -> f64 {
    let t0 = Instant::now();
    let _ = Model::open(model_path);
    t0.elapsed().as_secs_f64() * 1000.0
}

fn run_engine_bench(
    model_path: &Path,
    prompt_text: &str,
    seed: u64,
    decode_n: usize,
    threads: Option<usize>,
) -> engine::GenerationStats {
    let model = Model::open(model_path).expect("open gguf model");
    let gguf = GgufFile::open(model_path).expect("open gguf metadata");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let prompt = tok
        .encode(prompt_text, tok.config().add_bos)
        .expect("encode prompt");
    let mut engine = model
        .engine(default_engine_options(threads, false))
        .expect("engine");
    let gen = GenerateConfig {
        max_tokens: decode_n,
        add_bos: false,
        sampler: SamplerConfig {
            temperature: 0.0,
            seed,
            ..SamplerConfig::default()
        },
    };
    engine.generate(&prompt, &gen, |_| {}).stats
}

fn measure_cold_start_ms(executable: &Path) -> f64 {
    let t0 = Instant::now();
    let _ = Command::new(executable)
        .arg("help")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    t0.elapsed().as_secs_f64() * 1000.0
}

/// Parse peak RSS from `/usr/bin/time -v` (Linux) stderr.
pub fn parse_time_v_peak_rss_kb(stderr: &str) -> Option<u64> {
    for line in stderr.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("Maximum resident set size (kbytes):") {
            return rest.trim().parse().ok();
        }
    }
    None
}

/// Parse peak RSS from `/usr/bin/time -l` (macOS) stderr (bytes).
pub fn parse_time_l_peak_rss_kb(stderr: &str) -> Option<u64> {
    for line in stderr.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("maximum resident set size") {
            let bytes: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(bytes / 1024);
        }
    }
    None
}

/// Resolve the benchmark target executable path.
pub fn resolve_executable(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        return exe;
    }
    BenchConfig::default().executable
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_linux_time_v() {
        let stderr = "Maximum resident set size (kbytes): 12345\n";
        assert_eq!(parse_time_v_peak_rss_kb(stderr), Some(12345));
    }

    #[test]
    fn parse_macos_time_l() {
        let stderr = "          maximum resident set size               2097152\n";
        assert_eq!(parse_time_l_peak_rss_kb(stderr), Some(2048));
    }

    #[test]
    fn bench_smoke() {
        let exe = std::env::current_exe().unwrap();
        let config = BenchConfig {
            executable: exe,
            runs: 3,
            warmup: 1,
            ..BenchConfig::default()
        };
        let report = run_bench(&config);
        assert!(!report.json.is_empty());
        assert!(report.markdown.contains("benchmark receipt"));
    }
}
