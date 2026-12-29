use std::time::{Duration, Instant};

use crate::forward::{EngineOptions, InferenceEngine};
use crate::sampler::{Sampler, SamplerConfig};

#[derive(Clone, Debug, Default)]
pub struct GenerationStats {
    pub time_to_first_token_ms: f64,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
}

pub struct GenerateConfig {
    pub max_tokens: usize,
    pub add_bos: bool,
    pub sampler: SamplerConfig,
}

pub struct GenerationOutcome {
    pub tokens: Vec<u32>,
    pub stats: GenerationStats,
}

impl InferenceEngine<'_> {
    pub fn generate(
        &mut self,
        prompt_tokens: &[u32],
        gen: &GenerateConfig,
        mut on_token: impl FnMut(u32),
    ) -> GenerationOutcome {
        self.reset_kv();
        let mut tokens = Vec::new();
        if gen.add_bos {
            if let Some(bos) = self.config.bos_token_id {
                tokens.push(bos);
            }
        }
        tokens.extend_from_slice(prompt_tokens);

        let mut sampler = Sampler::new(gen.sampler.clone(), self.config.vocab_size);
        let mut history = Vec::new();

        let t0 = Instant::now();
        let prefill_n = tokens.len();
        let mut pos = 0usize;
        let mut last_logits = None;
        for &tok in &tokens {
            last_logits = Some(self.forward_token(tok, pos).expect("prefill forward"));
            history.push(tok);
            pos += 1;
        }
        let prefill_dt = t0.elapsed();

        let mut first_token_ms = 0.0;
        let mut decoded = 0usize;
        let t1 = Instant::now();
        while decoded < gen.max_tokens {
            let logits = last_logits.expect("prefill produced logits");
            let next = sampler.sample(logits, &history);
            if decoded == 0 {
                first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            tokens.push(next);
            on_token(next);
            history.push(next);
            decoded += 1;

            if let Some(eos) = self.config.eos_token_id {
                if next == eos {
                    break;
                }
            }

            if decoded == gen.max_tokens {
                break;
            }
            last_logits = Some(self.forward_token(next, pos).expect("decode forward"));
            pos += 1;
        }
        let decode_dt = t1.elapsed();

        let stats = GenerationStats {
            time_to_first_token_ms: first_token_ms,
            prefill_tokens: prefill_n,
            decode_tokens: decoded,
            prefill_tok_s: rate(prefill_n, prefill_dt),
            decode_tok_s: rate(decoded.saturating_sub(1), decode_dt),
        };
        GenerationOutcome { tokens, stats }
    }
}

fn rate(n: usize, dt: Duration) -> f64 {
    let s = dt.as_secs_f64().max(1e-9);
    n as f64 / s
}

/// Default matvec thread count: avoid using all logical CPUs on hybrid P+E parts
/// (E-cores hurt lock-heavy pools); explicit `--threads` overrides.
fn default_worker_threads() -> usize {
    let n = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    if n > 16 {
        16
    } else {
        n
    }
}

pub fn default_engine_options(threads: Option<usize>, fp16_kv: bool) -> EngineOptions {
    let threads = threads.unwrap_or_else(default_worker_threads);
    EngineOptions { threads, fp16_kv }
}
