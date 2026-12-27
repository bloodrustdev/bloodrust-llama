use std::io::{self, Write};
use std::path::Path;

use engine::{default_engine_options, GenerateConfig, GenerationStats, Model, SamplerConfig};
use gguf::GgufFile;
use tokenizer::Tokenizer;

pub struct RunOptions {
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub threads: Option<usize>,
    pub fp16_kv: bool,
    pub no_bos: bool,
    pub stats: bool,
}

pub fn run(path: &Path, opts: &RunOptions) -> io::Result<()> {
    let model = Model::open(path).map_err(io_err)?;
    let gguf = GgufFile::open(path).map_err(io_err)?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(io_err)?;

    let add_bos = if opts.no_bos {
        false
    } else {
        tok.config().add_bos
    };
    let prompt_tokens = tok.encode(&opts.prompt, add_bos).map_err(io_err)?;

    let eng_opts = default_engine_options(opts.threads, opts.fp16_kv);
    let mut engine = model.engine(eng_opts).map_err(io_err)?;

    let gen = GenerateConfig {
        max_tokens: opts.max_tokens,
        add_bos: false,
        sampler: SamplerConfig {
            temperature: opts.temperature,
            top_k: opts.top_k,
            top_p: opts.top_p,
            min_p: opts.min_p,
            repeat_penalty: opts.repeat_penalty,
            seed: opts.seed,
        },
    };

    let mut generated: Vec<u32> = Vec::new();
    let outcome = engine.generate(&prompt_tokens, &gen, |tok| {
        generated.push(tok);
    });

    print_generation(&tok, &prompt_tokens, &generated, &outcome.stats, opts.stats)
}

fn io_err(e: impl std::fmt::Display) -> io::Error {
    io::Error::other(e.to_string())
}

pub fn print_generation(
    tok: &Tokenizer,
    prompt_tokens: &[u32],
    generated: &[u32],
    stats: &GenerationStats,
    show_stats: bool,
) -> io::Result<()> {
    let mut out = io::stdout().lock();
    let gen_text = tok.decode(generated).unwrap_or_default();
    write!(out, "{gen_text}")?;
    if show_stats {
        let peak = bench_harness::memory::current_peak_rss()
            .map(|p| p.kilobytes)
            .unwrap_or(0);
        writeln!(out)?;
        writeln!(
            out,
            "\n[stats] prefill: {:.2} tok/s ({} tok), decode: {:.2} tok/s ({} tok), peak RSS: {} KiB",
            stats.prefill_tok_s,
            stats.prefill_tokens,
            stats.decode_tok_s,
            stats.decode_tokens,
            peak
        )?;
    } else if !gen_text.is_empty() && !gen_text.ends_with('\n') {
        writeln!(out)?;
    }
    let _ = prompt_tokens;
    Ok(())
}
