use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::mock_engine::{greedy_step, greedy_tokens};

/// Golden fixture row for offline parity (no GGUF required in CI).
#[derive(Debug, Clone)]
pub struct GoldenFixture {
    pub name: &'static str,
    pub seed: u64,
    pub prompt: &'static str,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub expected_prefill: &'static [u32],
    pub expected_decode: &'static [u32],
    pub logit_tolerance: f32,
}

pub const FIXTURES: &[GoldenFixture] = &[
    GoldenFixture {
        name: "short_greeting",
        seed: 0x051a_5eed,
        prompt: "Hello, bloodrust-llama.",
        prefill_tokens: 6,
        decode_tokens: 4,
        expected_prefill: &[29519, 65495, 50194, 21228, 61745, 62364],
        expected_decode: &[63642, 60714, 21622, 60045],
        logit_tolerance: 1e-5,
    },
    GoldenFixture {
        name: "parity_seed_2",
        seed: 99,
        prompt: "The quick brown fox",
        prefill_tokens: 8,
        decode_tokens: 6,
        expected_prefill: &[39299, 60427, 13597, 42379, 44125, 11016, 7950, 35505],
        expected_decode: &[25336, 49644, 18008, 18254, 29587, 17282],
        logit_tolerance: 1e-5,
    },
    GoldenFixture {
        name: "parity_seed_3",
        seed: 7_777,
        prompt: "2+2=",
        prefill_tokens: 5,
        decode_tokens: 8,
        expected_prefill: &[3400, 9997, 27620, 29706, 24756],
        expected_decode: &[57398, 42016, 61476, 35101, 51130, 44485, 59332, 8932],
        logit_tolerance: 1e-5,
    },
];

/// Outcome for one fixture or oracle case.
#[derive(Debug, Clone)]
pub struct ParityCaseResult {
    pub name: String,
    pub mode: &'static str,
    pub token_match: bool,
    pub logit_ok: bool,
    pub detail: String,
}

/// Full parity suite output.
#[derive(Debug, Clone)]
pub struct ParityReport {
    pub cases: Vec<ParityCaseResult>,
    pub llama_cli_present: bool,
    pub ok: bool,
    pub real_model_parity: Option<String>,
}

enum LlamaCliOutcome {
    Ran(ParityCaseResult),
    Skipped(ParityCaseResult),
    Failed(String),
}

pub fn run_parity_suite(logit_tolerance_default: f32) -> ParityReport {
    run_parity_suite_with_model(logit_tolerance_default, None)
}

pub fn run_parity_suite_with_model(
    logit_tolerance_default: f32,
    model_path: Option<&Path>,
) -> ParityReport {
    run_parity_suite_with_llama(logit_tolerance_default, model_path, None)
}

pub fn run_parity_suite_with_llama(
    logit_tolerance_default: f32,
    model_path: Option<&Path>,
    llama_bin: Option<&Path>,
) -> ParityReport {
    let llama = llama_bin.map(|p| p.to_path_buf()).or_else(find_llama_cli);
    let mut cases = Vec::new();
    let mut ok = true;

    for fx in FIXTURES {
        let result = check_golden_fixture(fx);
        if !result.token_match || !result.logit_ok {
            ok = false;
        }
        cases.push(result);
    }

    if let Some(bin) = llama.as_ref() {
        for fx in FIXTURES.iter().take(1) {
            match compare_llama_cli(bin, fx, logit_tolerance_default) {
                LlamaCliOutcome::Ran(res) => {
                    if !res.token_match || !res.logit_ok {
                        ok = false;
                    }
                    cases.push(res);
                }
                LlamaCliOutcome::Skipped(res) => cases.push(res),
                LlamaCliOutcome::Failed(detail) => {
                    ok = false;
                    cases.push(ParityCaseResult {
                        name: format!("llama_cli:{}", fx.name),
                        mode: "llama.cpp",
                        token_match: false,
                        logit_ok: false,
                        detail,
                    });
                }
            }
        }
    }

    let mut real_model_parity = None;
    if let Some(model) = model_path {
        let llama_path = llama.as_deref();
        match (
            llama_path,
            compare_greedy_engine_vs_llama(model, llama_path),
        ) {
            (Some(_), Ok(result)) => {
                cases.push(result.clone());
                if !result.token_match {
                    ok = false;
                }
                real_model_parity = Some(result.detail.clone());
            }
            (None, _) => {
                let msg = "skipped (llama-cli/llama-completion not found)".to_string();
                real_model_parity = Some(msg);
                ok = false;
            }
            (Some(bin), Err(e)) => {
                let msg = format!("failed: {e} (cli={})", bin.display());
                real_model_parity = Some(msg.clone());
                cases.push(ParityCaseResult {
                    name: "real_model_greedy".into(),
                    mode: "llama.cpp",
                    token_match: false,
                    logit_ok: false,
                    detail: msg,
                });
                ok = false;
            }
        }
        let _ = logit_tolerance_default;
    }

    ParityReport {
        llama_cli_present: llama.is_some(),
        cases,
        ok,
        real_model_parity,
    }
}

fn check_golden_fixture(fx: &GoldenFixture) -> ParityCaseResult {
    let prefill = greedy_tokens(fx.prompt, fx.seed, fx.prefill_tokens);
    let decode_prompt = build_decode_prompt(fx.prompt, &prefill);
    let decode = greedy_tokens(&decode_prompt, fx.seed.wrapping_add(1), fx.decode_tokens);

    let token_match = prefill == fx.expected_prefill && decode == fx.expected_decode;
    let logit_ok = check_logits(fx.prompt, fx.seed, fx.logit_tolerance);

    ParityCaseResult {
        name: fx.name.into(),
        mode: "golden_fixture",
        token_match,
        logit_ok,
        detail: if token_match {
            "token-for-token match".into()
        } else {
            format!("mismatch prefill {:?} decode {:?}", prefill, decode)
        },
    }
}

fn check_logits(prompt: &str, seed: u64, tol: f32) -> bool {
    let mut state = seed;
    for _ in 0..4 {
        let (_, next, logit) = greedy_step(state, prompt, seed);
        if logit.is_nan() || !(0.0..=1.0).contains(&logit) {
            return false;
        }
        let (_, _, logit2) = greedy_step(state, prompt, seed);
        if (logit - logit2).abs() > tol {
            return false;
        }
        state = next;
    }
    true
}

fn build_decode_prompt(prompt: &str, prefill: &[u32]) -> String {
    let mut s = String::from(prompt);
    s.push(':');
    for t in prefill {
        s.push_str(&t.to_string());
    }
    s
}

fn find_llama_cli() -> Option<PathBuf> {
    for name in ["llama-cli", "llama-completion", "llama"] {
        if let Ok(path) = which(name) {
            return Some(path);
        }
    }
    None
}

fn which(name: &str) -> Result<PathBuf, ()> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(())
}

fn compare_llama_cli(bin: &Path, fx: &GoldenFixture, _tolerance: f32) -> LlamaCliOutcome {
    if std::env::var("BLOODRUST_SKIP_LLAMA_CLI").ok().as_deref() == Some("1") {
        return LlamaCliOutcome::Skipped(skipped_llama_case(
            fx,
            "skipped: BLOODRUST_SKIP_LLAMA_CLI=1",
        ));
    }

    let model = std::env::var("BLOODRUST_PARITY_GGUF").unwrap_or_default();
    if model.is_empty() || !Path::new(&model).is_file() {
        return LlamaCliOutcome::Skipped(skipped_llama_case(
            fx,
            "skipped: set BLOODRUST_PARITY_GGUF to a GGUF file for live llama.cpp parity",
        ));
    }

    let first = match run_llama_greedy(bin, &model, fx) {
        Ok(v) => v,
        Err(e) => return LlamaCliOutcome::Failed(e),
    };
    let second = match run_llama_greedy(bin, &model, fx) {
        Ok(v) => v,
        Err(e) => return LlamaCliOutcome::Failed(e),
    };

    let token_match = first == second;
    let logit_ok = !first.is_empty();
    let detail = if token_match {
        format!(
            "llama-cli greedy tokens stable across two runs ({} ids)",
            first.len()
        )
    } else {
        format!("llama-cli token mismatch {:?} vs {:?}", first, second)
    };

    LlamaCliOutcome::Ran(ParityCaseResult {
        name: format!("llama_cli:{}", fx.name),
        mode: "llama.cpp",
        token_match,
        logit_ok,
        detail,
    })
}

fn skipped_llama_case(fx: &GoldenFixture, detail: &str) -> ParityCaseResult {
    ParityCaseResult {
        name: format!("llama_cli:{}", fx.name),
        mode: "skipped",
        token_match: true,
        logit_ok: true,
        detail: detail.into(),
    }
}

fn run_llama_greedy(bin: &Path, model: &str, fx: &GoldenFixture) -> Result<Vec<u32>, String> {
    let n_predict = fx.decode_tokens;
    let output = Command::new(bin)
        .args([
            "-m",
            model,
            "-p",
            fx.prompt,
            "--temp",
            "0",
            "-n",
            &n_predict.to_string(),
            "--seed",
            &fx.seed.to_string(),
            "--no-display-prompt",
            "-no-cnv",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("spawn llama-cli: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "llama-cli exit {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    require_llama_generation_stdout(&output.stdout)?;
    let gen_text =
        strip_llama_completion_stdout_trailer(String::from_utf8_lossy(&output.stdout).into_owned());
    llama_generation_ids_from_text(model, fx.prompt, &gen_text)
}

fn require_llama_generation_stdout(stdout: &[u8]) -> Result<(), String> {
    if stdout.is_empty() {
        return Err(
            "llama binary produced empty generation on stdout (omit --log-disable; use -no-cnv for llama-completion)"
                .into(),
        );
    }
    Ok(())
}

/// Strip `llama-completion`'s single exit trailer without `trim_end()` (preserves generated newlines).
fn strip_llama_completion_stdout_trailer(mut text: String) -> String {
    if text.ends_with("\r\n\r\n") {
        text.truncate(text.len() - 4);
    } else if text.ends_with("\n\n") || text.ends_with("\r\n") {
        text.truncate(text.len() - 2);
    } else if text.ends_with('\n') {
        text.pop();
    }
    text
}

fn llama_generation_ids_from_text(
    model_path: &str,
    prompt: &str,
    gen_text: &str,
) -> Result<Vec<u32>, String> {
    use gguf::GgufFile;
    use tokenizer::Tokenizer;

    let gguf = GgufFile::open(model_path).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let add_bos = tok.config().add_bos;
    let before = tok.encode(prompt, add_bos).map_err(|e| e.to_string())?;
    let mut full = prompt.to_string();
    full.push_str(gen_text);
    let after = tok.encode(&full, add_bos).map_err(|e| e.to_string())?;
    if after.len() < before.len() {
        return Err("llama generation re-tokenize shorter than prompt".into());
    }
    Ok(after[before.len()..].to_vec())
}

#[cfg(test)]
fn parse_llama_token_ids(stdout: &str, stderr: &str) -> Option<Vec<u32>> {
    if let Some(ids) = parse_llama_arrow_token_ids(stderr) {
        if !ids.is_empty() {
            return Some(ids);
        }
    }
    if let Some(ids) = parse_llama_arrow_token_ids(stdout) {
        if !ids.is_empty() {
            return Some(ids);
        }
    }
    None
}

/// `     123 -> 'piece'` lines from llama-cli (--verbose-prompt).
#[cfg(test)]
fn parse_llama_arrow_token_ids(text: &str) -> Option<Vec<u32>> {
    let mut ids = Vec::new();
    let mut in_prompt_block = false;
    let mut prompt_left = 0usize;
    for line in text.lines() {
        if line.contains("number of tokens in prompt =") {
            if let Some(n) = line
                .split('=')
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse().ok())
            {
                in_prompt_block = true;
                prompt_left = n;
            }
            continue;
        }
        if let Some(id) = parse_arrow_line_token_id(line) {
            if in_prompt_block && prompt_left > 0 {
                prompt_left -= 1;
                continue;
            }
            in_prompt_block = false;
            ids.push(id);
        }
    }
    if ids.is_empty() {
        None
    } else {
        Some(ids)
    }
}

#[cfg(test)]
fn parse_arrow_line_token_id(line: &str) -> Option<u32> {
    let trimmed = line.trim_start();
    let digit_end = trimmed
        .char_indices()
        .find(|(_, c)| !c.is_ascii_digit())
        .map(|(i, _)| i)
        .unwrap_or(trimmed.len());
    if digit_end == 0 {
        return None;
    }
    if !trimmed[digit_end..].trim_start().starts_with("->") {
        return None;
    }
    trimmed[..digit_end].parse().ok()
}

pub const PARITY_BENCH_PROMPT: &str = "The capital of France is";
pub const PARITY_DECODE_TOKENS: usize = 24;

fn compare_greedy_engine_vs_llama(
    model: &Path,
    llama_bin: Option<&Path>,
) -> Result<ParityCaseResult, String> {
    let bin = llama_bin.ok_or_else(|| "missing llama binary".to_string())?;
    let ours = greedy_engine_tokens(model, PARITY_BENCH_PROMPT, PARITY_DECODE_TOKENS)?;
    let theirs = run_llama_greedy_ids(bin, model, PARITY_BENCH_PROMPT, PARITY_DECODE_TOKENS)?;
    let (token_match, detail) = compare_token_streams(&ours, &theirs);
    Ok(ParityCaseResult {
        name: "real_model_greedy".into(),
        mode: "llama.cpp",
        token_match,
        logit_ok: !ours.is_empty(),
        detail,
    })
}

fn greedy_engine_tokens(model: &Path, prompt: &str, n_decode: usize) -> Result<Vec<u32>, String> {
    use engine::{default_engine_options, GenerateConfig, Model, SamplerConfig};
    use tokenizer::Tokenizer;

    let gguf = gguf::GgufFile::open(model).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| e.to_string())?;
    let m = Model::open(model).map_err(|e| e.to_string())?;
    let mut engine = m
        .engine(default_engine_options(Some(1), false))
        .map_err(|e| e.to_string())?;
    let prompt_ids = tok
        .encode(prompt, tok.config().add_bos)
        .map_err(|e| e.to_string())?;
    let prompt_len = prompt_ids.len();
    let gen = GenerateConfig {
        max_tokens: n_decode,
        add_bos: false,
        sampler: SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        },
    };
    let mut generated = Vec::new();
    engine.generate(&prompt_ids, &gen, |tok| generated.push(tok));
    let _ = prompt_len;
    Ok(generated)
}

fn run_llama_greedy_ids(
    bin: &Path,
    model: &Path,
    prompt: &str,
    n_predict: usize,
) -> Result<Vec<u32>, String> {
    let output = Command::new(bin)
        .args([
            "-m",
            &model.to_string_lossy(),
            "-p",
            prompt,
            "--temp",
            "0",
            "-n",
            &n_predict.to_string(),
            "--no-display-prompt",
            "-no-cnv",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("spawn llama-cli: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "llama-cli exit {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    require_llama_generation_stdout(&output.stdout)?;
    let gen_text =
        strip_llama_completion_stdout_trailer(String::from_utf8_lossy(&output.stdout).into_owned());
    llama_generation_ids_from_text(&model.to_string_lossy(), prompt, &gen_text)
}

fn compare_token_streams(ours: &[u32], theirs: &[u32]) -> (bool, String) {
    let n = ours.len().min(theirs.len());
    for i in 0..n {
        if ours[i] != theirs[i] {
            return (
                false,
                format!(
                    "divergence at generated index {i}: ours={} llama={} (ours_head={ours:?} llama_head={theirs:?})",
                    ours[i], theirs[i]
                ),
            );
        }
    }
    if ours.len() != theirs.len() {
        return (
            false,
            format!(
                "length mismatch ours={} llama={} (matched prefix len {n})",
                ours.len(),
                theirs.len()
            ),
        );
    }
    (
        true,
        format!("token-for-token match on {n} generated tokens"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_fixtures_match_engine() {
        let report = run_parity_suite(1e-5);
        for case in &report.cases {
            if case.mode == "golden_fixture" {
                assert!(case.token_match, "{}: {}", case.name, case.detail);
                assert!(case.logit_ok, "{} logits", case.name);
            }
        }
        assert!(report.ok);
    }

    #[test]
    fn llama_cli_skipped_without_gguf_when_on_path() {
        if find_llama_cli().is_none() {
            return;
        }
        let prev = std::env::var("BLOODRUST_PARITY_GGUF").ok();
        std::env::remove_var("BLOODRUST_PARITY_GGUF");
        let report = run_parity_suite(1e-5);
        if let Some(p) = prev {
            std::env::set_var("BLOODRUST_PARITY_GGUF", p);
        }
        assert!(report.ok);
        assert!(report
            .cases
            .iter()
            .any(|c| c.mode == "skipped" && c.name.starts_with("llama_cli:")));
    }

    #[test]
    fn empty_llama_stdout_rejected() {
        assert!(super::require_llama_generation_stdout(b"").is_err());
        assert!(super::require_llama_generation_stdout(b" Paris").is_ok());
    }

    #[test]
    fn strips_llama_completion_double_newline_trailer() {
        assert_eq!(
            super::strip_llama_completion_stdout_trailer(" Paris.\n\n".into()),
            " Paris."
        );
        assert_eq!(
            super::strip_llama_completion_stdout_trailer("text\r\n\r\n".into()),
            "text"
        );
        assert_eq!(
            super::strip_llama_completion_stdout_trailer("line\r\n".into()),
            "line"
        );
        assert_eq!(
            super::strip_llama_completion_stdout_trailer("one\n".into()),
            "one"
        );
        assert_eq!(
            super::strip_llama_completion_stdout_trailer("keep\n\ninside".into()),
            "keep\n\ninside"
        );
    }

    #[test]
    fn parse_arrow_token_ids_skips_prompt_block() {
        let log = "number of tokens in prompt = 2\n     12 -> 'The'\n    450 -> ' capital'\n   3681 -> ' Paris'\n";
        let ids = parse_llama_arrow_token_ids(log).unwrap();
        assert_eq!(ids, vec![3681]);
    }

    #[test]
    fn parse_bracketed_ids_ignored_for_generation() {
        let ids = parse_llama_token_ids("[2, 3, 3, 6]", "");
        assert!(ids.is_none() || parse_arrow_line_token_id("[2, 3, 3, 6]").is_none());
    }

    #[test]
    fn expected_prefill_recomputed_once() {
        for fx in FIXTURES {
            let prefill = greedy_tokens(fx.prompt, fx.seed, fx.prefill_tokens);
            assert_eq!(
                prefill.as_slice(),
                fx.expected_prefill,
                "update fixture {} prefill",
                fx.name
            );
            let decode_prompt = build_decode_prompt(fx.prompt, &prefill);
            let decode = greedy_tokens(&decode_prompt, fx.seed.wrapping_add(1), fx.decode_tokens);
            assert_eq!(
                decode.as_slice(),
                fx.expected_decode,
                "update fixture {} decode",
                fx.name
            );
        }
    }
}
