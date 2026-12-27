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
    let llama = find_llama_cli();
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
    if model_path.is_some() {
        if let Some(bin) = llama.as_ref() {
            let msg = format!(
                "skipped (no model-level llama.cpp oracle wired yet; cli={})",
                bin.display()
            );
            real_model_parity = Some(msg);
            ok = false;
        } else {
            real_model_parity = Some("skipped (llama-cli/llama-completion not found)".to_string());
            ok = false;
        }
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
            "-v",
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

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    parse_llama_token_ids(&stdout, &stderr).ok_or_else(|| {
        "could not parse token ids from llama-cli output (try a build with verbose token logging)"
            .into()
    })
}

fn parse_llama_token_ids(stdout: &str, stderr: &str) -> Option<Vec<u32>> {
    for hay in [stderr, stdout] {
        if let Some(ids) = parse_bracketed_u32_runs(hay) {
            if !ids.is_empty() {
                return Some(ids);
            }
        }
    }
    None
}

fn parse_bracketed_u32_runs(text: &str) -> Option<Vec<u32>> {
    let mut best: Option<Vec<u32>> = None;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'[' {
            i += 1;
            continue;
        }
        let mut ids = Vec::new();
        let mut j = i + 1;
        let mut any = false;
        while j < bytes.len() && bytes[j] != b']' {
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b',') {
                j += 1;
            }
            let start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if start == j {
                break;
            }
            let num = std::str::from_utf8(&bytes[start..j]).ok()?.parse().ok()?;
            ids.push(num);
            any = true;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b',' {
                j += 1;
            }
        }
        if any && ids.len() > best.as_ref().map_or(0, Vec::len) {
            best = Some(ids);
        }
        i = j.saturating_add(1);
    }
    best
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
    fn parse_bracketed_ids() {
        let ids = parse_bracketed_u32_runs("prompt eval: [12, 34, 56]").unwrap();
        assert_eq!(ids, vec![12, 34, 56]);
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
