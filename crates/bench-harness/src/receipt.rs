use std::fmt::Write as _;

use crate::binary_honesty::BinaryHonestyReport;
use crate::binary_size::BinarySizeRecord;
use crate::parity::ParityReport;
use crate::stats::SampleStats;

/// Honest 3-number receipt plus parity and honesty attachments.
#[derive(Debug, Clone)]
pub struct Receipt {
    pub binary_sizes: Vec<BinarySizeRecord>,
    pub peak_rss_kb: u64,
    pub peak_rss_label: &'static str,
    pub cold_start_ms: SampleStats,
    pub prefill_tok_s: SampleStats,
    pub decode_tok_s: SampleStats,
    pub runs: usize,
    pub cold_start_label: &'static str,
    pub prefill_tok_s_label: &'static str,
    pub decode_tok_s_label: &'static str,
    pub honesty: BinaryHonestyReport,
    pub parity: ParityReport,
}

/// Escape a string for JSON double quotes.
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn fmt_f(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        "null".into()
    }
}

impl Receipt {
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str("  \"honest_receipt\": {\n");

        out.push_str("    \"binary_size\": [\n");
        for (i, b) in self.binary_sizes.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            let _ = writeln!(
                out,
                "      {{\"path\": \"{}\", \"stripped\": {}, \"bytes\": {}, \"mib\": {}, \"label\": \"{}\"}}",
                json_escape(&b.path),
                b.stripped,
                b.bytes,
                fmt_f(b.mib),
                b.label
            );
        }
        out.push_str("\n    ],\n");

        let _ = writeln!(
            out,
            "    \"peak_ram_kb\": {{\"value\": {}, \"label\": \"{}\"}},",
            self.peak_rss_kb, self.peak_rss_label
        );

        out.push_str("    \"execution_speed\": {\n");
        let _ = writeln!(out, "      \"runs\": {},", self.runs);
        out.push_str("      \"cold_start_ms\": {\"median\": ");
        out.push_str(&fmt_f(self.cold_start_ms.median));
        out.push_str(", \"p95\": ");
        out.push_str(&fmt_f(self.cold_start_ms.p95));
        let _ = writeln!(out, ", \"label\": \"{}\"}},", self.cold_start_label);
        out.push_str("      \"prefill_tok_s\": {\"median\": ");
        out.push_str(&fmt_f(self.prefill_tok_s.median));
        out.push_str(", \"p95\": ");
        out.push_str(&fmt_f(self.prefill_tok_s.p95));
        let _ = writeln!(out, ", \"label\": \"{}\"}},", self.prefill_tok_s_label);
        out.push_str("      \"decode_tok_s\": {\"median\": ");
        out.push_str(&fmt_f(self.decode_tok_s.median));
        out.push_str(", \"p95\": ");
        out.push_str(&fmt_f(self.decode_tok_s.p95));
        let _ = writeln!(out, ", \"label\": \"{}\"}}", self.decode_tok_s_label);
        out.push_str("    }\n");
        out.push_str("  },\n");

        let _ = writeln!(
            out,
            "  \"binary_honesty\": {{\"ok\": {}, \"pie\": {}, \"unwind_tables\": {}, \"format\": \"{}\"}},",
            self.honesty.ok, self.honesty.pie, self.honesty.unwind_tables, self.honesty.format
        );

        out.push_str("  \"parity\": {\n");
        let _ = writeln!(
            out,
            "    \"ok\": {},\n    \"llama_cli_present\": {},",
            self.parity.ok, self.parity.llama_cli_present
        );
        if let Some(ref note) = self.parity.real_model_parity {
            let _ = writeln!(out, "    \"real_parity\": \"{}\",", json_escape(note));
        }
        out.push_str("    \"cases\": [\n");
        for (i, c) in self.parity.cases.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            let _ = writeln!(
                out,
                "      {{\"name\": \"{}\", \"mode\": \"{}\", \"token_match\": {}, \"logit_ok\": {}, \"detail\": \"{}\"}}",
                json_escape(&c.name),
                c.mode,
                c.token_match,
                c.logit_ok,
                json_escape(&c.detail)
            );
        }
        out.push_str("\n    ]\n  }\n");
        out.push_str("}\n");
        out
    }
}

pub fn format_markdown_table(receipt: &Receipt) -> String {
    let mut out = String::new();
    out.push_str("# bloodrust-llama benchmark receipt\n\n");
    out.push_str("## Honest 3-number receipt\n\n");
    out.push_str("| Metric | Value | Label |\n");
    out.push_str("| --- | --- | --- |\n");

    let total_bytes: u64 = receipt.binary_sizes.iter().map(|b| b.bytes).sum();
    let total_mib: f64 = total_bytes as f64 / (1024.0 * 1024.0);
    let _ = writeln!(
        out,
        "| Binary size (total) | {total_bytes} bytes ({total_mib:.4} MiB) | measured |"
    );
    for b in &receipt.binary_sizes {
        let note = if b.stripped { "stripped" } else { "unstripped" };
        let _ = writeln!(
            out,
            "|   - {} ({}) | {} bytes ({:.4} MiB) | {} |",
            b.path, note, b.bytes, b.mib, b.label
        );
    }
    let _ = writeln!(
        out,
        "| Peak RAM | {} KiB | {} |",
        receipt.peak_rss_kb, receipt.peak_rss_label
    );
    let _ = writeln!(
        out,
        "| Cold start (median / p95 ms) | {:.4} / {:.4} | {} |",
        receipt.cold_start_ms.median, receipt.cold_start_ms.p95, receipt.cold_start_label
    );
    let _ = writeln!(
        out,
        "| Prefill tok/s (median / p95) | {:.4} / {:.4} | {} |",
        receipt.prefill_tok_s.median, receipt.prefill_tok_s.p95, receipt.prefill_tok_s_label
    );
    let _ = writeln!(
        out,
        "| Decode tok/s (median / p95) | {:.4} / {:.4} | {} |",
        receipt.decode_tok_s.median, receipt.decode_tok_s.p95, receipt.decode_tok_s_label
    );

    out.push_str("\n## Binary honesty\n\n");
    let _ = writeln!(
        out,
        "- PIE: {} (format: {})",
        receipt.honesty.pie, receipt.honesty.format
    );
    let _ = writeln!(out, "- Unwind tables: {}", receipt.honesty.unwind_tables);
    let _ = writeln!(out, "- OK: {}", receipt.honesty.ok);

    out.push_str("\n## Parity\n\n");
    let _ = writeln!(out, "- Suite OK: {}", receipt.parity.ok);
    if let Some(ref note) = receipt.parity.real_model_parity {
        let _ = writeln!(out, "- Real model parity: {note}");
    }
    let _ = writeln!(
        out,
        "- llama-cli on PATH: {}",
        receipt.parity.llama_cli_present
    );
    out.push_str("\n| Case | Mode | Tokens | Logits |\n");
    out.push_str("| --- | --- | --- | --- |\n");
    for c in &receipt.parity.cases {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            c.name, c.mode, c.token_match, c.logit_ok
        );
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use crate::binary_honesty::verify_binary_honesty;
    use crate::parity::run_parity_suite;
    use crate::runner::{run_bench, BenchConfig};
    use crate::stats::summarize;

    use super::*;

    fn assert_strict_json_via_python(json: &str) {
        if Command::new("python3")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_err()
        {
            return;
        }
        let mut child = Command::new("python3")
            .args(["-c", "import json,sys; json.load(sys.stdin)"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("python3");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(json.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "invalid JSON: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn receipt_json_is_strict_json() {
        let exe = std::env::current_exe().unwrap();
        let honesty = verify_binary_honesty(&exe);
        let parity = run_parity_suite(1e-5);
        let receipt = Receipt {
            binary_sizes: vec![],
            peak_rss_kb: 0,
            peak_rss_label: "measured",
            cold_start_ms: summarize(&[1.0]),
            prefill_tok_s: summarize(&[2.0]),
            decode_tok_s: summarize(&[3.0]),
            runs: 1,
            cold_start_label: "measured",
            prefill_tok_s_label: "mock",
            decode_tok_s_label: "mock",
            honesty,
            parity,
        };
        let json = receipt.to_json_pretty();
        assert_strict_json_via_python(&json);
    }

    #[test]
    fn bench_report_json_is_strict_json() {
        let config = BenchConfig {
            executable: std::env::current_exe().unwrap(),
            runs: 2,
            warmup: 0,
            ..BenchConfig::default()
        };
        let report = run_bench(&config);
        assert_strict_json_via_python(&report.json);
    }
}
