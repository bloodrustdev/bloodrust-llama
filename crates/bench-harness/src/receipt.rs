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
    pub speed_label: &'static str,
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
        let _ = writeln!(out, "      \"label\": \"{}\",", self.speed_label);
        out.push_str("      \"cold_start_ms\": {\"median\": ");
        out.push_str(&fmt_f(self.cold_start_ms.median));
        out.push_str(", \"p95\": ");
        out.push_str(&fmt_f(self.cold_start_ms.p95));
        out.push_str("},\n");
        out.push_str("      \"prefill_tok_s\": {\"median\": ");
        out.push_str(&fmt_f(self.prefill_tok_s.median));
        out.push_str(", \"p95\": ");
        out.push_str(&fmt_f(self.prefill_tok_s.p95));
        out.push_str("},\n");
        out.push_str("      \"decode_tok_s\": {\"median\": ");
        out.push_str(&fmt_f(self.decode_tok_s.median));
        out.push_str(", \"p95\": ");
        out.push_str(&fmt_f(self.decode_tok_s.p95));
        out.push_str("}\n");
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
            "    \"ok\": {},\n    \"llama_cli_present\": {}",
            self.parity.ok, self.parity.llama_cli_present
        );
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
        receipt.cold_start_ms.median, receipt.cold_start_ms.p95, receipt.speed_label
    );
    let _ = writeln!(
        out,
        "| Prefill tok/s (median / p95) | {:.4} / {:.4} | {} |",
        receipt.prefill_tok_s.median, receipt.prefill_tok_s.p95, receipt.speed_label
    );
    let _ = writeln!(
        out,
        "| Decode tok/s (median / p95) | {:.4} / {:.4} | {} |",
        receipt.decode_tok_s.median, receipt.decode_tok_s.p95, receipt.speed_label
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
