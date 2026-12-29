//! bloodrust-llama command line.

mod info;
mod run;
mod tokenize;

use std::path::PathBuf;
use std::process::ExitCode;

use bench_harness::{run_bench, run_parity_suite, verify_binary_honesty, BenchConfig};

const USAGE: &str = "bloodrust-llama: extreme-performance LLM inference engine in bloodrust
https://bloodrust.dev

USAGE:
    bloodrust-llama <COMMAND> [ARGS]

COMMANDS:
    info <model.gguf>     Print GGUF metadata and tensor descriptors
    tokenize <model.gguf> <text>   Tokenize or decode with the model tokenizer
    run <model.gguf>      Generate tokens from a prompt (GGUF inference)
    generate              Alias for run
    bench [OPTIONS]       Run benchmark and parity receipt harness
    help                  Print this help

RUN OPTIONS:
    --metal              Use Metal transformer operations (macOS only)
    --context-size <N>   Override KV context capacity
    --token-ids          Print generated token IDs as a JSON array

BENCH OPTIONS:
    --binary <PATH>       Executable to measure (default: release binary or current exe)
    --runs <N>            Timed iterations after warmup (default: 5)
    --warmup <N>          Warmup iterations (default: 1)
    --json                Print JSON receipt to stdout
    --markdown            Print Markdown table to stdout
    --parity-only         Run golden / llama.cpp parity checks only
    --verify-honesty      Verify PIE and unwind tables, then exit
    --model <PATH.gguf>   Use real GGUF inference for timed tok/s (measured)
    --threads <N>         Matvec worker threads for timed inference
";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("info") => cmd_info(&mut args),
        Some("tokenize") => cmd_tokenize(&mut args),
        Some("run") | Some("generate") => cmd_run(&mut args),
        Some("bench") => {
            let rest: Vec<String> = args.collect();
            run_bench_command(&rest)
        }
        Some("help" | "--help" | "-h") | None => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("unknown command: {other}");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn cmd_info(args: &mut impl Iterator<Item = String>) -> ExitCode {
    let path = match args.next() {
        Some(p) => p,
        None => {
            eprintln!("info: missing model path");
            eprint!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match info::run(std::path::Path::new(&path)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("info: {e}");
            ExitCode::from(1)
        }
    }
}

const BENCH_HELP: &str = "bench: benchmark and parity receipt harness

USAGE:
    bloodrust-llama bench [OPTIONS]

OPTIONS:
    --model <PATH.gguf>   Timed inference against a GGUF model (measured tok/s)
    --binary <PATH>       Executable for honesty/size (default: release or current exe)
    --runs <N>            Timed iterations after warmup (default: 5)
    --warmup <N>          Warmup iterations (default: 1)
    --json                Print JSON receipt
    --markdown            Print Markdown receipt
    --parity-only         Golden / llama.cpp mock parity only
    --verify-honesty      Verify PIE and unwind tables, then exit
    --threads <N>         Matvec worker threads for timed inference
    --help                Print this help
";

fn run_bench_command(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{BENCH_HELP}");
        return ExitCode::SUCCESS;
    }

    let mut binary: Option<PathBuf> = None;
    let mut runs: usize = 5;
    let mut warmup: usize = 1;
    let mut print_json = false;
    let mut print_md = false;
    let mut parity_only = false;
    let mut verify_honesty = false;
    let mut model_path: Option<PathBuf> = None;
    let mut llama_bin: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("bench: --model requires a path");
                    return ExitCode::from(2);
                };
                model_path = Some(PathBuf::from(path));
            }
            "--llama-bin" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("bench: --llama-bin requires a path");
                    return ExitCode::from(2);
                };
                llama_bin = Some(PathBuf::from(path));
            }
            "--binary" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    eprintln!("bench: --binary requires a path");
                    return ExitCode::from(2);
                };
                binary = Some(PathBuf::from(path));
            }
            "--runs" => {
                i += 1;
                let Some(n) = args.get(i) else {
                    eprintln!("bench: --runs requires a number");
                    return ExitCode::from(2);
                };
                runs = match n.parse() {
                    Ok(v) if v > 0 => v,
                    _ => {
                        eprintln!("bench: invalid --runs value: {n}");
                        return ExitCode::from(2);
                    }
                };
            }
            "--warmup" => {
                i += 1;
                let Some(n) = args.get(i) else {
                    eprintln!("bench: --warmup requires a number");
                    return ExitCode::from(2);
                };
                warmup = match n.parse() {
                    Ok(v) => v,
                    _ => {
                        eprintln!("bench: invalid --warmup value: {n}");
                        return ExitCode::from(2);
                    }
                };
            }
            "--json" => print_json = true,
            "--markdown" => print_md = true,
            "--parity-only" => parity_only = true,
            "--verify-honesty" => verify_honesty = true,
            "--threads" => {
                i += 1;
                let Some(n) = args.get(i) else {
                    eprintln!("bench: --threads requires a number");
                    return ExitCode::from(2);
                };
                threads = match n.parse() {
                    Ok(v) if v > 0 => Some(v),
                    _ => {
                        eprintln!("bench: invalid --threads value: {n}");
                        return ExitCode::from(2);
                    }
                };
            }
            flag => {
                eprintln!("bench: unknown flag: {flag}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let executable = resolve_bench_binary(binary);

    if verify_honesty {
        let report = verify_binary_honesty(&executable);
        println!(
            "binary_honesty ok={} pie={} unwind={} format={}",
            report.ok, report.pie, report.unwind_tables, report.format
        );
        for note in &report.notes {
            eprintln!("note: {note}");
        }
        return if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(5)
        };
    }

    if parity_only {
        let parity = run_parity_suite(1e-5);
        println!(
            "parity ok={} llama_cli={}",
            parity.ok, parity.llama_cli_present
        );
        for case in &parity.cases {
            println!(
                "  {} [{}] tokens={} logits={}: {}",
                case.name, case.mode, case.token_match, case.logit_ok, case.detail
            );
        }
        return if parity.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(4)
        };
    }

    if !print_json && !print_md {
        print_json = true;
        print_md = true;
    }

    let config = BenchConfig {
        executable: executable.clone(),
        runs,
        warmup,
        logit_tolerance: 1e-5,
        model_path,
        llama_bin,
        threads,
    };
    let report = run_bench(&config);

    if print_json {
        println!("{}", report.json);
    }
    if print_md {
        if print_json {
            println!();
        }
        print!("{}", report.markdown);
    }

    if !report.receipt.honesty.ok {
        eprintln!("binary honesty check failed (PIE and unwind tables required)");
        return ExitCode::from(5);
    }
    if !report.receipt.parity.ok {
        eprintln!("parity suite failed");
        return ExitCode::from(4);
    }
    ExitCode::SUCCESS
}

fn resolve_bench_binary(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    let release = PathBuf::from("target/release/bloodrust-llama");
    if release.is_file() {
        return release;
    }
    if let Ok(exe) = std::env::current_exe() {
        return exe;
    }
    release
}

fn cmd_tokenize(args: &mut impl Iterator<Item = String>) -> ExitCode {
    let mut ids_flag = false;
    let mut decode_flag = false;
    let mut path = None;
    let mut text_parts: Vec<String> = Vec::new();
    for arg in args {
        if arg == "--ids" {
            ids_flag = true;
            continue;
        }
        if arg == "--decode" {
            decode_flag = true;
            continue;
        }
        if path.is_none() {
            path = Some(arg);
        } else {
            text_parts.push(arg);
        }
    }
    let Some(path) = path else {
        eprintln!("tokenize: missing model path");
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    let text = text_parts.join(" ");
    if !decode_flag && text.is_empty() {
        eprintln!("tokenize: missing text");
        eprint!("{USAGE}");
        return ExitCode::from(2);
    }
    let opts = tokenize::Options {
        ids: ids_flag,
        decode: decode_flag,
    };
    match tokenize::run(std::path::Path::new(&path), &text, &opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tokenize: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_run(args: &mut impl Iterator<Item = String>) -> ExitCode {
    let raw: Vec<String> = args.collect();
    let mut path = None;
    let mut prompt = String::new();
    let mut max_tokens = 128_usize;
    let mut temperature = 0.0_f32;
    let mut top_k = 0_usize;
    let mut top_p = 1.0_f32;
    let mut min_p = 0.0_f32;
    let mut repeat_penalty = 1.0_f32;
    let mut seed = 0_u64;
    let mut threads = None;
    let mut fp16_kv = false;
    let mut no_bos = false;
    let mut stats = false;
    let mut context_size = None;
    let mut metal = false;
    let mut token_ids = false;

    let mut i = 0;
    while i < raw.len() {
        let flag = raw[i].as_str();
        if flag == "--context-size" {
            i += 1;
            context_size = raw
                .get(i)
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0);
            if context_size.is_none() {
                eprintln!("run: --context-size requires a positive integer");
                return ExitCode::from(2);
            }
        } else if flag == "--metal" {
            metal = true;
        } else if flag == "--token-ids" {
            token_ids = true;
        } else if flag == "-p" || flag == "--prompt" {
            i += 1;
            if let Some(v) = raw.get(i) {
                prompt.clone_from(v);
            }
        } else if flag == "-n" || flag == "--max-tokens" {
            i += 1;
            if let Some(v) = raw.get(i) {
                max_tokens = v.parse().unwrap_or(128);
            }
        } else if flag == "--temp" {
            i += 1;
            if let Some(v) = raw.get(i) {
                temperature = v.parse().unwrap_or(0.0);
            }
        } else if flag == "--top-k" {
            i += 1;
            if let Some(v) = raw.get(i) {
                top_k = v.parse().unwrap_or(0);
            }
        } else if flag == "--top-p" {
            i += 1;
            if let Some(v) = raw.get(i) {
                top_p = v.parse().unwrap_or(1.0);
            }
        } else if flag == "--min-p" {
            i += 1;
            if let Some(v) = raw.get(i) {
                min_p = v.parse().unwrap_or(0.0);
            }
        } else if flag == "--repeat-penalty" {
            i += 1;
            if let Some(v) = raw.get(i) {
                repeat_penalty = v.parse().unwrap_or(1.0);
            }
        } else if flag == "--seed" {
            i += 1;
            if let Some(v) = raw.get(i) {
                seed = v.parse().unwrap_or(0);
            }
        } else if flag == "--threads" {
            i += 1;
            if let Some(v) = raw.get(i) {
                threads = v.parse().ok();
            }
        } else if flag == "--fp16-kv" {
            fp16_kv = true;
        } else if flag == "--no-bos" {
            no_bos = true;
        } else if flag == "--stats" {
            stats = true;
        } else if path.is_none() {
            path = Some(flag.to_string());
        } else {
            eprintln!("run: unknown flag or argument: {flag}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    let Some(path) = path else {
        eprintln!("run: missing model path");
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    if prompt.is_empty() {
        eprintln!("run: missing -p/--prompt");
        return ExitCode::from(2);
    }

    let opts = run::RunOptions {
        prompt,
        max_tokens,
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        seed,
        threads,
        fp16_kv,
        no_bos,
        stats,
        metal,
        token_ids,
        context_size,
    };
    match run::run(std::path::Path::new(&path), &opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("run: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::USAGE;

    #[test]
    fn usage_lists_every_subcommand() {
        for cmd in ["info", "tokenize", "run", "generate", "bench"] {
            assert!(USAGE.contains(cmd), "usage missing {cmd}");
        }
    }

    #[test]
    fn usage_links_bloodrust_dev() {
        assert!(USAGE.contains("https://bloodrust.dev"));
    }

    #[test]
    fn usage_documents_bench_flags() {
        assert!(USAGE.contains("--parity-only"));
        assert!(USAGE.contains("--verify-honesty"));
        assert!(USAGE.contains("--threads"));
    }
}
