//! bloodrust-llama command line.

mod info;

use std::process::ExitCode;

const USAGE: &str = "bloodrust-llama: extreme-performance LLM inference engine in bloodrust
https://bloodrust.dev

USAGE:
    bloodrust-llama <COMMAND> [ARGS]

COMMANDS:
    info <model.gguf>     Print GGUF metadata and tensor descriptors
    tokenize <text>       Tokenize text with the model's tokenizer
    generate              Generate tokens from a prompt
    bench                 Run the benchmark harness
    help                  Print this help
";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("info") => cmd_info(&mut args),
        Some("tokenize") => stub("tokenize"),
        Some("generate") => stub("generate"),
        Some("bench") => stub("bench"),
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

fn stub(name: &str) -> ExitCode {
    eprintln!("{name}: not implemented yet (Phase 1 scaffold)");
    ExitCode::from(3)
}

#[cfg(test)]
mod tests {
    use super::USAGE;

    #[test]
    fn usage_lists_every_subcommand() {
        for cmd in ["info", "tokenize", "generate", "bench"] {
            assert!(USAGE.contains(cmd), "usage missing {cmd}");
        }
    }

    #[test]
    fn usage_links_bloodrust_dev() {
        assert!(USAGE.contains("https://bloodrust.dev"));
    }
}
