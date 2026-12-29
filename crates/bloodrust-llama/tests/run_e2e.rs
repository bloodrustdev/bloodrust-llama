use std::io::Write;
use std::process::Command;

use engine::fixtures::llama_f32_cli_fixture;

#[test]
fn run_cli_on_synthetic_gguf() {
    let bytes = llama_f32_cli_fixture();
    let dir = std::env::temp_dir().join("bloodrust-llama-test");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("tiny.gguf");
    std::fs::File::create(&path)
        .and_then(|mut f| f.write_all(&bytes))
        .expect("write fixture");

    let bin = env!("CARGO_BIN_EXE_bloodrust-llama");
    let out = Command::new(bin)
        .args([
            "run",
            path.to_str().unwrap(),
            "-p",
            "a",
            "-n",
            "4",
            "--no-bos",
            "--seed",
            "1",
        ])
        .output()
        .expect("run cli");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn run_cli_reports_generated_ids() {
    let dir = std::env::temp_dir().join("bloodrust-llama-token-ids-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    std::fs::write(&path, llama_f32_cli_fixture()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_bloodrust-llama"))
        .args([
            "run",
            path.to_str().unwrap(),
            "-p",
            "a",
            "-n",
            "4",
            "--no-bos",
            "--token-ids",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let ids: Vec<u32> = text
        .trim()
        .strip_prefix('[')
        .unwrap()
        .strip_suffix(']')
        .unwrap()
        .split(',')
        .map(|id| id.trim().parse().unwrap())
        .collect();
    assert!(!ids.is_empty());
    assert!(ids.len() <= 4);
}

#[test]
fn run_cli_rejects_invalid_context_size() {
    for value in ["0", "invalid"] {
        let out = Command::new(env!("CARGO_BIN_EXE_bloodrust-llama"))
            .args(["run", "missing.gguf", "-p", "a", "--context-size", value])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&out.stderr).contains("positive integer"));
    }
}
