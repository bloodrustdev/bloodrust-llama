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
