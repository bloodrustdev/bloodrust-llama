use std::{env, path::PathBuf, process::Command};
fn run(args: &[&str]) {
    assert!(Command::new("xcrun")
        .args(args)
        .status()
        .expect("xcrun")
        .success());
}
fn main() {
    println!("cargo:rerun-if-changed=metal");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let air = out.join("kernels.air");
    let lib = out.join("kernels.metallib");
    let obj = out.join("bridge.o");
    let archive = out.join("libbrmetal.a");
    run(&[
        "metal",
        "-c",
        "-fno-fast-math",
        "metal/kernels.metal",
        "-o",
        air.to_str().unwrap(),
    ]);
    run(&[
        "metallib",
        air.to_str().unwrap(),
        "-o",
        lib.to_str().unwrap(),
    ]);
    run(&[
        "clang",
        "-fobjc-arc",
        "-c",
        "metal/bridge.m",
        "-o",
        obj.to_str().unwrap(),
    ]);
    run(&[
        "ar",
        "rcs",
        archive.to_str().unwrap(),
        obj.to_str().unwrap(),
    ]);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=brmetal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-env=BR_METALLIB={}", lib.display());
}
