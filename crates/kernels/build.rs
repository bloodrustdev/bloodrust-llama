fn main() {
    #[cfg(feature = "blood-kernels")]
    {
        cc::Build::new()
            .file("blood/q4_0_matvec.c")
            .compile("bloodrust_blood_kernels");
        println!("cargo:rustc-link-lib=static=bloodrust_blood_kernels");
    }
}
