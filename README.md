# bloodrust-llama

Extreme-performance LLM inference engine in bloodrust: zero-copy GGUF, AVX2/AVX-512/NEON CPU + precompiled Apple Metal + optional oracle-verified Blood C-FFI hot kernels.

https://bloodrust.dev

## Status

`run` performs GGUF inference, with CPU execution by default. On macOS, `--metal` selects the experimental dense Qwen3 and Qwen3 MoE backend with embedded shaders. The Metal release gate is incomplete: oracle parity and performance limitations are recorded in the [Metal documentation](docs/metal.md) and its measured receipts. The `bench --parity-only` harness is not a substitute for the real-model token suite.

## What it is

bloodrust-llama is a local LLM inference engine written as a bloodrust project: a zero-dependency pure Rust core, with optional Blood hot kernels linked over the standard C ABI behind `--features blood-kernels` wherever Blood measurably beats bare-metal Rust on real hardware. Every Blood kernel is checked bit for bit (or within a stated numeric tolerance) against the Rust implementation by an oracle.

Phase 1 targets:

- Zero-copy GGUF v3 loading over a read-only memory map, with lazy tensor indexing and no weight copies.
- CPU kernels for AVX2, AVX-512 and NEON, so Linux x86-64 hosts are first-class.
- Precompiled Apple Metal kernels (an embedded `.metallib`) instead of compiling shader source at startup.
- True continuous batching for multi-agent serving.
- Broad quant coverage: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q2_K through Q6_K.

## Roadmap

### Phase 1: standard GGUF drop-in

Phase 1 stays on standard GGUF v3, so anyone can drop in existing models right away. Correctness is gated on parity with llama.cpp before any speed number is published.

### Phase 2: Blood Model Format (`.bmf`)

Phase 2 starts once Phase 1 GGUF parity is green. It adds a one-time hardware-native repack:

```sh
bloodrust-llama pack model.gguf -o model.bmf
```

- `.bmf` (Blood Model Format) lays weights out directly for the host hardware: Metal simdgroups on Apple GPUs, or AVX-512/NEON tiles on CPUs.
- Weights are stored in 32-weight warp-uniform mixed-bit blocks (`BLOOD_Q4_ADAPTIVE`), mixing 2-bit, 4-bit and 8-bit by real-data error importance, so each block decodes uniformly within a warp or SIMD lane group.
- Loading stays memory-mapped and zero-copy, and the packed layout feeds fused dequantize-and-multiply kernels.
- Quantization quality is evaluated against FP16 output parity on real model outputs, rather than raw weight MSE.
- Standard GGUF remains the Phase 1 drop-in format. `.bmf` is an optional packed layout produced from a GGUF file, not a replacement for loading existing GGUF models.

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors is the reference implementation and the oracle we measure parity against. The GGUF format is its work.
- [llama.blood](https://github.com/Heman10x-NGU/llama.blood) (formerly blood.cpp) by Hemant showed that a small, fast inference engine outside C++ is possible, and its shared-prefix multi-agent design is a useful reference. We credit that work openly.
- The Blood language and community, including @anomalyco and @superlogical, inspired bloodrust. bloodrust builds on Blood hot kernels and Blood-written tooling.

## Honest 3-number receipt standard

Every benchmark receipt leads with three numbers, and every number is labelled measured, inferred or guessed:

1. **Binary size**: the full disk footprint, meaning the executable plus every shared library it needs to run. A stripped binary compared against another engine plus its libraries is not a receipt.
2. **Peak RAM**: the full unified memory footprint, including memory-mapped and GPU-mapped weights (for example `footprint` on macOS, RSS/PSS on Linux). RSS alone undercounts mapped weights.
3. **Execution speed**: interleaved runs, at least 5 rounds, reporting median and range for time to first token, prompt tokens per second and decode tokens per second, on the same GGUF file, prompts and token counts for every engine.

Comparisons run against llama.cpp with its default flags and with tuned flags (such as `--no-warmup` and `LLAMA_KV_ROWS_DISABLE=1`), and against llama.blood. Speed is never bought by dropping PIE, unwind tables, prebuilt linking, sanitizers or standard C ABI compatibility.

Correctness comes first: tokenizer IDs, logits within tolerance, and greedy token sequences must match llama.cpp across 20 or more prompts before any speed number is published.

## Build

```sh
cargo build --release
./target/release/bloodrust-llama --help
```

Optional Blood kernels:

```sh
cargo build --release --features blood-kernels
```

## License

MIT
