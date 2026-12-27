# bloodrust-llama agent rules

bloodrust-llama is an extreme-performance LLM inference engine in bloodrust. https://bloodrust.dev

## Rules

- Zero AI or tool attribution. No `Co-Authored-By` trailers in commits, and none in branch names, PR text, code or docs. Check `git log` before pushing.
- Every `unsafe` item or block has a `// SAFETY:` comment within the 3 lines above it.
- The core is zero-dependency pure Rust. Do not add crates.io dependencies to the core without a written reason in the PR.
- Oracle parity against llama.cpp: tokenizer IDs, logits within a stated tolerance, and greedy tokens must match on the same GGUF, prompts and token counts.
- Blood hot kernels are optional and live behind `--features blood-kernels`, linked over the standard C ABI, and oracle-verified against the Rust path. Use them only where Blood measurably beats bare-metal Rust on real hardware.
- Benchmark receipts lead with the honest 3-number combo: full disk footprint (binary plus required shared libraries), full unified RAM footprint (mapped weights included), and interleaved median and range for TTFT, prompt tok/s and decode tok/s. Compare llama.cpp at default and tuned flags.
- Never cheat speed by dropping PIE, unwind tables, prebuilt linking, sanitizers or standard C ABI compatibility.
- No em dashes in docs, PR text or commit messages.
- Credit llama.cpp and llama.blood openly. Credit Blood and the Blood community.
- Never commit model weights, secrets or tokens.
- Never merge your own PR.

## Checks

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
