# Metal backend

On macOS, `run --metal` selects native Metal computation for dense transformer
matrix products, RMSNorm, Q/K head normalisation, RoPE, attention, SwiGLU and
residual addition during both prefill and decode. The default remains CPU.
Metal selection fails explicitly if the device or compiled library is unavailable.
The shaders are compiled by `xcrun metal` at build time and embedded in the binary.
No external metallib file is needed at runtime.

```sh
bloodrust-llama run ~/models/Qwen3-8B-Q4_K_M.gguf --metal \
  --context-size 2048 --prompt 'The capital of France is' --max-tokens 32 --stats
```

This implementation stages activations and KV prefixes through host buffers and
prefills one token at a time. Embedding lookup, tokenisation and sampling remain
on the CPU. Quantised weights are copied into shared Metal buffers when Metal is enabled;
the original GGUF mapping remains live. `--fp16-kv` is unsupported with Metal.
Supported matrix formats are F32, F16, Q4_K and Q6_K.

`--token-ids` prints generated IDs as a JSON array. `--context-size` bounds KV
capacity without changing the model's RoPE parameters. Compute TTFT starts at
prefill and excludes model loading. Decode throughput counts forward steps after
the first sampled token, which comes from prefill. Metal allocation statistics
are current device allocations, not peak unified memory.

Run the hardware tests explicitly on a Mac with Metal access:

```sh
cargo test -p engine metal:: -- --ignored
python3 scripts/test_metal_parity.py
python3 scripts/metal_parity.py ~/models/Qwen3-8B-Q4_K_M.gguf --output scratch/parity
python3 scripts/metal_bench.py ~/models/Qwen3-8B-Q4_K_M.gguf --output scratch/bench
```

The oracle is llama.cpp. Its debug sampled-token stream supplies generated IDs;
an identity chat template aligns raw prompts and disables inserted chat markers.
The harness checks prompt tokenisation and prompt lengths and fails on a token
mismatch or incomplete diagnostics. Benchmark logs retain individual runs,
including warmup, with alternating engine order. Shared-machine contention is
not measured by these scripts.

Credit to llama.cpp for the reference implementation and GGUF conventions, and
to llama.blood, Blood and the Blood community for the surrounding work.

## Performance work remaining

The initial execution path submits and waits for each operation separately.
For Qwen3 8B this is 614 command-buffer submissions per token. Activations and
KV prefixes are copied between host and Metal buffers at these boundaries.
Prefill also evaluates the vocabulary projection for every prompt position.

The next implementation needs a persistent GPU activation/KV arena, one encoded
forward graph per token, and a distinct batched prefill graph using matrix-matrix
products and causal attention. Prefill should emit logits only for the final
prompt position. These changes require renewed token and logit parity evidence.

## Measurement boundaries

The command-line receipt reports RSS and the operating system's physical
footprint separately. Neither alone proves the full unified-memory peak:
physical footprint can omit clean mapped weights, while adding the full mapping
to RSS can double-count resident pages. The cached Metal allocations and GGUF
mapping size are additional accounting evidence, not values to sum blindly.
System framework bytes in the macOS shared cache are not included in executable
sizes. The oracle dependency inventory separately includes its backend plugins.


## Qwen3 mixture of experts

The Metal path recognises `qwen3moe`, loads rank-three expert banks, and uses the
model's expert count, active count and per-expert hidden width. Router matrix
products, softmax weights and weighted expert accumulation execute on Metal.
The host orders expert indices for dispatch. CPU MoE execution is rejected
explicitly. Dense CPU inference is unchanged.

The full-logit diagnostic is independent of the token harness. Build
`cargo build --release -p engine --example metal_logits` and compile
`scripts/oracle_logits.cpp` against the installed llama.cpp headers and libraries.
Both probes take `MODEL OUTPUT TOKEN_ID...` and emit little-endian f32 vectors.
The oracle additionally accepts `--microbatch 2 --no-flash` before the token IDs
for the precision-matched diagnostic; its KV type is f32.
Use `scripts/compare_logits.py ACTUAL EXPECTED --tolerance 0.05`. A mismatch
returns a nonzero exit status and reports its index and values.


## Release gate status

The committed 8B token receipt passes 96 generated IDs across three prompts, but
its full-logit diagnostic fails the declared 0.05 absolute tolerance. The 30B
MoE token receipt passes both short prompts and diverges on the 375-token prompt
at generated index 7: oracle ID 279, backend ID 1077. These are separate failures
from the measured performance gap. With the oracle set to f32 KV, batch/microbatch 2 and flash attention off, all
30B prompt outputs match. Both models' five-token full-logit diagnostics pass
with microbatch 2, at maximum errors below 0.000011. These configured passes do
not erase the default-configuration failures. The pull request remains a partial
draft because performance and full footprint accounting are incomplete.
