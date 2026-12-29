# Qwen3 8B Metal receipt

Disk: bloodrust executable **2,651,424 bytes**, including embedded Metal shaders;
llama.cpp plus its non-system libraries and installed backend plugins
**31,820,816 bytes**. Full required-library disk totals remain unestablished:
macOS system shared-cache framework bytes are excluded from both numbers.

Unified RAM: **full peak unestablished**. Median peak RSS is **9,557,032,960 bytes**
for bloodrust and **5,520,965,632 bytes** for default llama.cpp. RSS includes
resident mappings but cannot establish all unified GPU accounting. Physical
footprint excludes clean mapped weights and must not be substituted for total RAM.

Speed: bloodrust median **3.53 prefill / 3.26 decode tok/s**, versus default
llama.cpp **1,155.72 / 42.82 tok/s**. This implementation fails the intended
performance goal. It is not a completed release gate.

## Setup

Apple M5 Pro, 48 GB unified memory, macOS 26.5.1 arm64, Metal compiler
32023.883. llama.cpp 0.8.0, build 11960, commit 8642541b2.
Shared-machine contention was not inspected, following the restart instruction;
these measurements are not certified uncontended. Processes ran with `nice`.

Model: official Qwen/Qwen3-8B-GGUF Q4_K_M, 5,027,783,488 bytes.
SHA-256: `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`.
The download was verified before renaming its temporary file. Source URL and
hash are retained in `qwen3-8b-source.json`.

Measured release executable SHA-256:
`1ddbfda4f45eaafbe55af32a70a538fe07edeb03a584ce2f194f5a001f3074e9`.
PIE and unwind-table checks pass. No external metallib is needed.

Both engines use the same file and raw prompt, 366 prompt tokens and 32 generated
tokens, greedy sampling, context 2048. The oracle uses the identity chat template
and reasoning off. Default llama.cpp keeps default f16 KV. Tuned llama.cpp uses
`-ngl 99 -b 512 -ub 512 -ctk f32 -ctv f32`, matching bloodrust f32 KV.
Thread counts use each CLI's defaults: llama.cpp reports 6 inference and 6 batch
threads on 18 logical CPUs. Bloodrust caps its idle CPU matvec pool at 16; the
Metal path bypasses that pool. Metal uploads occur before prompt timing.

One warmup per engine, then three measured runs per engine, alternating execution
order. Each invocation starts a fresh process. Warmup warms OS/model caches, not a
persistent inference session. TTFT is compute time, excluding model load; oracle
TTFT is its reported prompt time, while bloodrust includes the first sample.
Decode rates count the 31 forward steps after the first token from prefill.

## Median and range

| Engine | Prefill tok/s | Decode tok/s | Compute TTFT ms |
|---|---:|---:|---:|
| bloodrust Metal | 3.53 (3.50-3.53) | 3.26 (3.25-3.26) | 103647.597 (103584.769-104655.760) |
| llama.cpp default | 1155.72 (1134.76-1158.91) | 42.82 (39.20-44.15) | 316.686 (315.815-322.534) |
| llama.cpp tuned | 1118.48 (1114.29-1121.24) | 35.34 (33.45-35.37) | 327.229 (326.423-328.460) |

| Engine | Median peak RSS bytes | Range bytes |
|---|---:|---:|
| bloodrust Metal | 9557032960 | 9557016576-9565110272 |
| llama.cpp default | 5520965632 | 5519458304-5521145856 |
| llama.cpp tuned | 5821562880 | 5820825600-5823741952 |

All individual measurements and physical-footprint values are retained in the
adjacent JSON receipts. Cached bloodrust Metal allocations were 4,671,258,624
bytes in the warmup, with the original GGUF mapping still live. These numbers
must not be added to RSS because that double-counts allocations.

## Correctness boundaries

The three-prompt token suite uses prompt lengths 5, 8 and 375, with 32 generated
IDs each. The recorded token arrays and first-mismatch fields are in the adjacent
parity JSON. A separate full-logit probe against installed libllama fails the declared 0.05
absolute tolerance on prompt IDs `[785, 6722, 315, 9625, 374]`. Across 151936 logits,
maximum error is 0.1378507614 at index 99459: bloodrust 10.4720764160 versus oracle
10.6099271774. RMS error is 0.0341777345. Switching oracle KV to f16 gives identical
values; disabling flash attention still fails at maximum error 0.13734913.
The cause remains unresolved. Full vectors came from Metal on both engines;
this diagnostic supplements, and does not replace, the passing CLI token suite.

Four explicit hardware tests cover quantised matrix products, transforms,
128-dimensional grouped attention, and synthetic Qwen3 full-forward parity
against the CPU. The synthetic full-forward test checks 12 positions at
`1e-4 * max(1, abs(reference))` logit tolerance plus greedy IDs. This is local
regression evidence, not llama.cpp oracle-logit evidence.

The backend stages buffers through the host and prefills serially. Persistent
GPU buffers, graph submission and batched prefill remain performance work.

Inspection of the oracle's Metal dequantization found different floating-point
arithmetic: its Q4_K high-nibble path divides a half scale by `16.h` before
conversion to float, and Q6_K subtracts a separately rounded zero point. Larger
batched matrix kernels also use half intermediates. Our GEMV dequantizes into
f32. These are candidate contributors, not a demonstrated root cause of the
measured error; no tolerance was relaxed and no passing logit claim is made.


A subsequent precision-matched diagnostic uses oracle batch 512, microbatch 2,
f32 KV and flash attention disabled. On the same five-token prompt, all 151936
logits pass the unchanged 0.05 tolerance: maximum error 0.0000104904 and RMS
0.00000231201. See `qwen3-8b-logits-matched.json`. The default-microbatch failures
remain recorded; this is a configuration-specific pass.
