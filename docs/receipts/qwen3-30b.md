# Qwen3 30B-A3B Metal receipt

Disk: bloodrust executable **2,670,080 bytes**, including embedded Metal shaders;
llama.cpp plus non-system libraries and installed backend plugins totals
**31,820,816 bytes**. System shared-cache frameworks are excluded, so full
required-library disk totals remain unestablished.

Unified RAM: **full peak unestablished**. Median peak RSS is **24,575,410,176 bytes**
for bloodrust and **18,924,109,824 bytes** for default llama.cpp. Physical footprint
omits clean mapped weights. Neither is claimed as the complete unified RAM peak.

Speed: bloodrust median **1.83 prefill / 1.81 decode tok/s**, versus default
llama.cpp **978.54 / 79.64 tok/s**. The intended performance goal is not met.

## Setup

Same Apple M5 Pro, 48 GB Mac and llama.cpp version as the 8B receipt. Processes
ran with `nice`; shared-machine contention was not inspected or certified absent.
Only one large model process ran at a time.

Official model: Qwen/Qwen3-30B-A3B-GGUF, Q4_K_M,
18,556,685,824 bytes. SHA-256:
`0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`.
The temporary download was hashed before renaming. See the source JSON.
Metadata describes `qwen3moe`, 48 layers, 128 experts and 8 selected experts,
with per-expert hidden width 768. No second model copy was downloaded.

Measured executable SHA-256:
`31934013265166ab099f0be9a7ecb7f9fcb8b3c37a949075fe302e3e44c202b9`.
The token-suite executable hash was
`324e0b888f0528160063dbb4ca91dc5c3a0a08aa25ab45ec1ec2d27462b9fafe`;
the measured build adds only the CLI rejection of CPU MoE, with unchanged Metal
computation. PIE and unwind-table checks pass. Router weighting, expert matrix products
and weighted accumulation execute on GPU. The host orders experts for dispatch.

```sh
python3 scripts/metal_bench.py MODEL --prompt-repeats 8 --runs 3 --tokens 32 --output scratch/bench30
```

All engines processed exactly 126 prompt tokens and 32 generated tokens, context
2048. This differs from the 8B benchmark's 366-token prompt and must not be used
as a direct cross-model throughput comparison. One warmup preceded three measured
runs per engine, alternating execution order, with a fresh process each time.
Metal weights upload before prompt timing; model load is excluded from compute
TTFT. Decode rates count 31 forward steps after the first token. Default oracle
KV is f16; tuned flags are `-ngl 99 -b 512 -ub 512 -ctk f32 -ctv f32`.
Raw prompts use the identity chat template and reasoning off. Oracle inference
and batch thread counts default to 6; bloodrust's idle CPU matvec pool caps at 16.

## Median and range

| Engine | Prefill tok/s | Decode tok/s | Compute TTFT ms |
|---|---:|---:|---:|
| bloodrust Metal | 1.83 (1.83-1.85) | 1.81 (1.71-1.82) | 68813.752 (68266.396-68973.379) |
| llama.cpp default | 978.54 (976.07-1000.43) | 79.64 (77.32-81.84) | 128.763 (125.946-129.089) |
| llama.cpp tuned | 966.87 (905.76-971.67) | 70.00 (63.50-70.68) | 130.318 (129.673-139.109) |

| Engine | Median peak RSS bytes | Range bytes |
|---|---:|---:|
| bloodrust Metal | 24575410176 | 22599696384-26335887360 |
| llama.cpp default | 18924109824 | 18794168320-18926829568 |
| llama.cpp tuned | 19125387264 | 19123552256-19126091776 |

Cached Metal allocations were 18,388,353,024 bytes. The original 18,556,685,824-byte
GGUF mapping remains live. These are separate accounting figures, not quantities
to add blindly to RSS. Individual runs, physical footprints and all ranges are
retained in the adjacent JSON receipts.

## Parity and diagnostic results

Default Metal oracle: both short prompts, lengths 5 and 8, match all 32 generated
IDs each. The 375-token prompt diverges at generated index 7 (zero-based): oracle
ID **279**, bloodrust ID **1077**. The first seven IDs are identical. Full arrays
are in `qwen3-30b-parity.json`. Oracle logs confirm 49/49 layers on Metal.

F32 KV alone gives the same mismatch. With f32 KV, flash attention off, batch size
2 and microbatch size 2, all three prompts match **96/96 generated IDs** against
the existing bloodrust outputs. See `qwen3-30b-matched-parity.json`. Reproduce with:

```sh
python3 scripts/metal_parity.py MODEL --oracle-batch-size 2 --oracle-f32-kv --oracle-no-flash --output scratch/parity30-matched
```

Batch size 1 aborted upstream during initialization:

```text
common/common.cpp:2277: get_sub_batch: failed to add token 0 at index 1 (error -1, n = 2)
```

Full-logit comparison on the five-token prompt with the usual oracle microbatch
fails the declared 0.05 absolute tolerance. Maximum error is **0.8163928986** at
index **118595**: bloodrust **7.298045635**, oracle **6.481652737**. RMS error is
**0.319660799** across 151936 logits. Both probes use Metal and oracle KV is f32.

With oracle batch 512, microbatch 2 and flash attention disabled, the same full
logit vector passes: maximum error **0.00000858307**, RMS **0.00000195123**.
The tolerance remains 0.05. Both passing and failing JSON receipts are retained.
This narrows the discrepancy to execution-configuration sensitivity; it does not
establish parity against the default numerical path.

The release gate remains partial: default oracle parity and the performance goal
fail, and full unified-memory accounting is unresolved.
