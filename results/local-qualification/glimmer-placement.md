# Compact Glimmer placement on 16 GiB

2027-01-01 Pacific. On the RTX 5080, moving the [compact Dev export](glimmer-architecture.md)
onto the GPU in stages improved 8K mixed throughput from 49.26 to 61.45
HTTP tok/s. **Move fusion onto the GPU first.** For 32K Q4_0 KV leave
the final down projection and both selector tables on CPU. Keeping early
attention on CPU too leaves another 106 MiB if the desktop needs it.
These are explicit probe settings. No serving defaults changed.

## 8K Q4_0 KV

Same ten greedy TRAIN inputs as the [export screen](glimmer-architecture.md#compact-exports-on-the-5080).
Two passes with draft order reversed, 2,560 output tokens per arm divided
by total request wall seconds. Each pass uses the same target first,
one warmup per arm excluded. RTX 5080, pinned Unsloth NVFP4, Q8_0 CPU
input embeddings, all 53 target layers on GPU, Flash Attention, B1, depth
three, 64-token batches, consistent decode 32 and cache RAM off.
Placements verified via mapped paths, launch arguments, server counters,
buffer sizes and sampled free VRAM. The audit confirmed matching output
IDs, text and stops for all draft requests.

| Arm in fair8 and fairrev | Draft CUDA MiB | Min free MiB | HTTP tok/s | Accepted / proposed per pass |
| --- | ---: | ---: | ---: | ---: |
| Target only | 0 | 965 | 38.82 | — |
| Matched Q4_K, 2/6 offloaded | 415 | 439 | 42.39 | 826 / 1,309 |
| Matched Q4_K, 3/6 offloaded | 708 | 137 | 46.56 | 826 / 1,309 |
| BitDraft Dev, original placement | 513 | 271 | 48.76 | 734 / 1,578 |
| Compact, only selector tables on CPU | 661 | 231 | 61.44 | 735 / 1,574 |

Compact was 32% faster than the stronger matched placement with a 778.2
vs 1,796.7 MiB file and 734 vs 828 MiB incremental peak VRAM. It accepted
fewer tokens. The matched assistant ran three draft blocks on CPU.
No claim about fully resident server GPUs, other target quants or the
official BF16 drafter. One prompt per scenario, repeated in both orders.

| HTTP tok/s | Target | Matched 3/6 | Compact |
| --- | ---: | ---: | ---: |
| Direct code | 48.43 | 63.81 | 86.77 |
| Thinking | 48.48 | 79.90 | 136.69 |
| Synthetic agentic | 19.59 | 21.34 | 24.06 |
| Documents | 42.51 | 47.32 | 59.90 |
| Conversation | 48.45 | 44.11 | 67.82 |
| Reasoning | 47.43 | 62.21 | 93.68 |
| Multilingual | 45.56 | 63.95 | 91.18 |
| Structured | 29.72 | 32.05 | 39.87 |
| Tools | 42.43 | 59.66 | 76.72 |
| Writing | 47.90 | 61.54 | 89.55 |

With the reply cap raised from 128 to 384, `mix384` and `back384` each
produced 3,393 response tokens per arm including four terminal tokens.
Both orders passed greedy parity. Pooled HTTP tok/s were 45.22 target,
48.47 matched 2/6, 54.18 matched 3/6, 60.90 original Dev and **77.70
compact**. The latter accepted 1,907/4,413 vs matched 3/6 at
2,137/3,721 per pass. These repeated prompts establish repeatability
on this machine. Independent held-out performance remains unmeasured.

In separate `mixplace` and `mixback` passes the same compact file at Dev
placement, then cumulatively moving fusion, attention and final down onto
GPU gave 49.26, 54.33, 58.97 and 61.45 HTTP tok/s. Quantizing the weights
alone barely changed speed. Reinvesting that memory changed the bottleneck.

## Filled 32K

A synthetic receipt retrieval and code request with 32,128 input tokens
and 512 output tokens. Times include uncached prefill. Q4_0 KV results
pooled across `place32` and `longrepeat` for shared arms. Combined fusion
and attention uses `longrepeat` and `bodylong`. Individual moves use
`place32`. All completed Q4 KV variants retrieved all receipts and matched
their own target. The context limit is a fit constraint.

| Placement | Prompt s | Total s | HTTP tok/s | Min free MiB |
| --- | ---: | ---: | ---: | ---: |
| Target | 16.91 | 28.38 | 18.04 | 849 |
| Matched 2/6 | 17.88 | 27.30 | 18.76 | 353 |
| Original Dev | 20.34 | 28.33 | 18.07 | 185 |
| Compact at Dev placement | 20.29 | 28.46 | 17.99 | 337 |
| Compact, move final down only | 20.28 | 28.25 | 18.12 | 265 |
| Compact, move early attention only | 19.69 | 27.24 | 18.79 | 227 |
| Compact, move fusion only | 17.57 | 25.38 | 20.17 | 261 |
| Compact, move fusion and early attention | 17.08 | 23.98 | 21.35 | 155 |

The 8K winner tripped the 128 MiB stop guard at 124.75 MiB free during
32K startup. The server was reaped. No throughput credited to that arm.
At Q8_0 KV, 32,512 input and 128 output tokens, target-only left
723 MiB free. Compact Q8 and Q4 conv left 159 and 211 MiB at Dev placement.
Both returned the target IDs and retrieved all three receipts. Q4 conv
decoded at 66.15 vs 44.64 tok/s but spent 20.69 vs 17.20 s in prefill
and took 22.62 vs 20.05 s total.

**Do not qualify 32K Q8_0 KV for compact Dev.** With a 512-token cap
and 32,128 input tokens, matched 2/6 passed. The compact draft diverged
at zero-based output index 158 in `q8long` and `repeatkv8`. Changing
convolution quantization to Q8_0 (`convkv8`) or moving fusion onto
CUDA (`fckv8`) reproduced the exact same divergence. Those four
target-only outputs agreed. One KV split in `singlekv8` changed the
target stream at index 99 and still failed against its own control at
196. Both servers logged split cap one. Cause unresolved. These failures
invalidate speed comparisons for the affected cases.

## Replay

Use [the panel](../../docs/glimmer.md#running-an-architecture-screen)
and [filled-context probe](../../native/glimmer/README.md#filled-contexts-on-the-rtx-5080)
from this result's commit and the retained consistent libraries with
`artifacts/recovery/compact-down/lib`. In fresh watched runs use
`--export artifacts/glimmer/night/aux1/Q4_0/dev.gguf` (SHA-256
`4035d8c16f6bbcc061b108fab376b305aa7832fc14c33b2997e60e896a2a18a1`).
Panel options for `fair8` are `--extra-matched --placements gpu_body`.
Add `--reverse` for `fairrev` and `--answer 384` for the long panel.
For filled prompts use `--answer 512` and matching target, matched, custom,
gpu_fc, gpu_attn, gpu_down and gpu_fc_attn cases at 32K Q4_0. Use
`--split-kv 1` only to reproduce the split diagnostic. Check requests
against their own target and inspect minimum free VRAM before comparisons.

## Artifact disposition

BitDraft maintainer retains `artifacts/glimmer/serving/` panel directories
above, including `mix384`, `back384`, `aux32q4`, `aux32q8`, all Q8 failure
cases, the `bodylong` guard stop and their pinned inputs. Keep until
independent placement replay and the Q8 discrepancy are resolved. No cleanup.
