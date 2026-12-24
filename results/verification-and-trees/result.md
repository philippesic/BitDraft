# Exact consistency-mode fixes accelerate speculative verification by +7.5% mixed and +22.2% long-context while KV quantization and wide draft trees lose net speed

This investigation screened two non-retraining avenues for speeding up speculative verification on
`Qwen3.5-4B` (`Q4_K_M`) with `Qwen3.5-4B-BitDraft-W1_M.gguf` on the RTX 5080 (CUDA 13.1):

1. **Exact verification runtime optimizations (`decode_consistent_opt_v1`, published in `bitdraft-runtime-v12`)**:
   recovering safe non-MatMul kernel fusions, constant split-KV FlashAttention parallelism (`SPLIT_KV=8`),
   and 4-warp MMVQ up to 8 columns (`WIDE_MMVQ`) under `GGML_CUDA_DECODE_CONSISTENT=32`.
2. **Quantized KV cache (`Q8_0`, `Q4_0`) and deeper / tree-structured drafting** across 36 mixed
   DEV prompts (9 categories, 192-token cap) and 10 long DEV prompts (4K–16K input tokens).

## Outcome

### 1. Exact verification consistency-mode fixes (`bitdraft-runtime-v12`)

Under `bitdraft-runtime-v11`, `GGML_CUDA_DECODE_CONSISTENT=32` disabled all CUDA graph fusions,
forced FlashAttention to `parallel_blocks = 1` (eliminating KV split parallelism at long context),
and capped 4-warp MMVQ at 4 columns (causing a −22% cliff at draft depth 4). Fixing all three
while preserving identical per-column arithmetic between 1-token target decode and `d+1`-token
verification recovers the entire consistency tax and beats inexact `dc=0` on both DEV slices:

| Arm (`W1_M`, depth 3, RTX 5080, `dc=32` unless noted) | DEV-36 mixed dec tok/s (vs `v11`) | DEV-36 exact vs own target | DEV-10 long (4K–16K) dec tok/s (vs `v11`) | DEV-10 exact vs own target |
| --- | ---: | ---: | ---: | ---: |
| `v11` baseline (`dc=32`) | 351.7 (1.000×) | 36/36 | 301.4 (1.000×) | 10/10 |
| `+ SAFE_FUSION` | 368.3 (1.047×) | 36/36 | 313.6 (1.041×) | 10/10 |
| `+ SPLIT_KV=8` | 361.3 (1.027×) | 36/36 | 354.7 (1.177×) | 10/10 |
| `+ SAFE_FUSION + SPLIT_KV=16` | 376.7 (1.071×) | 36/36 | 362.8 (1.204×) | 10/10 |
| **`v12` default (`SAFE_FUSION + SPLIT_KV=8 + WIDE_MMVQ`)** | **378.2 (1.075×)** | **36/36** | **368.2 (1.222×)** | **10/10** |
| Inexact `dc=0` ceiling | 360.9 (1.026×) | 14/36 | 353.2 (1.172×) | 4/10 |

- **Note on split-KV parity:** `SAFE_FUSION` alone matches `v11` target-only outputs 36/36 mixed and
  10/10 long. Setting `SPLIT_KV=8` uses a fixed 8-block FlashAttention reduction tree for both
  1-token target-only and multi-token verification, so speculative outputs match their own
  `SPLIT_KV=8` target 36/36 and 10/10 byte-for-byte, while differing on near-tie tokens from
  single-block `SPLIT_KV=1` (`24/36` mixed, `6/10` long). `GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=1`
  restores single-block parity on demand.
- **Wide 4-warp MMVQ removes the depth-4 cliff:** On DEV-36 mixed prompts with `W1_M`, widening
  4-warp MMVQ from 4 to 8 columns lifted depth-4 decode from `292.6 → 369.5 tok/s` (**+26.3%**,
  36/36 exact) and depth-5 from `298.6 → 357.8 tok/s` (**+19.8%**, 36/36 exact), though depth 3
  (`376.2–378.2 tok/s`) remained fastest overall.

### 2. Quantized KV cache (`Q8_0`, `Q4_0`) — negative for batch-1 speed

Measured against `F16` KV with the `v12` consistency fixes (`SAFE_FUSION + SPLIT_KV=8`):

| KV format | DEV-36 dec tok/s (vs `F16`) | DEV-36 acc (%) | DEV-10 long dec tok/s (vs `F16`) | DEV-10 long acc (%) | VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `F16` (reference) | 378.2 (1.000×) | 52.63 | 368.2 (1.000×) | 60.58 | 5,742 |
| `Q8_0` | 378.7 (1.001×) | 53.43 | 362.3 (0.984×) | 60.90 | 5,468 (−274) |
| `Q4_0` | 348.2 (0.921×) | 51.87 | 346.6 (0.942×) | 56.94 (−3.64) | 5,276 (−466) |

At batch 1 on Qwen3.5-4B (which uses hybrid DeltaNet + GQA with only 8 full-attention layers), KV
quantization saves 274–466 MiB VRAM at the cost of neutral/slower decode and (for `Q4_0`) −3.64
points of long-context acceptance. Keep `F16` KV as the default.

### 3. Deeper linear drafting and token trees — negative for net speed

Dumping top-10 draft token logits across all 2,204 aligned rounds of DEV-36 (`W1_M` depth 3,
`2,204/2,204` aligned; plus `control_4bit` 2,185 rounds and `dflash_q4km` 2,181 rounds) enabled
exact simulation of fixed trees (`1×2×4`, `2×2×1`, `2×2×2`) and dynamic probability-budget trees
(DDTree) at verify widths 4–16:

| Policy (`W1_M`, 2,204 aligned DEV-36 rounds) | Verify width | Mean accepted / rnd | Tokens / rnd | Gain vs linear d=3 |
| --- | ---: | ---: | ---: | ---: |
| `linear_d3` (served default) | 4 | 1.574 | 2.574 | 1.000× |
| `ddtree_d3_v4` | 4 | 1.636 | 2.636 | 1.024× |
| `ddtree_d3_v6` | 6 | 1.797 | 2.797 | 1.087× |
| `ddtree_d3_v8` | 8 | 1.881 | 2.881 | 1.119× |
| `ddtree_d3_v12` | 12 | 1.966 | 2.966 | 1.152× |
| `ddtree_d3_v16` | 16 | 2.021 | 3.021 | 1.174× |
| `fixed_d3_2x2x2_v15` | 15 | 1.864 | 2.864 | 1.113× |

On RTX 5080, verifying width 8 instead of width 4 increases round time by ~39% (`6.84 → 9.50 ms/rnd`),
whereas 1-pass DDTree at width 8 yields only `+11.9%` more tokens per round (`2.574 → 2.881`, and
even with depth-7 logits up to `+26%` on `d7` rounds). Wide token trees therefore lose net speed on
Qwen3.5-4B; linear depth-3 drafting remains optimal.

## Scope and limits

- DEV-36 mixed and DEV-10 long (4K–16K) screens on one RTX 5080 with `Qwen3.5-4B Q4_K_M`.
- `heldout24` and the 1,922-prompt release gate were not touched.
- Tree verification numbers are offline top-10 simulations against exact target greedy trajectories
  paired with measured native verification-width timings.

## Artifact disposition

- Clean runtime edits are integrated as `decode_consistent_opt_v1` in `benchmarks/runtime_edits.py`
  with unit coverage in `tests/test_consistency_runtime.py` and published in `bitdraft-runtime-v12`.
- Raw screen scripts, top-k JSONL dumps, and experimental builds remain retained under ignored
  `artifacts/pillars12-screen/`.
