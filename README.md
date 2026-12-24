<div align="center">

<img src="assets/bitdraft.svg" width="88" alt="BitDraft logo">

# BitDraft

**One-bit speculative-decoding drafters for llama.cpp**

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Qwen3.5--4B--BitDraft--W1__M-ffcc4d)](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF)
[![Runtime](https://img.shields.io/badge/runtime-llama.cpp%20fork-3a7bd5)](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v12)
[![Release](https://img.shields.io/github/v/tag/philippesic/BitDraft?label=release&color=65b78c)](https://github.com/philippesic/BitDraft/tree/main)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE.txt)

[Results](#results) · [Architecture](#model-architecture) · [Kernel](#the-one-bit-kernel) · [Quick start](#quick-start) · [Repository](#this-repository)

</div>

BitDraft trains DFlash-style block drafters whose feed-forward weights are a single bit, and runs
them directly on INT8 tensor cores in a llama.cpp fork. On a frozen 1,922-prompt benchmark for
Qwen3.5-4B, the first release (**W1_M**, 279 MB) matches a same-data 4-bit DFlash control within
about one acceptance point across all seven scenarios, runs feed-forward layers **2.1× faster**,
and beats the 4-bit control end-to-end in every scenario (**1.061×** general)—while beating
llama.cpp's standard 1-bit `IQ1_S` quantization by **1.201×** and the released DFlash drafter in
every scenario, with byte-identical greedy outputs.

| vs same-data 4-bit control | vs llama.cpp `IQ1_S` | vs released DFlash | FFN kernel (4 slots) | File size |
| :---: | :---: | :---: | :---: | :---: |
| **1.061×** (matched acceptance) | **1.201×** (1.14–1.45×) | **1.058×** general · **1.271×** tools | **136 µs** vs 292 µs (2.1×) | **279 MB** vs 381 MB |

## Results

On a public benchmark frozen before training (1,922 prompts from SPEED-Bench, SWE-rebench and
BFCL; RTX 5080, Qwen3.5-4B Q4_K_M, one request at a time), BitDraft W1_M is faster than both the
same-data 4-bit control and the released DFlash drafter in every scenario. Each cell is speed
relative to the released DFlash Q4_K_M drafter, with the share of drafted tokens accepted in
brackets. Speed is generated tokens over summed request seconds. Every drafter ran at draft depth
3, which calibration chose for each trained drafter and for `IQ1_S` (the built-in head was not
calibrated), and all ran in the BitDraft runtime, whose DFlash path includes fixes not in stock
llama.cpp.

| Drafter | File | General (880) | Thinking on (320) | Sampled (242 × 3) | Long input (180) | Agentic replay (60) | Tool calls (120) | Unseen tool format (120) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| DFlash Q4_K_M (released) | 381 MB | 1.000× (57%) | 1.000× (74%) | 1.000× (52%) | 1.000× (53%) | 1.000× (51%) | 1.000× (64%) | 1.000× (72%) |
| Target only | — | 0.638× | 0.542× | 0.740× | 0.767× | 0.906× | 0.648× | 0.568× |
| DFlash Q4_K_M + shortlist | 381 MB | 1.049× (57%) | — | — | — | — | — | — |
| DFlash `IQ1_S` | 145 MB | 0.881× (47%) | 0.896× (64%) | 0.915× (43%) | 0.881× (38%) | 0.930× (35%) | 0.878× (50%) | 0.911× (63%) |
| Target's built-in draft head | none | 0.947× (60%) | — | — | — | — | — | — |
| 4-bit control (same data) | 381 MB | 0.998× (52%) | 1.008× (69%) | 0.999× (47%) | 0.991× (49%) | 1.071× (74%) | 1.214× (87%) | 1.013× (68%) |
| **BitDraft W1_M** | **279 MB** | **1.058× (52%)** | **1.080× (70%)** | **1.042× (47%)** | **1.021× (49%)** | **1.083× (76%)** | **1.271× (87%)** | **1.068× (68%)** |

### What drives the speedup

Three separate changes sit behind the numbers above; the controls isolate each one:

| Lever | Measured effect | Notes |
| --- | --- | --- |
| **One-bit QAT + INT8 tensor-core kernel (`W1_M`)** | **1.061×** general (**1.011–1.072×** across all 7 scenarios) over the same-data 4-bit control; **−27%** file size | Acceptance stays within ~1 point of the 4-bit control in every scenario (52.1% vs 52.2% general, 70.1% vs 69.1% thinking, 76.3% vs 74.0% agentic, 87.1% vs 87.0% tool calls). |
| **Vocabulary shortlist (`vocabulary_shortlist_v1`)** | **1.049×** on general requests for released DFlash | A runtime feature any DFlash file can use. Against shortlisted DFlash on general, W1_M is **1.009×** because both retrained models trade ~5 SPEED-Bench acceptance points for +23–25 points on agentic replay and tool calls; other scenarios were not run with shortlisted DFlash. |
| **100k-prompt target-written retrain** | **+24–25** acceptance points on agentic replay and native tool calls, **−3 to −5** on SPEED-Bench | Applies equally to W1_M and the 4-bit control (which reaches 1.214× on native tool calls). On the unseen ReAct tool format kept out of training, W1_M leads released DFlash by 1.068× and the 4-bit control by 1.053×. |

- **Correctness.** Every greedy output matched the target alone, byte for byte, with
  `GGML_CUDA_DECODE_CONSISTENT=32` as in the quick start; sampled output follows the target's
  own distribution.
- **4-bit control.** DFlash's own architecture fine-tuned on exactly the same data, from the same
  start, for the same 825,000 updates and with the same shortlist. It is the apples-to-apples
  test of the one-bit format. The control had not fully plateaued by its stopping rule at
  825,000 updates; it is published in the Hugging Face repository's
  [`control/`](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/tree/main/control)
  folder so the comparison can be rerun.
- **`IQ1_S`.** llama.cpp's standard 1-bit format applied to the released DFlash weights with an
  importance matrix from real training-data activations. Post-training quantization still loses
  10–16 acceptance points and runs **1.14–1.45× slower** than W1_M; plain 1-bit (`Q1_0`) and
  ternary (`TQ1_0`) versions were slower than no drafter at all.

The [model card](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF) has the 95%
intervals, NVFP4 and serving numbers; the [result page](results/release-retrain/result.md)
has per-category numbers, attribution and every limitation.

### Concurrent serving (batch > 1, zero retraining)

With [`bitdraft-runtime-v11`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v11)
(fixing hybrid DeltaNet multi-slot rollback isolation, batching multi-slot DFlash feature handoff,
and tiling `recovered_imma` in 8-slot chunks with an `sm_80+` guard), the unchanged `W1_M` file
scales past `B = 1` on the RTX 5080 (`dc=0`, depth 3, `-kvu`):

| Workload (`dc=0`, depth 3) | `B = 1` | `B = 2` | `B = 4` | `B = 6` | `B = 8` | `B = 12` | Crossover `B*` |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| **DEV-64 mixed (128-cap)** `W1_M` vs Target / vs 4-bit | **1.53×** / **+4.5%** | **1.26×** / **+5.6%** | **1.14×** / **+3.4%** | **1.04×** / +0.4% | 0.94× / +1.9% | 0.84× / −1.6% | **~6.7** |
| **DEV-32 decode-heavy (512-cap)** `W1_M` vs Target / vs 4-bit | **1.50×** / **+5.1%** | **1.26×** / **+6.0%** | **1.16×** / **+3.3%** | — | **1.035×** / **+2.8%** | 0.95× / +0.8% | **~9.7** |
| **6-layer FFN kernel** (`n = 4B`) IMMA vs `Q4_K` (`dc=0`) | **2.27×** (`n=4`) | **1.93×** (`n=8`) | **1.24×** (`n=16`) | — | 0.76× (`n=32`) | 0.54× (`n=64`) | `n ≈ 22` |

- `W1_M` widens its lead over the matched 4-bit control at `B = 2` (**+5.6–6.0%**, the single
  8-slot MMA tile sweet spot), holds **+3.3–3.4%** at `B = 4`, and uses ~200 MiB less VRAM across
  every concurrency level.
- Past crossover (`B ≥ 8` on short mixed prompts, `B ≥ 12` on 512-cap decode-heavy prompts),
  target-only continuous batching beats all drafters on both aggregate throughput and ITL.
- Enabling `GGML_CUDA_DECODE_CONSISTENT=32` in `v11` forced `B × 4` target verification onto
  4-column MMVQ and compressed the profitable window to `B* ≈ 2.6`. Full tables, ITL Pareto
  frontier, and CUPTI round-time breakdowns are in [multislot-scaling](results/multislot-scaling/result.md).

### Faster exact verification (`bitdraft-runtime-v12`) and compact drafter research

- **Exact consistency-mode speedup (`bitdraft-runtime-v12`):** Re-enabling safe non-MatMul CUDA
  fusions, constant 8-block split-KV FlashAttention (`SPLIT_KV=8`), and 8-column 4-warp MMVQ under
  `GGML_CUDA_DECODE_CONSISTENT=32` lifts exact batch-1 `W1_M` decode on RTX 5080 by **+7.5%** on
  DEV-36 mixed prompts (`351.7 → 378.2 tok/s`, 36/36 exact) and **+22.2%** on DEV-10 long 4K–16K
  prompts (`301.4 → 368.2 tok/s`, 10/10 exact), beating inexact `dc=0` (`360.9` and `353.2 tok/s`)
  while eliminating the depth-4 latency cliff (+26.3% at `d=4`). Quantized KV (`Q8_0`/`Q4_0`) and
  wide draft trees (2,204 aligned rounds simulated) did not improve net batch-1 speed
  ([verification-and-trees](results/verification-and-trees/result.md)).
- **Compact shortlist variants & Weight-Space Programming (WSP):** Optional frequency-ranked
  **32K (`232.1 MB`, −47.3 MB)** and **24K (`220.3 MB`, −59.1 MB)** Q4_K shortlist GGUFs are
  published under `variants/` on Hugging Face and run natively today (`346.2` / `345.2` vs
  `347.1 tok/s`, 18/18 exact on DEV-18). Offline, surgical WSP compression of attention, `fc`, and
  vocab shrinks the full drafter to **166 MB (−41% vs W1_M, −56% vs DFlash)** at `71.7–72.0%` vs
  `73.2%` sealed-test acceptance, and **137 MB (−51%)** at `69.1%`, without touching the 1-bit FFN
  ([weight-space-programming](results/weight-space-programming/result.md)).

[Supplementary benchmarks](release/SUPPLEMENT.md) cover repository-specific drafting, coding assistant turns, document processing, Hadamard rotation, exact verification tuning and WSP compression.

## Model architecture

W1_M is a DFlash-style block drafter: it reads hidden features from eight layers of the target
and drafts a block of up to sixteen tokens in one pass through six transformer layers.

| Part | Format | Size |
| --- | --- | ---: |
| Feed-forward layers (gate, up, down) | One sign bit per weight, plus a learned scale and offset per row | 54 MB |
| Feed-forward inputs | Rounded per token to 4-bit (gate, up) and 8-bit (down) integers, with learned gains and clipping | — |
| Attention | Q4_K, some value projections Q6_K | 90 MB |
| Target-feature fusion (`fc`) | Q4_K | 30 MB |
| Vocabulary table (input and output) | Q4_K, 65,536-token shortlist | 94 MB |

That is 1.03 bits per weight in the feed-forward layers and 2.7 across the whole file (2.2
without the vocabulary table). The shortlist covers 98.85% of the target's token choices;
tokens from the request are added at request time, and the target can still emit any token.

**Training.** The drafter starts from the released DFlash weights and trains through the
rounding: the forward pass uses hard signs and integer activations, and the backward pass uses
a surrogate gradient through each sign. It ran for 825,000 updates on 100,000 licence-audited
prompts, and the target itself wrote every training response
([data card](release/DATA_CARD.md)). The [model description](docs/model.md) covers the graph and
trainable state.

## The one-bit kernel

The runtime runs the one-bit layers directly, without expanding weights to a wider format in
memory:

1. Each feed-forward input is rounded per token to signed integer codes and a scale.
2. The kernel reads the packed sign bits (32 weights per word), expands them to ±1 bytes in
   registers, and multiplies them against the integer codes on INT8 tensor cores
   (`mma.sync` m16n8k32). Sums are exact 32-bit integers, and the weights are read once for all
   draft slots.
3. A final step applies the row scale, the input scale and the row offset.

### Why a 2.1× FFN speedup becomes ~6% end-to-end

On the RTX 5080 at draft depth 3 (four slots), drafting is a small fraction of each speculative
round—the target's verification pass takes about 80% of the round:

| Scope (RTX 5080, depth 3 / 4 slots) | Released DFlash | DFlash + shortlist | BitDraft W1_M | Source |
| --- | ---: | ---: | ---: | --- |
| 6-layer feed-forward kernels (weights in cache) | 292 µs | 292 µs | **136 µs** (2.1×) | Kernel benchmark |
| Total drafter time per round (120-request DEV panel) | 1.58 ms | 1.19 ms | **0.92 ms** (−22% vs shortlisted) | [shortlist-only-table](results/shortlist-only-table/result.md) |
| Full round (short prompts, runtime-v8 full vocab) | 8.03 ms (1.54 drafter / ~6.5 target) | — | **7.71 ms** (1.20 drafter / ~6.5 target) | [native-linux-references](results/native-linux-references/result.md) |

Because verification dominates at 4B batch-1, cutting drafter FFN latency in half and total
drafting time by 22% translates to ~6% end-to-end against the matched 4-bit control. The same
kernel saves a larger share whenever drafting occupies more of the round (faster targets, deeper
draft depths, larger drafters, or memory-bandwidth-limited hardware).

The published [`bitdraft-runtime-v12`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v12)
runtime ([`benchmarks/runtime_edits.py`](benchmarks/runtime_edits.py), [`native/kernel-imma.cuh`](native/kernel-imma.cuh))
adds `decode_consistent_opt_v1` (safe non-MatMul fusion, fixed split-KV=8 FlashAttention, and
8-column 4-warp MMVQ under `GGML_CUDA_DECODE_CONSISTENT=32`) on top of `v11`'s 8-slot tiled
`recovered_imma`, `ampere_mma_available` (`sm_80+`) guard with DP4A fallback, general `k % 128 == 0`
alignment, hybrid DeltaNet multi-slot rollback isolation, and batched multi-slot DFlash feature
handoff. Earlier `bitdraft-runtime-v11` (multi-slot study) and `bitdraft-runtime-v10` (batch-1
release gate) snapshots remain archived alongside `v12`. The kernel source is
`ggml/src/ggml-cuda/w1a1.cu` in the
[runtime](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v12).

## Quick start

You need Linux, CUDA 13 (tested: 13.1), an NVIDIA GPU with compute capability 8.0 or newer
(RTX 30 series, A100 or later; tested: RTX 5080) and the BitDraft runtime, a llama.cpp fork.
Stock llama.cpp cannot load the drafter.

1. Build the runtime. It is upstream llama.cpp
   [`792fcf4e7`](https://github.com/ggml-org/llama.cpp/commit/792fcf4e7501972b595d3aeeb85153f9926f6aef)
   plus [one commit](https://github.com/philippesic/llama.cpp/commits/bitdraft-runtime-v12)
   with BitDraft's changes (including multi-slot DFlash and `v12` exact consistency-mode speedups),
   and the build took 2.5–3.5 minutes here:

   ```sh
   git clone --depth 1 --branch bitdraft-runtime-v12 https://github.com/philippesic/llama.cpp bitdraft-runtime
   cmake -S bitdraft-runtime -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
     -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
     -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
     -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16'
   cmake --build build --target llama-server llama-cli
   ```

   Set `CMAKE_CUDA_ARCHITECTURES` for your GPU; only `120a` is tested. The same source is on
   Hugging Face as `runtime/bitdraft-runtime-v12-source.tar.gz` (with `v11` and `v10` retained for
   reproducing earlier studies).
2. Download `Qwen3.5-4B-BitDraft-W1_M.gguf` from
   [Hugging Face](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF) and a Qwen3.5-4B
   Q4_K_M target, for example
   [Unsloth's](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf).
   The measurements used an earlier Unsloth Q4_K_M build (SHA256 `3874209241c9a397…`) that is
   no longer published; the current build gives about the same lead (below).
3. Serve. This starts the usual OpenAI-compatible API on port 8080:

   ```sh
   GGML_CUDA_DECODE_CONSISTENT=32 build/bin/llama-server \
     -m Qwen3.5-4B-Q4_K_M.gguf -md Qwen3.5-4B-BitDraft-W1_M.gguf \
     --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
     -np 1 -ngl 99 -ngld 99 -c 32768 -fa on --jinja
   ```

   `GGML_CUDA_DECODE_CONSISTENT=32` makes the target check drafts with the same arithmetic it
   uses for one token at a time, so greedy output is byte-identical to the target alone; in
   `bitdraft-runtime-v12`, safe non-MatMul fusion, fixed split-KV=8, and 8-column 4-warp MMVQ run
   by default under `dc=32`, recovering the batch-1 consistency tax (+7.5% mixed / +22.2% long vs
   `v11`; set `GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=1` for single-block `v10`/`v11` tie-break
   parity). Without `GGML_CUDA_DECODE_CONSISTENT`, long responses often differ from the target
   alone after a near-tie token (29 of 40 in a check); the setting changes the target's own text
   just as often, so neither is more correct. For concurrent serving (`-np 2..6` mixed or `-np 2..8`
   decode-heavy with `-kvu`), omit `GGML_CUDA_DECODE_CONSISTENT` (or set it to `0`).

   With Unsloth's current Q4_K_M, W1_M was 1.029× DFlash on 40 general prompts, against
   1.035× with the measured target on the same prompts, and outputs stayed byte-identical.

## This repository

The repository holds the full pipeline: training data capture, drafter training, GGUF export,
the benchmark harness that produced every number above, and the evidence for each result.
The runtime changes live in the [llama.cpp fork](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v12).

| Task | Guide |
| --- | --- |
| Set up the environment (Linux x86-64, Python 3.11, uv) | [Development](docs/development.md#setup) |
| Prepare training data from prompts and a target | [Data](docs/data.md) |
| Train or continue a drafter, and export it as GGUF | [Execution](docs/execution.md) |
| Benchmark drafters for acceptance, speed and tool workflows | [Benchmarks](docs/benchmarks.md) |
| Understand the code layout | [Architecture](docs/architecture.md) |
| Look up a project term (Baseline, DEV, heldout24, …) | [Domain terms](docs/domain.md) |

Model weights, compiled runtimes and datasets are not stored in Git. They live under the ignored
`artifacts/` folder ([storage guide](docs/storage.md)). Measured results and their limits are in
[FINDINGS](FINDINGS.md) and [supported configurations](docs/support.md).

**What you can reproduce from public material.** The runtime build, the served outputs and the
benchmark harness: a fresh clone and runtime build, with the measured target, reproduced the
release benchmark's 120 tool-call outputs byte for byte. The benchmark prompts come from their
public sources and are not redistributed. Retraining needs the captured training data (about
100,000 target-written responses and their features), which is not published; the
[data card](release/DATA_CARD.md) lists its sources and selection.

The `results/` folder keeps the project's full research record, including negative results
and older development states. Some older records still use the drafter's earlier name, HE4.

## Compatibility

The published runtime (`bitdraft-runtime-v12`) targets NVIDIA GPUs with compute capability 8.0 or
higher (falling back to DP4A below `sm_80`). The release gate used one RTX 5080 at batch one;
concurrent serving (`B = 1..12`) is measured on RTX 5080 with Qwen3.5-4B Q4_K_M in
[multislot-scaling](results/multislot-scaling/result.md). W1_M is trained specifically for
Qwen3.5-4B. See [runtime support](docs/support.md) for tested configurations and limits.

## Acknowledgements

- [DFlash](https://z-lab.ai/projects/dflash/) and the released
  [z-lab/Qwen3.5-4B-DFlash](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash) drafter, which
  BitDraft starts from.
- [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).
- [llama.cpp](https://github.com/ggml-org/llama.cpp).
- The training and benchmark datasets credited in the [data card](release/DATA_CARD.md) and
  [NOTICE](release/NOTICE.md).

## Citation

```text
@software{pesic2026bitdraft,
  author = {Pesic, Philip},
  title  = {BitDraft: one-bit speculative-decoding drafters},
  year   = {2026},
  url    = {https://github.com/philippesic/BitDraft}
}
```

## License

Apache License 2.0; see [LICENSE.txt](LICENSE.txt). Copyright 2026 Philip Pesic.
