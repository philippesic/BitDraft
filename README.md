<div align="center">

<img src="assets/bitdraft.svg" width="88" alt="BitDraft logo">

# BitDraft

**One-bit speculative-decoding drafters for llama.cpp**

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Qwen3.5--4B--BitDraft--W1__M-ffcc4d)](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF)
[![Runtime](https://img.shields.io/badge/runtime-llama.cpp%20fork-3a7bd5)](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10)
[![Release](https://img.shields.io/github/v/tag/philippesic/BitDraft?label=release&color=65b78c)](https://github.com/philippesic/BitDraft/tree/v1.0.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE.txt)

[Results](#results) · [Architecture](#model-architecture) · [Kernel](#the-one-bit-kernel) · [Quick start](#quick-start) · [Repository](#this-repository)

</div>

BitDraft trains DFlash-style block drafters whose feed-forward weights are a single bit, and runs
them on INT8 tensor cores in a llama.cpp fork. The first release, **W1_M** for Qwen3.5-4B, is
faster than the released DFlash drafter in every scenario of a frozen 1,922-prompt benchmark,
in a smaller file, and never changes what the target generates.

| Speed vs DFlash, general | Speed vs DFlash, tool calls | File size | Feed-forward weights | Greedy outputs |
| :---: | :---: | :---: | :---: | :---: |
| **1.058×** | **1.271×** | **279 MB** vs 381 MB | **1.03** bits per weight | **byte-identical** to the target |

## Results

On a public benchmark frozen before training (1,922 prompts from SPEED-Bench, SWE-rebench and
BFCL; RTX 5080, Qwen3.5-4B Q4_K_M, one request at a time), BitDraft W1_M is faster than the
released DFlash drafter in every scenario. Each cell is speed relative to the released DFlash
Q4_K_M drafter, with the share of drafted tokens accepted in brackets. Speed is generated tokens
over summed request seconds. Every drafter ran at draft depth 3, which calibration chose for
each trained drafter and for `IQ1_S` (the built-in head was not calibrated), and all ran in the
BitDraft runtime, whose DFlash path includes fixes not in stock llama.cpp.

| Drafter | File | General (880) | Thinking on (320) | Sampled (242 × 3) | Long input (180) | Agentic replay (60) | Tool calls (120) | Unseen tool format (120) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| DFlash Q4_K_M (released) | 381 MB | 1.000× (57%) | 1.000× (74%) | 1.000× (52%) | 1.000× (53%) | 1.000× (51%) | 1.000× (64%) | 1.000× (72%) |
| Target only | — | 0.638× | 0.542× | 0.740× | 0.767× | 0.906× | 0.648× | 0.568× |
| DFlash Q4_K_M + shortlist | 381 MB | 1.049× (57%) | — | — | — | — | — | — |
| DFlash `IQ1_S` | 145 MB | 0.881× (47%) | 0.896× (64%) | 0.915× (43%) | 0.881× (38%) | 0.930× (35%) | 0.878× (50%) | 0.911× (63%) |
| Target's built-in draft head | none | 0.947× (60%) | — | — | — | — | — | — |
| 4-bit control (same data) | 381 MB | 0.998× (52%) | 1.008× (69%) | 0.999× (47%) | 0.991× (49%) | 1.071× (74%) | 1.214× (87%) | 1.013× (68%) |
| **BitDraft W1_M** | **279 MB** | **1.058× (52%)** | **1.080× (70%)** | **1.042× (47%)** | **1.021× (49%)** | **1.083× (76%)** | **1.271× (87%)** | **1.068× (68%)** |

- **Correctness.** Every greedy output matched the target alone, byte for byte, with
  `GGML_CUDA_DECODE_CONSISTENT=32` as in the quick start; sampled output follows the target's
  own distribution.
- **4-bit control.** DFlash's own architecture fine-tuned on exactly the same data, from the same
  start, for the same number of updates and with the same shortlist. BitDraft's lead over it
  (1.061× on general requests) is what the one-bit format adds. The control had not fully
  plateaued by its stopping rule at 825,000 updates. It is published in the Hugging Face
  repository's [`control/`](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/tree/main/control)
  folder so the comparison can be rerun.
- **Shortlist.** Restricting drafting to a 65,536-token vocabulary shortlist is a runtime
  feature any DFlash file can use, and it gives most of the general-request lead. BitDraft is
  1.009× DFlash with the same shortlist; the other scenarios were not run with that arm.
- **`IQ1_S`.** llama.cpp's standard 1-bit format applied to the released DFlash weights, with an
  importance matrix from real training-data activations. Plain 1-bit (`Q1_0`) and ternary
  (`TQ1_0`) versions were slower than no drafter at all.
- **Tool calls.** Most of the native tool-call gain comes from training on the target's own
  tool-call format, as the control shows. On the ReAct-style format kept out of training, the
  lead shrinks to 1.068×.

The [model card](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF) has the 95%
intervals, NVFP4 and serving numbers; the [result page](results/release-retrain/result.md)
has per-category numbers, attribution and every limitation.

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

The tensor-core path runs at draft depths 1, 3 and 7 (two, four or eight slots); other depths use
a DP4A kernel. It needs compute capability 8.0 or newer. On older GPUs that kernel is absent and
the drafter's guesses are wrong: output stays correct, but drafting only slows the target down.

On the RTX 5080, the six feed-forward layers at four draft slots take 136 µs, against 292 µs for
DFlash's 4-bit tables (weights in cache). In serving, BitDraft spent 0.92 ms drafting per round
against 1.19 ms for DFlash with the same shortlist (development state, 120-request panel). The
drafter is a small part of each round; the target's verification dominates. That is why the
end-to-end lead is a few percent. The kernel source is `ggml/src/ggml-cuda/w1a1.cu` in the
[runtime](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10).

## Quick start

You need Linux, CUDA 13 (tested: 13.1), an NVIDIA GPU with compute capability 8.0 or newer
(RTX 30 series, A100 or later; tested: RTX 5080) and the BitDraft runtime, a llama.cpp fork.
Stock llama.cpp cannot load the drafter.

1. Build the runtime. It is upstream llama.cpp
   [`792fcf4e7`](https://github.com/ggml-org/llama.cpp/commit/792fcf4e7501972b595d3aeeb85153f9926f6aef)
   plus [one commit](https://github.com/philippesic/llama.cpp/commits/bitdraft-runtime-v10)
   with BitDraft's changes, and the build took 2.5 minutes here:

   ```sh
   git clone --depth 1 --branch bitdraft-runtime-v10 https://github.com/philippesic/llama.cpp bitdraft-runtime
   cmake -S bitdraft-runtime -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
     -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
     -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
     -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16'
   cmake --build build --target llama-server llama-cli
   ```

   Set `CMAKE_CUDA_ARCHITECTURES` for your GPU; only `120a` is tested. The same source is on
   Hugging Face as `runtime/bitdraft-runtime-v10-source.tar.gz`.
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
   uses for one token at a time, so greedy output is byte-identical to the target alone, at
   3–7% of speed. Without it, long responses often differ from the target alone after a
   near-tie token (29 of 40 in a check); the setting changes the target's own text just as
   often, so neither is more correct. `-np 1` serves one request at a time, as measured.

   With Unsloth's current Q4_K_M, W1_M was 1.029× DFlash on 40 general prompts, against
   1.035× with the measured target on the same prompts, and outputs stayed byte-identical.

## This repository

The repository holds the full pipeline: training data capture, drafter training, GGUF export,
the benchmark harness that produced every number above, and the evidence for each result.
The runtime changes live in the [llama.cpp fork](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10).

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

## Status and remaining work

BitDraft is a research project. The release is measured on one GPU model (RTX 5080), one target
(Qwen3.5-4B Q4_K_M) and one request at a time. Not yet measured or done:

- other GPUs (the kernel needs compute capability 8.0+; older GPUs should fall back to a
  working kernel instead of drafting badly), and concurrent serving;
- the NVFP4 target beyond general requests (1.061× there, outputs exact);
- DFlash with the shortlist on tool calls and agentic replay, which would separate the
  shortlist's share of those leads;
- other targets: each target needs its own drafter;
- one-bit attention and vocabulary tables, which the drafter still keeps at 4 bits;
- merging the runtime changes into upstream llama.cpp.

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
