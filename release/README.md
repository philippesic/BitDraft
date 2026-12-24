---
license: apache-2.0
base_model: z-lab/Qwen3.5-4B-DFlash
base_model_relation: finetune
pipeline_tag: text-generation
datasets:
- nvidia/Nemotron-Post-Training-Dataset-v2
- allenai/WildChat-4.8M
- bigcode/self-oss-instruct-sc2-exec-filter-50k
- nebius/SWE-rebench-openhands-trajectories
- allenai/qasper
- OpenAssistant/oasst2
- CohereLabs/aya_dataset
- Team-ACE/ToolACE
- glaiveai/glaive-function-calling-v2
- NousResearch/hermes-function-calling-v1
- emozilla/pg19
- microsoft/orca-math-word-problems-200k
- openai/gsm8k
- ccdv/govreport-summarization
tags:
- speculative-decoding
- draft-model
- dflash
- gguf
- llama.cpp
- one-bit
- w1_m
- qwen3.5
---

# BitDraft W1_M drafter for Qwen3.5-4B (Q4_K_M)

A speculative-decoding draft model for **Qwen3.5-4B Q4_K_M** with **one-bit feed-forward
weights** (279 MB, against the released DFlash Q4_K_M drafter's 381 MB). On a frozen 1,922-prompt
public benchmark, it matches the acceptance of a same-data 4-bit (Q4_K_M) DFlash control within
about one point across all seven scenarios while running **1.061× faster** on general requests
(1.011–1.072× across all scenarios, with 2.1× faster feed-forward kernels on INT8 tensor cores).
Against llama.cpp's standard 1-bit quantization (`IQ1_S` with a real importance matrix) of the
same DFlash drafter it is **1.201×** faster on general requests (1.14–1.45× across all scenarios),
and against the released DFlash drafter it is **1.058×** faster on general requests (**1.271×** on
native tool calls) and faster in every tested scenario.

The target checks every drafted token, so the drafter changes only speed: with the setting in
[Use](#use), greedy output is identical to the target alone, and sampled output follows the
target's own distribution.

> **Needs the BitDraft runtime.** This file does not load in stock llama.cpp, Ollama, LM Studio
> or other GGUF apps, and it is not a standalone language model: it only drafts for
> Qwen3.5-4B. See [Use](#use).

## Model

- **Architecture:** W1_M, a DFlash-style block drafter with one-bit (W1) feed-forward weights
  and mixed (M) higher precision elsewhere: 1.03 bits per weight in the feed-forward layers,
  including scales, and 2.7 bits per weight across the whole file (2.2 without the vocabulary
  head).
  - Feed-forward weights are a sign plus a learned scale and offset per row. Gate and up inputs
    are rounded to 4 bits, and down-projection inputs to 8 bits.
  - Attention and the input fusion layer are Q4_K, with some value projections in Q6_K.
  - The vocabulary table is Q4_K and restricted to a 65,536-token shortlist; tokens from the
    request are added at request time.
- **Origin:** converted from the released DFlash drafter
  ([z-lab/Qwen3.5-4B-DFlash](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash), Apache-2.0), then
  trained for 825,000 updates on 100,000 licence-audited prompts. Every training response was
  written by the target itself ([data card](DATA_CARD.md)). It was not trained from scratch.
- **File:** `Qwen3.5-4B-BitDraft-W1_M.gguf`, 279.4 MB, SHA256
  `5d1f4e76c35db1643ad6b85d1f0a257b9e50af11f2de81aa550c5a5b5cad84f4`. Its internal GGUF name
  reads `Qwen3.5 4B DFlash`, inherited from the DFlash conversion; it was kept so the file stays
  byte-identical to the one measured.
- **Target:** Qwen3.5-4B Q4_K_M GGUF
  ([Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), Apache-2.0). Measured with an
  earlier Unsloth build, SHA256
  `3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630`, that is no longer
  published. With Unsloth's current Q4_K_M (`00fe7986…`) on 40 general prompts, this drafter
  was 1.029× DFlash, against 1.035× with the measured target on the same prompts, and outputs
  stayed byte-identical.

## Use

You need an NVIDIA GPU with compute capability 8.0 or newer (RTX 30 series, A100 or later;
tested on an RTX 5080) for the INT8 tensor-core path; `bitdraft-runtime-v12` (and `v11`) falls back
to DP4A below `sm_80` (earlier `bitdraft-runtime-v10` had no guard on older GPUs).

The file needs the BitDraft llama.cpp runtime (`bitdraft-runtime-v12`, or `v11`/`v10` for
reproducing earlier studies): upstream llama.cpp (MIT) at
[`792fcf4e7`](https://github.com/ggml-org/llama.cpp/commit/792fcf4e7501972b595d3aeeb85153f9926f6aef)
plus one commit with BitDraft's DFlash, W1_M kernel, vocabulary-shortlist, multi-slot concurrent
serving, and `v12` exact consistency-mode speedups. It is on GitHub as the
[`bitdraft-runtime-v12`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v12)
branch, and the identical source tree is in this repository's `runtime/` folder alongside the
archived `v11` and `v10` source tarballs. Build it for CUDA (tested: CUDA 13.1, `sm_120a`, RTX 5080) as
described in
[`runtime/README.md`](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/runtime/README.md),
with a Qwen3.5-4B Q4_K_M target such as
[Unsloth's](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf),
then run:

Batch-1 exact greedy serving (byte-identical to target alone):

```sh
GGML_CUDA_DECODE_CONSISTENT=32 llama-server -m Qwen3.5-4B-Q4_K_M.gguf -md Qwen3.5-4B-BitDraft-W1_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -np 1 -kvu -ngl 99 -ngld 99 -c 32768 -fa on --jinja
```

Concurrent serving (`B = 2..6` mixed, or up to `B = 8` for long outputs; default batched CUDA dispatch):

```sh
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -md Qwen3.5-4B-BitDraft-W1_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -np 4 -kvu -ngl 99 -ngld 99 -c 32768 -fa on --jinja
```

- `GGML_CUDA_DECODE_CONSISTENT=32` makes the target check drafts with the same arithmetic it
  uses for one token at a time, so batch-1 greedy output is byte-identical to the target alone. In
  `bitdraft-runtime-v12`, safe non-MatMul fusion, constant `SPLIT_KV=8` FlashAttention, and
  8-column 4-warp MMVQ run automatically under `dc=32`, recovering the consistency tax (+7.5% mixed
  and +22.2% long-context 4K–16K decode vs `v11`; set `GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV=1` for
  single-block `v10`/`v11` tie-break parity). For concurrent serving (`-np > 1`), omit it (or set
  it to `0`).
- `-kvu` (unified KV cache) is required for multi-slot DFlash serving.
- Depth 3 (`--spec-draft-n-max 3`) is this drafter's measured best for `B = 1..6` on the RTX 5080.
  The release-gate benchmark also turned the prompt cache off (`--cache-ram 0`) so no request
  reused another's work.

## Results

The benchmark has 1,922 prompts from SPEED-Bench, SWE-rebench and BFCL, frozen before
training, run on an RTX 5080 (batch one, context 32,768, prompt cache off, outputs checked
against the target alone). Each cell is speed relative to the released DFlash Q4_K_M drafter,
with the share of drafted tokens accepted in brackets. Speed is generated tokens over summed
request seconds. Every drafter ran at draft depth 3, which calibration chose for each trained
drafter and for `IQ1_S`; the built-in head was run at depth 3 without calibration. All drafters
ran in the BitDraft runtime, whose DFlash path includes fixes not in stock llama.cpp.

| Drafter | File | General (880) | Thinking on (320) | Sampled (242 × 3) | Long input (180) | Agentic replay (60) | Tool calls (120) | Unseen tool format (120) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| DFlash Q4_K_M (released) | 381 MB | 1.000× (57%) | 1.000× (74%) | 1.000× (52%) | 1.000× (53%) | 1.000× (51%) | 1.000× (64%) | 1.000× (72%) |
| Target only | — | 0.638× | 0.542× | 0.740× | 0.767× | 0.906× | 0.648× | 0.568× |
| DFlash Q4_K_M + shortlist | 381 MB | 1.049× (57%) | — | — | — | — | — | — |
| DFlash `IQ1_S` | 145 MB | 0.881× (47%) | 0.896× (64%) | 0.915× (43%) | 0.881× (38%) | 0.930× (35%) | 0.878× (50%) | 0.911× (63%) |
| Target's built-in draft head | none | 0.947× (60%) | — | — | — | — | — | — |
| 4-bit control (same data) | 381 MB | 0.998× (52%) | 1.008× (69%) | 0.999× (47%) | 0.991× (49%) | 1.071× (74%) | 1.214× (87%) | 1.013× (68%) |
| **BitDraft W1_M** | **279 MB** | **1.058× (52%)** | **1.080× (70%)** | **1.042× (47%)** | **1.021× (49%)** | **1.083× (76%)** | **1.271× (87%)** | **1.068× (68%)** |

Scenarios: General is SPEED-Bench's qualitative set; Thinking on covers maths, reasoning,
coding and STEM with thinking enabled; Sampled uses temperature 0.7 and top-p 0.9 with three
seeds; Long input is SPEED-Bench's 8K–16K inputs; Agentic replay replays SWE-rebench coding
sessions from 60 repositories; Tool calls is BFCL in the target's native template; Unseen tool
format is a ReAct-style convention kept out of training.

<details>
<summary>Paired speed ratios with 95% intervals</summary>

Ratios of BitDraft W1_M's speed to each comparator's in the same session, with paired
bootstrap 95% intervals over source groups:

| Scenario | vs DFlash Q4_K_M | vs 4-bit control | vs DFlash `IQ1_S` |
| --- | --- | --- | --- |
| General | **1.058 (1.055–1.061)** | **1.061 (1.059–1.062)** | **1.201 (1.197–1.205)** |
| Thinking on | 1.080 (1.077–1.082) | 1.072 (1.070–1.073) | 1.206 (1.202–1.209) |
| Sampled | 1.042 (1.039–1.045) | 1.043 (1.041–1.044) | 1.138 (1.135–1.141) |
| Long input | 1.021 (1.017–1.026) | 1.031 (1.028–1.034) | 1.159 (1.147–1.170) |
| Agentic replay | 1.083 (1.075–1.091) | 1.011 (1.006–1.017) | 1.164 (1.154–1.176) |
| Tool calls | 1.271 (1.241–1.303) | 1.047 (1.043–1.051) | 1.448 (1.402–1.495) |
| Unseen tool format | 1.068 (1.052–1.079) | 1.053 (1.048–1.058) | 1.172 (1.155–1.185) |

</details>

### Notes

- **Sessions.** Target only, DFlash, the 4-bit control and BitDraft ran together on all seven
  scenarios. The shortlist and built-in head ran with DFlash on general requests in a second
  session. `IQ1_S` ran with the target and BitDraft in a third, so its row is placed through
  BitDraft, whose speed over the target matched across sessions within 0.3%; placing it through
  the target gives the same values. DFlash timed against itself gave 0.9996 (0.9991–1.0001).
- **Fewer accepted drafts, more speed.** On the SPEED-Bench scenarios BitDraft accepts 3–5
  points fewer drafts than DFlash, but each draft is cheaper to make, so it is faster overall.
  On agentic replay and tool calls, training on the target's own outputs raised acceptance by
  23–25 points.
- **Vocabulary shortlist.** Restricting drafting to the 65,536-token shortlist is a runtime
  feature any DFlash file can use. On general requests it makes DFlash 1.049× faster, and
  BitDraft is 1.009× (1.006–1.012) faster than DFlash with the same shortlist. That comparison
  was not run on the other scenarios.
- **4-bit control.** DFlash's own architecture with the same start, training data, update count
  and shortlist, so BitDraft's lead over it is what the one-bit format adds. The control had not
  fully plateaued by its stopping rule at 825,000 updates. It is published in
  [`control/`](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/tree/main/control)
  with its shortlist, so the comparison can be rerun.
- **`IQ1_S` setup.** llama.cpp quantized the released DFlash BF16 drafter to `IQ1_S` (145 MB)
  with an importance matrix from real activations on training data; the `fc` input layer,
  whose raw inputs were not kept, used uniform importance. Its calibrated depth was 3. Without
  real activation statistics `IQ1_S` was slower than the target alone, and plain 1-bit
  (`Q1_0`, 100 MB) and ternary (`TQ1_0`) DFlash files were slower still (development screen).
- **Size against `IQ1_S`.** BitDraft's one-bit feed-forward layers are smaller (54 MB against
  83 MB). The file is larger because attention stays at Q4_K/Q6_K (90 MB against 40 MB), the
  `fc` layer at Q4_K (30 MB against 10 MB), and it carries its own 94 MB shortlist vocabulary
  head where `IQ1_S` uses the target's. Tokenizer and metadata are 11 MB in both.
- **NVFP4 target.** On general requests with the NVFP4 build of Qwen3.5-4B, BitDraft is 1.061×
  (1.058–1.065) faster than DFlash, with exact outputs. Other scenarios were not run.
- **Serving** (one slot, 20 general requests). GPU memory 5,936 MiB against DFlash's 6,000
  (target alone 4,214); time per generated token 2.37 ms against 2.46 (target alone 4.8);
  time to first token 28.0 ms and cold start-up 1.51 s for both.
- **By category.** On general requests the lead over DFlash ranges from 1.041× (writing) to
  1.133× (multilingual).
- **Comparator files.** DFlash is the released Q4_K_M conversion
  ([Anbeeld/Qwen3.5-4B-DFlash-GGUF](https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF),
  SHA256 `83586a63…`) of
  [z-lab/Qwen3.5-4B-DFlash](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash), run as published.

### Concurrent serving (batch > 1, zero retraining, `bitdraft-runtime-v11`)

Measured on RTX 5080 with Qwen3.5-4B Q4_K_M (`-kvu -fa on -c 32768`, depth 3, default batched
CUDA dispatch `GGML_CUDA_DECODE_CONSISTENT=0`) on 64 mixed-category DEV prompts (128-token cap,
two rotated passes) and 32 decode-heavy DEV prompts (512-token cap), with zero retraining of the
published `W1_M` weights:

| Concurrency `B` | DEV-64 mixed (`128-cap`): Target / DFlash / 4-bit ctl / **W1_M** (tok/s) | `W1_M` vs Target / vs 4-bit | `W1_M` p50 ITL vs Target | DEV-32 decode-heavy (`512-cap`): Target / 4-bit ctl / **W1_M** (tok/s) |
| ---: | --- | --- | --- | --- |
| 1 | 198.2 / 278.5 / 289.2 / **302.3** | **1.53×** / **+4.5%** | **2.6** vs 4.6 ms | 209.8 / 299.1 / **314.5** (**1.50×**, +5.1%) |
| 2 | 331.3 / 385.8 / 394.3 / **416.2** | **1.26×** / **+5.6%** | **3.8** vs 5.2 ms | 370.1 / 438.3 / **464.7** (**1.26×**, **+6.0%**) |
| 4 | 460.4 / 498.1 / 507.7 / **524.8** | **1.14×** / **+3.4%** | **6.5** vs 7.3 ms | 528.0 / 594.0 / **613.8** (**1.16×**, +3.3%) |
| 6 | 547.6 / 557.6 / 565.0 / **567.5** | **1.04×** / +0.4% | 9.1 vs 9.2 ms | — |
| 8 | **620.5** / 580.9 / 572.8 / 583.5 | 0.94× / +1.9% | 11.9 vs **9.9** ms | 737.9 / 743.0 / **763.6** (**1.035×**, +2.8%) |
| 12 | **677.7** / 577.4 / 577.5 / 568.1 | 0.84× / −1.6% | 16.8 vs **13.6** ms | **812.9** / 769.3 / 775.5 (0.954×, +0.8%) |

- **Crossover:** Speculative decoding beats target-only continuous batching through `B = 6` on
  short mixed prompts (`B* ≈ 6.7`) and through `B = 8` on decode-heavy 512-cap prompts
  (`B* ≈ 9.7`), after which target-only wins on both aggregate tok/s and ITL. Under
  `GGML_CUDA_DECODE_CONSISTENT=32`, the crossover drops to `B* ≈ 2.6`.
- **Kernel scaling (18 FFN projections, CPU byte-exact):** 8-slot tiled `recovered_imma` beats
  `Q4_K` (`dc=0` MMVQ→MMQ) at `n = 4` (**2.27×**), `n = 8` (**1.93×**), and `n = 16` (**1.24×**),
  before `Q4_K` MMQ overtakes at `n = 32` (**0.76×**) and `n = 64` (**0.54×**). Full study and
  round-time breakdowns are in
  [`results/multislot-scaling/`](https://github.com/philippesic/BitDraft/blob/main/results/multislot-scaling/result.md).

[Supplementary benchmarks](https://github.com/philippesic/BitDraft/blob/main/release/SUPPLEMENT.md) cover repository-specific drafting, coding assistant turns, document processing, Hadamard rotation, exact consistency-mode speedups (`v12`), and Weight-Space Programming compression.

### Optional compact shortlist variants (`variants/`)

For deployments prioritizing a smaller drafter file without custom kernels, two optional
frequency-ranked Q4_K shortlist trims of the unchanged `W1_M` weights live under
[`variants/`](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/tree/main/variants)
(measured on 18 DEV tasks with `bitdraft-runtime-v12`, `dc=32`, `18/18` exact outputs; not rerun on
the 1,922-prompt release gate):

| File | Size (vs 65K) | DEV-18 decode tok/s | DEV-18 acceptance | Exact outputs |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3.5-4B-BitDraft-W1_M.gguf` (65K primary) | 279.4 MB | 347.08 | 42.39% | 18/18 |
| `variants/Qwen3.5-4B-BitDraft-W1_M-shortlist32k.gguf` | **232.1 MB (−47.3 MB)** | 346.15 (−0.3%) | 41.64% | 18/18 |
| `variants/Qwen3.5-4B-BitDraft-W1_M-shortlist24k.gguf` | **220.3 MB (−59.1 MB)** | 345.22 (−0.5%) | 41.31% | 18/18 |

## Limitations

- Measured on one GPU model (RTX 5080) and one primary target (Qwen3.5-4B Q4_K_M); NVFP4 was
  measured on batch-one general requests only. Other GPUs and multi-slot NVFP4 are unmeasured.
- Concurrent speculative decoding stops beating target-only continuous batching past `B ≈ 6.7` on
  mixed 128-cap prompts (`B ≈ 9.7` on 512-cap decode-heavy prompts) under `dc=0`, and past
  `B ≈ 2.6` under `GGML_CUDA_DECODE_CONSISTENT=32`. Disable drafting at high concurrency.
- The large tool-call gain (1.27×) comes mostly from fine-tuning on the target's native
  tool-call format: the same-data 4-bit control reaches 1.21×. On a tool-call format absent from
  training, this drafter accepts fewer drafts than the released one, and is faster only through
  cheaper drafting.
- Other targets need their own drafter.
- The runtime is a fork; drafting needs its DFlash path and the shortlist support.
- The vocabulary shortlist covers 98.85% of the target's training-time token choices. Tokens
  outside it can still be emitted by the target; they just cannot be drafted unless they
  appear in the request.
- Output quality is the target's. The drafter changes speed only.

## Reproducing

A fresh clone with the runtime built from `runtime/` (stock CUDA 13.1) and the measured target
reproduced the benchmark's 120 tool-call outputs byte for byte, at the same speed. The training
recipe, benchmark harness, benchmark definition (`release-gate-v1.json`, SHA256 `92eb558c…`)
and the evidence for every number above are in the
[BitDraft repository](https://github.com/philippesic/BitDraft) (`results/release-retrain/`). The
benchmark prompts come from their public sources and are not redistributed. SPEED-Bench's
licence allows evaluation and publishing results, but not redistribution.

## Licence

Apache-2.0. Training data attributions are in the [data card](DATA_CARD.md) and `NOTICE`.
