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
weights**. It is 279 MB, against the released DFlash drafter's 381 MB. On a frozen public
benchmark it generates **1.058× faster than the released DFlash drafter** on general requests,
and faster in every tested scenario. Against llama.cpp's standard 1-bit quantization of the same
DFlash drafter (`IQ1_S`) it is **1.201×** faster on general requests, and 1.14–1.45× across all
scenarios. Against a 4-bit DFlash drafter fine-tuned on the same data, it is **1.061×**.

In speculative decoding, a small draft model guesses the next few tokens and the target model
checks them all in one pass. The target checks every drafted token, so output does not change,
only speed. Greedy output is identical to the target alone, and sampled output follows the
target's own distribution.

> **Needs the BitDraft runtime.** This file does not load in stock llama.cpp, Ollama, LM Studio
> or other GGUF apps, and it is not a standalone language model: it only drafts for
> Qwen3.5-4B. See [Use](#use).

## Model

- **Architecture:** W1_M, a DFlash-style block drafter. The name stands for one-bit (W1)
  feed-forward weights with the rest at mixed (M) higher precision.
  - Feed-forward weights are one-bit (sign plus per-row scale).
  - Gate and up inputs are 4-bit, and down-projection inputs 8-bit.
  - The output head is Q4_K, restricted to a 65,536-token vocabulary shortlist; requested
    tokens are added at request time.
  - Attention and the other parts keep higher precision.
- **Origin:** converted from the released DFlash drafter
  ([z-lab/Qwen3.5-4B-DFlash](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash), Apache-2.0), then
  trained for 825,000 updates on 100,000 licence-audited prompts. Every training response was
  written by the target itself ([data card](DATA_CARD.md)). It was not trained from scratch.
- **File:** `Qwen3.5-4B-BitDraft-W1_M.gguf`, 279.4 MB, SHA256
  `5d1f4e76c35db1643ad6b85d1f0a257b9e50af11f2de81aa550c5a5b5cad84f4`.
- **Target:** Qwen3.5-4B Q4_K_M GGUF
  ([Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), Apache-2.0). Measured with an
  earlier Unsloth build, SHA256
  `3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630`, that is no longer
  published. Any Q4_K_M build of the same model keeps outputs exact; speed with other builds is
  not measured.

## Use

The file needs the BitDraft llama.cpp runtime (runtime v10): upstream llama.cpp (MIT) at
[`792fcf4e7`](https://github.com/ggml-org/llama.cpp/commit/792fcf4e7501972b595d3aeeb85153f9926f6aef)
plus one commit with BitDraft's DFlash, W1_M kernel and vocabulary-shortlist changes. It is on
GitHub as the
[`bitdraft-runtime-v10`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10)
branch, and the identical source tree is in this repository's `runtime/` folder. Build it for
CUDA (tested: CUDA 13.1, `sm_120a`, RTX 5080) as described in
[`runtime/README.md`](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/runtime/README.md), with a Qwen3.5-4B Q4_K_M target such as
[Unsloth's](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf),
then run:

```sh
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -md Qwen3.5-4B-BitDraft-W1_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -ngl 99 -ngld 99 -c 32768 -fa on --jinja
```

Depth 3 (`--spec-draft-n-max 3`) is this drafter's measured best on the RTX 5080. The gate also
used `-np 1 --cache-ram 0`, exact decode consistency (`GGML_CUDA_DECODE_CONSISTENT=32`) and
F16 KV caches.

## Results: frozen release gate

The gate was frozen before training and run once on the finalists (RTX 5080, batch one, context
32,768, prompt cache off). Every arm ran at its own calibrated depth, which was 3 for all of
them. Speed is generated tokens over summed request seconds, relative to the comparator, with
paired bootstrap 95% intervals.

| Scenario | Prompts | vs released DFlash | vs 4-bit fine-tuned control |
| --- | ---: | --- | --- |
| **General** (SPEED-Bench qualitative, primary) | 880 | **1.058 (1.055–1.061)** | **1.061 (1.059–1.062)** |
| Thinking on (math, reasoning, coding, STEM) | 320 | 1.080 (1.077–1.082) | 1.072 (1.070–1.073) |
| Sampled (T 0.7, top-p 0.9, 3 seeds) | 242 | 1.042 (1.039–1.045) | 1.043 (1.041–1.044) |
| Long input (SPEED-Bench 8K/16K) | 180 | 1.021 (1.017–1.026) | 1.031 (1.028–1.034) |
| Agentic replay (SWE-rebench, 60 repositories) | 60 | 1.083 (1.075–1.091) | 1.011 (1.006–1.017) |
| Tool calls (BFCL, native template) | 120 | 1.271 (1.241–1.303) | 1.047 (1.043–1.051) |
| Held-out ReAct tool convention (not in training) | 120 | 1.068 (1.052–1.079) | 1.053 (1.048–1.058) |

- **Against the main model alone:** the drafter gives 1.50× by depth calibration on DEV
  prompts; the released DFlash drafter gives 1.47×.
- **Session drift:** the released drafter timed against itself gave 0.9996 (0.9991–1.0001).
- **Acceptance:**
  - On the SPEED-Bench scenarios this drafter accepts 3–5 points fewer drafts than the
    released one, but each draft costs less, so it is faster overall.
  - On agentic replay and tool calls it accepts 23–25 points more.
- **By category:** general speed ranges from 1.041× (writing) to 1.133× (multilingual) against
  the released drafter.

### Against standard 1-bit quantization

The released DFlash drafter, quantized by llama.cpp to `IQ1_S` (145 MB) with an importance
matrix from real activations on training data (the `fc` input layer, whose raw inputs were not
kept, used uniform importance), served at its calibrated depth of 3. Same frozen gate and
session:

| Scenario | This drafter / `IQ1_S` | `IQ1_S` / target only | Drafts accepted (this / `IQ1_S`) |
| --- | --- | --- | --- |
| General | **1.201 (1.197–1.205)** | 1.383 | 52.1% / 47.0% |
| Thinking on | **1.206 (1.202–1.209)** | 1.652 | 70.1% / 63.6% |
| Sampled | **1.138 (1.135–1.141)** | 1.237 | 46.8% / 42.9% |
| Long input | **1.159 (1.147–1.170)** | 1.152 | 49.5% / 38.2% |
| Agentic replay | **1.164 (1.154–1.176)** | 1.028 | 76.3% / 34.7% |
| Tool calls | **1.448 (1.402–1.495)** | 1.359 | 87.1% / 50.2% |
| Held-out ReAct | **1.172 (1.155–1.185)** | 1.603 | 67.8% / 63.2% |

Without real activation statistics, `IQ1_S` was slower than the target alone; plain 1-bit
(`Q1_0`, 100 MB) and ternary (`TQ1_0`) quantizations of DFlash were slower still (DEV screen).

**Size against `IQ1_S`.** This file is about twice the size of the `IQ1_S` file, but its
one-bit layers are smaller. The difference is in the parts this drafter keeps at higher
precision and in its own vocabulary head:

| Part | This drafter (279 MB) | DFlash `IQ1_S` (145 MB) |
| --- | --- | --- |
| Feed-forward layers | **54 MB** (one bit plus row scales) | 83 MB (`IQ1_S`) |
| Attention | 90 MB (Q4_K, Q6_K) | 40 MB (`IQ1_S`, `IQ2_XXS`, Q4_K) |
| Input fusion layer (`fc`) | 30 MB (Q4_K) | 10 MB (`IQ1_S`) |
| Vocabulary head | 94 MB (65,536-token shortlist, Q4_K) | none (uses the target's head) |
| Tokenizer and metadata | 11 MB | 11 MB |

### Where the lead comes from (general scenario, same session)

| Arm | Tokens/s | Drafts accepted | Speed vs released DFlash |
| --- | ---: | ---: | --- |
| Target only | 205.7 | — | 0.64 |
| Released DFlash | 322.1 | 57.2% | 1.000 |
| Released DFlash + the same shortlist | 338.0 | 57.1% | 1.049 (1.049–1.050) |
| Target's built-in draft head (depth 3) | 305.0 | 60.5% | 0.947 (0.943–0.951) |
| **This drafter** | **341.0** | 52.1% | **1.058 (1.056–1.062)** |

- **Against DFlash with the same shortlist:** this drafter is 1.009× (1.006–1.012). It
  accepts fewer drafts on these prompts, and each draft costs less.
- **Not yet measured:** on tool calls and agentic replay, DFlash with a shortlist has not been
  measured.
- **NVFP4 target, general scenario:** 1.061× (1.058–1.065) against the released DFlash
  drafter. Outputs are exact.

### Serving (RTX 5080, one slot, 20 general requests)

| | Start-up (cold cache) | GPU memory | Time to first token | Time per token |
| --- | ---: | ---: | ---: | ---: |
| Target only | 1.27 s | 4,214 MiB | 26.6 ms | 4.8 ms |
| Released DFlash | 1.51 s | 6,000 MiB | 28.0 ms | 2.46 ms |
| This drafter | 1.51 s | 5,936 MiB | 28.0 ms | 2.37 ms |

**Comparators**

- Target only.
- The released DFlash Q4_K_M drafter as published
  ([Anbeeld/Qwen3.5-4B-DFlash-GGUF](https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF),
  SHA256 `83586a63…`).
- A 4-bit control: DFlash's architecture, the same start, the same training data and update
  count, and the same shortlist.

**What the comparisons show**

- The lead over the control is what the one-bit format adds.
- The lead over the released drafter also includes the shortlist and the new training data.
  The released drafter was run as published, without a shortlist. The table above separates
  the shortlist's share on general requests.
- The control had not fully plateaued by its rule at 825,000 updates.

## Limitations

- Measured on one GPU model (RTX 5080), one target (Qwen3.5-4B Q4_K_M) and batch-one requests.
  The NVFP4 target was measured on general requests only. Concurrent serving and other GPUs are
  not measured.
- The large tool-call gain (1.27×) comes mostly from fine-tuning on the target's native
  tool-call format: the same-data 4-bit control reaches 1.21×. On a tool-call format absent from
  training, this drafter accepts fewer drafts than the released one, and is faster only through
  cheaper drafting. Other targets need
  their own drafter.
- The runtime is a fork; drafting needs its DFlash path and the shortlist support.
- The vocabulary shortlist covers 98.85% of the target's training-time token choices. Tokens
  outside it can still be emitted by the target; they just cannot be drafted unless they
  appear in the request.
- Output quality is the target's. The drafter changes speed only.

## Reproducing

A fresh clone with the runtime built from `runtime/` (stock CUDA 13.1) and the measured target reproduced the gate's 120
tool-call outputs byte for byte, at the same speed. The training recipe, benchmark harness, gate definition (`release-gate-v1.json`, SHA256
`92eb558c…`) and the evidence for every number above are in the
[BitDraft repository](https://github.com/philippesic/BitDraft) (`results/release-retrain/`). The
benchmark prompts come from their public sources and are not redistributed. SPEED-Bench's
licence allows evaluation and publishing results, but not redistribution.

## Licence

Apache-2.0, as for the DFlash drafter it was converted from and the Qwen3.5-4B target. Training
data attributions are in the [data card](DATA_CARD.md) and `NOTICE`.
