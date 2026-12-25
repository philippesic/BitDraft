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

# BitDraft W1_M WSP for Qwen3.5-4B

**BitDraft W1_M with weight-space programming (WSP)** drafts tokens for Qwen3.5-4B.
The target verifies each draft and can still emit any token. WSP cuts the drafter from
**279 MB to 166 MB** (40.6% smaller) while keeping the original one-bit feed-forward layers.
On an RTX 5080 it generated **343 tokens/s** on general prompts, **1.586×** the target alone.

Choose **WSP** for the smaller file or **original W1_M** for speed. WSP gave up 4.7% of
W1_M’s general throughput and 1.6 percentage points of draft acceptance.

## Results

Each cell shows **speed vs released DFlash** and draft acceptance in parentheses.
We measured generated tokens per second over full requests on one RTX 5080.
All six configurations used the same Qwen3.5-4B Q4_K_M target, v13 runtime, 32K context
and consistency setting of 32. Each drafter proposed up to three tokens at a time.

| Drafter | File | General (880) | Thinking on (320) | Sampled (242 × 3) | Long input (180) | Agentic replay (60) | Tool calls (120) | Unseen tool format (120) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| Released DFlash Q4_K_M | 381 MB | 1.000× (57.0%) | 1.000× (73.6%) | 1.000× (51.8%) | 1.000× (53.4%) | 1.000× (52.0%) | 1.000× (63.9%) | 1.000× (72.0%) |
| Target only | — | 0.635× | 0.540× | 0.740× | 0.795× | 0.934× | 0.644× | 0.565× |
| DFlash `IQ1_S` | 145 MB | 0.881× (46.8%) | 0.894× (63.2%) | 0.918× (43.0%) | 0.887× (38.3%) | 0.941× (35.3%) | 0.881× (50.5%) | 0.908× (62.9%) |
| 4-bit control | 381 MB | 0.998× (51.8%) | 1.011× (68.9%) | 1.001× (47.1%) | 0.999× (49.1%) | 1.063× (75.4%) | 1.233× (89.4%) | 1.014× (68.0%) |
| BitDraft W1_M | 279 MB | 1.057× (51.8%) | 1.081× (69.7%) | 1.041× (46.9%) | 1.028× (49.6%) | 1.074× (76.9%) | 1.288× (89.9%) | 1.071× (68.0%) |
| **BitDraft W1_M WSP** | 166 MB | 1.007× (50.2%) | 1.036× (68.4%) | 1.007× (45.6%) | 0.986× (47.2%) | 1.058× (75.0%) | 1.238× (87.7%) | 1.027× (66.6%) |

All five drafters matched target text on all 1,680 single-request greedy cases.
Sampling used three seeds per prompt and the native verifier.
The 4-bit control shares the original W1_M training budget and vocabulary.
WSP also changes the vocabulary and adds 80 training steps, so the comparison measures
the whole model update. The [measurement record](https://github.com/philippesic/BitDraft/blob/main/results/wsp-release/result.md)
includes uncertainty intervals and how we rebuilt the 1,922-prompt workload.

### Batch size

Aggregate tokens/s on 64 mixed requests capped at 128 tokens, averaged over two orders.
This test used default CUDA dispatch and shared KV storage. Its rates are specific to this workload.

| Concurrent requests | Target only | 4-bit control | W1_M | W1_M WSP | WSP vs target |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 196.3 | 309.3 | 320.7 | 304.2 | 1.549× |
| 2 | 328.6 | 416.7 | 430.7 | 408.4 | 1.243× |
| 4 | 475.3 | 517.6 | 530.8 | 496.9 | 1.045× |
| 6 | 563.8 | 564.7 | 575.9 | 545.4 | 0.967× |
| 8 | 643.2 | 583.5 | 588.2 | 558.6 | 0.868× |
| 12 | 702.1 | 586.5 | 579.8 | 553.0 | 0.788× |

WSP beat the target alone through four concurrent requests and fell behind at six.
Concurrent greedy text can differ from the target alone even with consistency enabled.

### Specialized drafters

In an earlier study, domain-trained W1_M delivered **1.091×** decode speed on llama.cpp
code, **1.082×** on coding assistant turns and **0.990×** on documents against equally
specialized 4-bit controls. [Study details](https://github.com/philippesic/BitDraft/blob/main/release/SUPPLEMENT.md) cover the original
model. We have no specialized WSP measurements.

## Model architecture

W1_M reads eight layers of target features and drafts a block in one pass through
six transformer layers. WSP spends more bits on the projections and channels that
need them. It stores small corrections alongside the packed weights.

| Component | Original W1_M | W1_M WSP |
| --- | --- | --- |
| Feed-forward | One sign bit per weight with row scale and offset | Unchanged |
| Activations | 4-bit gate and up, 8-bit down | Unchanged |
| Attention | Q4_K and Q6_K | 2–4 bits with selected FP16 corrections |
| Target feature fusion | Q4_K | 1–4 bits by target layer with FP16 corrections |
| Tied vocabulary | 65,536 Q4_K rows | 24,576 Q4_K rows |

Original W1_M trained for 825,000 updates on 100,000 target-written responses.
For WSP we froze the one-bit layers and trained the compressed model to match W1_M’s
hidden states. The [data card](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/DATA_CARD.md) describes the training subset.
See the [model guide](https://github.com/philippesic/BitDraft/blob/main/docs/model.md) and [reference decoder](https://github.com/philippesic/BitDraft/blob/main/release/wsp/README.md)
for the format and weight checks.

## Quick start

Use the BitDraft llama.cpp fork on Linux with full CUDA offload to one GPU.
We tested CUDA 13.1 on an RTX 5080. Stock llama.cpp cannot read this packed model.

1. Build [runtime v13](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v13).

   ```sh
   git clone --depth 1 --branch bitdraft-runtime-v13 https://github.com/philippesic/llama.cpp bitdraft-runtime
   cmake -S bitdraft-runtime -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
     -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
     -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
     -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16'
   cmake --build build --target llama-server llama-cli
   ```

2. Download [W1_M WSP](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/resolve/main/Qwen3.5-4B-BitDraft-W1_M-WSP.gguf)
   and the [measured target](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf).
3. Start the OpenAI-compatible server.

   ```sh
   GGML_CUDA_DECODE_CONSISTENT=32 build/bin/llama-server \
     -m Qwen3.5-4B-Q4_K_M.gguf -md Qwen3.5-4B-BitDraft-W1_M-WSP.gguf \
     --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
     -np 1 -ngl 99 -ngld 99 -c 32768 -fa on --jinja
   ```

   Look for `WSP CUDA packed projections launched` after a request. For the original
   model, change the draft filename to `Qwen3.5-4B-BitDraft-W1_M.gguf`.
   Use temperature zero for the greedy comparison. To run the target alone, keep
   the environment setting and remove `-md` and all `--spec-*` options.

## Files and license

[Source and measurements](https://github.com/philippesic/BitDraft) ·
[Runtime](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/runtime/README.md) · [4-bit control](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/control/README.md) · [Checksums](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/SHA256SUMS)

Apache-2.0. See the [data card](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/DATA_CARD.md) and [NOTICE](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/blob/main/NOTICE) for attributions.
