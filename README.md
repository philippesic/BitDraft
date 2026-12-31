<div align="center">

<img src="assets/bitdraft.svg" width="88" alt="BitDraft logo">

# BitDraft

**One-bit speculative-decoding drafters for llama.cpp**

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Qwen3.5--4B--BitDraft--W1__M-ffcc4d)](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF)
[![Runtime](https://img.shields.io/badge/runtime-llama.cpp%20fork-3a7bd5)](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v13)
[![Release](https://img.shields.io/github/v/tag/philippesic/BitDraft?label=release&color=65b78c)](https://github.com/philippesic/BitDraft/tree/main)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE.txt)

[Results](#results) · [Architecture](#model-architecture) · [Kernel](#the-one-bit-kernel) · [Quick start](#quick-start) · [Repository](#this-repository)

</div>

**Active development** · [Glimmer 1.5 30B](docs/glimmer.md) is the 1.3 research target.
Run `.venv/bin/python -m bitdraft glimmer --help` for data, QAT, export, replay and runtime commands.
The released Qwen3.5-4B models below remain supported.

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
the whole model update. The [measurement record](results/wsp-release/result.md)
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
specialized 4-bit controls. [Study details](release/SUPPLEMENT.md) cover the original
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
hidden states. The [data card](release/DATA_CARD.md) describes the training subset.
See the [model guide](docs/model.md) and [reference decoder](release/wsp/README.md)
for the format and weight checks.

## The one-bit kernel

The runtime runs the one-bit layers directly, without expanding weights to a wider format in
memory:

1. Each feed-forward input is rounded per token to signed integer codes and a scale.
2. The kernel reads the packed sign bits (32 weights per word), expands them to ±1 bytes in
   registers, and multiplies them against the integer codes on INT8 tensor cores
   (`mma.sync` m16n8k32). Sums are exact 32-bit integers, and the weights are read once for all
   draft slots.
3. A final step applies the row scale, the input scale and the row offset.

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

## This repository

The repository holds the full pipeline: training data capture, drafter training, GGUF export,
the benchmark harness, and the evidence for each result.
The runtime changes live in the [llama.cpp fork](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v13).

| Task | Guide |
| --- | --- |
| Set up the single Python environment (Linux x86-64, Python 3.11, uv) | [Training & Setup](docs/training.md#setup) |
| Prepare prompt banks, generate answers, replay and fuse features | [Training & Data](docs/training.md#data-pipeline) |
| Train a drafter, calibrate, build shortlists or run WSP | [Model](docs/model.md) · [Training](docs/training.md) |
| Benchmark drafters for acceptance, speed, release gate and tool workflows | [Evaluation](docs/evaluation.md) |
| Understand the unified `bitdraft/` layout | [Architecture](docs/architecture.md) |
| Run local checks and tests | [Checks](docs/checks.md) |

Model weights, compiled runtimes and datasets are not stored in Git. They live under the ignored
`artifacts/` folder. Measured results and their limits are in
[FINDINGS](FINDINGS.md) and [Evaluation](docs/evaluation.md).

Training captures and evaluation prompts are not redistributed. Earlier results in
`results/` use their own targets and runtime versions.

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
