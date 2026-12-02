# BitDraft

![BitDraft](assets/bitdraft.svg)

**A one-bit speculative-decoding drafter that makes Qwen3.5-4B generate faster than the released
DFlash drafter, at 279 MB instead of 381 MB.**

[Model on Hugging Face](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF) ·
[Runtime](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10) ·
[Results](results/release-retrain/result.md) · [Findings](FINDINGS.md) · Apache-2.0

In speculative decoding, a small draft model guesses the next few tokens and the large target
model checks them all in one pass. Output stays exactly what the target alone would produce;
only speed changes. BitDraft asks whether the drafter can be cut to **one bit per feed-forward
weight**, which makes each guess much cheaper, and still guess well enough to win.

## Results

On a public benchmark frozen before training (1,922 prompts from SPEED-Bench, SWE-rebench and
BFCL; RTX 5080, Qwen3.5-4B Q4_K_M, one request at a time), the release drafter is faster in
every scenario. The table gives BitDraft's speed (generated tokens per second) divided by each
comparator's, measured in the same session, with 95% confidence intervals:

| Scenario | Prompts | vs DFlash Q4_K_M (381 MB) | vs DFlash `IQ1_S` (145 MB) |
| --- | ---: | --- | --- |
| General requests | 880 | **1.058× (1.055–1.061)** | **1.201× (1.197–1.205)** |
| Thinking on | 320 | **1.080× (1.077–1.082)** | **1.206× (1.202–1.209)** |
| Sampled (temperature 0.7) | 242 × 3 | **1.042× (1.039–1.045)** | **1.138× (1.135–1.141)** |
| Long inputs (8K–16K) | 180 | **1.021× (1.017–1.026)** | **1.159× (1.147–1.170)** |
| Agentic coding replay | 60 | **1.083× (1.075–1.091)** | **1.164× (1.154–1.176)** |
| Tool calls, native format | 120 | **1.271× (1.241–1.303)** | **1.448× (1.402–1.495)** |
| Tool calls, format not in training | 120 | **1.068× (1.052–1.079)** | **1.172× (1.155–1.185)** |

- **DFlash Q4_K_M:** the released drafter as published. The target alone runs at 0.64× of it on
  general requests.
- **DFlash `IQ1_S`:** llama.cpp's standard 1-bit format applied to the released DFlash weights,
  with an importance matrix from real training-data activations, at its own calibrated draft
  depth. It is 1.38× faster than the target alone on general requests, but well behind
  BitDraft. Plain 1-bit (`Q1_0`) and ternary (`TQ1_0`) versions were slower than no drafter at
  all.
- **Against a 4-bit control:** BitDraft is 1.06× faster on general requests than a 4-bit
  DFlash drafter fine-tuned on exactly the same data for the same number of updates.
- **Tool-call formats:** most of the native tool-call gain comes from training on the target's
  own tool-call format. On a ReAct-style format that was kept out of training, the lead shrinks
  to 1.07×.
- **Size:** BitDraft's one-bit feed-forward layers take 54 MB, against 83 MB for the same layers
  in `IQ1_S`. The whole file is larger (279 MB against 145 MB) because attention stays 4-bit and
  the file carries its own 94 MB shortlist vocabulary head.
- **Correctness:** every greedy output matched the target alone, byte for byte.

The [result page](results/release-retrain/result.md) has the full tables, per-category numbers,
the NVFP4 target, serving latency and memory, and every limitation.

## Quick start

You need Linux, an NVIDIA GPU with CUDA 13 (tested: RTX 5080, CUDA 13.1) and the BitDraft
runtime, a llama.cpp fork. Stock llama.cpp cannot load the drafter.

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
   no longer published; any Q4_K_M build keeps outputs exact, but its speed is not measured.
3. Serve. This starts the usual OpenAI-compatible API on port 8080:

   ```sh
   build/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf -md Qwen3.5-4B-BitDraft-W1_M.gguf \
     --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
     -ngl 99 -ngld 99 -c 32768 -fa on --jinja
   ```

## How it works

- **Architecture.** W1_M is a DFlash-style block drafter. The name stands for one-bit (W1)
  feed-forward weights with the rest at mixed (M) higher precision.
  - Its feed-forward weights are one bit (a sign plus a per-row scale).
  - The inputs to those layers are rounded to 4 and 8 bits.
  - Attention and the output head keep higher precision.
  - Custom CUDA kernels in the runtime run the one-bit layers directly.
- **Training.** The drafter starts from the released DFlash weights and trains through the
  rounding: 825,000 updates on 100,000 licence-audited prompts. The target itself wrote every
  training response ([data card](release/DATA_CARD.md)).
- **Vocabulary shortlist.** The drafter scores only the 65,536 tokens that cover 98.85% of the
  target's choices, plus tokens from the request. This is part of why the file is smaller.

The [model description](docs/model.md) covers the details.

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
release gate's 120 tool-call outputs byte for byte. The benchmark prompts come from their public sources and are not
redistributed. Retraining needs the captured training data (about 100,000 target-written
responses and their features), which is not published; the [data card](release/DATA_CARD.md)
lists its sources and selection.

The `results/` folder keeps the project's full research record, including negative results
and older development states. Some older records still use the drafter's earlier name, HE4.

## Status and limitations

BitDraft is a research project.

- **Measured scope.** The release is measured on one GPU model (RTX 5080), one target
  (Qwen3.5-4B Q4_K_M; NVFP4 on general requests) and one request at a time.
- **Not measured.** Other GPUs, concurrent serving and other targets. Each target needs its own
  drafter.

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
