# BitDraft runtime v10

`bitdraft-runtime-v10-source.tar.gz` holds the exact llama.cpp source tree that served every
release-gate measurement. It is upstream llama.cpp (MIT, `LICENSE` inside) at
[`792fcf4e7`](https://github.com/ggml-org/llama.cpp/commit/792fcf4e7501972b595d3aeeb85153f9926f6aef)
with BitDraft's changes, published with the same content as one reviewable commit on the
[`bitdraft-runtime-v10`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10)
branch and tag of `philippesic/llama.cpp`. The changes: DFlash drafting, the W1_M one-bit
kernels, the vocabulary shortlist (`vocabulary_shortlist_v1`, `vocabulary_shortlist_only_v1`)
and the runtime repairs listed in the BitDraft repository's `benchmarks/runtime_edits.py`.

Tested build (Linux x86-64, CUDA 13.1, RTX 5080):

```sh
tar -xzf bitdraft-runtime-v10-source.tar.gz
cmake -S bitdraft-runtime-v10 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16'
cmake --build build --target llama-server llama-cli
```

Set `CMAKE_CUDA_ARCHITECTURES` for your GPU. The one-bit tensor-core kernel needs compute
capability 8.0 or newer (RTX 30 series, A100 or later); on older GPUs the drafter's guesses are
wrong, so output stays correct but drafting slows the target down. Serve with
`GGML_CUDA_DECODE_CONSISTENT=32` set, as in the model card, for output byte-identical to the
target alone.

This exact build, from a fresh unpack with a stock CUDA 13.1 install, took 2.5 minutes. It
reproduced the release gate's tool-call outputs byte for byte (2026-11-29). GPUs other than the
RTX 5080 have not been tested.
