# BitDraft runtime v10

`bitdraft-runtime-v10-source.tar.gz` holds the exact llama.cpp source tree that served every
release-gate measurement. It is upstream llama.cpp (MIT, `LICENSE` inside) with BitDraft's
changes: DFlash drafting, the HE4 one-bit kernels, the vocabulary shortlist
(`vocabulary_shortlist_v1`, `vocabulary_shortlist_only_v1`) and the runtime repairs listed in the
repository's `benchmarks/runtime_edits.py`.

Tested build (Linux x86-64, CUDA 13.1, RTX 5080):

```sh
cmake -S bitdraft-runtime-v10 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16'
cmake --build build --target llama-server llama-cli
```

The tested build also put a CUDA toolkit header directory on the CUDA include path. Those
headers are NVIDIA's and are not redistributed here. A build against a stock CUDA toolkit
install, and GPUs other than the RTX 5080, have not been tested yet.
