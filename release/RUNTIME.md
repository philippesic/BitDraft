# BitDraft runtime (`v11` and `v10`)

- **`bitdraft-runtime-v11-source.tar.gz` (recommended, multi-slot & batch-1):** upstream llama.cpp
  (MIT, `LICENSE` inside) at
  [`792fcf4e7`](https://github.com/ggml-org/llama.cpp/commit/792fcf4e7501972b595d3aeeb85153f9926f6aef)
  plus one reviewable commit published on the
  [`bitdraft-runtime-v11`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v11)
  branch and tag of `philippesic/llama.cpp`. Adds four changes over `v10` (8 files, 438 lines):
  1. 8-slot tiled `recovered_imma<4, false>` for `n >= 2` slots, `ampere_mma_available` (`sm_80+`)
     dispatch guard with DP4A fallback, and general `k % 128 == 0` alignment checks.
  2. Run-based non-contiguous `extract_layer_inputs` scattering for multi-slot continuous batching.
  3. Hybrid DeltaNet recurrent-cache rollback isolation (`rs_max` swap in `find_slot` and
     `states_extra` snapshot-plane `1..n_rs_seq` preservation in `build_rs`).
  4. Batched multi-sequence DFlash feature handoff in `common/speculative.cpp::process()`
     (`LLAMA_SPEC_PER_SEQ_PROCESS=1` disables batching for A/B comparison).
- **`bitdraft-runtime-v10-source.tar.gz` (archived batch-1 release-gate runtime):** exact source
  tree that served every batch-1 release-gate measurement, published on the
  [`bitdraft-runtime-v10`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10)
  branch and tag.

Tested build (Linux x86-64, CUDA 13.1, RTX 5080):

```sh
tar -xzf bitdraft-runtime-v11-source.tar.gz
cmake -S bitdraft-runtime-v11 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-f16;bf16-bf16'
cmake --build build --target llama-server llama-cli
```

Set `CMAKE_CUDA_ARCHITECTURES` for your GPU. The INT8 tensor-core kernel (`recovered_imma`) runs
on compute capability 8.0 or newer (RTX 30 series, A100 or later), with automatic DP4A fallback on
older CUDA GPUs in `v11`. For batch-1 greedy output byte-identical to the target alone, set
`GGML_CUDA_DECODE_CONSISTENT=32`; for concurrent serving (`-np > 1`, requires `-kvu`), omit it
(`GGML_CUDA_DECODE_CONSISTENT=0`) so multi-slot verification uses batched MMQ kernels. GPUs other
than the RTX 5080 have not been tested.
