# BitDraft runtime (`v12`, `v11`, and `v10`)

- **`bitdraft-runtime-v12-source.tar.gz` (recommended, exact verification speedups + multi-slot):**
  upstream llama.cpp (MIT, `LICENSE` inside) at
  [`792fcf4e7`](https://github.com/ggml-org/llama.cpp/commit/792fcf4e7501972b595d3aeeb85153f9926f6aef)
  plus one reviewable commit published on the
  [`bitdraft-runtime-v12`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v12)
  branch and tag of `philippesic/llama.cpp`. Adds `decode_consistent_opt_v1` on top of `v11`
  (4 files, +36/−9 lines):
  1. Safe non-MatMul CUDA graph fusion (`GGML_CUDA_DECODE_CONSISTENT_SAFE_FUSION`, default `1`)
     under `GGML_CUDA_DECODE_CONSISTENT > 0`, keeping `MUL_MAT`/`MUL_MAT_ID` fusion disabled for
     exact per-column arithmetic.
  2. Constant split-KV FlashAttention parallelism (`GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV`, default
     `8`, set `1` to match `v10`/`v11` single-block reduction order), restoring long-context GPU
     parallelism while keeping 1-token and multi-token attention reductions identical.
  3. Wide 8-column 4-warp MMVQ (`GGML_CUDA_DECODE_CONSISTENT_WIDE_MMVQ`, default `1`), eliminating
     the depth-4 latency cliff.
- **`bitdraft-runtime-v11-source.tar.gz` (archived multi-slot study runtime):** exact source tree
  for the `B = 1..12` concurrent serving study (`multislot_dflash_v1` + 8-slot tiled
  `recovered_imma` + `sm_80+` guard), published on
  [`bitdraft-runtime-v11`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v11).
- **`bitdraft-runtime-v10-source.tar.gz` (archived batch-1 release-gate runtime):** exact source
  tree that served every batch-1 release-gate measurement, published on
  [`bitdraft-runtime-v10`](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v10).

Tested build (Linux x86-64, CUDA 13.1, RTX 5080):

```sh
tar -xzf bitdraft-runtime-v12-source.tar.gz
cmake -S bitdraft-runtime-v12 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16'
cmake --build build --target llama-server llama-cli
```

Set `CMAKE_CUDA_ARCHITECTURES` for your GPU. The INT8 tensor-core kernel (`recovered_imma`) runs
on compute capability 8.0 or newer (RTX 30 series, A100 or later), with automatic DP4A fallback on
older CUDA GPUs in `v11`/`v12`. For batch-1 greedy output byte-identical to the target alone, set
`GGML_CUDA_DECODE_CONSISTENT=32` (in `v12`, +7.5% mixed and +22.2% long-context decode vs `v11`);
for concurrent serving (`-np > 1`, requires `-kvu`), omit it (`GGML_CUDA_DECODE_CONSISTENT=0`) so
multi-slot verification uses batched MMQ kernels. GPUs other than the RTX 5080 have not been tested.
