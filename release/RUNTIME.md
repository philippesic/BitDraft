# BitDraft runtime

Use [bitdraft-runtime-v13](https://github.com/philippesic/llama.cpp/tree/bitdraft-runtime-v13) for W1_M with weight-space programming (WSP).
It also runs the original W1_M and four-bit control. Older releases cannot load the WSP file.
All models in the new comparison share the same target verification code and settings.

## Build on Linux with CUDA

Download `bitdraft-runtime-v13-source.tar.gz` from this directory. The source includes
llama.cpp’s MIT license. This build targets the RTX 5080 with CUDA 13.1.

```sh
tar -xzf bitdraft-runtime-v13-source.tar.gz
cmake -S bitdraft-runtime-v13 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_UNITY_BUILD=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16'
cmake --build build --target llama-server llama-cli
```

Run the [model card example](../README.md) with the built server. The WSP model needs full
CUDA offload. Look for `WSP CUDA packed projections launched` and nonzero draft counts.
One request with greedy decoding uses `GGML_CUDA_DECODE_CONSISTENT=32`. To compare
with the target alone, preserve that setting and remove the draft file and speculative flags.
For concurrent serving use `-kvu` and choose the number of slots with `-np`.

## Archive

- v12 introduced the shared consistency-mode optimizations.
- v11 served the original concurrent benchmark.
- v10 served the original single-request release benchmark.
