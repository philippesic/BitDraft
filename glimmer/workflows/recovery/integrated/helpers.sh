#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in test_w1ax_ops test_dflash2_native; do
    g++ -std=c++17 -O2 -DGGML_USE_CUDA -Isrc/include -Isrc/ggml/include -Isrc/ggml/src \
      "../native/tests/$name.cpp" -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lllama -lggml -lggml-cpu -lggml-cuda -lggml-base -o "build/bin/$name"
done
