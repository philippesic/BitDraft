#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
n=$(realpath ../native)
sed '/^int main/i #include "trace.hpp"
    /llama_context_params dc =/a\    dc.cb_eval = capture;
' "$n/tests/test_dflash2_native.cpp" > harness.cpp
g++ -std=c++17 -O2 -I"$n/src/include" -I"$n/src/ggml/include" harness.cpp -L"$n/build/bin" -Wl,-rpath,"$n/build/bin" -lllama -lggml-base -o trace
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared arithmetic.cpp -L"$n/build/bin" -Wl,-rpath,"$n/build/bin" -lggml-cpu -o libarithmetic.so
