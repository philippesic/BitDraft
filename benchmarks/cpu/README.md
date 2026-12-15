# CPU serving experiment

Use a fresh extraction of the same [BitDraft runtime](../metal/README.md).
The installer checks both CPU files before changing them. It can also follow
the Metal installer in the same tree. Apply the optional [verification installer](../verification/README.md)
after the CPU installer and before configuring the build. Set W1 and TARGET to the local W1_M
drafter and Q4_K_M target. Use Apple Clang on Apple Silicon or GCC on x86.

```sh
runtime="$PWD/artifacts/bitdraft-runtime-v10"
build="$PWD/artifacts/cpu-build"
cmake -DRUNTIME="$runtime" -P benchmarks/cpu/apply.cmake &&
cmake -S "$runtime" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON &&
cmake --build "$build" --target llama-server -j 5 &&
c++ -DBITDRAFT_VERIFY_CPU -std=c++17 -O3 -ffp-contract=off \
    -I"$runtime/ggml/include" benchmarks/metal/verify.cpp \
    -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml-cpu -lggml-base -lggml \
    -o "$build/check-cpu"
```

```sh
export BITDRAFT_CPU=1
BITDRAFT_CPU_TRACE=1 "$build/check-cpu" "$W1" &&
BITDRAFT_CPU_TRACE=1 BITDRAFT_CPU_SCALAR=1 "$build/check-cpu" "$W1"
```

The check covers the 18 released projections at five batch sizes and rejects
dynamic activation scaling. The CPU path applies gains, fixed clipping,
round-to-even quantization and midpoint correction. Each worker processes
a range of output rows. The AVX2 kernel unpacks 32 signs at a time and
sums signed bytes. Arm dot product expands 16 signs at a time. Both read
the existing row-major file directly. Other builds use scalar multiplication.
The separate [lookup benchmark](../projections/README.md) uses retiled weights.

```sh
BITDRAFT_CPU=1 "$build/bin/llama-server" --device none --no-repack -ngl 0 -ngld 0 \
    -m "$TARGET" -md "$W1" --host 127.0.0.1 --port 8080 --no-webui \
    --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 0 \
    --spec-draft-p-min 0 --spec-draft-sampling greedy -np 1 -c 8192 \
    -t 8 -fa on --kv-unified
```

Use `--no-repack` on all arms. The four-bit control crashed in shortlist
initialization on the M3 Max under the default repacking settings.
All switches test presence. Unset BITDRAFT_CPU to restore CPU backend
admission defaults. Only use BITDRAFT_CPU_TRACE to verify dispatch and
BITDRAFT_CPU_SCALAR to force the reference multiplication.
