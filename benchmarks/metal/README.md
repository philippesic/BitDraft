# Experimental BitDraft Metal backend

Run from the BitDraft checkout on Apple Silicon with Xcode command line tools
and CMake. This builds a separate llama.cpp server. It leaves the release
binary and models unchanged. Use a fresh extraction of the published
[BitDraft v10 source](https://huggingface.co/philippesic/Qwen3.5-4B-BitDraft-GGUF/tree/main/runtime).
The installer checks all five files it edits before writing. Run once per extraction.

```sh
root="$PWD"
runtime="$PWD/artifacts/bitdraft-runtime-v10"
build="$PWD/artifacts/metal-build"
cmake -DRUNTIME="$runtime" -P benchmarks/metal/apply.cmake &&
cmake -S "$runtime" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON &&
cmake --build "$build" --target llama-server -j 6
```

Set W1 to the local Qwen3.5-4B-BitDraft-W1_M.gguf file and TARGET to the matching
Qwen3.5-4B Q4_K_M target. Run both checks before serving.

```sh
clang++ -std=c++17 -O3 -ffp-contract=off -I"$runtime/ggml/include" \
  "$root/benchmarks/metal/verify.cpp" -L"$build/bin" -Wl,-rpath,"$build/bin" \
  -lggml-metal -lggml-base -lggml -o "$build/check-metal" &&
BITDRAFT_METAL_TRACE=1 "$build/check-metal" "$W1" &&
BITDRAFT_METAL_TRACE=1 BITDRAFT_METAL_DIRECT=1 "$build/check-metal" "$W1"
```

The check uses all 18 projection tables and synthetic float inputs. It compares
the quantized codes, scales, scaled sums and final projection bytes with a scalar
reference at 4, 1, 3, 5 and 8 slots, including saturation and zero rows. The
direct control reads the same signed bytes, expands sign bits in the shader and
skips the bit-plane dispatch. Set neither environment variable for timing.

```sh
"$build/bin/llama-server" -m "$TARGET" -md "$W1" -ngl 99 -ngld 99 \
  --host 127.0.0.1 --port 8080 --no-webui --spec-type draft-dflash \
  --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  --spec-draft-sampling greedy -np 1 -c 8192 -fa on --kv-unified
```

## Implementation scope

The pack kernel supports the released fixed-clip A4 and A8 operations at input
widths 2,560 and 9,216. It applies gains, rounds to nearest even and writes
the existing signed-byte layout. The projection allocates temporary bit planes
after its output, with one word per 32 input channels per bit per slot. This
keeps the shared gate/up buffer readable by both paths. The Metal encoder orders
plane construction before projection and records the output for later dependencies.
Four slots share a weight read. A partial tile reuses the last input and suppresses
extra stores. The final two products round separately. See the
[projection benchmark](../projections/README.md) for the bit-count identity.

## Greedy output checks

The [initial M3 Max screen](../../results/metal-serving/result.md) found differences
between the default target and speculative decoding, including the 4-bit control.
For the narrower follow-up use the [verification installer](../verification/README.md)
after applying this backend and before building. It leaves the last four prompt
tokens on the default path when only one output is requested. For the original
diagnostic set `BITDRAFT_METAL_STABLE=1` on **both** servers. This routes
contiguous two to four column products through the vector kernel when the
input is F32 and the matrix is F16, F32, Q8_0, Q4_K, Q5_K or Q6_K. It can
also affect short prompt batches and change target-only tokens. All three
switches test presence. Unset them to restore default behavior.
