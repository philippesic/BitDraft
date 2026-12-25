# Verify BitDraft WSP weights

[expand.cpp](expand.cpp) is a CPU reference decoder for version 1 of the packed model.
It expands the 24 attention matrices and the feature fusion matrix into FP32. The one-bit
feed-forward weights, normalization parameters and Q4_K vocabulary pass through unchanged.
The output is a diagnostic file. The packed runtime reads the smaller file directly.

## Check the release

With the BitDraft runtime source in `bitdraft-runtime` and its shared libraries in `build/bin`,
start from the BitDraft repository root. Set `model` to the downloaded GGUF. Use a fresh output
path with at least 1 GB free.

```sh
model=Qwen3.5-4B-BitDraft-W1_M-WSP.gguf
printf '%s  %s\n' 608477597fda46ab045428d6ef81b33e5a918e507a9aed921ccf11517f3f66f7 "$model" | sha256sum -c - &&
g++ -std=c++17 -O2 -Ibitdraft-runtime/ggml/include release/wsp/expand.cpp \
  -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml-base -o build/expand &&
build/expand "$model" build/reference.gguf &&
printf '%s  %s\n' 379cced2ef3eb4cf91ea61027c8b27b0dd7b4dc053e1b9a4aab1143008f76970 build/reference.gguf | sha256sum -c -
```

The 165,935,840-byte file expands to 939,825,856 bytes. The expected digest comes from
independently decoding the original training package in PyTorch. The C++ decoder matched
that file byte for byte, including 209,715,200 expanded coefficients. This checks the packed
representation. Check the CUDA projections with the following command.

```sh
g++ -std=c++17 -O2 -Ibitdraft-runtime/ggml/include bitdraft-runtime/tests/test-bitdraft-wsp.cpp \
  -Lbuild/bin -Wl,-rpath,"$PWD/build/bin" -lggml -lggml-base -o build/check-wsp &&
build/check-wsp "$model" build/reference.gguf
```

For each matrix the test checks 1, 4, 15, 17 and 32 input positions against double-precision
dot products on the decoded weights. It checks every row on the first position and samples
the remaining positions. The relative L2 thresholds are 0.00002 for direct packed decoding
and 0.001 for the temporary half-precision tiles used above 16 positions.

## Layout

The GGUF key `dflash.wsp.version` is a UINT32 with value 1. Each packed matrix uses a
two-dimensional I8 tensor storing raw bytes, with the byte count per row in `ne[0]`.
Multibyte fields use little-endian order. Each bit plane covers 128 weights in 16 bytes,
with the lowest bit of the first byte corresponding to the first weight.

Attention blocks start with an FP16 scale and offset, then planes in increasing significance.
Each weight is the unsigned code times the scale plus the offset. The query, key and value
rows end with four FP16 slots. The decoder adds the query residuals to columns 0 and 850,
and key and value residuals to columns 0, 177 and 850. Unused slots are zero.

| Projection | Bits by layer, starting at zero | Input width |
| --- | --- | ---: |
| Query and key | 2, 2, 2, 2, 2, 2 | 2560 |
| Value | 4, 3, 2, 2, 2, 3 | 2560 |
| Output | 3, 3, 3, 2, 2, 2 | 4096 |

Layer 0 value head 5 uses four bits. The other seven heads have a zero fourth plane.

Each fusion row occupies 5,936 bytes. Each tap supplies 2,560 input values. Signed planes
map set bits to +1 and clear bits to −1.

| Taps | Bytes per tap | Encoding |
| --- | ---: | --- |
| 0–3 | 400 | 20 blocks of FP16 scale and midpoint, then a signed plane |
| 4 | 800 | 20 blocks of two FP16 scales, midpoint, padding and two signed planes |
| 5–6 | 1,040 | 20 three-bit blocks using the attention encoding |
| 7 | 1,440 | 10 unchanged Q4_K blocks |

The final 16 bytes hold eight FP16 residuals. Add the first seven to local column zero of
taps 0 through 6 in order, then the last to local column one of tap 6.
