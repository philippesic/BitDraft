# Glimmer W1A8 width on RTX 5080

2026-12-31. **Keep 32,768 and 49,152 as plausible intermediate
widths for a two-layer, 6,656-channel binary body.** At four columns
they cost 0.336 and 0.486 ms respectively with the serving defaults.
A 65,536 body alone uses 315 MiB, leaving just 85 MiB of a 400 MiB
weight allowance. Adding three Q4_K taps would take another 71 MiB.
98,304 misses the memory allowance even before adding any other modules.
These are synthetic kernel measurements. They say nothing about learned
quality, actual acceptance or complete requests.

## Two-layer equivalents

W1A8 pair time in microseconds, lower is better. Each N is the total
number of input columns. N=4 models one anchor and three draft slots.
N=12 and 16 only measure matrix shapes, without batching or scheduling
logic. Fusion is off except in the last column.

| Width | N=1 | N=3 | N=4 | N=8 | N=12 | N=16 | Fused N=4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 98.8 | 82.8 | 86.7 | 99.3 | 154.3 | 174.5 | 80.8 |
| 12,288 | 135.0 | 126.2 | 134.0 | 150.9 | 222.8 | 252.6 | 138.8 |
| 16,384 | 170.5 | 181.8 | 192.9 | 237.8 | 349.2 | 384.4 | 161.6 |
| 19,968 | 203.2 | 199.4 | 209.0 | 251.6 | 369.2 | 414.7 | 181.7 |
| 32,768 | 315.9 | 321.5 | 336.0 | 394.4 | 571.1 | 638.2 | 325.4 |
| 49,152 | 465.9 | 467.5 | 485.7 | 553.9 | 797.9 | 912.1 | 543.1 |
| 65,536 | 617.0 | 588.3 | 618.7 | 731.8 | 1056.2 | 1226.2 | 828.0 |
| 98,304 | 922.1 | 934.5 | 978.5 | 1122.8 | 2368.4 | 2576.2 | 1371.0 |

At N=4 enabling the existing gate, up, SwiGLU and down-pack fusion saved
13% at 19,968. It **increased** time by 12%, 34% and 40% at the three
largest widths. At 49,152, N=12 rose from 798 to 1,199 µs. Leave fusion
off for the wider shapes. The narrow tile handles eight columns in a
pass. The jump above eight is consistent with issuing more than one
tile. N=1 uses the single-column integer dot path.

| Width | Matrix parameters (B) | W1A8 MiB | FP32 AdamW GiB | Dense training GFLOP/column |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 0.327 | 39.46 | 4.88 | 1.96 |
| 12,288 | 0.491 | 59.12 | 7.31 | 2.94 |
| 16,384 | 0.654 | 78.78 | 9.75 | 3.93 |
| 19,968 | 0.797 | 95.98 | 11.88 | 4.78 |
| 32,768 | 1.309 | 157.40 | 19.50 | 7.85 |
| 49,152 | 1.963 | 236.03 | 29.25 | 11.78 |
| 65,536 | 2.617 | 314.65 | 39.00 | 15.70 |
| 98,304 | 3.926 | 471.90 | 58.50 | 23.56 |

Calculated for two SwiGLUs with H=6,656, width F and P=6HF. Device
weights use P/8 + 2(20F + 12H) bytes including FP32 midpoint, scale
and gain. The training column uses 16P bytes for trainable FP32 latent
signs, gradients and both AdamW moments, excluding all other memory.
Dense forward and both dense backward matmuls cost about 6P FLOP per
column, excluding quantization, optimizer and recomputation. A local
16 GiB full AdamW fit is already ruled out from 32,768 by the signs
alone under these assumptions. Training throughput was not measured.

## Verification and replay

BitDraft e4690b02 plus the [width probe](../../native/glimmer/probes/width.cpp),
GCC 15.2.0, CUDA 13.1, NVIDIA 595.112.07. Linked the existing
`artifacts/glimmer/serving/coherent/build/bin/libggml-cuda.so` with
SHA-256 `a1a5206a772072a4e7e2ec16d5df02bf3ab147d6352f797368b6ebf0ed880c91`.
Use the same local build or a W1Ax-enabled [native profile](../../native/glimmer/README.md).
Pilot at 19,968 passed both seeds with fusion off/on, N=4 at
209–210/179–185 µs, well below the exploratory 1.5 ms pair allowance.

Four different sets of random packed signs prevent a tiny hot working
set. The probe times a four-layer dependent chain, then halves its time
to normalize to two layers. Each timing synchronizes after 12 graphs.
Discard one warm-up batch, use the median of seven, then average seeds
203 and 204 in opposite width orders. Fusion ran second. No normalization,
residual, target, data transfer, output head, selector or attention was
timed. A standalone two-layer invocation may differ.

The full screen produced 96 matching paired output fingerprints across
all widths, seeds and column counts. The first-column fingerprint also
matched N=1 within every arm. The control logged dc_w1ax=0,
swiglu_narrow=0 and down_narrow=2688. Fusion logged dc_w1ax=1, a fused
launch and 896 counts each for swiglu_narrow and down_narrow. These
count dispatches, including graph capture, rather than every GPU replay.

Run in a fresh directory under jobwatch from the repo root.

```bash
set -euo pipefail
p=$PWD/artifacts/glimmer/serving/coherent
b=$p/build/bin
d=$(mktemp -d "$PWD/artifacts/glimmer/width-XXXXXXXX")
g++ -std=c++17 -Wall -Wextra -Werror -O3 -I"$p/src/ggml/include" \
    native/glimmer/probes/width.cpp -L"$b" -Wl,-rpath,"$b" \
    -Wl,-rpath-link,"$b" -lggml-cuda -lggml-base -o "$d/width"
export OMP_NUM_THREADS=1 GGML_CUDA_DECODE_CONSISTENT=32 GGML_CUDA_DC_TILE=4
export BITDRAFT_PACK_W1WIDE=0 BITDRAFT_PACK_TRACE=1
for f in 0 1; do
    GGML_CUDA_DC_W1AX_FUSION=$f "$d/width" 2>&1 | tee "$d/full.$f"
    test "$(grep -c '^seed=' "$d/full.$f")" -eq 96
    grep -Eq 'down_narrow=[1-9]' "$d/full.$f"
done
grep -q 'swiglu_narrow=0 ' "$d/full.0"
grep -Eq 'swiglu_narrow=[1-9]' "$d/full.1"
diff <(grep '^seed=' "$d/full.0" | cut -d' ' -f1-5) \
     <(grep '^seed=' "$d/full.1" | cut -d' ' -f1-5)
```

Use `"$d/width" --pilot` and expect 12 cases for just the 19,968 pilot.

## Artifact disposition

BitDraft retains `artifacts/glimmer/width-v1/` for width selection and
kernel regression comparisons until superseded by a trained live test.
The logs and preflight need no private data or model files. No assets
were removed. Replay relies on the native runtime identified above.
