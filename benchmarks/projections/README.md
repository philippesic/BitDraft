# Packed projection benchmark

This standalone experiment checks 18 feed-forward projections on real BitDraft signs
and synthetic inputs. It does not register a llama.cpp backend. Run from an empty
artifact directory with the benchmark sources copied there. Use the numerical
interpreter with NumPy and gguf installed. Save this recipe as make_fixture.py
in that directory and pass the 16k coding pack as its first argument.

```python
import sys
import numpy as np
from gguf import GGUFReader

r = GGUFReader(sys.argv[1])
ts = {t.name: t.data for t in r.tensors}
rng = np.random.default_rng(272)
with open("fixture.bin", "wb") as f, open("signs.bin", "wb") as weights:
    for layer in range(6):
        for role in ["gate", "up", "down"]:
            base = f"blk.{layer}.ffn_{role}"
            scale = ts[base + ".w1a1_scale"]
            mid = ts[base + ".w1ax_midpoint"]
            m = len(scale)
            k = 9216 if role == "down" else 2560
            lim = 127 if role == "down" else 7
            assert r.fields[base + ".w1ax.mode"].contents() == 2
            clip = np.float32(r.fields[base + ".w1ax.clip"].contents())
            beta = clip / np.float32(lim)
            if role != "up":
                gain = ts[base + ".w1ax_gain"]
                x = rng.normal(0, float(clip) / 2, (8, k)).astype(np.float32)
                x[0] = 0
                x[1] = clip * 100
                x[2] = -x[1]
                q = np.rint(np.clip((x * gain) * (np.float32(lim) / clip), -lim, lim)).astype(
                    np.int8
                )
            a = ts[base + ".w1a1_packed"].view(np.uint8)
            assert a.shape == (m, k // 8)
            weights.write(a.tobytes())
            signs = np.unpackbits(a, bitorder="little", axis=1).astype(np.float32) * 2 - 1
            dots = q.astype(np.float32) @ signs.T
            sums = q.sum(axis=1).astype(np.float32) * beta
            y = (dots * scale) * beta + sums[:, None] * mid
            for arr in [q, scale, mid, np.array([beta]), sums, y]:
                assert np.isfinite(arr).all()
                f.write(arr.tobytes())
```

On Apple Silicon with macOS 15 or later, run the following commands.

```sh
clang++ -std=c++17 -O3 -mcpu=native -ffp-contract=off cpu.cpp -o cpu && ./cpu
clang++ -std=c++17 -O3 -mcpu=native -ffp-contract=off -fobjc-arc -framework Metal -framework Foundation run.mm -o run && ./run
```

On x86 Linux with AVX2 and OpenMP, use the CPU command below.

```sh
g++ -std=c++17 -O3 -mavx2 -ffp-contract=off -fopenmp cpu.cpp -o cpu && ./cpu
```

Both drivers fail on any output byte difference. CPU reports milliseconds for
eight work partitions, excluding the first iteration. Metal prints slots, repetition,
verified float count, elapsed milliseconds and GPU milliseconds. Use repetitions
8–32 for steady-state medians. The timing excludes fixture generation, allocation,
initial weight layout conversion and output checks. Activation codes and their scaled
sums are given. Lookup construction and Metal bit packing are timed.

Each lookup represents four signed products. For A4, four inputs of magnitude at
most seven fit a signed byte. A8 splits each table value into a signed low byte and
a signed correction times 256. Widening after 256 inputs bounds the partial sum
by 32,512. Metal adds a bias of half the code range, then counts mismatches of
each activation bit plane with the weight signs. For width K and bias B, the dot
equals K times B minus the number of positive weights minus the sum of mismatch
counts weighted by bit significance. The final scale and midpoint products round
separately. See the [measured limits](../../results/apple-projections/result.md).
