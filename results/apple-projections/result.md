# Packed Metal and CPU projections matched the reference on M3 Max

The Metal kernel took 1.16 ms at four slots and 1.64 ms at eight for all 18
feed-forward projections. It merits a serving trial. The tested Core ML Neural
Engine conversion lost integer precision and produced two nonfinite outputs.

## Outcome

Medians in milliseconds on the 1,000-prompt coding pack. All four-slot runs
matched 503,808 reference floats byte for byte and all eight-slot runs matched
1,007,616. The scalar arm uses direct bit extraction without lookup tables.

| Implementation | 4 slots | 8 slots |
| --- | ---: | ---: |
| Ryzen 7 9850X3D scalar | 114.586 | 229.668 |
| Ryzen SIMD lookup | 2.482 | 4.950 |
| M3 Max scalar | 38.106 | 75.778 |
| M3 Max NEON lookup | 3.726 | 6.803 |
| M3 Max Metal, submit through completion | 1.158 | 1.638 |
| Same Metal commands, GPU timestamp interval | 0.807 | 1.311 |

Metal initially disagreed on 4,854 first-matrix values with a maximum absolute
difference near 0.000004. Disabling floating-point contraction restored exact
rounding. Expanding signs directly took 3.79/7.36 ms, counting differing bits
with a runtime activation width took 1.93/3.68 ms, and specializing the width at
compile time took 1.03/1.42 ms in development. The table uses the final rerun
with output buffers overwritten before every iteration.

### Neural Engine screen

Separate single-matrix Core ML FP16 convolution using expanded layer-zero signs.
Each cell is median prediction time in microseconds and differing sums versus
the FP32 integer-valued reference across eight inputs. The compute plan preferred
the named device for the convolution in each case.

| Projection | CPU only | CPU + Neural Engine | CPU + GPU | Sums |
| --- | ---: | ---: | ---: | ---: |
| Gate 4 | 566 / 0 | 823 / 0 | 499 / 0 | 294,912 |
| Gate 8 | 574 / 0 | 802 / 0 | 608 / 0 | 589,824 |
| Down 4 | 581 / 81,397 | 822 / 42,727 | 608 / 0 | 81,920 |
| Down 8 | 578 / 163,070 | 827 / 100,295 | 833 / 0 | 163,840 |

Repeating down at eight slots reproduced the mismatch counts. Two Neural Engine
outputs were nonfinite and the largest finite absolute error was eight. Core ML
device preference is placement evidence, not a hardware execution trace.

## Scope and limitations

2026-12-14. M3 Max 36 GB on AC, macOS 27.0, Apple clang 21, and x86 Linux.
Real pack weights and synthetic activations, including zeros and saturation in
the packed tests. The timer starts with activation codes and scaled sums ready.
It includes CPU table construction or Metal plane packing and affine correction.
Weights are resident. The 18 independent projections do not execute attention,
nonlinearities, token verification, sampling or model loading. The CPU comparisons
are against a simple scalar reference. There is no optimized 4-bit comparison here.
Core ML uses a different representation and separate Python calls, so its times
cannot be extrapolated to the packed implementation or served tokens/s.

## Decision

Keep the [benchmark](../../benchmarks/projections/README.md) and prioritize packed
Metal for integration. Keep the CPU lookup path as an exact fallback candidate.
Avoid this FP16 Neural Engine route for exact down projection. The prior runtime's
CPU code in `runtime-pack/source/ggml/src/ggml-cpu/ggml-cpu.c` uses absolute-maximum
A8 scaling and omits the gain and midpoint calculation. Qualification still needs
the complete packer and graph with target-token and draft-count checks.

## Evidence and reproduction

[Samples, counts and hashes](measurements.json). Follow the benchmark instructions
with `artifacts/phase1-speed-packs/runs/llamacpp-1000-w1m/packs/llamacpp_dom16k.pack.gguf`.
Eight CPU work partitions, one warmup, three scalar and 13 lookup samples.
Metal rows record slots, index, elapsed ms and GPU ms. Use indices 8 through
32 from metal-final. Command buffers completed and every output was checked.
The Linux undefined-behavior sanitizer run also passed. Lookup design follows the
four-sign grouping used in [T-MAC](https://github.com/microsoft/T-MAC).

For the separate conversion, run `artifacts/apple-cpu-01/probe.py` on Mac with
Python 3.11, coremltools 9.0 and NumPy 2.4.6 from a directory containing signs.bin.
Pass gate or down, then 4 or 8. Use a fresh directory per run. Seed 1201, eight
uniform integer input matrices in the A4 or A8 range, eight warmups and 40 measured
predictions per device setting. Inspect MLComputePlan for the convolution.
Use confirm.py with down 8 to count nonfinite values separately.

## Artifact disposition

The project retains prototype sources, logs, projection fixtures and local probes
in `artifacts/apple-cpu-01/` for the first served parity test. Retire those inputs
once the integrated fixture replaces them. The coding pack remains an input to the
[pack screen](../pack-screen/result.md). Temporary Mac builds and expanded models
are disposable after verifying the sample transfer. No serving binary was changed.
