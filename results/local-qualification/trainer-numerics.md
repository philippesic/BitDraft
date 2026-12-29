# What caused the 10,846 binary sign differences in the optimized trainer?

2026-12-29. Keep the private `398a40c6` trainer separate until
full-length quality testing. On the RTX 5080, **two floating-point
reordering switches (`dot` and `share`) account for 100% of the 10,846
binary sign differences**, while **five other switches (`clamp`, `norm`,
`pack`, `rope`, `weights`) are bit-for-bit identical to the maintained
trainer** across both seeds and 20 updates. Both `control` and the
candidate passed independent FP64 gradient checks within 8e-7 relative
error. The combined candidate ran **1.143×–1.153×** accelerated synthetic CUDA updates by **1.143×–1.153×**; the real-shape
step-2031 branch check did not execute because its preflight required
15.0 GiB free VRAM (a separate live `torch.cuda.mem_get_info()` check on
this host reported 14.86 GiB free of 15.47 GiB total).

## CUDA attribution

Replaying the archived 10-step synthetic fixture (`seed 8101`, guarded
and recompute) reproduced both archived endpoints exactly
(`param_exact=True`, `sign_delta=0`, `loss_delta=0.0`), recovering the
exact **10,846 / 11,010,048** (0.0985%) sign discrepancies. Over 20
updates across two seeds (`8101`, `8102`), every single switch and
leave-one-out combination separated cleanly:

| Switch / arm | Bit-exact vs control | First sign diff (8101 / 8102) | Different signs at step 10 (8101 / 8102) | Different signs at step 20 (8101 / 8102) |
| --- | --- | --- | ---: | ---: |
| `repeat` (control) | Yes | none / none | 0 / 0 | 0 / 0 |
| `clamp`, `norm`, `pack`, `rope`, `weights` (each to step 20; combined `other_five` to step 10) | Yes | none / none | 0 / 0 | 0 / 0 (each & `without_*`) |
| `slice` (invisible local context) | No (continuous only) | none / none | 0 / 0 | 0 / 0 |
| `dot` (custom binary dot/backward) | No | 3 / 1 | 10,811 / 24,150 | 16,479 / 30,964 |
| `share` (shared gate/up quantization) | No | 3 / 5 | 10,811 / 4,710 | 16,501 / 9,122 |
| `dot + share`, `arithmetic`, `all` (guarded & recompute) | No | 3 / 1 | 10,846 / 24,168 | 16,669 / 30,959 |

- **Gradient correctness.** Independent FP64 references on CUDA checked
  4-bit and 8-bit outputs and input, sign, scale, midpoint, gain and
  clip gradients. Worst relative max error was `7.72e-7` for control
  and `4.95e-7` for the combined candidate. Chunked head accumulation
  and split-vs-whole sensitivity matched (`loss_delta=5.17e-4`,
  `max_gradient_delta=2.26e-3` on both arms).
- **Mechanism.** As traced on CPU (`morning/trainer/REPORT.md`), `dot`
  reorders quantization relative to multiplication/reduction and `share`
  merges gate/up gradients before quantizer backward. Those ulp-level
  rounding differences cross activation quantization boundaries and
  latent-sign zero crossings early (steps 1–5), ruling out exact
  checkpoint continuation while staying numerically consistent with the
  same objective.
- **Timing.** On quiet-host synthetic ABBA (`trainer29-pilot`, 8 measured
  updates after 2 warmups), the combined candidate reduced update time
  from 15.04 ms to 13.17 ms on seed 8101 (**1.142×**) and from 15.01 ms
  to 13.13 ms on seed 8102 (**1.143×**). In `trainer29-matrix` (18 measured updates), combined ABBA hit
  **1.143×** (`8101`) and **1.153×** (`8102`); on seed `8101` the main
  individual contributors were `share` (`1.066×`), `pack` (`1.035×`) and
  `rope` (`1.034×`). Seed `8102` single-switch timings overlapped a
  concurrent CPU test run (`./check`) and should not be used for
  per-switch attribution.
- **Startup and checkpoint overhead.** CPU timestamp analysis of four
  `core-live-v4` fits (`morning/trainer/audit.jsonl`) found 484.5 s mean
  wall time with 399.9 s updating and 84.6 s (17.5%) outside updates:
  48.8 s launch-to-metrics, 12.1 s checkpoint+export+verify, and 22.9 s
  post-run provenance checks.

## What remains open

- **Real-shape branch check (`trainer29-real`).** Job 1075 failed at
  startup (`ValueError: VRAM headroom`) because `probe.py` required
  `free >= 15.0 GiB` (`CAP = 15`); a separate live
  `torch.cuda.mem_get_info()` probe on this RTX 5080 (with desktop
  compositor resident) reported `14.86 GiB` free of `15.47 GiB` total
  (not logged in `real.log`). Preserve `real.log` as failure evidence;
  re-check with a realistic headroom bound before promoting any switch
  to production QAT.
- **Long-horizon quality.** Short 10–20 step numerics cannot establish
  whether `dot` + `share` matches control acceptance over a full QAT
  run. The five bit-exact switches (`clamp`, `norm`, `pack`, `rope`,
  `weights`) can be evaluated separately as exact optimizations.

## Artifact disposition

Philip retains `artifacts/foundation-1228/morning/trainer/` including
`pilot.log` (job 1073, 26 s), `matrix.log` (job 1074, 79 s), `real.log`
(job 1075, preflight VRAM failure), `verified.jsonl`, `audit.jsonl`,
`plan.jsonl`, `REPORT.md` and `inputs.sha256` through the 1.3 decision.
Verify pins from the checkout root with
`sha256sum --check artifacts/foundation-1228/morning/trainer/inputs.sha256`.
