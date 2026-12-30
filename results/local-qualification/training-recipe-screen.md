# Training recipe, batching, export VRAM and fast W1_M screen (F089)

December 29, 2026, RTX 5080, `0a94c243`, unified `runtime-v15` (`fffc2848`).
**Promote `dot+share+slice` (`+17.5%` training speed, `−504 MiB` VRAM, parity
on all 4 slices), adopt `0.25×` LR (`sign 0.001`, others `2.5e-6`) as the new
leading recipe (check `0.125×`/`0.18×` next), keep `logical_windows=116`, and
confirm `0/16` CUDA allocator warnings.**

## Protocol & runtime witnesses

All 12 Phase 2 fits trained on the exact approved v4 `d1-s8101` (`2,031`
control steps, `617,655` labels) and `d2-s8102` (`2,005` control steps,
`611,019` labels) fused corpora with identical disjoint calibration
(`values_sha256 = 0f3ceb463c85196e171b83ae6b5588ac424ae0a828e1cf20cd65c4536761c87f`,
including `T_fast_dss` with prefix slicing disabled during calibration).
- **Training #3 witness (`0a94c243`):** **0/16** fits across Phase 1 + Phase 2
  logged any CUDA allocator/OOM warning (down from 20/20 fits warning prior to
  chunked `_verify_finite` + pre-export `optimizer.zero_grad`).
- **Bit-exact 5080 reproducibility:** Re-running `d1-s8101-C_core` on `0a94c243`
  reproduced the Dec 28 exported GGUF **byte-for-byte** (`542,373,856` bytes,
  `058b6783e7befd557676d04506e0dc0089945c8c1e74668d3c4ba783d8555c69`) while
  cutting loop time `398.2s → 386.2s` (`−3.0%`).
- **`T_clip30` witness:** Telemetry `clip_rate` dropped from `98.8%` (`C_core`)
  to **12.75%** (`d1`) and **13.95%** (`d2`).
- **`T_fast_dss` witness:** Hard `WITNESS_FAST_DSS=1` (`_BinaryDot` + shared
  `gate`/`up` quant + sliding-window prefix slice, calibration unsliced) active
  on both draws; loop time dropped `386.2s → 330.4s` (`d1`, **+16.9%**) and
  `389.5s → 329.9s` (`d2`, **+18.1%**), averaging **+17.5% (`1.175×`)** with
  peak CUDA allocation down **504 MiB** (`14,440 → 13,936 MiB`).

## 512/384-cap paired DEV results (`2,048` requests, `0` mismatches)

All 6 treatment arms and archived `C_core` control were scored together on
`runtime-v15` (B1, depth 3, `GGML_CUDA_DECODE_CONSISTENT=32`, `--cache-ram 0`,
reversed order on `d2-s8102`). Cells show mean `Δacc` (pp) across both draws
with 10,000-draw paired family 95% CI and per-draw `[d1, d2]` deltas:

| Arm vs. `C_core` | Loop s | General (53 @ 512) | Thinking (12 @ 512) | Agentic (23 @ 512) | Tools (40 @ 384) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C_core` (`0.5×`, `clip=1`, `lw=116`) | 387.9 | 42.84% (359.5 tok/s) | 59.40% (445.7 tok/s) | 62.86% (226.1 tok/s) | 86.99% (495.0 tok/s) |
| **`T_lr025`** (`0.25×` LR) | 388.1 | **+0.33** `[+0.04, +0.63]` (`+0.24`/`+0.42`) | **+0.83** `[−0.03, +1.75]` (`+0.90`/`+0.76`) | **+1.32** `[+0.44, +2.18]` (`+1.44`/`+1.21`) | +0.02 `[−0.47, +0.53]` |
| `T_lr035` (`0.35×` LR) | 388.1 | **+0.38** `[+0.10, +0.66]` (`+0.01`/`+0.75`) | **+0.99** `[+0.16, +1.88]` (`+1.11`/`+0.88`) | +0.91 `[−0.03, +1.78]` (`+1.26`/`+0.57`) | −0.45 `[−0.93, +0.07]` |
| `T_clip30` (`0.5×`, `clip=3.0`) | 387.8 | +0.06 `[−0.26, +0.36]` | +0.30 `[−0.65, +1.09]` | **+0.75** `[+0.15, +1.31]` (`+0.60`/`+0.90`) | −0.41 `[−0.93, +0.14]` |
| `T_lw58` (`lw=58`, 3,737 steps) | 476.1 | **−0.43** `[−0.86, −0.01]` | −0.32 `[−1.00, +0.31]` | +0.94 `[−0.04, +1.92]` (`+1.76`/`+0.13`) | +0.23 `[−0.56, +0.97]` |
| `T_unpacked` (`lw=None`, 2,125 steps) | 373.3 | −0.10 `[−0.48, +0.26]` | +0.03 `[−0.94, +1.02]` | **−0.01** `[−1.00, +0.95]` (`−0.90`/`+0.88`) | +0.03 `[−0.83, +0.84]` |
| **`T_fast_dss`** (`dot+share+slice`) | **330.1** | −0.14 `[−0.41, +0.13]` (`−0.26`/`−0.01`) | +0.01 `[−0.87, +0.85]` | +0.23 `[−0.76, +1.10]` (`+0.16`/`+0.30`) | −0.07 `[−0.62, +0.60]` |

## Decisions & open edges

1. **LR floor (`#1`):** `0.25×` (`sign 0.001`, others `2.5e-6`) beat `0.5×` on
   general (`+0.33 pp`), thinking (`+0.83 pp`), and agentic (`+1.32 pp`) across
   both draws with zero tool regression (`+0.02 pp`), and sits on the bottom
   edge of the sweep — include `0.125×` / `0.18×` alongside the upcoming KL
   distillation screen to locate the true floor. Keep `clip=1.0` default.
2. **Batching & coalescing (`#2`):** `T_unpacked` tied `lw=116` dead even
   (`agentic −0.01 pp`), clearing `lw=116` of the earlier `F058` coalescing
   concern. Reject `lw=58` (`+23%` slower, `−0.43 pp` general).
3. **Fast W1_M (`#4`):** `dot+share+slice` (with calibration unsliced) passed
   every quality guardrail while saving **14.9% wall time (+17.5% throughput)**
   and **504 MiB VRAM** — promoted to `bitdraft/model/w1m.py`.

## Artifact disposition

Retain all 12 verified fit receipts, exports, telemetry logs, and
`score_summary_phase2.json` under `artifacts/screens-1229/`. Temporary `5.1 GiB`
`.pt` checkpoints for the 12 throwaway screening fits were removed after export
and hash verification.
