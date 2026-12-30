# Learning-rate floor and top-64 KL distillation screen (F090)

December 30, 2026, RTX 5080, `e9796e0b`, unified `runtime-v15` (`fffc2848`).
**Keep `0.25×` LR (`sign 0.001`, others `2.5e-6`) with hard cross-entropy
(`alpha=0.0`); reject `0.125×` LR and skip `soft.bin` capture for 100K.**
All 1,536 512/384-cap DEV scoring requests matched target outputs with zero drift.

## Protocol & runtime witnesses

- **Soft-target replay:** Replayed all 967 approved v4 records (`484` `d1-s8101`
  + `483` `d2-s8102`) with `bitdraft replay-fuse` (`soft_targets=64`,
  `strict_greedy=true`) in **10 min**. All `967/967` `fused.f16` files matched
  archived v4 features 0-ULP byte-for-byte; all `444,321` `soft.bin` positions
  (`227.49 MB`) passed size, finiteness, descending order, and `top1 == greedy`
  checks.
- **Training fits (8 fits on promoted fast `w1m.py`):** Exact matched anchors
  (`2,031` / `2,005` updates), identical disjoint calibration
  (`0f3ceb463c85...`), **0/8** CUDA allocator warnings. KL overhead was only
  `+3.3%` (`340.5–341.2s` vs `329.3–330.3s` hard CE) and `+121 MiB` peak VRAM
  (`13,948–14,057 MiB`). Every KL fit logged `soft_positions_used ==
  observed_labels` (`617,655` / `610,338`) and `last_kl_loss > 0`; `T_lr0125`
  logged `distillation=None`.

## 512/384-cap paired DEV results vs. `T_lr025` (`1,536` requests, `0` mismatches)

All 4 treatment arms and archived `T_lr025` control were scored together on
`runtime-v15` (B1, depth 3, `GGML_CUDA_DECODE_CONSISTENT=32`, `--cache-ram 0`,
reversed draw-2 order). Cells show mean `Δacc` (pp) across both draws with
10,000-draw paired family 95% CI and `[d1, d2]` deltas:

| Arm vs. `T_lr025` (`0.25×`, CE) | Loop s | General (53 @ 512) | Thinking (12 @ 512) | Agentic (23 @ 512) | Tools (40 @ 384) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T_lr025` baseline | 388.1* | 43.17% (`360.9` tok/s) | 60.23% (`449.5` tok/s) | 64.18% (`227.9` tok/s) | 87.01% (`494.9` tok/s) |
| **`T_lr0125`** (`0.125×`, CE) | 329.8 | **−0.44** `[−0.79, −0.09]` (`−0.54`/`−0.35`) | −0.19 `[−1.07, +0.77]` | **−1.27** `[−2.20, −0.32]` (`−1.50`/`−1.05`) | −0.32 `[−0.87, +0.20]` |
| `T_kl_a025_t1` (`α=0.25, T=1`) | 340.8 | +0.28 `[−0.06, +0.61]` (`+0.33`/`+0.22`) | +0.07 `[−0.49, +0.58]` | −0.37 `[−1.18, +0.32]` (`−0.16`/`−0.58`) | −0.24 `[−0.81, +0.34]` |
| `T_kl_a050_t1` (`α=0.50, T=1`) | 340.8 | +0.14 `[−0.18, +0.46]` (`+0.12`/`+0.16`) | −0.38 `[−1.05, +0.35]` | −0.42 `[−1.19, +0.40]` (`−0.32`/`−0.51`) | +0.04 `[−0.58, +0.65]` |
| `T_kl_a050_t2` (`α=0.50, T=2`) | 340.8 | **−3.46** `[−4.02, −2.89]` | **−2.66** `[−3.81, −1.60]` | **−3.83** `[−4.97, −2.78]` | **−3.78** `[−4.99, −2.65]` |

*\*`T_lr025` trained prior to `dot+share+slice` promotion (`~330s` on current `main`).*

## Conclusions

1. **LR floor located:** `0.125×` underfit on every slice across both draws
   (`−0.44 pp` general, `−1.27 pp` agentic). Together with `F089`, the full
   sweep (`0.50× → 0.35× → 0.25× → 0.125×`) peaks cleanly at **`0.25×`**
   (`sign=0.001`, others=`2.5e-6`).
2. **KL distillation (top-64 greedy):** `T=1` KL was a wash (`+0.28 pp` general
   offset by `−0.37 pp` agentic and `−0.24 pp` tools at `α=0.25`; worse at
   `α=0.50`), and `T=2` with `T^2` scaling swamped top-1 CE (`kl_loss` 5–10 vs
   `ce_loss` 0.9–1.9, losing `−2.7` to `−3.8 pp` across all slices). Sampled
   decoding was not separately scored; opt-in `Distillation` support remains
   in `bitdraft/` (`alpha=0` default = 0 overhead), and 100K replay does not
   need `soft.bin`.

## Artifact disposition

Retain receipts, logs, verified exports, and `score_summary_kl1229.json` under
`artifacts/kl-screen-1229/`. Throwaway `5.1 GiB` `.pt` checkpoints were deleted
after export verification; `fused-soft64-{d1,d2}` (`~10.3 GiB`) can be retired
once no further soft-target checks are requested.
