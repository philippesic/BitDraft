# Overnight 1.3 R&D Integration & Qualification (F091)

December 30, 2026, RTX 5080, `17c8c4a0` + verified overnight worktrees, `runtime-v15` (`fffc2848`) & combined C++ patches (`f4ff9b3` + `21b100bb`).
**Merged full A8 (`col_gptq`) training, unified A8/guarded compact export + fast GGUF I/O, opt-in greedy B1 `q8_rs_cg0` flags, and verified C++ target-table guard + `fast_topp` v2 patches.**

## 1. Full A8 training & unified export stack (`6e910de3`)

- **Full A8 training (`gate_up_bits=8` + `calibration_policy: {"mode": "col_gptq"}`):** Two-draw v4 DEV (`1,408` req, `0` greedy diffs) reached `44.36% / 61.87% / 65.10% / 87.39%` (general / thinking / agentic / tools), gaining `+1.22 / +1.21 / +2.07 / +1.10 pp` over matched A4 (`+0.35 / +1.34 / +0.72 / +0.23 pp` beyond free 12-byte `a8zero`) with `0%` kernel latency overhead (`6.118 ms/vr`).
- **Unified export & compact packaging:** Fast zero-copy GGUF I/O (`34.63s → 17.76s` full 248K load+export, `48.52s → 3.25s` shortlist build), unified W1Ax/WSP contracts, `a8-export`/`a8-verify`, and guarded `derived65k` shortlists (`185.1 MB` `W1_A8` default; `130.7 MB` unpolished `WSP` size-only due to `+0.175 ms/draft` / `−4.23%` general speed tax). End-to-end CPU seam test verified trained full-A8 `col_gptq` (`w1ax_gain != 1`) → guarded `derived65k` → verify.

## 2. Full 128-family greedy B1 `q8_rs_cg0` confirmation (`pueue 1229`)

Paired `OFF → ON → ON → OFF` ABBA via `python -m bitdraft compare` on frozen `runtime-v15` with trained full-A8 `d1-s8101-T_a8_colgptq_lr025` + 65K shortlist (`d=3`, `GGML_CUDA_DECODE_CONSISTENT=32`, `--cache-ram 0`, `0/128` output or draft-count diffs, `24/24` `/proc/<pid>/environ` witnesses, `12/12` `BITDRAFT_CUDA_WITNESS` active ON / absent OFF, `+4 MiB` VRAM):

| Slice (`N @ cap`) | `W1_A8` OFF → ON (tok/s) | `W1_A8` Δ (95% CI) | `target` Δ | Control drift | Diffs |
| --- | ---: | ---: | ---: | ---: | :---: |
| `general` (`53 @ 512`) | `363.53 → 373.13` | **+2.64%** `[+2.27, +3.13]` | +1.43% | +0.05% | `0/53` |
| `thinking` (`12 @ 512`) | `454.19 → 467.60` | **+2.95%** `[+2.19, +4.03]` | +1.86% | −0.68% | `0/12` |
| `agentic` (`23 @ 512`) | `227.49 → 229.82` | **+1.02%** `[+0.50, +1.50]` | +1.69% | −0.62% | `0/23` |
| `tools` (`40 @ 384`) | `492.30 → 502.97` | **+2.17%** `[+1.89, +2.48]` | +1.22% | −0.75% | `0/40` |

Merged as opt-in `"runtime_env": "b1-greedy-q8-rs-cg0"` (leaving `qualified_runtime_env(1)` untouched for sampled/suite13/gate paths).

## 3. Target-table guard + fast CPU `top-p` v2 (`pueue 1230`–`1231`)

Built fresh Blackwell `sm_120a` copy of `runtime-v15` (`fffc2848`) + [target-table-guard.patch](../../native/target-table-guard.patch) (`f4ff9b3`) + [fast-topp-v2.patch](../../native/fast-topp-v2.patch) (`21b100bb`). Closed every open gate with `0` parity diffs across all regimes (`top_k=0`):
- **`binary-verifier-test` (`COMMON_SAMPLER_TYPE_TOP_P`, 6 cases + full-vocab rejection):** `0` diffs (`OFF` vs `T=1` vs `T=2`).
- **Guarded compact A8 `W1_M`/`WSP` smoke:** `0/4` diffs across 12 checks, `2/2` mismatched-table refusals (`rc=1`), greedy `T=0` 100% bypassed.
- **Live `post_sampling_probs=True`:** `0` token / `0` probability diffs (`9/9` checks).
- **Multi-slot `B4` sampled parity (`8` cleared prompts, `W1_M d=2`):** `0/8` diffs (`B4 v2 == B4 v15` and `B4 == B1`), **`+33.02%`** (`T=1`, `399.65` vs `300.45 tok/s`) and **`+38.73%`** (`T=2`).
- **Symmetric ABBA complete-request throughput (`0/44` diffs, bracket spreads `−0.61%..+0.02%`):**
  - Normal 12 prompts (`T=0.7, p=0.9`, incl. `oasst2`): **`+21.00%`** (`T=1`) / **`+25.00%`** (`T=2`); `v2 OFF`: `+0.01%`.
  - High `top_p=0.99` (`B2`): **`+30.13%`** (`T=1`) / **`+31.83%`** (`T=2`) (`+31.54% / +34.25%` with `k_max_fast_buf=8192`).
  - Forced tail `B1` (`W1_M`) / `B7` (`target`): **`+6.47%`** / **`+6.36%`** (`T=1`) — zero regression vs `v15`.

## 4. Tools-only `depth=5` & closed negative hypotheses

- **Short greedy B1 tools `depth=5`:** `+14.17%` (`W1_A8`, 40 prompts, `+100 MiB`, `−0.16%` drift) and `+12.53%` (`WSP`); loses outside short greedy B1 tools (`−5.2%` gen, `−7.8%` ag, `−17.6%` B2).
- **Closed stops (do not re-fund):** Post-hoc WSP MSE/KL/STE polish, `cal_bridge_l02`, late `fc` taps, `blk.32` MTP hybrids, `GCE`/`QEAL` losses, folded attention LoRA, 4-bit hidden-state teacher, naive A8 QAT without column calibration, NVFP4 TC IMMA, `WIDE_MMVQ_MIN=4`, frozen `v15` `backend_sampling`, `cg_cache2`, `batch_argmax`, `ngram`, `Q1_0`, and `ema35`/`conf35` depth heuristics.

## Artifact disposition

Retain `artifacts/night-1230/` and the qualification receipts under the private worktrees (`t3-98b17970-4423cf09893d564f/artifacts/b1-abba/live-128/` and `t3-ee090e67-f8f8f1a5df561ff1/artifacts/runtime-v16-cand/`) until `runtime-v16` is promoted into `artifacts/runtime-v16/` and obsolete worktrees are retired. Frozen `artifacts/runtime-v15/` remains unmodified (`9/9` SHA-256 verified).
