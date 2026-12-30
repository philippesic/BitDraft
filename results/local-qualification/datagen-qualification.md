# Datagen qualification and full-budget prompt weighting (F088)

December 29, 2026, RTX 5080, `0a94c243`, unified `runtime-v15` (`fffc2848`).
**Keep natural window weighting (`C_core`), promote persistent `replay-fuse`,
and qualify `B8_qual` long/sampled writing on `runtime-v15`.** All 1,024
512/384-cap DEV scoring requests matched target outputs with zero drift.

## Fast production datagen qualification

1. **Persistent `replay-fuse` (`Check A`):** Ran `bitdraft replay-fuse`
   (persistent `runtime-v15/helpers/bin/binary-capture`, inline CUDA FP16
   fusion, `discard_raw=True`) across 8 approved control shards (**64 real
   NVFP4 records**, `145,021` tokens, mean `2,266` tok/rec).
   - **0-ULP parity:** **64/64** `fused.f16` files matched the archived
     two-step fused outputs byte-for-byte (`0` mismatches, `0/18,954` greedy
     differing tokens, `25/25` EOS agreements, `0` leftover `layer-*.f16`
     files, `TrainingCorpus(verify=True)` passed all 64 rows).
   - **Throughput:** **45.20s** (`3,208.4` tok/s, `1.416` rec/s), projecting
     **17.7 hours** for 100K records at `C_core`'s `2,046` mean tok/rec on one
     RTX 5080 (down from ~61h with per-shard model reloads; ~4–5h on H100/A100)
     with `< 1.5 GiB` peak raw scratch instead of `7.62 TiB`.
2. **Concurrent `B8` writer parity (`Check B`):** Ran 24 approved NVFP4
   `control/train.jsonl` rows (`order_seed=9410`, `first=64`, caps `384`×1,
   `512`×13, `768`×7, `1536`×3; **16 greedy + 8 seeded sampled `0.7/0.9`**,
   5 prompts ≥4K tokens, `11,874` answer tokens) on `runtime-v15` with
   `forbidden_ids=[248045, 248066, 248067]`, `slot_context=18432`,
   `context_checkpoints=false`, `GGML_CUDA_DECODE_CONSISTENT=32`.
   - **Exactness:** **24/24** exact token and stop matches for both `B8_min`
     and `B8_qual` against `B1_ref` across all greedy and sampled rows.
   - **Runtime witness:** `BITDRAFT_GPU_TOP1_TRACE=1` on `B8_qual` logged
     `compact_batches=15`, `fallback_ineligible_batches=2138`,
     `fallback_nonfinite_batches=0`.
   - **Throughput:** `B1_ref` **183.7** tok/s (`64.6s`), `B8_min` **395.3**
     tok/s (`2.15×`), `B8_qual` **403.7** tok/s (`2.20×`, projecting **31.5h**
     for 100K records on one 5080).

## Full-budget prompt-cap screen (512/384-cap DEV)

Both capped variants reused the approved v4 `d1-s8101` / `d2-s8102` fused
corpora at full `C_core` update budget (`2,031` / `2,005` updates, identical
calibration `0f3ceb46...`, `0/4` CUDA allocator warnings):
- `D_cap128_think384`: cap non-thinking prompts at 128 windows and thinking at
  384 windows (`65K` windows, holding thinking at **20.7%** vs. `C_core`'s
  21.8% while lifting tools 2.2× and agentic 1.5×).
- `D_cap128_all`: uniform 128-window cap on all prompts (`56K` windows, **8.0%**
  thinking, no 32-window starvation on unfinished reasoning).

Each cell reports `Δacc` in percentage points vs. paired `C_core` (mean of two
draws with 10,000-draw paired family 95% CI) and geometric HTTP speed ratio
(`runtime-v15`, B1, depth 3, reversed draw-2 order, 1,024 measured requests):

| Arm | General (53 @ 512) | Thinking (12 @ 512) | Agentic (23 @ 512) | Tools (40 @ 384) |
| --- | ---: | ---: | ---: | ---: |
| `C_core` baseline | 42.84% (365.6 tok/s) | 59.40% (453.5 tok/s) | 62.86% (226.4 tok/s) | 86.99% (495.0 tok/s) |
| `D_cap128_think384` | **−0.56** `[−0.95, −0.18]` (−0.66%) | −0.26 `[−0.98, +0.47]` (−0.21%) | −0.44 `[−1.35, +0.40]` (−0.30%) | −0.34 `[−1.32, +0.60]` (−0.26%) |
| `D_cap128_all` | **−0.87** `[−1.32, −0.40]` (−1.08%) | −0.29 `[−1.59, +1.06]` (−0.31%) | +1.02 `[+0.27, +1.76]` (`+2.11`/`−0.07`) | −0.28 `[−1.37, +0.89]` (−0.23%) |

**Interpretation:** The earlier `+6.34 pp` tool gain at 1/4 budget (`861`
updates) vanished once `C_core` reached full update budget (already **86.99%**
on tools at `495.0` tok/s). Discarding ~70% of unique training windows to
cycle ~2–2.5 epochs over capped prompts significantly hurt `general` on both
draws (`−0.56` to `−0.87 pp`) with no tool gain and an inconsistent agentic
split. Keep natural weighting.

## 100K storage & permissive source audit

- **1 TB projection breakdown:** `77.6%` (`757 GiB`) is prompt activations and
  `22.4%` (`219 GiB`) is answers; `agentic` (`406 GiB`), `documents` (`253 GiB`),
  and `structured` (`49 GiB`) account for `72.5%` of total fused size.
- **Supply ceilings & vetted additions:** Local `swe-rebench` caps at `3,133`
  clean instances (`3.1%`) and tightened `OASST2` at `1,362` 3-turn trees
  (`1.4%`). Permissive additions vetted for Philip's decision to keep the
  loadout intact: `nvidia/SWE-Hero-openhands-trajectories` (CC-BY-4.0, 11.8K
  unique issues → clears 12K agentic with `swe-rebench`) and
  `OpenAssistant/oasst1` (Apache-2.0); `SWE-smith` (Claude 3.7) and wholesale
  `smoltalk` (DMCA math + Llama 3.1) were rejected.
- **Soft-target KL readiness:** `native/capture.cpp` and `replay-fuse` already
  capture and preserve `soft.bin` (`+1.1%–3.6%` at 100K; `227 MB` for v4).

## Artifact disposition

Retain receipts and reports in `artifacts/datagen-qual-1229/` (`check_a_report.json`,
`check_b_report.json`) and `artifacts/screens-1229/` (`exposure_audit.json`,
`score_summary_phase1.json`, verified exports and logs). Redundant raw 8-tap
`layer-*.f16/.f32` binaries inside `artifacts/foundation-1228/runs/integrated-v4/*/raw/`
were deleted with Philip's approval (+185 GiB freed, all metadata and fused
corpora verified intact).
