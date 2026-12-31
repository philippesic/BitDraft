# BitDraft 1.3 Release & Screening Board

## Goal

Track every remaining feature screen, decision, and release gate for BitDraft 1.3
(Qwen3.5-4B NVFP4) in plain English — grouped by what blocks final training vs.
what can be shipped independently in the runtime — with difficulty, time
estimates, and live status. Rewrite in place as items land or get rejected.

## Authorized

- **2026-12-30.** Train and ship full 8-bit activation W1_M (`col_gptq`
  calibration, `185 MB` unpacked default with guarded 65K shortlist; `131 MB`
  WSP size-only). Publish the 100K training dataset to Hugging Face (permissive
  sources only; `commitpackft` and `WildChat-4.8M` excluded).
- Keep `heldout24` strictly out of training, calibration, and selection.
- Local 5080 GPU jobs serialize via `jobwatch`; Colab uses 1 active GPU at a
  time via [hosted Colab MCP](glimmer-recovery.md#state). Explicit go required before costly compute
  (>1 GPU-hour) or production training.

## Done when

All chosen pre-training screens are decided, the 100K production drafter is
trained and exported, all chosen runtime speedups are merged, and the final
5-way release evaluation passes with clean isolation and publication artifacts.

## State

2026-12-31. [Glimmer development](glimmer-recovery.md) is the active track.
The Qwen items below are fallback context.

2026-12-30. Philip authorized minimal local retention. Removed generated
banks, checkpoints, models, runtime builds and environments across the
checkout and experiment worktrees. Previous local artifact paths below
are historical. Retained source, Git history, uncommitted work, whiteboard
and compact research records under `artifacts/minimal/`. Restore dependencies
and reacquire weights before running. Exact checkpoint restarts are unavailable.

2026-12-30. Philip chose 10,000 records for the Glimmer screening bank.
At 2,048 tokens per record, budget 129 GiB for full-width grouped INT8
features alone. Generation has not started. Keep IQ3 development-only.

2026-12-30. Philip restricted IQ3 to development only. Exclude IQ3 answers,
hidden states, labels and derived caches from training, including small fits.
Keep calibration and training banks on the chosen production target precision.
Qwen4 work is paused. Glimmer is a feasibility screen only. The drafter
architecture and full migration remain open.

Local screen complete in `artifacts/minimal/glimmer/batch-fusion.md`.
Short IQ3 requests favored drafting at B1–2, marginal at B4, off at B8.
Greedy drift prevents qualification. Full-width grouped INT8 gave 0.63%
normalized reconstruction error on a development segment. No IQ3 training data retained.

2026-12-30. Philip chose grouped INT8 (`int8_g128_sqrt_v1`) as the default
for cached fused training features. Token labels stay unchanged. The fusion
projection and width remain open. The codec is on the research branch.
Glimmer acceptance versus FP16 remains unmeasured on the production target.

Updated 2026-12-30. Core training stack, fast sampling, and 500K source pins
are done; 500K prompt bank build is currently running on CPU.

### 1. Prereqs Before Final 100K Training (Recipe, Data & Architecture)

| Item | Impact | Effort | Est. Time | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| Full 8-bit activation training (`col_gptq`) | Drafter quality | — | — | **Done** | Merged on `main`; clear #1 baseline across all slices |
| Weight slot #1 higher in training loss (`tau=1.5`) | Drafter quality | Easy | — | **Ready to merge** | `+0.49 pts` general (`+2.4` reasoning, `+1.1` code); tested on branch, waiting for bank build to finish |
| 500K prompt bank build & isolation audit | Data prereq | — | Running | **In progress** | Running on CPU (`bank-13-500k-v2`); blocks final 100K selection |
| Confirm `tau=1.5` on 2nd training draw | Drafter quality | Easy | ~20 min | **To screen** | Optional quick 2nd-seed sanity check on 5080 |
| Training batching, cooldown & 2× faster striding | Training speed + quality | Easy | ~1 hr (5080) / ~2 hr (Colab) | **To screen** | Script ready: 4-seq batching, clean cooldown, non-overlapping stride-3 (`-53%` steps) |
| Progressive 1-bit annealing (`RelaxQAT`) | Drafter quality | Easy | ~45 min | **To screen** | Pure PyTorch, zero C++ changes; soft-to-hard 1-bit schedule |
| Last-layer 4-bit hybrid (`L0–L4` 1-bit, `L5` 4-bit) | Drafter quality | Medium | ~1–1.5 hr | **To screen** | `~214 MB` total; ~10-line C++ relaxation + 1 pilot fit |
| Extra 1-bit capacity on top 10% neurons (`1.5×` RNS) | Drafter quality | Hard | ~1 hr offline / ~3 hr e2e | **To screen** | Beat `2×` uniform width in offline MSE checks; needs kernel timing if quality wins |
| Suffix-copy drafting (`CoPyro`) | Drafter quality | Hard | ~1.5 hr offline / ~3.5 hr e2e | **To screen** | Feeds prompt suffix copies into draft slots; needs train + runtime wiring |
| Final 100K data generation + production QAT run | Release model | Hard | ~1–2 days GPU | **Blocked** | Needs 500K bank + final training/arch recipe locked + explicit go |

### 2. Serving & Runtime Speedups (Independent — Can Screen Anytime)

| Item | Impact | Effort | Est. Time | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| Exact greedy B1 kernel flags | All-model + BitDraft | — | — | **Done** | Merged (`+1.0%` to `+3.0%` across all 4 slices, `0` diffs) |
| Fast CPU `top_p` sampling + target-table guard | All-model sampled speed | — | — | **Done** | Merged & promoted to `runtime-v16` (`+22.8%` sampled, `0` diffs) |
| Tools-only draft depth 5 | BitDraft tools speed | — | — | **Done** | Merged (`+14.2%` on tools) |
| Compact shortlist rows (B1) + depth-5 wider NVFP4 | BitDraft + all-model | Easy | ~15 min | **Ready to merge** | Verified (`+0.25–0.35%` general, `+1.52%` stacked on tools `d=5`, `0` diffs) |
| Confidence-based adaptive draft depth | BitDraft speed | Easy | ~1 hr | **To screen** | Top-1 vs top-2 margin (`~0 µs`, `0.90` AUROC); projected `+10–21%` on code/tools/reasoning |
| Fix drafter 0% CUDA graph reuse | BitDraft speed | Easy | ~45–60 min | **To screen** | Rebuilds graph `100%` of steps (`~0.33 ms/round`); add 2nd small scheduler |
| 5-warp quantized drafter matmul (`Q4_K K=2560`) | BitDraft speed | Medium | ~1.5–2 hr | **To screen** | Fixes 75% idle threads on 60% of every draft round (65K head + attn) |
| Recurrent state-replay (with prefill fix) | All-model + BitDraft | Medium | ~2.5–3.5 hr | **To screen** | Layer 1 staged + prefill drag root-caused; saves `150–250 MB` VRAM, boosts `d=5` |
| Target FFN (`gate+up+SwiGLU`) + norm fusions | All-model + BitDraft | Hard | ~3–4 hr | **To screen** | Attacks main verification bottleneck (`434–623 GB/s` vs `870 GB/s` roofline) |
| Multi-slot scaling (`B2/B4/B8`) & shortlist sizing | Concurrency / size | Easy | ~1 hr | **To screen** | Cut short earlier; `24K–96K` shortlists already built |

### 3. Prereqs for Final Release & Evaluation

| Item | Impact | Effort | Est. Time | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| Wire `runtime-v16` into release eval runner | Release eval | Easy | ~30 min | **To do** | Add `runtime-v16` manifest support alongside `v15` |
| Lock 1.3 release verdict & pass/fail criteria | Release gate | Easy | ~20 min | **To decide** | Needs Philip sign-off before final runs |
| Final 5-way release eval + isolation re-audit | Release gate | Medium | ~4–6 hr GPU | **Blocked** | Needs final 100K model + locked runtime + verdict criteria |
| Publish model + 100K dataset to Hugging Face | Release | Easy | ~1 hr | **Blocked** | Needs final eval pass + explicit go |

### 4. Recently Rejected (Do Not Re-Fund)

- **Disable continuous batching at B1:** Literal no-op (`-0.1%` to `+0.0%`); earlier `+6%` was CPU noise.
- **`min_p` before `top_p` as silent default:** Faster (`+39.7%`), but changes sampled tokens (`11/12` diverge); opt-in preset only.
- **Wider NVFP4 kernel at depth 3:** Regressed `-0.1%` to `-1.0%` at `d=3` (keep gated to `d>=5` only).
- **Unfreezing all continuous training LRs (`gain`/`midpoint`/`scale`/`clip`):** Hurt thinking acceptance `-0.78 pts` (if revisited on 500K, test `clip`-only).
- **Per-group grad clip (with unfrozen LRs):** Sub-additive offline, dipped tools.
- **Disabling column calibration on `ffn_down`:** Recovered documents/reasoning, but lost `-0.77 pts` on agentic (`tau=1.5` fixes them better).
- **Looped/weight-tied drafters & Blackwell LUT kernels:** Sequential latency / tensor-core mismatch.
- **Earlier closed dead ends:** Post-hoc WSP polish, top-64 KL (`T=1/2`), `0.125×` LR, prompt caps, `Q1_0`, `ngram`, `ema35`/`conf35`, `blk.32` MTP hybrids.

## Next

1. Once `bank-13-500k-v2` finishes, merge `tau=1.5` and the verified B1 runtime flags onto `main`.
2. Decide which screening sprint to run next:
   - **Quickest ROI (~2–2.5 hr):** Adaptive depth + drafter CUDA graph reuse on 5080, plus training batching/cooldown/striding on Colab in parallel.
   - **Full pre-train sweep (~7–9 hr):** Run all remaining items in Sections 1 & 2 before locking the final 100K training run.
