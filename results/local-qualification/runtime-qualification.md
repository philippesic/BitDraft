# Which existing runtime optimizations survive matched NVFP4 qualification?

2026-12-29. Keep all three experimental builds private until integration
review, and prioritize three clear winners: **GPU token selection at B1**
(+10.3% general, +11.6% thinking at 512 cap; +1.9%–3.5% on 8.8K–14.7K
long inputs), **consistent drafter batch packing (`p1f1`)** (+4.5% at B2,
+6.3% at B4, +7.4% at B8), and the **exact B4/B8 verification kernel
stack** (+23.5% at B4, +29.2% at B8, led by wide NVFP4 MMVQ at +13.6% /
+15.6%). Drop **adaptive depth** (flat vs fixed d2: +0.14% B4, +0.02%
B8) and **unsafe `p1f0` packing** (disqualified by count drift at B2, B4
and B8). Treat **graph caching** as low-priority (≤ +1.8% at B4 target;
flat at B2 and B8). On short general waves with the optimized stack and
graph cache 2, **W1_M beats target-only at B1 and B2 (+14.5%), while
target-only wins at B4 (+12.7%, W1_M −11.3%) and B8 (+33.8%, W1_M
−25.3%)**.

## B1 GPU token selection (`fixedtop`)

Paired reverse-order runs on Qwen3.5-4B NVFP4 at B1, depth 3, consistency
32, `--cache-ram 0`. General (20 families) and thinking (8 families) used
a 512-token output cap; long-input panels (13 families, 8,847–14,670
prompt tokens) used a 128-token cap. Every greedy contrast had **zero
signature differences and zero draft count differences**.

| Panel (cap) | Arm | Off → On (tok/s) | Speedup | 95% paired CI | p95 latency (s) |
| --- | --- | ---: | ---: | --- | ---: |
| General (512, 38/40 >128) | W1_M d3 | 371.7 → 410.0 | **+10.31%** | +9.46% to +11.27% | 1.609 → 1.482 |
| General (512) | Stock DFlash d3 | 358.7 → 398.2 | **+11.02%** | +10.04% to +12.04% | 1.630 → 1.493 |
| General (512) | Target only | 228.5 → 241.9 | **+5.83%** | +5.69% to +5.96% | 2.243 → 2.123 |
| Thinking (512, 16/16 >128) | W1_M d3 | 428.6 → 478.2 | **+11.58%** | +11.11% to +12.12% | 1.329 → 1.197 |
| Thinking (512) | Stock DFlash d3 | 402.8 → 451.1 | **+12.00%** | +11.37% to +12.70% | 1.421 → 1.285 |
| Thinking (512) | Target only | 229.2 → 242.6 | **+5.85%** | +5.74% to +5.98% | 2.291 → 2.150 |
| Long structured (128, 14 req) | W1_M d3 | 129.8 → 134.0 | **+3.22%** | +2.90% to +3.55% | 1.047 → 1.014 |
| Long agentic (128, 10 req) | W1_M d3 | 103.1 → 105.1 | **+1.90%** | +1.24% to +2.63% | 1.241 → 1.224 |
| Long general (128, 2 req) | W1_M d3 | 157.6 → 163.1 | **+3.46%** | — (1 family) | 0.815 → 0.788 |

**Sampled compatibility** (8 general tasks × 3 seeds × 2 orders = 48
requests per arm, temp 0.7, top-p 0.9): zero signature or count differences on both
target (`170.65 → 170.09 tok/s`) and W1_M (`229.31 → 230.24 tok/s`,
`44.94%` acceptance), confirming safe fallback when greedy compact
selection is ineligible.

## Drafter batch packing (`packing`, d3 factorial)

Forty general prompts (128-cap) across B1, B2 (20 waves), B4 (10 waves)
and B8 (5 waves) in reversed launch orders. Turning on
`PACK_FA_CONSISTENT` alone (`p0f0 → p0f1`) shifted acceptance slightly
(`46.84% → 46.58%`) and cost **−0.78% to −0.90%** across all widths.
Enabling packing without consistent attention (`p1f0`) caused count drift
against B1 at every batch width (22/80 at B2, 20/80 at B4, 32/80 at B8)
and was disqualified. At fixed consistent attention (`p0f1 → p1f1`),
packing had **zero signature or count drift** and improved throughput and
p95 latency at every width:

| Width | `p0f1 → p1f1` (tok/s) | Packing gain (CI) | `p1f1` vs target-only |
| --- | ---: | --- | ---: |
| B2 | 431.5 → 450.7 | **+4.45%** (+3.95% to +4.88%) | **+11.63%** (450.7 vs 403.7) |
| B4 | 452.2 → 480.8 | **+6.32%** (+5.23% to +7.26%) | −19.58% (480.8 vs 597.8) |
| B8 | 457.4 → 491.4 | **+7.42%** (+6.45% to +8.33%) | −34.99% (491.4 vs 755.9) |

## Verification kernels, adaptive depth and graph caching (`throughput`)

Using the same 40 general prompts (128-cap) with fixed d2 W1_M
(`57.87%` acceptance, zero signature or count drift across every exact
kernel step), individual conditional increments separated cleanly:

| Step (conditional increment) | B4 gain (CI) | B8 gain (CI) |
| --- | --- | --- |
| `base → q8` (Q8 reuse) | +0.85% (+0.63% to +1.08%) | +1.17% (+0.92% to +1.35%) |
| `q8 → state` (direct recurrent state) | +1.50% (+1.24% to +1.77%) | +1.56% (+1.35% to +1.74%) |
| `state → streams` (verification stream packing) | +2.95% (+0.36% to +6.36%) | +5.67% (+2.05% to +9.21%) |
| `streams → nv` (wide NVFP4 MMVQ) | **+13.64%** (+12.22% to +15.04%) | **+15.55%** (+14.02% to +17.21%) |
| `nv → exact` (wide Q6_K head) | +3.11% (+2.77% to +3.49%) | +3.01% (+2.76% to +3.25%) |
| **Full stack (`base → exact`, d2)** | **+23.47%** (469.7 → 579.9 tok/s) | **+29.23%** (494.0 → 638.4 tok/s) |
| Target-only (`target → optimized`) | +7.99% (599.1 → 647.0 tok/s) | +12.33% (758.1 → 851.5 tok/s) |
| `d3 → adaptive` | +4.44% (556.1 → 580.8 tok/s) | +5.86% (603.2 → 638.5 tok/s) |
| `exact d2 → adaptive` | +0.14% (−0.31% to +0.60%) | +0.02% (−0.46% to +0.61%) |

- **Adaptive depth is redundant vs fixed d2.** All of its gain over d3
  came from dropping from d3 to d2 (`57.87%` vs `46.84%` acceptance),
  not from runtime adaptation (`exact d2 → adaptive` had order reversals
  and CIs spanning zero at both B4 and B8).
- **Graph caching (mode 0 vs 2; four orders at B4/B8, two at B2):** On B4 target-only it
  gained **+1.76%** (`647.7 → 659.1 tok/s`, CI `+1.44% to +2.12%`) and
  +0.72% on B4 W1_M (`580.5 → 584.7`). At B2 (`−0.02%` target, `+0.19%`
  W1_M) and B8 (`+0.54%` target, `+0.17%` W1_M) CIs crossed zero.
- **Concurrency routing boundary (same optimized stack, graph cache 2):**
  At **B2**, W1_M d2 beat optimized target-only by **+14.53%**
  (`470.1 vs 410.5 tok/s`, CI `+9.67% to +19.63%`, p95 `0.631s vs 0.679s`,
  orders `+14.43% / +14.64%`). At **B4** (`584.7 vs 659.1`, −11.30%) and
  **B8** (`639.6 vs 856.0`, −25.28%), optimized target-only led on both
  throughput and p95 latency.

## Verification and limits

Four serialized GPU jobs on the RTX 5080 (boot `d3ef22aa-ae70-4556-abe7-52c6f15819c2`)
verified **5,896 measured requests** across 187 launches:
- `bd29runtime-pilot-114305` (job 1076, 33 cells, 248 req, 2m35s) and
  `bd29runtime-main-114630` (job 1077, 121 cells, 4,724 req, 30m39s),
  both audited cleanly via `morning/runtime/run.sh audit`.
- `bd29runtime-b2-pilot` (job 1078, 11 cells, 44 req, 33s) and
  `bd29runtime-b2-main` (job 1079, 22 cells, 880 req, 4m52s), both
  audited cleanly via `morning/runtime-b2/run.sh audit`.

Each build (`fixedtop`, `packing`, `throughput`) was evaluated separately
against its own control. Combined-build interactions, staggered/continuous
batching, 512-cap batched decoding, WSP weights and release-gate prompts
remain outside this screen.

## Unified `runtime-v15` build validation

On December 29 we merged the three qualified runtime winners (`fixedtop`
GPU token selection + `native/stock-sampling.patch`, `packing.patch`
with unsafe `p1f0` made unreachable by forcing `BITDRAFT_PACK_FA_CONSISTENT`
and `BITDRAFT_PACK_WSP_CONSISTENT` active whenever draft/process packing
is enabled, and the `throughput` exact verification kernel stack) into
`artifacts/runtime-v15` (`fffc2848`, 2m30s Release CUDA build) and added
`qualified_runtime_env()` in `bitdraft/config.py`.

A serialized 5080 check (`v15-validate-2`, job 1085, 2m32s, standard
`-b 512`, `--spec-draft-shortlist-request-rows 2048`, `--cont-batching
--no-kv-unified` at B>1) verified **zero signature drift and zero draft
count drift** across every B1, sampled, B2, B4, B8 and `p1f0`-lock cell:

| Regime (validation subset) | Base → Combined `W1_M` | Gain | Combined `W1_M` vs opt. target-only | Drift |
| --- | ---: | ---: | ---: | --- |
| B1 mixed (9 × 512-cap + 3 long, d3) | 308.7 → 335.4 tok/s | **+8.64%** | **+55.98%** (335.4 vs 215.0) | 0 sig / 0 cnt |
| B1 sampled (4 tasks × 2 seeds, d3) | 231.6 → 232.8 tok/s | +0.51% | — | 0 sig / 0 cnt |
| B2 general (16 tasks @ 128-cap, d2) | 420.0 → 518.9 tok/s | **+23.54%** | **+21.82%** (518.9 vs 425.9) | 0 sig / 0 cnt |
| B4 general (16 tasks @ 128-cap, d2) | 440.6 → 685.7 tok/s | **+55.64%** | **+1.26%** (685.7 vs 677.1) | 0 sig / 0 cnt |
| B8 general (16 tasks @ 128-cap, d2) | 453.8 → 776.0 tok/s | **+70.99%** | −14.31% (776.0 vs 905.6) | 0 sig / 0 cnt |
| B4 `p1f0` lock attempt (`PACK_FA=0`) | `PACK_FA` forced ON | — | 684.6 tok/s | 0 sig / 0 cnt |

Because drafter packing and target verification kernels accelerate
orthogonal halves of each step, combining them in `runtime-v15` lifted
B2/B4/B8 W1_M throughput multiplicatively and closed the B4 gap to
optimized target-only on this 16-prompt subset (full 40-prompt paired
reverse-order confirmation at B4 remains open before changing B4 routing
policy).

## Artifact disposition

Philip retains `artifacts/foundation-1228/morning/runtime/`,
`artifacts/foundation-1228/morning/runtime-b2/` (plans, frozen pins,
logs, sealed cell directories, `evidence.json` and `report.json`), and
`artifacts/runtime-v15/` (`source/`, `build/`, `helpers/`, `validate/`)
through the 1.3 decision. Verify from the checkout root with:

```sh
(cd artifacts/foundation-1228/morning/runtime && sha256sum -c frozen.sha256)
artifacts/foundation-1228/morning/runtime/run.sh audit main
(cd artifacts/foundation-1228/morning/runtime-b2 && sha256sum -c frozen.sha256)
artifacts/foundation-1228/morning/runtime-b2/run.sh audit main
```
