# How much does launch noise move identical-model throughput?

2026-12-29. Back-to-back identical launches stayed within 0.85% across
all 32 scenario-level comparisons, with zero pairs reaching 1%. Launch
order added no systematic bias above 0.19%. Treat sub-1% single-session
speed shifts as noise; balanced multi-launch moves above roughly 1% stand
above ordinary same-boot jitter on this host, though occasional larger
outliers (such as the unrepeated −2.83% [human follow-up](human-followups.md)
reading) still require balanced fresh-launch repeats before claiming a
serving regression or gain.

## Identical-model pairs

Each of 24 fresh sessions served the NVFP4 target first, followed by two
identical launches (`repeat_A` and `repeat_B`) of the pinned
`C_human_boost` drafter using the same GGUF, 65,536-token shortlist,
depth three, one slot, `--cache-ram 0` and `GGML_CUDA_DECODE_CONSISTENT=32`
at a 128-token cap. Four sessions per draw alternated `repeat_A` first
and `repeat_B` first across both training draws (`d1-s8101`, `d2-s8102`),
yielding eight identical-model comparisons per scenario.

| Scenario | Families | Median |Δ| | Max |Δ| | Order bias (2nd vs 1st) | Balanced pair range | Drafter speed range (tok/s) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| General | 53 | 0.13% | 0.56% | +0.01% | −0.13% to +0.30% | 305.48–309.26 |
| Thinking | 12 | 0.17% | 0.47% | +0.00% | −0.06% to +0.29% | 405.24–414.02 |
| Agentic | 23 | 0.33% | 0.70% | +0.08% | −0.32% to +0.36% | 139.44–140.95 |
| Tools | 40 | 0.46% | 0.85% | −0.19% | −0.65% to +0.27% | 410.55–416.82 |

No pair crossed 1%, 2% or 3% in any scenario (0/32 at each threshold).
Because `repeat_A` and `repeat_B` served the exact same weights and
greedy decoding matched identically, verification round counts differed
by zero on every request. Decomposing the remaining millisecond wall
differences with `timing_components.py` showed that 95–105% of the tiny
variation on general, thinking and tools came from prediction time per
round (`ms/round`), with HTTP overhead near zero. On long-prefill
agentic prompts, 45% came from prompt prefill and 55% from `ms/round`.

## Verification and limits

Jobs 1071 (pilot, sessions 1–3, 4m17s) and 1072 (sessions 4–24, 30m01s)
verified 3,072 measured greedy requests (2,048 drafted, 1,024 target) on
the RTX 5080 during boot `d3ef22aa-ae70-4556-abe7-52c6f15819c2`. Every
drafter launch verified exact command equivalence (apart from port),
active W1_M fused FFN and 65,536-token compact shortlist, inactive WSP,
reaped cleanup, exact response SHA-256, tokens, stop types and native
acceptance/proposal counts matching the archived `human_boost` reference.
All 24 offline negative checks passed before execution.

This measures single-slot, 128-cap greedy repeatability within one
continuous quiet-host window. It does not bound cross-boot, thermal-drift,
longer-output, sampled or batched multi-slot variance.

## Artifact disposition

Philip retains all 24 sessions, manifests, dry checks, logs and audit
outputs under `artifacts/foundation-1228/morning/timing/` plus
`artifacts/foundation-1228/morning/components-timing.json` through the
1.3 decision. Verify from the repository root with:

```sh
(cd artifacts/foundation-1228/morning/timing && sha256sum -c locked.sha256)
CUDA_VISIBLE_DEVICES="" .venv/bin/python artifacts/foundation-1228/morning/timing/audit.py all
CUDA_VISIBLE_DEVICES="" .venv/bin/python artifacts/foundation-1228/morning/timing_components.py timing
```
