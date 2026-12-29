# Which data changes survived short DEV?

December 29, 2026. Keep the mixed teacher and conversational history
as controls. The short screen rejected 60% thinking prompts as a general
default. It found a thinking gain and a general regression in both draws.
The lower 30% setting remains a useful comparison. None of the four
decision contrasts passed every requirement.

## Paired results at 128 output tokens

Each row compares the first training choice with the second. Acceptance
is accepted proposals divided by all proposals. Differences are percentage
points. Mean gives equal weight to each draw. Speed is the geometric mean
of the within-draw ratios of complete-request tokens per HTTP second,
shown as a change. The last column is the scorer's adjusted 95% BCa
interval for the mean acceptance difference, with 10,000 paired family
resamples and a 12-comparison correction.

| Training choice | Primary panel | Draw one | Draw two | Mean | Speed | Interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| History vs issue only | Agentic | +0.48 | +0.80 | +0.64 | +0.18% | −2.57 to +5.12 |
| History vs issue only | General | +0.09 | +0.33 | +0.21 | +0.13% | −0.53 to +1.03 |
| Greedy vs mixed teacher | General | −0.05 | −0.51 | −0.28 | −0.11% | −1.17 to +0.54 |
| Greedy vs mixed teacher | Sampled | +0.18 | −0.12 | +0.03 | −0.02% | −0.46 to +0.47 |
| Thinking 30% vs 7% | Thinking | +1.09 | +2.00 | +1.54 | +1.29% | −0.49 to +3.60 |
| Thinking 30% vs 7% | General | −0.28 | −0.37 | −0.32 | −0.32% | −1.21 to +0.49 |
| Thinking 60% vs 7% | Thinking | +2.15 | +2.00 | +2.07 | +2.26% | +0.44 to +4.28 |
| Thinking 60% vs 7% | General | −0.63 | −1.30 | −0.97 | −1.24% | −1.79 to −0.15 |

The mixed control accepted 41.00% of proposals on general, 65.50% on
thinking and 64.86% on agentic cases. Corresponding pooled request rates
were 308, 407 and 140 tokens/s. The target alone reached 217, 223 and
114. These are single-request screening measurements of small fits.
Keep them separate from release comparisons and batched serving.

## How to interpret the trade

- **History.** Only 58 swaps affected the corpus and less than 1% of
  the selected windows changed. The 23 agentic families form two groups
  of 10 and 13 through shared identifiers. Acceptance changes were
  +0.05 and +1.15 points in the two groups. The history includes
  [formatting examples](swe-format.md). The screen cannot isolate
  the benefit of conversation state.
- **Sampling.** The mixed teacher supplied 93,251 sampled windows.
  Removing them also changed distinct label coverage from 433,584 to
  437,620 positions. The two tiny sampled effects had opposite signs.
  Keep this inconclusive even though the agentic secondary panel rose
  1.29 points. Its throughput changed by −0.03%.
- **Thinking.** At 30%, thinking consumed 59% of the selected windows,
  reaching 84% at 60%. The [exposure audit](training-exposure.md)
  shows how extensively these changes redistributed the budget. At
  60%, tools also lost 1.98 points. Sampled general lost 0.65 while
  sampled thinking gained 2.20, for a combined −0.35. At 30% the
  corresponding changes were −0.19, +1.41 and −0.01. Every thinking
  answer hit the 128-token cap before the close marker.
- **Coverage.** History and thinking still lack their dedicated
  long-input guard. Among 13 overlapping cases with at least 8,192
  input tokens, the three respective changes for history, 30% and 60%
  were +0.97, −0.25 and −2.39 points. These cases cannot clear that
  guard. Longer output on the same inputs addresses another question.

The legacy follow-up contrast and direct 60% vs 30% comparison were
exploratory. Use the [larger paired human test](human-followups.md)
for the follow-up question. Both exploratory results remain in the
independent tables. Repeated sampling, related tasks and different
training seeds on different draws limit inference about new workloads.

## Verification

Twelve [budget-matched fits](fit-health.md), two training draws, six
variants per draw. General and thinking covered 53 and 12 families.
Agentic, tools, follow-up and structured covered 23, 40, 27 and 29.
Sampled reused the first 65 at seeds 8101–8103. Jobs used the RTX
5080, Qwen3.5-4B NVFP4, depth three, one slot, cache RAM zero and
decode consistency 32. The target ran first. Drafter order reversed
on draw two. A fixed 65,536-row shortlist and direct W1_M execution
were witnessed on all 96 drafted launches and absent on all 16 target
launches. WSP was inactive.

All 2,576 greedy and 2,730 sampled measurements passed. Greedy outputs
and stops matched the prior targets exactly. Sampled outputs also
matched for these seeds. This observation provides no general sampling
guarantee. Raw request and response fingerprints, native counters,
rounds, panel membership, training evidence and distinct exports passed
verification. An independent calculation reproduced pooled rates and
computed 100,000 paired resamples for a percentile cross-check.

## Artifact disposition

At revision `809ac2ce` under local `artifacts/foundation-1228/`, Philip
retains `mix-score-v4/` sessions, prepared inputs, analysis, verification
and draw manifests for core6, with all training sources, checkpoints
and exports, through the 1.3 decision. No cleanup. Preserve the unmodified
checkout's code digest for the original run. Check `lead/mix-score-review/`
lists `core6-approved.sha256` and `core6-results.sha256`, then
`morning/core-rates.sha256` from the repo root. Use the project Python
with CUDA hidden to run `morning/panel-receipts.py core6 12` and
`morning/core-rates.py verify`. Keep the 243 reserve cases unexposed.
