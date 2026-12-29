# Three-label admission gained little on the four-bit pilot

On 60 DEV prompt families and two training shuffles, requiring three consecutive
target labels instead of fifteen improved greedy acceptance by **0.11 percentage
points** at the primary 512-token cap. The adjusted interval spans −0.21 to +0.41.
The extra windows cost 24% more update time. Keep the fifteen-label control for
the next comparison. The binary model could respond differently.

## Outcome

Measured 2026-12-26 on one RTX 5080. Each trained drafter started from the
original BF16 source and reproduced all 69 Baseline tensors on export before
the first update. Each pass used the [same 928 captures](../fresh-bank/result.md).
The control and the expanded recipe each scored the first three labels of a
window. The control required fourteen matching transitions and the expanded
recipe required two. The final available label can stop the chain.

| One complete pass | Fifteen required | Three required |
|---|---:|---:|
| Prompts contributing updates | 910 | 928 |
| Eligible windows | 309,139 | 387,401 |
| Scored labels, with repeats | 927,417 | 1,162,203 |
| Adam steps | 5,796 | 7,092 |
| Physical batches | 6,143 | 7,561 |
| Steps requiring more than one batch | 259 | 346 |
| Most steps from a single prompt | 27 | 27 |
| Update seconds, seeds 8101 / 8102 | 627.7 / 627.3 | 780.8 / 780.9 |
| Training process seconds, seeds 8101 / 8102 | 887.7 / 815.3 | 1,053.4 / 986.6 |

Update seconds measure successful updates. The process clock sums recorded
attempts, including startup and checkpoint work. It excludes separate DEV
runs and time between attempts. Seed 8101 stopped at a quarter pass and
resumed. Seed 8102 ran through in one attempt per arm and reversed training
order. These are observed costs for these schedules.

### Acceptance

Percent of proposed tokens accepted, pooled within each arm. Every row has
one freshly measured target, one stock Baseline and both trained models.
All 60 tasks matched the target's greedy token, text and stopping signatures
in each comparison. The 128-token run produced 7,215 tokens per arm and
the longer run 25,003. Stock counts replicated per request across seeds.

| Checkpoint | Cap | Baseline | Fifteen | Three | Three minus fifteen, points |
|---|---:|---:|---:|---:|---:|
| Quarter, 8101 | 128 | 54.88% | 55.78% | 55.48% | −0.29 |
| End, 8101 | 128 | 54.88% | 56.06% | 55.42% | −0.64 |
| End, 8102 | 128 | 54.88% | 55.41% | 55.62% | +0.21 |
| End, 8101 | 512 | 55.77% | 55.96% | 56.08% | +0.12 |
| End, 8102 | 512 | 55.77% | 55.89% | 55.98% | +0.09 |

All short responses were prefixes of the corresponding longer responses.
54 of 60 reached the short cap and 36 reached the long cap. The short
comparison changed sign with the seed. Counting the two caps or seeds as
independent prompts would overstate the evidence.

| End contrast at 512 tokens | Mean change, points | Adjusted 95% interval |
|---|---:|---:|
| Fifteen minus Baseline | +0.16 | −0.35 to +0.69 |
| Three minus Baseline | +0.26 | −0.21 to +0.76 |
| Three minus fifteen | +0.11 | −0.21 to +0.41 |

Resample whole prompt families within category 10,000 times with seed 31701.
For each draw, recompute ratios of sums within each fit, then average the
two paired differences. Both seeds use the same sampled families. Percentile
limits use a Bonferroni adjustment for the three contrasts at the primary cap.
Intervals condition on these two fits, the runtime and this prompt mix.

## Execution and restart checks

The four-slot worker divides each same-trajectory group of up to 58 windows
into batches allowed by the 3 GiB activation budget. It normalizes by the
whole group and clips and steps Adam once. The 15 GiB device budget held
throughout. Peak allocated memory across the four fits was 13,153,540,096
bytes. Planned anchors matched actual journal entries exactly. Every eligible
anchor appeared once per pass. No update failed or was discarded.

Before these trials, a separate seed chosen by geometry (8205) put a
five-batch update into the first 32 updates. Three steps split, one into five
batches. The 39 batches scored 5,283 labels. Resuming after update eight
matched the uninterrupted run on the 44 model tensors, 132 Adam tensors,
both RNG states, cursor, last loss and all 69 exported tensors. This covers
a planned restart.

### Review on 2026-12-26

The first report overstated restart coverage. Five batches was the maximum
for the three-label view. Both full15 passes reached six batches in an
update. The planned restart did not exercise that case.

The [bank review](../fresh-bank/result.md#follow-up-review-on-2026-12-26)
identified one malformed sampled ToolACE prompt. In each seed it contributed
90 of 927,417 labels in one of 5,796 full15 updates and 681 of 1,162,203
labels in four of 7,092 three-label updates. These fractions describe exposure.
Only a matched retrain could measure the effect on acceptance.

Reconstructing the eligible anchors independently from saved token streams
and replay labels matched every journaled exposure in all four fits. All
nine saved states had finite model and optimizer tensors, nonnegative Adam
second moments and matching step counts. The CPU recheck (`../fresh-bank/review.json` in `archive/pre-cleanup`)
also reconciled 3,920 measured requests and 56 warmups across the 11 training
and WSP panels. The minimum measured drafter count was 21 proposals per
request. Recomputing 10,000 paired draws per cap reproduced the published
marginal and adjusted intervals. These checks use the original timings.

## Scope and decision

The two recipes use the same target vocabulary head (Q6_K), plain Baseline
feed-forward tables, decay by position, 3e-5 peak feed-forward rate, 1e-5
norm rate and cosine schedule with 2% warmup rounded down. Each schedule
covers one full pass. The extra windows change both exposure and update count.
The comparison cannot isolate a particular label, grouping change or data
source. Both fits use fresh data. Baseline also differs in training history.

Keep the expanded view opt-in. A one-point four-bit gain looks unlikely on
this mix. A small benefit remains plausible. This result cannot establish the
benefit of the new bank over the previous bank, binary QAT acceptance, task
quality or a serving speedup. The 320-family general DEV panel and public
gate were kept out of screening. No model was promoted or discarded.

## Evidence and reproduction

Measurements and identities (`result.json` in `archive/pre-cleanup`) bind the 5080, target, sources,
workloads, state and export hashes, exact per-source allocation, checks and
measurements. Under `artifacts/overnight-1226/`, the presets, ordered groups,
journals, model receipts and frozen sources are in `screen/qualify/`,
`screen/seed8101/` and `screen/seed8102/`. Training used b3b02bc5 and
its source digest `2e2a7fe5`. Native comparisons used local runtime
`76617d22`, 32K context, depth three, consistency 32, one slot and one warmup
per arm. The first order was target, Baseline, fifteen, three. The second
swapped the trained arms.

Run `PYTHONPATH=. .venv/numerical-clean/bin/python -B artifacts/overnight-1226/fit_record.py --both --check`
from the root. This rechecks the retained journals, paired native results
and intervals. It does not repeat training. The input receipt includes all
928 identities. The full15 recipe has 18 zero-window inputs.

## Artifact disposition

On December 28 Philip approved retiring 7,424 raw layer arrays from
`artifacts/overnight-1226/screen/replay/` (80.2 GiB). The verified
loader reopened all 928 fused rows and counted 387,401 min3 windows.
Fresh fusion requires teacher replay from the 116 retained stream shards.
Retained the pilot bank, writer streams, capture metadata, fused features, inputs,
qualification states, trained checkpoints and exports, and quarter and
end DEV evidence in the local directory above. Store retention rotated
intermediate recovery states during training. Arbitrary intermediate steps
cannot be resumed. The planned quarter and final publications for 8101
and final publications for 8102 remain available. No release artifact changed.
