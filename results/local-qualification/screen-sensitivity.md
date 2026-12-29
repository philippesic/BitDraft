# How much can short DEV resolve?

2026-12-29. Keep the current controls for screening. Separate sampled
general and thinking cases in the interpretation, and check longer
generations before deciding on a training recipe.

## What the 128-token screen measured

The combined prompt and unfinished-reasoning caps lost 0.33 percentage
points on sampled acceptance. The general subset lost 0.08 points,
while the thinking subset lost 2.24 points, with losses of 2.86 and
1.63 on the two training draws. Thinking supplied only 14.8% of sampled
proposals. This is a secondary breakdown of the original 65 families.
The pooled sampled guardrail still passed under the original rules.

All 240 greedy and 432 sampled thinking responses across the recipe,
weighting and human comparisons reached the cap before closing reasoning.
These are repeated observations on 12 prompts. They measure early reasoning.
The greedy cap loss of 2.37 points persisted after dropping any one family.
The adjusted percentile interval was −5.21 to −0.16 points with category
strata and −5.87 to +0.14 without. Treat the loss as a risk signal.

The 23 agentic repositories form two groups of 10 and 13 by shared
passages in the identity check. Matched min3 gained 3.97 points in the
first and 0.94 in the second. The direction held in both groups, but
transfer to new prompt formats remains uncertain.

## Approximate sensitivity

These estimates describe the tested contrasts conditional on their
training draws and launches. Each row gives the approximate acceptance
change detectable with 80% power and the chance of detecting a true
one-point gain at the same adjusted threshold.

| DEV scenario | Families | Detectable change in points | Power at one point |
| --- | ---: | ---: | ---: |
| General | 53 | 0.98–1.38 | 42–82% |
| Thinking | 12 | 1.73–3.17 | 4–22% |
| Agentic | 23 | 2.10–4.49 | 2–14% |
| Human follow-ups | 27 | 1.32–1.96 | 15–46% |
| Tools | 40 | 1.38–3.00 | 4–42% |
| Structured | 29 | 1.75–2.36 | 9–23% |

These are planning estimates from paired family bootstrap standard
errors, a normal approximation and the original comparison factors of
12 or 18. Each of 100,000 resamples kept both fits and all sampling seeds
together. Singleton strata required an unstratified fallback. Direction
checks, correlated prompts and training variance can lower actual power.
Treat small unresolved effects as uncertain. Throughput also needs fresh
launches, as the [human repeat](human-followups.md) showed.

## Verification and limits

Rechecked 6,020 initial requests and 648 timing repeats across 42
sessions. All 110 drafter launches activated the direct kernel and
65,536-token shortlist, and all 50 target launches lacked them. There
was no observed protocol drift. The 184 short tasks had no collisions
among 2,364 normalized identities. The isolation review covered all
293 shard bindings and 2,321 admitted views, with five historical
exceptions still quarantined. Historical coverage remains incomplete.
The protected confirmation material stayed outside these measurements.

## Artifact disposition

Philip retains the private short sessions, isolation receipts and
analysis through the 1.3 decision. The audit ran against revision
`817e1ee5`. From `artifacts/foundation-1228/morning/` use the project
Python with `benchmark-audit/audit.py` to rebuild `effects.csv`.
The separate replay matched the table and log byte for byte.
`secondary.py weighting` and `secondary.py human_boost` recompute the
sampled splits and shared-passage checks. Verify `review-0057.sha256`
from the checkout root. No raw inputs or outputs removed.
