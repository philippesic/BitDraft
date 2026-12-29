# Which training windows should the four-slot drafter admit?

2026-12-28. Keep the three-label threshold for the data screens.
With training exposure held fixed, it raised agentic acceptance by
2.32 percentage points across two seeds. Neither seed showed a broad
speed advantage. Use the matched budget for comparisons. The case
for spending another 20% on all eligible windows remains open.

## What changed

Every window trained three predictions. The stricter rule required
15 valid labels to admit a window and then used only three. The
matched rule admitted windows with at least three valid labels while
keeping the strict rule's counts per record, update order and learning
rate schedule. Both used 516,660 labels in 1,770 updates per seed.
Unrestricted min3 used 624,879 labels in 2,050 updates and also changed
the share of sampled responses. Its updates took 402 seconds on average
versus 335 seconds for matched min3. See the [fit checks](overnight-writer.md#first-complete-recipe-fit).

All six fits used draw one, the same calibrated initializer, 116-window
logical batches and half rates. A second training seed repeats one data
draw. It does not independently replicate the data selection.

## Short DEV measurements

RTX 5080, Qwen3.5-4B NVFP4, one request at a time, greedy, depth three,
128 output tokens maximum. Each cell for a drafter shows acceptance
(accepted tokens divided by proposed tokens) and complete-request tokens/s.
Rates use total output tokens divided by total HTTP wall time across
both seeds within each scenario. Target alone is in tokens/s.

| Scenario | Families | Target | Strict 15 | Matched 3 | All 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agentic | 23 | 113.26 | 62.56% / 138.10 | 64.88% / 137.53 | 64.46% / 138.33 |
| Multi-turn follow-up | 27 | 220.61 | 27.33% / 261.50 | 27.78% / 261.41 | 28.54% / 264.14 |
| General | 53 | 217.05 | 40.21% / 298.85 | 40.25% / 298.82 | 40.53% / 299.74 |
| Structured | 29 | 144.07 | 66.78% / 195.10 | 66.24% / 194.04 | 66.39% / 193.15 |
| Thinking enabled | 12 | 223.22 | 66.19% / 402.26 | 65.61% / 399.53 | 65.22% / 398.27 |
| Tools | 40 | 209.58 | 85.16% / 405.19 | 85.64% / 405.03 | 85.57% / 406.18 |

## Interpretation

Agentic acceptance improved by 2.74 and 1.91 points at matched exposure.
Dropping any single repository left a gain of 1.89 to 2.62 points.
Accepted tokens per verification round rose from 1.865 to 1.934.
There were 36 fewer verification rounds over 46 requests, yet prompt
processing accounted for 64% of wall time. The server reported 31 ms
less prediction time and 169 ms more prompt time in total. HTTP time
increased by 139 ms. The speed difference changed direction between
seeds. The adjusted speed interval spans a 1.10% loss to a 0.47% gain.

On follow-ups, unrestricted min3 beat strict admission by 1.20 acceptance
points and about 1% in observed throughput. At matched exposure the
acceptance difference was only 0.45 points and changed sign between
seeds. No scenario separated unrestricted and matched min3 on acceptance
at the unadjusted 95% level. The unrestricted run also trailed strict
admission by 0.97 points on thinking and about 1% in speed on structured
tasks. All 12 thinking requests per seed hit the cap. The structured
speed difference reversed between seeds. Check both on longer prompts
and an independent draw before adopting a production recipe.

The analysis resampled paired prompt families with both seeds together.
It used category strata except for follow-ups, where one writing family
required an unstratified bootstrap. Each metric adjusts for three
comparisons across six scenarios. The 10,000-draw results were checked
with 200,000 independent resamples for acceptance. The adjusted 95%
BCa intervals were +0.32 to +5.17 points for matched agentic and
+0.07 to +2.26 for unrestricted follow-ups, both versus strict admission.
These intervals reflect prompt variation conditional on the two fits.
Seed and drafter order changed together, limiting timing conclusions.
No stock drafter, WSP, production gate, reserve, long or sampled run
entered this comparison.

## Artifact disposition

Philip retains the private inputs, six fits and receipts under
`artifacts/foundation-1228/` through the 1.3 recipe decision. No cleanup.
Run 1053 took 1,022 seconds for ten sessions on revision `3e79b606`
with the private launcher `recipe-score-v4/run-d1-sessions.sh` and
the fixed concurrency runtime `b53e59896c24` on driver 595.112.07.
The runtime loaded the 65,536-row shortlist and fused W1_M kernel on
all 30 drafter launches and neither on the ten target launches. Decode
consistency was 32 with cache RAM zero. Target ran first. Drafter order
reversed on seed 8102. All 1,104 speculative outputs matched the target
exactly, including stop type. All 184 target outputs repeated across seeds.

From the repository root, set `B=artifacts/foundation-1228` and
`S=$B/recipe-score-v4`. Verify `$S/receipts/d1-outputs.sha256` and
`$B/lead/score-review/current.sha256` with `sha256sum -c`.
Use the project interpreter on `$S/cli.py verify-sessions --manifest
$S/prepared-d1/manifest.json --sessions-dir $S/sessions-d1`.
Run `$B/lead/score-review/verify-short.py` to reproduce the independent
raw request checks, timing decomposition and acceptance intervals.
Keep `recipe-live-v4/run/`, the fixed sidecar, original DEV workload
files, audited replay, plans and preflight receipts with these records.
