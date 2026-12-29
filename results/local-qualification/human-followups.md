# Does training on later human turns improve follow-up drafting?

2026-12-29. Keep the current human conversation mix. We found no
reliable gain from replacing opening turns with follow-ups in a sample
rich in human conversations. Both arms used the same human families.
This comparison cannot tell us how much human data to use overall.

## What changed

In each of two disjoint training draws, 125 of 484 records came from
OASST2. We swapped the first request for a later turn with its history
from the same conversation. The other 359 records stayed fixed.
The median prompt length in the swapped subset rose from 33 to 345
tokens on draw one and from 36 to 283 on draw two. Target replies
also changed. Each pair matched windows, labels, optimizer updates
and learning rate exposure per record. Only four of the 250 pairs
used thinking mode.

The short DEV screen used Qwen3.5-4B NVFP4 on the RTX 5080, one
request at a time, depth three and at most 128 generated tokens.
Acceptance changes are follow-up training minus opening-turn training
in percentage points. Each draw changed both training seed and subset.

| Primary scenario | Families | Draw 1 | Draw 2 | Mean | Adjusted interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Follow-ups | 27 | −0.47 | +0.08 | −0.19 | −1.31 to +0.97 |
| General | 53 | −0.37 | +0.81 | +0.22 | −0.63 to +1.02 |

The independent intervals use 100,000 paired family resamples with
both draws together and adjust for 12 comparisons. The standard
stratified interval was unavailable for follow-ups because just one
prompt was a writing task. The table uses unstratified resampling for
that panel. Stratifying the remaining 13 conversation and 13 multilingual
cases gave −1.32 to +0.98 points. Agentic results remain inconclusive.
The overlapping 19-family multilingual subset lost 0.25 points and
leaves the separate multilingual check open.

## How much of the slowdown repeated?

Initial follow-up throughput fell 2.83%, from 273.90 to 266.14 tokens/s
across both draws. The extra ten verification rounds explained about
64 ms of the 689 ms difference at the control's average cost per round.
That prompted a separate timing check.

We repeated the same 27 prompts in eight fresh sessions, with the
target first. The control ran before the treatment in sessions one and
four within draw one, with the order reversed on draw two. Each speed
is total tokens divided by total HTTP wall time. The geometric mean
of the eight paired speed ratios was 0.9963. Follow-up training was
slower in all eight sessions, by 0.06% to 0.76%. The losses averaged
0.57% and 0.18% by draw and 0.44% and 0.31% by order. No group
reached the 2% threshold set before the repeat. The original magnitude
was sensitive to the run. The repeat adds timing evidence only.

## Longer replies

December 29. Two matched draws at a 512-token cap verified all 162
requests on the same 27 families. Of those families, 23 extended beyond
128 and 17 hit 512. The acceptance difference was −0.29 points on the
first draw and +0.23 on the second. The mean was −0.03 points with a
pointwise 95% interval of −0.52 to +0.49. The change from the short result
was +0.17 points, with bounds −0.39 to +0.73. The throughput change
averaged −0.18%. There is still no clear reason to prioritize later
turns over openings at this mix.

Both intervals used 100,000 paired family resamples. Fixing the counts
at 13 conversation, 13 multilingual and one writing family gave the
same longer interval to two decimals. The larger human test remains
separate from the [legacy contrast](long-greedy.md).

## Artifact disposition

Philip retains the four fits, exports and source replay through the 1.3
data decision. Jobs 1056 and 1057 trained the pairs. Job 1059 scored
2,274 requests on revision `76d35f9d`. All 736 greedy drafter responses
matched the target. The 1,170 sampled requests reused 65 families at
three seeds. Job 1062 repeated 648 greedy requests in 497 seconds.
The revision changed during the repeat only to record task status in
`e794bb54`. All repeated tokens, stops, draft counters and rounds matched.
Only drafter launches used the direct W1_M path and 65,536-token
shortlist. Cache RAM was zero and decode consistency was 32.

From the project root set `B=artifacts/foundation-1228` and
`V=$B/lead/mix-score-review`. Keep `$B/human-live-v4/`,
`$B/lead/shortfall-check/mix-ready/`, the replay inputs, runtime,
shortlist, `$B/mix-score-v4/{prepared,sessions}-human_boost/` and
`$V/human-order/`. Verify with
`sha256sum -c "$V"/human_boost-{approved,results}.sha256 "$V"/human-order/frozen.sha256 "$V"/human-order-results.sha256`.
Run `.venv/bin/python "$V/verify_scores.py" human_boost` and
`.venv/bin/python "$V/check_order_repeat.py"` to recompute the primary
and timing results. No artifacts removed.

Keep `$B/morning/long-human/` and the 512-token session receipts.
`bash "$B/morning/long-human/env.sh" verify` rechecks the measurements
and both resampling schemes on the pinned checkout at `ca8a46b2`.
