# A larger WSP shortlist improved acceptance and left throughput flat

Deriving the original 24,576 vocabulary rows at startup saved **35,389,440
file bytes**. All 160 prompts retained the same per-request counts and greedy
outputs. Switching to 65,536 derived rows improved acceptance by about one
percentage point on both panels. Original W1_M still had the best measured
throughput. Keep the compact WSP option and the speed option separate.

## Outcome

Measured 2026-12-26 on one RTX 5080 with the same local v14 build and target.
Each entry shows the percentage of proposed tokens accepted. The two panels
were the [mixed triage and authored developer workloads](../fresh-bank/result.md).
The 100 authored cases are diagnostic examples. Neither panel is the release gate.

| Drafter | File MB | Mixed 60 | Authored 100 |
|---|---:|---:|---:|
| Baseline | 381.46 | 55.77% | 59.00% |
| W1_M | 279.43 | 51.23% | 53.33% |
| WSP stored 24,576 | 165.94 | 49.37% | 51.26% |
| WSP derived 24,576 | 130.55 | 49.37% | 51.26% |
| WSP reranked 24,576 | 130.55 | 49.19% | 51.64% |
| WSP derived 65,536 | 130.71 | 50.41% | 52.24% |

All 117 common tensor payloads and layouts matched across WSP variants.
The original stored variant also carries a Q4_K shortlist tensor. The
derived variant removes that tensor and requests reconstruction from the
target. Deriving 65,536 rows adds 163,840 file bytes over deriving 24,576.
The larger list contains all original IDs. The runtime allows 2,048
additional request rows per sequence under the same runtime policy.

### Changes relative to the original derived 24,576

| Change | Mixed acceptance, points | Authored acceptance, points |
|---|---:|---:|
| Increase to 65,536 | +1.03 [+0.81, +1.26] | +0.98 [+0.79, +1.17] |
| Rerank at the same size | −0.18 [−0.67, +0.25] | +0.38 [+0.22, +0.55] |

Intervals are marginal 95% paired percentiles using 10,000 draws of whole
families within category, seed 31701. Counts were identical in reversed
order. Orders do not add independent prompts. The larger list reduced
draft calls from 10,056 to 9,933 on mixed and from 17,295 to 17,097 on
authored. The lower call counts did not reduce request time.

| Output tokens per request-wall second | Mixed A / B | Authored A / B |
|---|---:|---:|
| Target alone | 204.95 / 204.29 | 214.20 / 214.26 |
| Baseline | 309.33 / 309.91 | 344.48 / 344.82 |
| W1_M | 330.60 / 330.28 | 365.99 / 366.10 |
| WSP stored 24,576 | 323.58 / 323.41 | 357.50 / 357.49 |
| WSP derived 24,576 | 323.77 / 323.60 | 357.54 / 357.58 |
| WSP derived 65,536 | 323.70 / 323.66 | 357.24 / 357.29 |

The reranked arm was added after the first mixed experiment. In the mixed
repeat, its 323.19 / 323.01 tokens per second trailed the paired original
derived control at 324.51 / 324.01. On authored prompts it reached
358.83 / 358.89. The apparent speed benefit did not transfer.

### Why the ranking needs a separate test

The existing reranked file changed 8,828 IDs. Its IDs matched the top 24,576
by frequency at distinct supervised positions in the historical 13,394-record
TRAIN mixture. Coverage of 8,985,510 labels rose from 93.10% to 97.36%.
The two DEV panels moved in opposite directions. Historical TRAIN frequency
alone is a poor basis for selecting this option.

The existing local files retain a common shortlist mixture field despite
different membership. The input used for the independent recount has digest
`88c2481a` and its historical target is `38742092`. The embedded field starts
with `8eead14b`. Treat the measured ID lists as authoritative for this
diagnostic. Regenerate accurate provenance before any packaging. The 65,536
list is the original W1_M list, not the top 65,536 from that recount.

## Scope and decision

Carry the 65,536 derived option for an acceptance-oriented WSP comparison.
Keep the original 24,576 ranking as the small working-set control and leave
the rerank open. This evidence covers the pinned compatible target only.
The file saving does not remove runtime row storage. No startup speed,
concurrency, sampled decoding, answer quality or release decision follows.
The [v13 release result](../wsp-release/result.md) remains the public comparison.
The earlier derived-row study (`../shortlist-derived-rows/result.md` in `archive/pre-cleanup`) used a
different drafter.

## Evidence and reproduction

Measurements (`result.json` in `archive/pre-cleanup`) bind all model digests, shortlist checks, runtime
source, counters, prompt and prediction times, workload identities, comparisons
and order. Native v14 `76617d22` used target `00fe7986`, full CUDA offload,
depth three, context 32,768, consistency 32, one slot, one warmup per arm and
one greedy pass per order. Baseline and target logs lacked the binary
and WSP launch markers. Binary arms showed the fused FFN launch and their
actual shortlist counts. Only WSP arms showed packed projection launches.

Each order began with a fresh target, then ran the listed drafters forward
or reversed. Every greedy output and stop matched the target. Output totals
were 25,003 and 43,985 tokens per arm, with 36 and 75 responses reaching the
512-token cap. Request-wall speed divides total output tokens by summed
request times including prefill, excluding warmup and server startup.
Counts compare accepted and proposed tokens, draft calls, output lengths and
cap hits per task. This does not prove identity of rejected token IDs.

Recheck the saved comparisons and summaries from the repository root with
`PYTHONPATH=. .venv/numerical-clean/bin/python -B artifacts/overnight-1226/short_record.py --check`.
The original tensor and TRAIN checks use `wsp_models.py` and `rank_review.py`
in that directory. The recheck authenticates their receipts without rebuilding
the files or rerunning the GPU measurements.

## Artifact disposition

Retained original local W1_M and WSP models, v14 startup variants, the
historical mixture and frozen native build. Under `artifacts/overnight-1226/`,
`shortlist/`, `authored-screen/` and `rank-repeat/` hold locked rosters,
verified summaries and scripts alongside the corresponding `shortA/B`,
`authA/B` and `rankA/B` result directories. No fork, model file or published
artifact was changed.
