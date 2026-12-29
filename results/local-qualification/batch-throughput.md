# NVFP4 throughput by concurrency

2026-12-28. Keep drafting at one and two requests on this short workload.
At four and eight, the optimized target alone still wins. Keep the private
patch for review. Do not promote it or use these exposed DEV numbers for
release claims.

## Synchronized requests

RTX 5080, 64 exposed prompts, greedy cap 128, forward and reverse orders.
Pool 16,370 output tokens per arm over the summed HTTP wave wall seconds,
excluding warmup. Use GPU top-1, consistent decode 32 and zero prompt cache
on both sides. The optimized target here ran without graph caching.
Adaptive drafting used the private kernels, packing, depth up to three
and graph caching. The comparison measures the combined change.

| Requests | Optimized target | Earlier best W1_M | Adaptive W1_M | Adaptive WSP65 | W1_M vs optimized target |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 236.3 | 384.4 | 393.4 | untested | +66.5% |
| 2 | 424.1 | 480.5 | 497.6 | untested | +17.3% |
| 4 | 668.1 | 517.9 | 611.7 | 585.9 | −8.4% |
| 8 | 872.0 | 548.5 | 676.1 | 642.6 | −22.5% |

Rates are tokens per second. Earlier best means the best fixed depth
tested per width. Most of the gain over that drafter survived at fixed
depth two with the optimized kernels and graph caching off, at 608.5
and 674.7 tokens/s for four and eight requests. The extra gain from
adaptive depth and caching together was under 0.6% at both widths.

The initial recurrent-state optimization failed greedy parity. The final
revision fixed a second state-index reset. The harness checked greedy
signatures live. Only wave summaries and logs survived for this grid.
The parent rechecked tasks, token totals, native acceptance counters,
server exits and runtime witnesses, including controls with switches off.
Individual grid responses cannot be independently rechecked offline.

## Staggered requests

Four slots, initial starts spaced 80 ms apart, then immediate replacement.
Use 24 short and eight longer prompts, cap 128, four balanced arm orders,
alternating prompt direction. Each arm produced 16,356 tokens across four
runs. Divide by summed first-start to last-finish time. The earlier
target ran at 547.9 tokens/s, the optimized target at 571.5 and that
same target with graph caching at 586.2. Adaptive W1_M reached 552.5
with 65.0% acceptance. Its apparent 0.8% edge over the earlier target
became a 5.7% deficit against the matched cached target. That target
won every repetition. The gap depends on arrival pattern and workload.

After the first baseline cell, a JSON reader rejected the saved array.
Verified and retained that complete cell and resumed with the next one.
All 512 saved responses matched the archived greedy signatures. Recomputed
the requests, counts and elapsed times, and verified nonzero cache hits
only in the two cached arms and depth adaptation only in the drafted arm.

## Artifact disposition

The runtime owner retains the private source at revision
`e82b4ec90f41c00bb0d7526e0bec32aafd2b53cd`, patches, builds, validation
runs and logs in `artifacts/batch-1228/throughput/`. Retain the baseline
in `artifacts/overnight-1228/lead/fixedtop/`, the reference responses
used by `bench_bt.py` and `artifacts/foundation-1228/lead/throughput-paired/`
through the integration decision and parity rerun. No raw files retired.
At BitDraft revision `a9bb92ce`, run `artifacts/foundation-1228/lead/check_batch.py`
with the project interpreter and `PYTHONPATH=.`, once with `wave` and
once with `stagger`, to recheck the saved results.
