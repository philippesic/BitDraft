# Draft depth by concurrency on the RTX 5080

2026-12-28. For short NVFP4 requests, retain depth three for one request,
test depth two for paired requests, and include target-only routing at
four or eight. Keep the public comparison fixed at depth three. This is
an exposed DEV screen. It does not qualify a dynamic serving policy.

## Full-request throughput

Tokens divided by summed HTTP wave spans, including prompts, excluding
server startup and one separate warmup. Target-only ran at 221.5, 384.9,
576.8 and 723.2 tokens/s for 1, 2, 4 and 8 simultaneous requests.

| Requests | Drafter | Depth 1 | 2 | 3 | 4 | 5 | 7 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Stock | 257.7 | 302.2 | 329.2 | 330.6 | 327.2 | 286.2 |
| 1 | W1_M | 287.3 | 337.7 | 352.5 | 349.4 | 337.9 | 288.6 |
| 1 | WSP | 281.6 | 330.6 | 337.6 | 335.9 | 323.3 | 278.8 |
| 2 | Stock | 347.0 | 380.2 | 386.5 | 339.6 | 337.6 | 302.6 |
| 2 | W1_M | 394.8 | 430.4 | 416.4 | 359.3 | 343.2 | 307.6 |
| 2 | WSP | 389.1 | 422.4 | 398.8 | 344.6 | 332.1 | 294.2 |
| 4 | Stock | 398.2 | 400.6 | 406.9 | 371.6 | 358.2 | 310.5 |
| 4 | W1_M | 468.2 | 452.7 | 440.3 | 387.5 | 366.4 | 312.2 |
| 4 | WSP | 458.0 | 439.1 | 423.1 | 369.2 | 352.9 | 298.4 |
| 8 | Stock | 420.0 | 423.2 | 405.6 | — | — | — |
| 8 | W1_M | 487.9 | 473.0 | 444.7 | — | — | — |
| 8 | WSP | 479.8 | 458.7 | 422.4 | — | — | — |

At depth three the stock, W1_M and WSP drafters respectively accepted
55.96%, 50.51% and 48.13% of proposals. At one request W1_M beat stock
by 7.1%. At two requests, switching to depth two improved W1_M by 2.4%
and 4.4% in opposite orders and WSP by 6.8% and 5.1%. The exploratory
paired 95% intervals were +2.1 to +4.6% and +4.2 to +7.7% respectively
(10,000 bootstrap draws over 32 intact waves, both orders together).
The 2% per-order criterion is for follow-up. No multiplicity adjustment
or independent confirmation. Stock depth four at B1 changed sign between
orders. Even the fastest B4 and B8 drafters trailed target alone.

## Correctness and limits

Job 929 found target signature drift on eight of eight W1_M depth-five
requests at B8, first differences at indices 10–103. This can put 48
verification positions in one batch. Job 930 matched all 88 outputs
including B4 depth seven and B8 depth three. The mechanism causing drift
is unconfirmed. Omitted cells exceed 32 potential verification positions.

Job 932 used the [fixed sampler](stock-sampling.md), separate KV, context
32K, greedy, prompt cache off, consistency 32. The same 64 development
inputs (48 general and 16 authored, cap 128) ran in forward and opposite
orders. All 8,576 measured signatures matched the target and all proposal
and acceptance counts repeated at matching depth, including under slot
changes. The legacy harness diagnostic compares counts to archived depth
three, so changes at other depths are expected. A separate audit replayed
the actual request, response and wave receipts. The 64 prompts and two
orders are the sampling units relevant to generalization. Recheck on
longer, sampled, agentic and continuous arrivals before choosing a router.

## DFlash 2 at a longer cap

Job 934 compared the [oneiron-dev DFlash 2 export](https://huggingface.co/oneiron-dev/Qwen3.5-4B-DFlash2-GGUF)
at revision `5253639948c42e6aeae90ed58914635125b26ff4` to fresh controls
on 48 general DEV prompts at B1, cap 512. Each configuration ran twice
in opposite orders. The server selected DFlash with an eight-position
block. The model declares a top-16 selector. We did not independently
instrument that selector. The other drafters used depth three.

| Drafter | Depth | Accepted / proposed | Full-request tok/s |
| --- | ---: | ---: | ---: |
| None | — | — | 229.0 |
| Stock | 3 | 56.20% | 354.4 |
| W1_M | 3 | 50.79% | 379.1 |
| DFlash 2 | 2 | 64.17% | 326.3 |
| DFlash 2 | 3 | 53.80% | 339.7 |
| DFlash 2 | 4 | 45.58% | 340.5 |
| DFlash 2 | 5 | 39.25% | 330.9 |
| DFlash 2 | 7 | 30.69% | 288.8 |

All 768 outputs matched the target. Counts repeated for each configuration.
Even the fastest observed DFlash 2 depth trailed stock by 3.9% in both
orders (paired 95% interval −6.3% to −1.8%) and W1_M by 10.2%.
High proposal acceptance at depth two did not yield the fastest responses.
Deprioritize this export for this workload. The comparison does not
establish how a retrained architecture or another runtime would perform.

## Wider binary FFN kernel

Job 937 exercised only the narrow kernel at B4 depth three. Job 942
checked the actual number of rows with CPU dispatch and GPU execution
counters for W1_M and WSP. At depth three each drafter launch took at
most four positions, even at B8. Both modes recorded zero wide launches.
B1 depth nine and B1/B2 depth fifteen reached ten and sixteen positions.
Both wide operations executed with the switch enabled, never with it
disabled. All 160 responses matched the target with identical counts
at equal depth. Instrumented timings cannot establish a kernel speedup.
Defer it for current serving depths. Retest if a future runtime groups
drafter work from multiple slots into one operation.

## Artifact disposition

Philip owns the retained private receipts in
`artifacts/overnight-1228/lead/{pilot,edge,broad}/`. Keep the failed
pilot, all raw timings, preflight, `depth.py`, `report.py`, the pinned
`stock-concurrency-1227/fixed/` build and `nv-study-1227/` inputs until
independent confirmation and review. Parent checkout 369ae18d at launch.
With the lead environment sourced, reproduce offline with
`python "$D/report.py" broad`. No released defaults changed.

Keep `lead/d2pilot/`, `lead/d2long/`, `lead/d2.py` and the private
`lead/newD2.gguf` (SHA-256 prefix `e6a4d0ba`). Replay the longer
comparison with `python "$D/report.py" d2long`.

Retain `lead/tiles.py`, `lead/tile-proof/`, `lead/tilefix.py`,
`lead/tile-diagnostic/` and the private `tile/` build and patch.
