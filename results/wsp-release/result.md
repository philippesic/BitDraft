# WSP reduces W1_M to 166 MB and retains 95.3% of general throughput

On 2026-12-25 the packed WSP model passed the Q4_K_M release gate against both released
DFlash and the trained 4-bit control. It saves 113,491,936 bytes against original W1_M.
Original W1_M remains faster across all seven scenarios.

## Outcome

On general prompts WSP accepted 50.2% of drafts, down from 51.8% for W1_M. It accepted
1.50 tokens per round and emitted 2.50 including the target token. The file shrank 40.6%.
The following ratios use generated tokens divided by total HTTP request seconds.

| Workload | WSP tok/s | vs target | vs DFlash (95% CI) | vs control | vs W1_M (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| General | 342.85 | 1.586× | 1.007× (1.004–1.011) | 1.009× | 0.953× (0.952–0.954) |
| Thinking on | 418.27 | 1.917× | 1.036× (1.033–1.038) | 1.025× | 0.958× (0.957–0.959) |
| Sampled | 234.00 | 1.361× | 1.007× (1.004–1.010) | 1.006× | 0.967× (0.966–0.968) |
| Long input | 170.26 | 1.241× | 0.986× (0.983–0.989) | 0.988× | 0.959× (0.957–0.962) |
| Agentic replay | 75.59 | 1.133× | 1.058× (1.051–1.066) | 0.995× | 0.985× (0.981–0.989) |
| Tool calls | 374.67 | 1.924× | 1.238× (1.213–1.264) | 1.005× | 0.961× (0.958–0.965) |
| Unseen tool format | 384.55 | 1.820× | 1.027× (1.012–1.038) | 1.013× | 0.960× (0.956–0.963) |

| Concurrent requests | Target only | 4-bit control | W1_M | W1_M WSP | WSP vs target |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 196.3 | 309.3 | 320.7 | 304.2 | 1.549× |
| 2 | 328.6 | 416.7 | 430.7 | 408.4 | 1.243× |
| 4 | 475.3 | 517.6 | 530.8 | 496.9 | 1.045× |
| 6 | 563.8 | 564.7 | 575.9 | 545.4 | 0.967× |
| 8 | 643.2 | 583.5 | 588.2 | 558.6 | 0.868× |
| 12 | 702.1 | 586.5 | 579.8 | 553.0 | 0.788× |

The second table reports aggregate tokens/s for 64 mixed DEV prompts capped at 128 tokens,
averaged over two arm orders with shared KV and default CUDA dispatch. At six requests
WSP lost to the target. [Batch measurements](batch.json) also include consistency 32 at
1, 2, 4 and 8 requests and a separate 32-prompt, 512-token, single-pass long workload.
Default dispatch changed some greedy outputs. Both consistency passes matched at batch
one. Concurrent outputs could differ even with consistency enabled.

## Scope and limitations

One RTX 5080, full CUDA offload, one request at a time for the main comparison, 32K context,
consistency 32 and depth three. The same v13 build ran all arms. Each completed 2,406 requests
on 1,922 prompts from SPEED-Bench, SWE-rebench and BFCL. All 1,680 greedy outputs per drafter
matched the target. The sampled workload used 242 prompts and three seeds with native verifier
qualification. This does not establish identical sampled text or assess answer quality.

We rebuilt the evaluation from pinned sources because the original manifest was unavailable.
All 120 BFCL prompt lengths matched retained logs in order, but byte identity with the old
workload is unconfirmed. The public target also changed. Compare arms within this run.
The original four-bit control matches W1_M’s data, update budget and 65,536-token shortlist.
WSP combines mixed-precision projections, 24,576 vocabulary rows and additional fitting.
These results cannot assign its speed or acceptance change to any one component.
File size excludes the target and working memory.

## Decision

Release WSP as the compact model and keep W1_M for peak throughput. Long inputs fell
1.4% below released DFlash. The [gate](../../benchmarks/definitions/release-gate-v1.json)
permits this regression within its guardrails. The unseen tool format is reported separately
and does not determine the verdict.

## Evidence and reproduction

- [Comparison](comparison.json) contains all arm hashes, request counts, tokens, times,
  acceptance and paired intervals. [Verdict](verdict.json) records drift and both pass
  decisions. The 95% intervals use 2,000 paired bootstrap draws over source groups within
  category strata. General stock-vs-stock drift was 1.00007×.
- Build [runtime v13](https://github.com/philippesic/llama.cpp/commit/6dcd2a8a625b248903c78f7c9cb85e4097b5a33c)
  using the [build instructions](../../release/RUNTIME.md). Use the [server command](../../README.md#quick-start)
  and Unsloth Qwen3.5-4B-Q4_K_M.gguf revision
  `e87f176479d0855a907a41277aca2f8ee7a09523`. Follow the
  [benchmark guide](../../docs/benchmarks.md) and [control setup](../../release/CONTROL.md).
  The WSP CUDA launch marker appeared only on the WSP arm. The independent
  [decoder](../../release/wsp/README.md) checks packed weights. Across 25 matrices at
  1, 4, 15, 17 and 32 positions, maximum relative L2 error was 5.27e-7 for direct
  projections and 2.20e-4 for the tiled path.
- Rebuilt the v13 archive with CUDA 13.1 and ran four DEV prompts capped at 64 tokens.
  All four matched target text. Only the drafter logged packed launches. The independent
  decoder reproduced the full reference SHA256 using this build.
- The [data card](../../release/DATA_CARD.md) details the TRAIN-only selection and
  80-step hidden-state fit. The earlier [compression study](../weight-space-programming/result.md)
  used a simulator. Its exploratory weights and the initial runtime pilot are excluded here.

## Artifact disposition

Keep the released files and source under `artifacts/release/wsp13`, base files in
`artifacts/release/hf-staging`, and selected weights, training inputs, exporter and checks
in `artifacts/wsp-clean`. Retain the reconstructed workload, executed scripts, native logs
and per-request records under `artifacts/update-gate` and `artifacts/update-batch` for
paired reanalysis. The interrupted drift run, rejected reconstruction and pilot remain
separate for provenance. Local training captures and evaluation prompts are not distributed.
The missing original manifest prevents exact replay of the original benchmark from this record.
