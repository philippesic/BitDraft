# Output cap sensitivity on DEV

December 27, 2026, RTX 5080. **Quarantined historical diagnostics only.**
The [reverse audit](isolation.md) found a TRAIN token match and a
repository shared with WSP ranking on two DEV tasks. Do not use this
panel to select models or tune caps. The caps change speed estimates. The order of
W1_M, published WSP and stock stayed the same in all 24 cells. There
is no evidence here that a 2,048-token thinking run captures complete
answers. Even at 4,096 every thinking request ran to the limit. Long
requests amortize prefill as their caps rise. On follow-ups, just two
continued beyond 512 and the later proposals were unusually easy.

These 52 inputs have distinct keys from the public and reference
panels of the [1.3 suite](../../docs/evaluation.md#compact-bitdraft-13-nvfp4-suite).
General and sampled each draw two from each of six bank domains,
thinking draws three each from reasoning and code, long uses six 7.5–9.4K
bank documents, agentic six native histories, tools six native DEV tool
cases and multi four authored follow-ups on frozen target answers.
These small DEV slices characterize sensitivity only. They differ from
the public source mix. Sampled uses four prompts per seed. Each cap ran
as a separate complete HTTP request with natural EOS and no cache.
Each arm completed 186 requests. All 414 greedy draft outputs matched
target tokens, text and stops. All 144 sampled pairs also matched on
these seeds. The separate CUDA verifier qualifies the sampled policy.

| Slice | Cap | Hits | Target tok/s | Stock × | W1_M × | WSP × | Stock % | W1_M % | WSP % | Continued | Tail % stock / W1_M / WSP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| general | 256 | 11/12 | 223.1 | 1.427 | 1.518 | 1.484 | 50.0 | 45.0 | 43.1 | – | – |
| general | 512 | 7/12 | 226.8 | 1.458 | 1.557 | 1.527 | 51.1 | 45.9 | 44.3 | 11 | 52.5 / 47.0 / 45.9 |
| general | 1024 | 5/12 | 227.8 | 1.486 | 1.577 | 1.557 | 52.4 | 46.6 | 45.6 | 7 | 54.5 / 47.8 / 47.7 |
| general | 2048 | 1/12 | 228.6 | 1.518 | 1.611 | 1.586 | 54.5 | 48.5 | 47.4 | 5 | 62.6 / 55.9 / 53.9 |
| sampled | 256 | 8/12 | 175.3 | 1.210 | 1.349 | 1.327 | 40.7 | 43.4 | 41.2 | – | – |
| sampled | 512 | 5/12 | 177.4 | 1.251 | 1.367 | 1.343 | 44.0 | 44.2 | 42.2 | 8 | 51.1 / 45.6 / 44.0 |
| sampled | 1024 | 1/12 | 179.0 | 1.292 | 1.392 | 1.371 | 47.8 | 46.4 | 44.5 | 5 | 57.1 / 51.6 / 49.8 |
| sampled | 2048 | 0/12 | 179.1 | 1.296 | 1.396 | 1.377 | 48.1 | 46.7 | 44.7 | 1 | 56.3 / 54.4 / 51.7 |
| thinking | 512 | 6/6 | 229.4 | 1.788 | 1.933 | 1.911 | 71.1 | 66.3 | 65.0 | – | – |
| thinking | 1024 | 6/6 | 230.6 | 1.762 | 1.915 | 1.893 | 69.1 | 64.8 | 63.7 | 6 | 67.2 / 63.3 / 62.5 |
| thinking | 2048 | 6/6 | 230.2 | 1.790 | 1.949 | 1.919 | 71.0 | 66.8 | 65.3 | 6 | 72.9 / 69.0 / 66.9 |
| thinking | 4096 | 6/6 | 228.3 | 1.832 | 2.001 | 1.972 | 74.0 | 70.2 | 68.7 | 6 | 77.2 / 73.8 / 72.3 |
| long | 256 | 5/6 | 155.5 | 1.250 | 1.310 | 1.295 | 53.4 | 50.1 | 48.6 | – | – |
| long | 512 | 5/6 | 178.8 | 1.319 | 1.387 | 1.362 | 52.7 | 48.5 | 46.7 | 5 | 51.9 / 46.8 / 44.6 |
| long | 1024 | 2/6 | 193.0 | 1.365 | 1.454 | 1.429 | 51.9 | 48.5 | 46.9 | 5 | 51.0 / 48.5 / 47.2 |
| multi | 256 | 3/4 | 220.4 | 1.523 | 1.608 | 1.599 | 57.6 | 51.4 | 51.2 | – | – |
| multi | 512 | 2/4 | 225.9 | 1.544 | 1.645 | 1.605 | 57.8 | 51.9 | 49.8 | 3 | 58.1 / 52.4 / 48.2 |
| multi | 1024 | 1/4 | 227.0 | 1.623 | 1.749 | 1.707 | 62.1 | 57.1 | 55.1 | 2 | 75.7 / 74.9 / 73.4 |
| agentic | 256 | 1/6 | 95.7 | 1.099 | 1.217 | 1.214 | 54.4 | 79.6 | 79.6 | – | – |
| agentic | 512 | 0/6 | 109.1 | 1.143 | 1.267 | 1.261 | 56.5 | 75.8 | 75.8 | 1 | 64.8 / 64.4 / 64.4 |
| agentic | 1024 | 0/6 | 109.1 | 1.142 | 1.265 | 1.263 | 56.5 | 75.8 | 75.8 | 0 | – |
| tools | 128 | 4/6 | 207.6 | 1.617 | 1.892 | 1.876 | 71.0 | 79.6 | 78.6 | – | – |
| tools | 256 | 2/6 | 214.8 | 1.725 | 2.012 | 1.995 | 75.2 | 83.1 | 82.1 | 4 | 85.0 / 91.0 / 90.3 |
| tools | 512 | 1/6 | 217.5 | 1.790 | 2.102 | 2.071 | 77.7 | 86.1 | 84.0 | 2 | 87.4 / 97.9 / 91.1 |

Rates divide total emitted tokens by summed request wall time. Multipliers
are relative to target-only. Percentages divide accepted by proposed drafts.
The first row in each slice is early acceptance. Later tail cells use the
incremental native counts of requests continuing past the preceding cap.
Every shorter token sequence was an exact prefix at the next cap.
Counter differences include any end-of-block effects at the cap. No
timing came from clipping a longer answer.

## Artifact disposition

Philip owns `artifacts/suite13/validation/dev/`, its prepared inputs and
the CUDA receipt in `artifacts/suite13/sampler/`. Retain them through
the 1.3 release decision to replay the full suite report. Jobwatch 925
used the locally edited runner before commit 5735e1c5, then passed
independent receipt verification with that commit. The private
`dev-report.json` is a derivation from the same sessions. Regenerate
the full report with the [suite command](../../docs/evaluation.md#running).
