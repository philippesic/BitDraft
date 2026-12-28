# Synthetic writer throughput

2026-12-28. Advance the eight-slot target writer to a real-data pilot
after clearance. Use single-request W1_M as an alternative for greedy
work. The screening program called HTTP completion and replay directly,
so actual bank creation, persistence, resume and data quality still need
qualification.

## Matched runs

Jobs 933 and 939 used the pinned NVFP4 target and fixed sampler on
the RTX 5080, 32K total context, separate KV, continuous arrivals,
no cache reuse, greedy consistency 32. Each synthetic panel contained
16 prompts, eight with thinking enabled, four sampled at temperature
0.7 and top-p 0.9. Greedy-only rows exclude these four prompts. The two
panels reuse tasks with different caps and some longer prefixes. Each
ran twice, reversing configuration order and request order. Measure
total answer tokens divided by elapsed wall time for each group of
requests, including the slowest request and excluding warmup and startup.

| Synthetic panel | Requests per pass | Short cap tok/s | Longer cap tok/s |
| --- | ---: | ---: | ---: |
| Mixed target B1 | 16 | 208.1 | 212.6 |
| Mixed target B8 | 16 | 488.6 | 460.0 |
| Greedy target B1 | 12 | 223.7 | 228.5 |
| Greedy W1_M B1 depth 3 | 12 | 365.1 | 405.0 |

B8 reached all eight slots. The longer mixed orders ran at 443.3 and
477.9 tok/s. All 224 outputs matched their same-panel B1 reference
including seeded sampling, tokens and stop fields. Sampled W1_M was
outside this comparison. Most requests hit their 128–256 or 512–1,536
token cap. Only two distinct longer greedy completions ended naturally.

## Replay

The pinned 32-token replay helper reproduced every greedy label
(2,112 short and 10,124 longer) and predicted end for both natural
stops. Sampled sequences differed from greedy argmax at 105/704 and
431/3,584 positions as expected. Replay took 3.62 and 13.55 seconds
respectively, including helper startup. These are synthetic examples,
not an estimate for the full distribution. Verify short answers, tool
calls, human multi-turn, tail latency and EOS coverage on realistic
inputs. Do not promote a writer until the actual capture path passes.

## Artifact disposition

Retain private scripts `proxy.py` and `proxyaudit.py` and runs
`proxy-small/` and `proxy-long/` under `artifacts/overnight-1228/lead/`.
Run `python "$D/proxyaudit.py" proxy-small proxy-long` after sourcing
the lead environment to replay the HTTP and label checks. No TRAIN or
protected benchmark inputs were used. No production artifacts changed.
