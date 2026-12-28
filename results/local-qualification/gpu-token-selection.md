# GPU token selection on short NVFP4 requests

December 28, 2026. **Advance the opt-in path to representative serving
tests.** Selecting the greedy token on the GPU increased full-request
throughput in both orders for every model and concurrency tested.
The improvement applies to stock and target-only serving too. Use the
same runtime setting on all arms in future comparisons.

## Matched throughput

RTX 5080, Qwen3.5-4B NVFP4, fixed multi-slot sampler, separate KV,
greedy, consistency 32, RAM prompt cache disabled. Each cell reports
off → on in tokens/s. Divide generated tokens by summed HTTP wave
durations including prompt handling. Exclude one warmup and server startup.
All four drafters used depth three.

| Arm | 1 request | 2 requests | 4 requests | 8 requests |
| --- | ---: | ---: | ---: | ---: |
| Target alone | 220.9 → 232.4 | 383.5 → 417.8 | 573.0 → 656.9 | 723.8 → 853.1 |
| Stock | 331.6 → 362.7 | 390.2 → 433.6 | 414.5 → 464.8 | 420.8 → 472.4 |
| Released W1_M | 352.3 → 384.4 | 418.5 → 462.5 | 442.8 → 493.3 | 446.0 → 497.0 |
| WSP 24K | 344.0 → 369.6 | 406.8 → 446.2 | 428.8 → 474.0 | 432.1 → 476.0 |
| WSP 65K | 343.9 → 370.6 | 405.0 → 446.5 | 426.9 → 474.1 | 430.4 → 477.2 |

At one request, W1_M gained 9.10% over itself (8.98% and 9.23% by
order), compared with 9.39% for stock, 7.44% for WSP 24K and 7.77% for
WSP 65K. W1_M was 6.0% faster than stock with both enabled. Target-only
won at four and eight requests in this workload. Keep depth and routing
decisions open until longer requests and continuous arrivals are tested.

## Verification and limits

Job 965 reran all 80 configurations on one boot, reversing the order of
both configurations and prompts. No results from the interrupted jobs
953 and 954 entered these timings. Each configuration used the same 64
previously exposed DEV requests capped at 128 tokens. The 5,120 measured
responses generated 654,800 tokens. Every greedy output matched the
archived single-slot target. Every proposal and acceptance count matched
the corresponding single-slot control. For example, WSP 65K accepted
4,816 of 9,783 proposals in each configuration.

Job 955 traced target and W1_M at one and eight requests. Job 944 also
covered both WSP sizes and stock. The timed runs disabled tracing. All
40 enabled runs logged compact readback and all 40 disabled runs kept it
off. Enabled speculative runs also executed fast argmax. This comparison
measures both changes together. No nonfinite fallback was reported.

All 20 comparisons cleared 2% in each order. The 95% paired bootstrap
interval for W1_M at one request was +8.78% to +9.45%. Resample prompt
waves together across orders with 10,000 draws and seed 2812. The
interval measures variation on these short prompts. At eight requests
there are only eight distinct waves. No release, sampling or long-context
claim follows. The host [incident](host-diagnosis.md#december-28-interruption)
remains unexplained. Keep long training on hold.

## Artifact disposition

Philip owns the private replay material under `artifacts/overnight-1228/`.
Keep `morning/{trace,top1}/`, `morning/top_audit.py`, `morning/preflight.md`,
`lead/{fixedtop,fixed-proof}/`, the lead scripts and logs, `top1/top1.patch`,
the pinned `stock-concurrency-1227/fixed/` and `nv-study-1227/` inputs through
independent confirmation. Parent 2b6189a1 used runtime 1bdbc810 plus the
fixed sampler and GPU selection patches. Source and binary pins passed
before and after. From the repo root, source `artifacts/overnight-1228/lead/env`
and run `python "$D/anafixed.py" "$D/../morning/top1"` followed by
`python "$D/../morning/top_audit.py"`. No production defaults changed.
