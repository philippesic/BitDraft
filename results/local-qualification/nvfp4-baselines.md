# NVFP4 development baselines and concurrency

2026-12-27, RTX 5080. W1_M was fastest on the 48 previously seen general
DEV prompts. It gained 7.04% over stock DFlash despite accepting 5.41
percentage points fewer proposals. Keep W1_M as the single-request speed
reference. The 65K derived WSP gained 1.09 acceptance points over the
published WSP with no resolved throughput gain. Keep both file size and
working memory visible when evaluating compact models.

## Single request

Primary comparison on local patched v14 (`ae04c480`) with the November
NVFP4 target (`5447bdb8`), no built-in MTP, depth three, 32K context,
F16 KV, decode consistency 32, no prompt reuse, thinking off and one
warmup per server. All arms used the target's template and identical prompt
tokens. Rates are total output tokens divided by total HTTP seconds,
excluding startup and warmup. Acceptance is accepted over proposed tokens.
Memory is server residency from the comparison runner, not a peak.

| Model | MB on disk | MiB resident | Greedy tok/s | Acceptance | Accepted per verification | Speed vs target | Speed vs stock |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target | — | 4,220 | 229.27 | — | — | 1.000× | — |
| Stock DFlash | 381.46 | 5,918 | 354.83 | 56.20% | 1.683 | 1.548× | 1.000× |
| W1_M | 279.43 | 5,152 | 379.82 | 50.79% | 1.521 | 1.657× | 1.070× |
| Published WSP | 165.94 | 4,884 | 370.83 | 48.60% | 1.455 | 1.617× | 1.045× |
| Derived WSP 65K | 130.71 | 5,100 | 369.97 | 49.69% | 1.488 | 1.614× | 1.043× |

Each arm served 21,766 output tokens per pass, with 34 of 48 answers
reaching the 512-token cap. Five cyclic orders place each model in each
position once. The 95% simultaneous paired intervals versus stock were
1.061–1.080× for W1_M, 1.033–1.058× for published WSP and 1.032–1.053×
for derived WSP. Derived/published was 0.994–1.001×. The 5,000 draws
resample source families within categories, keeping repeats together,
adjusting for three stock or two compact comparisons respectively.
These are conditional on this panel and models. Repetition adds no
independent prompts. This is neither a release gate nor a test of QAT.

### Repeatability

An additional target-first run reversed drafter order. All 1,152 measured
greedy draft responses over six passes matched B1 target tokens, text and
stops. Counts were identical per request across launches. W1_M led stock
in every pass. Relative speed by launch position, normalized to each
arm's five-order mean and then averaged over arms, varied by less than
0.3 percentage points. No consistent model ranking reversal except
between the WSP variants.

| Model | Six runs, min–max tok/s | Range relative to min | Sample CV |
|---|---:|---:|---:|
| Target | 228.85–230.33 | 0.65% | 0.25% |
| Stock | 354.16–355.21 | 0.30% | 0.11% |
| W1_M | 379.26–380.73 | 0.39% | 0.13% |
| Published WSP | 369.88–372.29 | 0.65% | 0.22% |
| Derived WSP | 369.20–371.11 | 0.52% | 0.17% |

Three ranges exceed the 0.5% watch threshold. Treat sub-percent leads
with caution. The same launch order and thermal history can still bias
a single pass. The engineering screen required 2% and separation beyond
drift and paired uncertainty to call a gain.

### Specialist and sampled checks

| Diagnostic tok/s | Target | Stock | W1_M | Published WSP | Derived WSP |
|---|---:|---:|---:|---:|---:|
| Agentic replay | 140.01 | 175.44 | 195.19 | 193.53 | 192.23 |
| Structured | 182.58 | 265.27 | 285.75 | 280.30 | 281.65 |
| Tool requests | 185.51 | 299.85 | 324.78 | 324.86 | 323.34 |
| Sampled general | 177.20 | 225.79 | 236.44 | 233.73 | 233.14 |

Specialists use the first order, only four prompts per slice at cap 512.
All 96 drafter responses across both orders matched greedy B1. This tests
one response per history. No tool execution or task-success claim.

CUDA verifier `b9340957` mapped the six required runtime libraries. All
eight controlled distribution cases passed at 10,000 trials each across
sample-and-match and rejection. Maximum absolute errors were 0.59 points
for token frequency and 0.60 for acceptance. EOS passed. Live sampling
used four general prompts per category, temperature 0.7, top-p 0.9, top-k
and min-p off, seeds 9201–9203, cap 256. All 288 draft responses matched
same-seed target token sequences. All 48 target comparisons to the first
seed changed tokens. This observed equality is not required in general.
68/72 outputs per arm reached the cap. W1_M led stock by 4.72% here.
No semantic or long-generation quality inference follows.

## Concurrency

For these short synchronized requests, use W1_M at one or two concurrent
requests and target-only at four or eight. Avoid interpolating a threshold
at three. This is the [isolated candidate](batch-fix.md) with separate KV,
isolated prefill and vector attention (`BITDRAFT_PREFILL=1`,
`BITDRAFT_VECTOR=1`, patch `3f1f5af4`). The primary comparison above uses
the standard single-slot build. None of these runs changed the serving default.

The reference run replayed 79 cases at B1 on standard v14. At each
width, the isolated build served 64 common cases and eight stress cases
with the longest eligible prompts. Maximum input lengths were 14,801,
6,736 and 2,486 for B2, B4 and B8. Context allowance per slot halves
at each step from 16K to 4K. All 1,080 measured checks across the five
arms matched the single-slot target signature. All 648 BitDraft responses
also reproduced proposed and accepted counts per request. Three extra
WSP65 trace waves matched on 14 requests and recorded 48/44/36 full-width
hybrid decode batches, isolated prompt views and vector dispatch.

The two untraced timing passes reversed arm order and prompt order.
Each cell contains 128 responses, 16,370 output tokens. The same
64 cases (48 general plus 16 previously exposed authored cases) had
a 128-token cap. All slots received concurrent independent HTTP requests,
and all requests in a wave overlapped. Total tokens divided by total
wave wall time gives aggregate tok/s. Parentheses show median / p95
full request latency in ms. Every timed row passed the reference checks.

| Model | B1 | B2 | B4 | B8 |
|---|---:|---:|---:|---:|
| Target | 221.3 (570 / 636) | 383.9 (648 / 740) | 577.0 (870 / 955) | 726.2 (1395 / 1487) |
| Stock | 332.1 (376 / 492) | — | — | — |
| W1_M | 352.8 (359 / 464) | 419.6 (585 / 717) | 443.2 (1076 / 1281) | 446.6 (2065 / 2517) |
| Published WSP | 344.0 (376 / 484) | 407.3 (607 / 746) | 428.6 (1119 / 1338) | 431.6 (2132 / 2590) |
| Derived WSP | 344.3 (375 / 484) | 406.1 (609 / 746) | 427.7 (1115 / 1339) | 430.0 (2136 / 2601) |

W1_M gained 9.3% at B2, then lost 23.2% at B4 and 38.5% at B8. The
two WSP variants achieved slightly higher throughput than target-only
at B2 but slightly worse p95 latency. These numbers exclude streaming,
cache reuse, variable arrival rates, saturation and sampled concurrency.

### Why stock timings are withheld

The [follow-up GPU fix](stock-sampling.md) resolved the count drift
on this panel. Its standalone timings use a separate build. The
original comparison below preserves the failure evidence.

The default stock drafter changed proposed or accepted counts in 28/72,
42/72 and 57/72 requests at B2/B4/B8. Every such request was in a slot
above zero. Across just the 64 common cases its acceptance fell from
55.96% at B1 to 39.80%, 28.48% and 16.28%. Final outputs stayed exact.
A comparison against this impaired control would exaggerate BitDraft's
advantage.

For six affected pairs, each of the 12 prompts matched B1 counts when
served alone in either slot. With the pair active in both orders, slot
zero matched 12/12 and slot one failed 11/12. The same 11 failures
occurred with GPU top-k selection at a 0.000001 minimum probability.
Turning off backend draft sampling at that same threshold cleared all
48 cases. This narrows the failure to the execution path that changes
with backend sampling. The underlying operation remains unresolved.

Disabling CUDA graphs alone left 28 B2 discrepancies. With
`--no-spec-draft-backend-sampling --spec-draft-p-min 0.000001`, stock
matched the original B1 target and drafter counts for 288/288 checks
(72 per width including B1). A verbose B2 repeat logged 378 backend
token selections with default stock and zero with the fallback, including
warmup. Only the default repeat reproduced a count discrepancy.

A separate two-order timing run used this fallback and freshly measured
target controls. All cases again passed parity. These are diagnostic
fallback costs, excluded from the default comparison.

| Slots | Fresh target tok/s | Stock with CPU draft selection tok/s | Stock median / p95 ms |
|---:|---:|---:|---:|
| 1 | 221.84 | 321.61 | 389 / 511 |
| 2 | 383.38 | 379.28 | 631 / 788 |
| 4 | 578.15 | 399.38 | 1182 / 1419 |
| 8 | 722.45 | 406.16 | 2304 / 2733 |

## Reproduction and evidence

Code at `56bb8fe6`, driver 595.112.07 on the local RTX 5080. The
launcher used the project Python environment, jobwatch GPU queue,
a two-hour wall limit starting 16:42:55 PST and no model fitting.
Jobs 907–910 cover pilot, B1, sampling and concurrency qualification.
A timing launcher read an array as an object before any timed session,
so job 911 failed and 912 did not launch. After correcting the array
reader and verifying all 18 initial verdicts, jobs 913–916 covered
timings and stock diagnosis through 18:08:04. No model or runtime
patch was made. All timings exclude diagnostic tracing.

Use the commands below on this host to recheck the saved evidence.
The comparison specifications include all model and runtime digests.
The Python audit reopens HTTP receipts and native logs. The comparison
runner pins the mapped libraries. Packed WSP kernels logged launches
only for WSP arms, binary FFNs only for BitDraft and DFlash only when
drafting was enabled. All greedy runs validated stops and tokens.
Raw wave timestamps support recomputation without adding overlapping
latencies. No public or reserved evaluation results informed this run.

```sh
D="$PWD/artifacts/nv-study-1227"
(cd "$D" && sha256sum --quiet -c SHA256SUMS)
export PYTHONPATH="$PWD"
.venv/bin/python "$D/finalaudit.py"
.venv/bin/python "$D/audit.py" balanced special sampled
.venv/bin/python "$D/waveaudit.py" timings
.venv/bin/python "$D/controlaudit.py"
```

## Artifact disposition

Philip owns `artifacts/nv-study-1227/`. Keep the specs, scripts, prior
launcher, per-request results, traces, checksums and logs through the
1.3 benchmark decision and resolution of stock slot drift. Keep referenced
models, `runtime-fix-1227/`, `batch-fix-1227/`, `broad-1227/data/panels/`
and the original source pins for reproduction. No data retired or published.
