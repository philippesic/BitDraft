# Compact BitDraft 1.3 measurement study

December 27, 2026, RTX 5080. **Historical diagnostic only.** Four of seven
workloads met the planned resampling limits. The 342-request suite is
not qualified for release. Keep the roster unchanged pending the
[isolation review](isolation.md). Two DEV prompts have hard historical
links. Lexical flags affect 34 public and 67 reference cases. No task was
dropped, replaced or selected by outcome. No clearance inventory was
activated. Do not use these results for selection, tuning or release claims.

## Precision

The prespecified limits were 3 acceptance percentage points and 3% relative
speedup error vs target on general, 5 points and 5% on each other workload.
Each pair below shows the largest acceptance error across stock, W1_M and
published WSP, then the largest relative speedup error across those arms.
Errors are absolute. The maxima can come from different arms. The paired
column compares drafters directly using differences in acceptance points
and relative errors in their speed ratios.

| Workload | Public / reference | Actual gap | Draw p95 | Finite p95 | Paired p95 | Larger n and draw p95 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| general | 110 / 176 | 2.45/3.00 | 2.71/2.83 | 1.69/1.78 | 0.83/0.87 | — |
| thinking | 24 / 40 | 4.77/4.71 | 3.19/2.91 | 2.10/1.92 | 0.76/0.72 | — |
| sampled | 66 / 132 | 0.86/0.21 | 2.91/2.37 | 2.35/1.91 | 0.62/0.48 | — |
| multi | 16 / 32 | 7.39/7.42 | 7.71/7.23 | 6.03/5.67 | 1.87/1.87 | 32 at 5.46/5.20, 48 at 4.44/4.22 |
| long | 24 / 48 | 6.67/3.37 | 5.76/4.07 | 4.35/3.01 | 1.09/0.81 | 48 at 4.06/2.89 |
| agentic | 30 / 60 | 5.60/3.30 | 6.74/5.63 | 4.79/4.03 | 9.72/1.17 | 60 at 4.68/4.00 |
| tools | 72 / 144 | 3.34/1.86 | 2.14/1.99 | 1.54/1.46 | 3.01/1.94 | — |

The decision column is draw p95. For each scenario, resample source groups
within category and sampled seed from the separate 632-case NVFP4 pool,
with replacement, at the compact quotas. Pair all arms on each of 10,000
draws and compare each ratio of totals to its full reference value.
Finite draws without replacement understate transfer uncertainty when
sampling most of a small pool. The actual gap compares the fixed public
panel to the independent panel. The latter has its own sampling error.
General just met the draw limits, yet its observed WSP speedup differed
by 3.004%. Thinking's observed acceptance gap was 4.77 points.

Only the three deficient workloads entered offline sensitivity extensions.
At the tested increments, 48 follow-ups, 48 long and 60 agentic would
give **428 total**. This is a conditional estimate from limited sources.
No larger independent run confirmed it. The paired acceptance difference
on agentic still has 6.60 points of p95 error at 60. It was outside the
formal per-arm criterion. Long-context source composition matters more
than any one task. Removing Gutenberg changed reference W1_M acceptance
by 8.99 points. Removing HLE changed compact general W1_M speedup by
3.64%, versus at most 0.48% for any individual general source group.
Dropping one compact repository changed agentic acceptance up to 2.74
points and speedup up to 1.91%.

## Complete requests

Every cell below is the original compact measurement. Tokens/s divide
total emitted tokens by summed HTTP seconds, including prompt processing.
Draft cells also show percent accepted among proposed tokens. Final two
columns show paired speed ratios over stock and marginal 95% intervals.
The private report includes all pairs and simultaneous intervals per
workload. Repeat timings stay separate.

| Workload | Output / hits | Target | Stock | W1_M | WSP | W1_M / stock | WSP / stock |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| general | 55,895 / 30 | 228.8 | 355.8 / 56.5% | 380.5 / 51.0% | 372.6 / 49.4% | 1.069 (1.062–1.077) | 1.047 (1.040–1.054) |
| thinking | 40,201 / 15 | 231.0 | 441.0 / 78.3% | 486.1 / 75.0% | 479.4 / 73.8% | 1.102 (1.094–1.110) | 1.087 (1.076–1.097) |
| sampled | 33,274 / 16 | 180.2 | 239.8 / 50.9% | 252.3 / 46.1% | 249.6 / 45.0% | 1.052 (1.047–1.058) | 1.041 (1.036–1.047) |
| multi | 6,490 / 11 | 224.8 | 347.1 / 57.4% | 372.6 / 52.5% | 364.3 / 50.7% | 1.073 (1.059–1.086) | 1.050 (1.034–1.066) |
| long | 10,345 / 18 | 154.7 | 209.8 / 63.6% | 221.0 / 61.3% | 215.8 / 58.2% | 1.054 (1.045–1.062) | 1.029 (1.021–1.037) |
| agentic | 4,058 / 2 | 86.3 | 94.7 / 54.9% | 103.6 / 77.9% | 103.0 / 76.8% | 1.094 (1.082–1.107) | 1.088 (1.075–1.102) |
| tools | 7,052 / 7 | 211.8 | 343.2 / 68.1% | 436.1 / 89.2% | 427.1 / 86.9% | 1.271 (1.238–1.305) | 1.245 (1.211–1.280) |

The reference served 286,234 tokens per arm against 157,315 on the
compact panel. W1_M and WSP had lower general acceptance than stock
but higher throughput on both panels. W1_M's lead over WSP on agentic
was small relative to single-session noise. The reverse-order run
repeated one public request per workload/category, 44 per arm. Largest
absolute per-slice drift was 0.481%. The agentic repeat was only one
repository. The [DEV cap study](suite13-caps.md) and [batch and coverage
audit](suite13-audit.md) give separate limits. The native BFCL check found
complete named calls with required parameter names on 64/72 public and
135/144 reference replies. It did not grade values or execute calls.

### General category mix

Every category supplies 10 requests (9.09%). The token and time shares
below use target-only. The report contains each arm and each workload.
Writing, math and STEM supplied just over half of generated tokens.
Draft acceptance shows how predictable the actual continuations were
for these models, distinct from the nominal prompt categories.

| Category | Output % | HTTP % | Stock acceptance % | W1_M % | WSP % |
| --- | ---: | ---: | ---: | ---: | ---: |
| coding | 11.1 | 11.1 | 72.3 | 64.8 | 62.5 |
| humanities | 8.5 | 8.4 | 57.7 | 52.9 | 52.5 |
| math | 16.4 | 16.3 | 67.0 | 60.8 | 58.9 |
| multilingual | 6.4 | 6.4 | 46.9 | 44.4 | 43.0 |
| qa | 5.1 | 5.1 | 52.9 | 48.3 | 47.7 |
| rag | 4.1 | 4.4 | 68.8 | 65.7 | 64.5 |
| reasoning | 6.8 | 6.8 | 61.8 | 54.9 | 52.9 |
| roleplay | 3.6 | 3.6 | 31.9 | 28.1 | 27.2 |
| stem | 15.7 | 15.6 | 58.4 | 53.3 | 51.4 |
| summarization | 4.0 | 4.2 | 51.0 | 46.7 | 44.7 |
| writing | 18.2 | 18.2 | 47.1 | 40.6 | 39.2 |

## Integrity and reproduction

Jobwatch 922–928 on the local 5080, driver 595.112.07. The fixed local
v14 source diff begins 546b5b7e and libllama 903f2c95. See [inputs](../../bitdraft/eval/suite13-inputs.json)
and [roster](../../bitdraft/eval/suite13-roster.json). All arms used the
same build, depth three for draft, F16 KV, consistency 32, no prompt
reuse, CUDA and the November NVFP4 target. Startup and one warmup per
server were excluded. The sampler passed eight CUDA cases at 10,000
trials each and both EOS checks with six mapped libraries.

The full offline replay checked 5,328 measured responses including DEV,
batch, repeats and reference. All 3,225 greedy drafter comparisons matched
target IDs, text and stops. All 771 sampled pairs also matched on these
seeds. That equality is not required for distribution qualification.
Raw replay reproduced totals and rates. Corruption checks on pilot
copies rejected altered seed, token, wall time, count, kernel log,
library mappings, slot and stop even after recomputing local file seals.

Pilot and DEV used the edited checkout before 5735e1c5. Batch and public
used that implementation. Reference launched under 038a3ebb before
03bc4b4f added the isolation guard. The current report revalidates these
historical sessions offline. Fresh measurements require clearance. Replay
only the stored report on the original host with the locked environment.

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv/bin/python -m bitdraft \
  suite13 report artifacts artifacts/suite13 --run artifacts/suite13/validation
```

## Artifact disposition

Philip owns `artifacts/suite13/` and its pinned dependencies through the
1.3 isolation and measurement decision. Keep private inputs, sessions,
logs, sampler, checks and historical report for audit. The retained report
SHA-256 is `54f91994b2b07e71f6c5294e91f8a26be6cf78dbf83ad6c578e58a755d203500`.
No production training, shared runtime change or publication.
