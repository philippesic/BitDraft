# Hadamard recovered accuracy but trailed both controls at 4,000 updates

On 2026-12-16 Philip authorized bounded RTX 5080 research, including extra
training if useful. Both ways of introducing the signed transform lost to
ordinary one-bit and the equally trained four-bit comparator. Keep it as a
local research option. The evidence gives no reason to fund a full retrain.
The strongest specialization was the existing llama.cpp pack.

## Outcome

### Rotation and training

Greedy accepted proposals divided by all proposals, in percent. Pool 36
prompts within each seed and average the two seed rates. All arms generated
the same 3,276 target tokens per pass. The last column uses a separate
untraced run of all endpoints, reported as decode / wall tokens per second.

| Initialization and method | 500 | 1,500 | 4,000 | Training seconds | Decode / wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16, Hadamard | 31.16 | 32.27 | 46.11 | 604.5 | 331.1 / 272.3 |
| BF16, one-bit | 45.18 | 46.41 | 49.89 | 603.5 | 345.9 / 282.3 |
| BF16, four-bit | — | — | 61.73 | 506.5 | 369.2 / 297.5 |
| Release, Hadamard | 54.01 | 52.62 | 54.16 | 607.2 | 361.1 / 292.3 |
| Release, one-bit | 57.71 | 56.76 | 57.30 | 603.5 | 374.1 / 300.8 |
| Release, four-bit | — | — | 59.84 | 506.9 | 362.3 / 292.9 |

An untouched release pair scored 59.12% one-bit and 58.74% four-bit on this
panel. Four-bit training exports were measured only at the endpoint.
Fresh Hadamard minus ordinary one-bit was −3.78 percentage points (paired
95% interval −4.95 to −2.64) and minus four-bit was −15.62 (−17.35 to
−13.72). For release adaptation the respective differences were −3.14
(−5.47 to −0.90) and −5.68 (−8.96 to −1.97). Fresh Hadamard scored
46.17% and 46.05% separately, versus 49.00% and 50.78% for ordinary
one-bit and 61.69% and 61.77% for four-bit. Neither seed reversed the
ranking. The research gate required a lead over one-bit above one point
and a win over four-bit. Neither experiment qualified for longer training.

Fresh Hadamard improved **14.95 points** from step 500 to 4,000, about
48% relative to its own early result. This is training progress. The effect
of introducing rotation at equal budget was negative. Even the early
teacher diagnostic was misleading. On the first fresh seed, top-1 accuracy
at initialization was 51.9% rotated vs 17.8% ordinary. At step 500 it was
50.6% vs 71.7%. This diagnostic covered only 120 windows × three positions.

### Why there is no 825,000-update forecast

Fitting a line through 500 and 1,500 updates predicted 35.05% at 4,000 for
fresh Hadamard. It missed by 11.06 points. A line in log updates predicted
33.27%. The linear equivalent for ordinary one-bit missed by only 0.42
points. For release adaptation the linear Hadamard miss was 5.00 points.
A separate [historical check](../release-retrain/result.md) using rounded
264k and 528k greedy rates predicts 59.26% at 825k for ordinary one-bit
(actual 59.3%) and 57.59% for four-bit (actual 59.0%). That check used
different prompts, vocabulary and training coverage. There is no long
rotated curve. The full horizon is over 206 times the pilot budget.
Assuming the early deficit persists, vanishes or changes sign would
determine the answer by assumption.

### Specialization and LoRA

One training order, 800 updates per arm, 192 TRAIN records per domain.
Seconds show training loop / whole process including loading, diagnostics
and export. Four-bit refers to deployment. The full four-bit comparator
updates floating-point feed-forward weights and norms before quantization.
LoRA freezes the released base including norms, uses its dequantized
four-bit FFN or the one-bit forward path, and learns 1,695,744 parameters
in 18 rank-eight adapters. The unmerged F16 payload is 3,391,488 bytes,
plus the shortlist. Each adds B(A(x)) before the residual addition, using
the projection input before gain and quantization. Deployment pays for 36
extra products. A merged adapter would be a different comparison.

| Domain | W1 pack | W1 LoRA | Four-bit full | Four-bit LoRA |
| --- | ---: | ---: | ---: | ---: |
| Coding agent | 115 / 150 | 73 / 114 | 97 / 144 | 65 / 108 |
| Documents | 107 / 142 | 69 / 110 | 88 / 135 | 60 / 104 |

Acceptance percent / decode tokens per second with the same 16,384-row
domain shortlist plus 512 request rows. The general pair uses its original
65,536 rows plus 512. Training used 140,174 labels on agent transcripts
and 196,300 on documents, matched exactly across the four arms for each.

| Domain | General W1 | General four | W1 pack | W1 LoRA | Four full | Four LoRA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coding agent | 90.0 / 470 | 90.0 / 446 | 93.7 / 473 | 92.3 / 439 | 89.3 / 449 | 91.6 / 427 |
| Documents | 52.7 / 327 | 54.3 / 322 | 48.4 / 304 | 50.0 / 288 | 51.0 / 313 | 50.7 / 291 |
| llama.cpp | 51.4 / 341 | 50.5 / 320 | 57.4 / 370 | — | 54.4 / 339 | — |

The previously trained repo pair (`../pack-screen/result.md` in `archive/pre-cleanup`) used 1,000
records and 4,000 updates. On 64 prompts from 60 disjoint test files the
one-bit pack gained 9.12% over trained four-bit (7.13 to 11.22%) and
8.39% over general one-bit (6.24 to 10.84%). Changing only the shortlist
gave 348 and 326 tokens/s respectively for general one-bit and four-bit.
The one-bit pack still gained 6.29% against this matched shortlist.
The earlier 8.26 GB training cache had been retired. No repo LoRA was
trained. The comparison with LoRA covers the other two domains.

Restoring 65,536 rows changed the agent result. The W1 pack reached
94.5% and 483 tokens/s against general W1 at 469 and general four-bit at
448. The full four-bit adaptation achieved 90.6% and 447. W1 and four-bit
LoRA reached 93.7% and 449, 93.5% and 428 respectively. Pack vs general
W1 gained 3.14% decode (0.84 to 5.59%) and 0.99% wall (0.17 to 1.73%).
This follow-up used the same seven sessions after inspecting the first
result. A new panel is needed before promotion.

On documents, the short list alone cut general W1 to 307 and four-bit to
314 tokens/s. With the original list the W1 pack reached 50.3% and 320
against 328 for general W1. Full four-bit reached 54.4% and 323 against
323 for general four-bit. W1 and four-bit LoRA reached 52.7% and 306,
54.0% and 300. Changing the vocabulary explains only part of the W1 loss.

### Selection, lookup and adaptive speculation

The ordinary CUDA server already selected ten candidates on device.
Direct greedy selection from the shortlist saved the scatter and top-ten
path. In two clean orders, ordinary and direct one-bit averaged 380.64 and
385.72 decode tokens/s (+1.33%), four-bit 358.93 and 362.14 (+0.90%).
Including prompt processing and local HTTP the values were 304.97 to
308.24 and 290.72 to 292.86. All 36 traces per precision matched every
proposal ID and acceptance count. The standalone selector matched 360
cases including 150 ties and 82 request-row winners. No live ties occurred.
Instrumented median drafting fell from 894 to 789 microseconds one-bit
and 1,157.5 to 1,036 four-bit. The rest of each round limits the total gain.

Native ngram-simple lookup with match/draft lengths 2/7 and 4/15 achieved
217 and 252 tokens/s on agent turns, 155 and 183 on documents, 185 and
201 on repo code. Target-only measured 202, 202 and 208 respectively.
All fell short of the general four-bit drafter. This measured prompt lookup
only. It does not evaluate a repository index or retrieval-augmented answers.

In a separate simulation, a permanent switch to target-only when the
trailing 2, 4 or 8 rounds fell below a cost threshold estimated on earlier
requests yielded 0.725×, 0.880× and 0.941× for one-bit, 0.746×, 0.881× and
0.963× for four-bit, even at zero handoff cost. These use traced prefixes
rescaled to the first clean run. No live adaptive policy was enabled.

## Scope and limitations

This is a local development experiment on an RTX 5080 with one greedy
request at a time, Qwen3.5-4B Q4_K_M target, depth three for neural
drafting, 8,192 context, f16 caches, Flash Attention and one 16-token
warmup. Greedy verification uses the same prompt IDs and token caps as
target-only. Decode divides total predicted tokens by server prediction
seconds. Wall time includes local HTTP and prompt processing and excludes
server startup. Agent and document caps were 128 tokens, repo and mixed
96. Repeats used the same prompts. DEV only, no heldout24 data in any
stage. Twelve repo prompts also appear on mixed DEV.

Mixed DEV comprises 12 general, 12 ReAct and 12 llama.cpp prompts. Coding
agent DEV covers 16 assistant decision prefixes in seven tool sessions
(742 output tokens), documents 16 prompts (1,689 tokens), repo 64 prompts
(6,144 tokens). These measure drafting, with no tool execution, task success
or summary quality assessment. Intervals are percentile intervals from
2,000 paired resamples of prompt groups, PRNG seed 5080. Use common group
draws for both training seeds. Group by session for agent and file for
repo. Uncertainty is conditional on these seeds, workloads and sequential
timing passes. A development result cannot qualify a release.

## Decision

Retain experimental rotation behind the local flags and keep normal
training and serving unchanged. The shortlist optimization merits broader
tie and sampling checks before integration. Prefer the existing repo pack
on this workload. Skip the document-specific shortlist and unmerged
adapters for speed. Neither the target-only handoff nor prompt lookup
justified a switch. No further training is scheduled.

## Evidence and reproduction

[Requests](requests.csv) gives every arm in serving order. Row and cluster
numbers are panel-local. Structured results (`result.json` in `archive/pre-cleanup`) identifies
sources, training, measured checks and paired effects. Each paired entry
lists intervals for acceptance difference in points, decode gain in percent
and wall gain in percent, in that order. Forecast entries give prediction
and signed prediction error, both in points. Recompute by pooling counts
per arm and seed before averaging. Compare only within a panel or the
specified repeated panels. Use final36 for endpoint latency. Capital H, W,
Q there denote fresh Hadamard, one-bit and four-bit. Lowercase denotes
adaptation. fx1/fx2 and mx1/mx2 supply learning curves. Second passes have
path tracing, first passes are clean. The 4k acceptance counts were checked
again against final36.

The local root is artifacts/research-5080. See README.md there for the
replay path, env.sh, watch.sh, per-run trainer copies, runtime patches and
domain.py. Project revision 2274ee69, frozen numerical source SHA-256
d9701d5592a98ddc14cf41aae32c032728e162775f6736b8c0d0bdbc958b7a9f,
PyTorch 2.14 CUDA 13.0. Check data/audit.json and the individual domain
manifests. From the checkout root, running
`python3 -B artifacts/research-5080/collect.py` rebuilds these tables from
retained measurements. All native numerical inputs and harness files
are local dependencies. The linked tables can be analyzed independently.

* Both seeds (8201, 8202) used 1,000 mixed TRAIN records, 653,387 unique
  positions, identical sampling digests within each comparison. Labels
  were 892,096 and 894,332 fresh, 981,285 and 994,983 for adaptation.
  Warmup lasted 266 updates followed by cosine decay. Training seconds
  include batch loading and optimizer updates, excluding diagnostic windows,
  startup and exports. No run exceeded 4,000 updates.
* Fresh runs started from the same BF16 drafter. The two one-bit arms
  calibrated with 16 sequences × 16 windows from TRAIN. Use four slots,
  sign rate 0.004 and remaining W1 rates 0.00001. Fresh rotation transforms
  the original weights and calibrates after the same signed orthonormal
  128-channel Walsh-Hadamard transform on gained gate/up activations.
  Down projection stays A8. The CUDA fast transform and training matrix
  product can differ at floating-point rounding boundaries.
* Adaptation used the 825k W1 parent and the corresponding plain full
  precision control initialization with fresh optimizers. Rotate the
  effective binary rows with midpoint, absorbing each old activation clip
  into the weights, dividing gains by that clip and clamping to ±1 before
  rotation. Fit new row scales and midpoints. Non-sign W1 rates were
  0.00002. Both four-bit experiments used FFN rate 0.0001 and norm rate
  0.00001. Adaptation samples 4/8/16 slots with probabilities 35/45/20%.
  The two rotation experiments differ in initialization, clipping and
  training schedule. Only their within-experiment contrasts isolate the
  tested recipe. No conclusion about all rotations follows.
* Specialization reused adaptation schedules with 53 warmup updates,
  seed 8301 and peak adapter rate 0.0003. Agent TRAIN used captured
  session-commitpack transcripts. Document TRAIN used 160 Dolly and
  32 QASPER records. The full adapter comparison uses both same-shortlist
  general controls and the released defaults. A runtime audit traced all
  36 adapter matrices on each base and none with adapters off. Disabled
  adapters matched the adapter-free counts. The first trace attempt lacked
  the required verbosity and is retained as ltest. lcheck verified actual
  dispatches. The first logging and plain intent pilots failed before any
  updates, then pilot2 and pilot4 passed at 32 updates.
* CPU and CUDA fixtures matched 1,806,336 activation codes and 2,644,992
  projected values in each of ordinary, rotated and preclipped modes.
  Training dispatch counters were positive on rotation and zero on both
  controls. Native logs confirm rotation only for A4 and preclipping only
  for the migration arm. The flags are external to the overlay. Loading a
  rotated pack on an ordinary server would use the wrong basis.

## Artifact disposition

Retain the frozen worker, both isolated server builds, source patches,
training inputs and manifests, raw timing, trace and sampling receipts,
compact tables and matched second-seed endpoints for research replay.
Retain the small domain adapters and W1 packs. No full optimizer snapshots
were written, so exact training continuation is unavailable. Temporary
adapter containers were regenerated from base and adapter arrays and
released after each request panel. The generic retirement plan covers
only this study's superseded W1 overlays. Store retirement covers the pilot,
first-seed mixed and document and agent full four-bit exports. After
retirement those exact model replays require re-creation and may differ.
The release, original corpora and other projects were left unchanged.

Verified retirement removed 21 overlays (1,145,192,160 bytes) and five
Store exports (1,907,280,320 bytes). See retirement.json, applied.json,
store-closure.log and the individual Store receipts under the local root.
The retained mixed comparison is seed 8202. The retained raw request
records permit recalculation for both seeds without a GPU.
