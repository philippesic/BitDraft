# Findings

Active and published research conclusions. Earlier November 2026 findings (`F001`–`F046`)
and their raw measurement records are archived verbatim in Git tag `archive/pre-cleanup`
and the local backup outside this repository.

## Summary index

2027-01-01. [Glimmer supervision v2](results/local-qualification/glimmer-supervision.md)
restored all 3,000 development slots. Use the new audits for architecture
work. Of 1,770,853 depth-three starts, 45.37% use thinking mode. Keep
232 capped reasoning traces out of answer evaluation. Actual domain
weights still differ from the planned caps.

2027-01-01. [Glimmer architecture](results/local-qualification/glimmer-architecture.md)
screened 3K Unsloth TRAIN prompts. Retained 2,682. Late layers lost
the most from short history. No scratch variant qualified for scaling.
[Local placement](results/local-qualification/glimmer-placement.md) put
the 778 MiB compact Dev body on GPU at 8K, reaching 61.44 vs 46.56 HTTP
tok/s for matched Q4_K with 3/6 offloaded. Keep Q4_0 KV. At 32K leave
the final down projection on CPU. Q8_0 KV failed long greedy parity.

2026-12-31. [Glimmer width screen](results/local-qualification/glimmer-width.md)
measured two 49,152-wide W1A8 FFNs at 236 MiB and 0.486 ms for four
columns on the 5080. Fusion regressed at this width. Accuracy and full
request performance require separate qualification.

2026-12-31. [Glimmer development screens](results/local-qualification/glimmer-1231.md)
favor four-column verification, raw selector logits and a Q4_K final FFN down
projection. Preserve all five target taps for training research. Matched Q4_K
still wins speed in the IQ3 comparison. [Development guide](docs/glimmer.md).

2026-12-28. [Independent review](results/local-qualification/isolation.md#december-28-combined-inventory)
blocked the first 1.3 screening bank. Five likely task rewrites escaped
retrieval, including two in proposed confirmation. The rebuild replaced
nine training families including precautionary cases. Historical reviews
identified 15 private DEV prompts related to older runs or proposals.
Five had counterparts in completed experimental fits. The fourth inventory
passed independent review for [2,321 answer streams](results/local-qualification/isolation.md#december-28-generated-answers). Keep all 15 out of DEV,
preserve the public benchmarks and quarantine the historical suite DEV
panel. Repeat the audit on the eventual production inventory.

| ID | Status | Headline takeaway | Detail |
| --- | --- | --- | --- |
| F091 | active | Overnight 1.3 R&D & qualification merged: full A8 (`col_gptq`) training (`44.36% / 61.87% / 65.10% / 87.39%`, `+1.22/+1.21/+2.07/+1.10 pp` vs A4), unified A8 + guarded `derived65k` export (`185.1 MB` `W1_A8` default, `130.7 MB` WSP size-only), tools-only B1 `depth=5` (`+14.17%`), full 128-family greedy B1 `q8_rs_cg0` (`+2.64/+2.95/+1.02/+2.17%`, `0/128` diffs), and `target-table-guard` + `fast_topp` v2 C++ patches (`+21.0%` normal, `+30.1%` `top_p=0.99`, `+33.0%` B4, `+6.4%` forced tail, `0` diffs on `verifier-test`/`post_sampling_probs`/B4) | [Overnight 1.3 integration](results/local-qualification/overnight-1230-integration.md) |
| F090 | active | LR floor & top-64 KL screen (8 fits, 1,536 512/384-cap DEV req vs `T_lr025`): `0.125×` LR lost on all 4 slices (−0.44 general, −1.27 agentic), confirming **`0.25×`** (`sign=0.001`, others=`2.5e-6`) as the clear peak; top-64 KL at `T=1` was a wash (+0.28 general, −0.37 agentic, −0.24 tools at `α=0.25`) and `T=2` crashed −2.7 to −3.8 pp — keep hard CE (`alpha=0`), no `soft.bin` needed for 100K | [KL and LR floor](results/local-qualification/kl-and-lr-floor.md) |
| F089 | active | Training #1–#4 screen (12 fits, 2,048 512/384-cap DEV req): `0.25×` LR beat `0.5×` on general (+0.33), thinking (+0.83) and agentic (+1.32) with zero tool loss (still on bottom edge); `lw=116` tied unpacked (`agentic −0.01`); `0/16` allocator warnings after chunked export; `dot+share+slice` (+17.5% train speed, −504 MiB VRAM, parity on all 4 slices) promoted to `main` | [Training recipe screen](results/local-qualification/training-recipe-screen.md) |
| F088 | active | Datagen qualification & full-budget weighting: persistent `replay-fuse` 0-ULP exact (`64/64`, 17.7h/100K on 5080, <1.5 GiB scratch); `B8_qual` writer exact (`24/24` across 384–1536 caps & seeded sampling, 403.7 tok/s, 2.20× B1); full-budget caps hurt general (−0.56 to −0.87 pp) with no tool gain — keep natural `C_core` weighting | [Datagen qualification](results/local-qualification/datagen-qualification.md) |
| F087 | active | Merged verified 0-ULP Python speedups (`rope`/`norm`/`weights`/`clamp`/`pack`, low-RAM load/export, fast `_finite_array`, O(N) `span_supervision`) and unified `runtime-v15` (`fixedtop` + `p1f1` packing with `p1f0` hard-locked off + exact verification kernels): zero drift across B1/sampled/B2/B4/B8, lifting B2/B4/B8 W1_M by +23.5%/+55.6%/+71.0% | [Runtime qualification](results/local-qualification/runtime-qualification.md#unified-runtime-v15-build-validation) |
| F086 | active | Integrated `alias-v3` and `checkpoint-v3` guards; all three 5080 local recovery drills (DEV 81 rows, writer shard resume, final-checkpoint training 80 tensors + 463,840-byte GGUF) and live v4 inventory re-audit passed with exact parity | [Local recovery](results/local-qualification/local-recovery.md) |
| F085 | active-caveat | Matched NVFP4 runtime screen (5,896 req): GPU selection +10.3%/+11.6% at B1 512-cap, consistent packing +4.5%/+6.3%/+7.4% at B2/B4/B8, exact kernel stack +23.5%/+29.2% at B4/B8; adaptive depth flat vs d2, graph cache ≤ +1.8%; W1_M wins B1/B2 (+14.5%), target-only wins B4/B8 | [Runtime qualification](results/local-qualification/runtime-qualification.md) |
| F084 | active-caveat | On CUDA, `dot` + `share` caused all 10,846 sign diffs in private `398a40c6` while `clamp`/`norm`/`pack`/`rope`/`weights` were bit-exact; FP64 grads matched (<8e-7), synthetic ABBA ran 1.14–1.15×, real-shape branch blocked by 15 GiB VRAM preflight | [Trainer numerics](results/local-qualification/trainer-numerics.md) |
| F083 | active-caveat | Identical back-to-back B1 drafter launches stayed within 0.85% across all 32 scenario pairs (0/32 ≥ 1%, order bias ≤ 0.19%) | [Launch timing](results/local-qualification/launch-timing.md) |
| F082 | active-caveat | Short and longer generations agreed in direction on 33 of 40 comparisons. Prompt caps gained 6.34 points on tools at 384 and lost 0.16 on thinking at 512 | [Longer greedy outputs](results/local-qualification/long-greedy.md) |
| F081 | active-caveat | At a 128-token cap, 60% thinking prompts gained 2.07 acceptance points on thinking and lost 0.97 on general. History, greedy-only teaching and 30% thinking remain inconclusive | [Core data screen](results/local-qualification/core-data.md) |
| F080 | active-caveat | Raising thinking prompts from 7% to 30% or 60% moved their share of training windows from 22% to 59% or 84%. The history swap changed less than 1% of the windows | [Training exposure](results/local-qualification/training-exposure.md) |
| F079 | active-caveat | All 20 fits matched their budgets. Clipping affected at least 97% of updates, and every fit logged an allocator warning near checkpoint completion | [Fit health](results/local-qualification/fit-health.md) |
| F078 | active-caveat | At pilot lengths, 100K captures project to 976–1,182 GiB of fused features. Plan storage before production and test process reuse across eight-record replay shards | [Training capacity](results/local-qualification/training-capacity.md) |
| F077 | active-caveat | Matching the reduced weighting budget left 314 control responses below 32 windows, versus 22 at full exposure. The tool gain and thinking loss apply to the two tested allocations | [Weighting audit](results/local-qualification/weighting-audit.md) |
| F076 | active-caveat | The sampled aggregate hid a 2.24-point thinking loss under the caps. All 672 short thinking responses stopped at 128 tokens before reasoning closed | [Screen sensitivity](results/local-qualification/screen-sensitivity.md) |
| F075 | active-caveat | On 16 paired SWE conversations using JSON or Markdown, 15 calls matched the requested format with history and none did without it. All 42 native pairs passed both ways | [SWE format](results/local-qualification/swe-format.md) |
| F074 | active-caveat | Replacing opening turns with human follow-ups gave no clear acceptance gain. The 2.83% slowdown shrank to 0.37% in eight balanced repeats | [Human follow-ups](results/local-qualification/human-followups.md) |
| F073 | active-caveat | Capping prompts and unfinished reasoning gained 7.19 acceptance points on tools but lost 2.37 on thinking. Keep natural weighting as the control | [Prompt weighting](results/local-qualification/prompt-weighting.md) |
| F072 | active-caveat | Admitting three-label windows at equal exposure gained 2.32 points of agentic acceptance across two seeds on one training draw. Speed was flat | [Window admission](results/local-qualification/recipe-admission.md) |
| F071 | active-caveat | Adaptive W1_M beat the earlier drafter by 18–23% at four and eight requests. The optimized target alone still won, including staggered B4 | [Matched throughput](results/local-qualification/batch-throughput.md) |
| F070 | active-caveat | GPU token selection gained 7.4–9.4% at one request with drafters on short NVFP4 DEV. All 5,120 outputs and draft counts matched | [GPU token selection](results/local-qualification/gpu-token-selection.md) |
| F069 | quarantined | Two interruptions at 6400 MT/s. Local screens resumed at 6000 MT/s. Cause unresolved | [December 28 restart](results/local-qualification/host-diagnosis.md#december-28-restart) |
| F068 | active-caveat | B8 matched B1 on eight real NVFP4 rows and wrote 2,321 screening views at 527.7 answer tokens/s. Of 70 thinking controls, 47 hit the cap inside reasoning | [Writer](results/local-qualification/overnight-writer.md#seven-screening-banks) |
| F067 | active-caveat | Native NVFP4 and IQ1_S exports ran. Q1_0 conversion trailed target alone. Price a fitted IQ1_S control before choosing | [Control feasibility](results/local-qualification/overnight-controls.md) |
| F066 | active-caveat | On short NVFP4 DEV, test depth two at B2 and target-only above it. B8 depth five broke greedy parity. DFlash 2 trailed stock at B1 | [Depth by concurrency](results/local-qualification/overnight-depth.md) |
| F065 | quarantined | Six proposed fit families overlap historical DEV or protected material. Twelve others need review. Both new suite ledgers must be included | [Source and overlap review](results/local-qualification/overnight-rights.md) |
| F064 | quarantined | All 24 reused public long inputs match frozen records and rendered token hashes. Three historical DEV identity findings remain | [Evaluation reuse](results/local-qualification/overnight-isolation.md) |
| F063 | active-caveat | The short DEV cap agreed with the longer cap in 29 of 34 directions. Recheck small gains and slow learners | [Screening backtest](results/local-qualification/overnight-screen-history.md) |
| F062 | quarantined | NVFP4 compact study missed precision targets on follow-ups, long inputs and agentic replay. No selection or release claims | [1.3 suite](results/local-qualification/suite13.md) |
| F061 | active | Preserving GPU sampler outputs restored stock DFlash acceptance to 55.96% through B8 on the 64 common NVFP4 cases | [Stock sampling](results/local-qualification/stock-sampling.md) |
| F060 | active-caveat | On NVFP4 DEV, W1_M gained 7.0% vs stock at B1. Short waves favored target-only at B4/B8. Stock draft counts drifted above B1 | [NVFP4 baselines](results/local-qualification/nvfp4-baselines.md) |
| F059 | active-caveat | Guarded trainer and local v14 pass single-slot checks. Qualify host memory before long QAT | [local-qualification](results/local-qualification/result.md) |
| F058 | active-caveat | Halving peak rates improved both batch sizes. Keep 116 windows for speed and recheck on more unique data | [binary-screen](results/binary-screen/result.md) |
| F057 | active | Guarded binary pass took 12% less time with identical final weights. Fresh-process restart matched through native serving | [binary-rehearsal](results/binary-rehearsal/result.md) |
| F056 | active-caveat | Keep B1 and WSP weights. Four-slot outputs diverged and all nine reductions lost specialist acceptance | [runtime-screen](results/runtime-screen/result.md) |
| F055 | active | Startup-derived WSP shortlists save 35.4 MB with identical counts; 65K rows adds ~1 pt acceptance, flat speed | [wsp-dev-shortlists](results/wsp-dev-shortlists/result.md) |
| F054 | dead-end | Three-label admission on 4-bit gave +0.11 pts (CI −0.21..+0.41) for +24% step time; keep `full15` control | [four-slot-screen](results/four-slot-screen/result.md) |
| F053 | active-caveat | Single-slot writer + `--ctx-checkpoints 0` gave 100% replay parity; old bank superseded by corrected F057 inputs | [fresh-bank](results/fresh-bank/result.md) |
| F052 | active | Separate admission vs. per-prompt step weighting before scaling QAT (1 prompt took ~5% of steps under old rule) | [qat-readiness](results/qat-readiness/result.md) |
| F051 | active-release | 166 MB W1_M WSP (−40.6% size) passes Q4_K_M gate at 1.007× DFlash general / 1.238× tools; original W1_M stays faster | [wsp-release](results/wsp-release/result.md) |
| F050 | active | Spike-channel FP16 + weighted-ALS GPTQ compresses non-FFN W1_M weights 279 → 166 MB with minimal offline loss | [weight-space-programming](results/weight-space-programming/result.md) |
| F049 | active / dead-end | `SAFE_FUSION`+`SPLIT_KV=8`+`WIDE_MMVQ` lifted exact decode +7.5%/+22.2%; batch-1 KV quant & wide draft trees failed | [verification-and-trees](results/verification-and-trees/result.md) |
| F048 | active | `multislot_dflash_v1` + tiled IMMA passes 704/704 mixed stress runs; beats target through B=6 (128-cap) / B=8 (512-cap) | [multislot-scaling](results/multislot-scaling/result.md) |
| F047 | dead-end / active | Signed Hadamard hurt W1 (46.1% vs 49.9%); domain-specialized W1_M led 4-bit control +9.1% on llama.cpp code | [5080-research](results/5080-research/result.md) |
| F042 | active-release | 279 MB W1_M (825K updates, 100K prompts) ran 1.058× stock DFlash & 1.061× 4-bit control on public gate | [release-retrain](results/release-retrain/result.md) |
| F034 | active | 4-bit accepts more per round on matched data; W1_M wins or ties serving speed via cheaper 1-bit FFN & compact vocab | [one-bit-attribution](results/one-bit-attribution/result.md) |

## Training and evaluation audits

### F062: How precise was the compact NVFP4 benchmark?

On December 27 the [historical 342-case study](results/local-qualification/suite13.md)
met its 10,000-draw limits on general, thinking, sampled and tools. The
separate 632-case reference suggests 48 follow-ups, 48 long and 60 agentic
for 428 total. These are conditional estimates only. The [December 28
candidate](results/local-qualification/suite13-candidate.md) preserves the
original panels and pins 86 additions. All 24 long additions exactly match
protected gate tasks. V2 execution remains blocked before the 32 target
histories and independent measurements. [Isolation review](results/local-qualification/isolation.md)
blocks release use. The [DEV cap results](results/local-qualification/suite13-caps.md)
are quarantined. All 512 [wave checks](results/local-qualification/suite13-audit.md#b1-and-concurrency)
matched B1 target outputs and draft counts where applicable.

### F061: Why did concurrent stock DFlash lose acceptance?

The allocator reused candidate ID storage across draft positions when
the active slot changed. A [local patch](results/local-qualification/stock-sampling.md)
keeps outputs alive through readback for every sampler chain. The
unpatched control reproduced 127 count discrepancies across 216
concurrent requests. The fixed GPU path reproduced single-slot output
signatures and draft counts on all 216. Apply the patch on top of the
isolated multi-slot build for new greedy comparisons. Retain the old
results as failure evidence and remeasure all arms together for speed claims.

### F060: What changes on the NVFP4 target?

On 48 exposed general prompts, W1_M reached 379.82 tok/s versus
354.83 for stock, 370.83 for published WSP and 369.97 for derived WSP
65K. All five launch orders and the reverse check agreed on the leader.
The [development study](results/local-qualification/nvfp4-baselines.md)
also qualified the CUDA sampler on this build and target. The isolated
multi-slot candidate matched single-slot outputs and counts for BitDraft
through B8. Default stock returned exact text but lost acceptance in
nonzero slots under simultaneous load. Exclude that impaired comparator
from concurrent speed claims. Keep B1 as the primary measurement.

### F059: What is ready for the next local screen?

The [split audit](results/local-qualification/split-audit.md) retained
974/1,000 TRAIN, 296/320 general DEV and 60/60 agentic DEV. Rebuild
the writer after the data decision. Preserve original fused features
for [exact restarts](results/local-qualification/portable-smoke.md).

The trainer now has opt-in guarded updates and sign recomputation. Device
calibration reproduced the full initializer in 18.92 s versus 37.41 s.
Both modes passed fresh-process restart and byte-identical export checks
on 16 Q4_K_M pilot records while a concurrent read audit found no drift.
Local v14 fixed cache ordering, overflow handling and WSP unpacking.
The [opt-in multi-slot fix](results/local-qualification/batch-fix.md)
passed short greedy checks through B8 on Q4_K_M and at B4 on NVFP4.
Keep B1 for benchmarks. Both overnight input discrepancies hit the same two
cache-line offsets on each affected page. The compromised drafter changed
proposal or acceptance counts on 38/72 requests despite exact output.
[Investigate memory stability](results/local-qualification/host-diagnosis.md)
before long local QAT. The root cause is still open.
[Engineering checks and limits](results/local-qualification/result.md).

### F058: What should go into the next 1.3 screen?

Packed min3 at half rates improved from 40.43% to 42.81% at cap 512
relative to balanced full15. Halving rates alone gained 1.96 points
at 58 windows and 1.16 at 116. The larger update's advantage shrank to
0.21 points at matched lower rates. Pack for speed. The best tested rate
was on the boundary. Packing lost 1.52 points against the same half-rate
116-window update with separate pieces on fresh agentic prompts,
with a wide interval. Recheck that trade-off before committing to QAT.
[Paired native screens, outliers and WSP](results/binary-screen/result.md).

### F057: Can we use faster training and recover an interrupted binary fit?

The guarded path matched the full pass in both shuffles and took 162.5 s
instead of 184.7 s. Sign recomputation saved 1.49 GiB. Exact restart now
rejects a reordered dataset. A fresh process resumed before a 16K anchor
and reproduced both exports and every native count. Two later buffered
model reads differed from disk. The verified replacement passed. Resolve
host stability before production.
[Controls, inputs and restart evidence](results/binary-rehearsal/result.md).

### F056: Which serving and size changes are credible?

Single-slot comparisons stayed exact with the isolated cache fixes.
Four-slot greedy outputs still diverged under controlled admission. The
16-position FFN tile saved about 21% in isolation. Sharing tokenizer fields
saved 10.93 MB raw but only 2.42 MB beyond zstd 19.
[Native controls, kernels and nine WSP variants](results/runtime-screen/result.md).

### F055: What does WSP shortlist size buy on fresh DEV?

Deriving rows at startup saved 35.39 MB with matching per-request counts.
Increasing to 65,536 rows added about one acceptance point on both panels,
with flat speed. Reranking 24,576 rows reversed direction between panels.
[Measurements and provenance limits](results/wsp-dev-shortlists/result.md).

### F054: Do three-label windows improve four-bit acceptance?

Across two shuffles and 60 matched families, the expanded pass gained
0.11 percentage points at cap 512, adjusted interval −0.21 to +0.41.
Update time increased 24%. Keep `full15` as the control.
[Exposure, restart and paired comparisons](results/four-slot-screen/result.md).

### F053: Can the writer reproduce its own training targets?

Eight-slot generation changed 19 of 25 greedy answers on repeat. With one
slot, context checkpoints disabled and 32-token replay, all 15,818 greedy
transitions matched on the pilot and all 279,284 on the larger slice.
Direct fusion preserved all 32 feature payloads in both timing orders.
The [2026-12-26 review](results/fresh-bank/result.md#follow-up-review-on-2026-12-26)
found one malformed TRAIN prompt and a contact pattern in one unscored
DEV trace. Rebuild before reuse. [Measurements and limits](results/fresh-bank/result.md).

### F052: What should change before another full QAT run?

Four-slot training could use 42.2% more windows on 987 audited TRAIN records.
With current grouping, one prompt would get 585 of 11,787 steps. A pooled DEV
gain also masked a 2.96-point general deficit. Separate eligibility, weighting
and serving quality. A guarded calculation matched the reference gradients on
17 synthetic RTX 5080 shapes, with about 1.1× projected update throughput.
[Audit, counterexamples and reproduction](results/qat-readiness/result.md).

## Released models

### F051: How much speed does the 166 MB WSP model retain?

The packed model cut W1_M file size 40.6% and kept 95.3% of its general throughput.
It passed the Q4_K_M release gate, running at 1.007× released DFlash on general prompts,
1.238× on tools and 0.986× on long inputs. Original W1_M remained faster on all seven.
[Result](results/wsp-release/result.md).

### F050: Can weight-space programming compress the non-FFN weights of W1_M without losing acceptance?

Protecting extreme attention activation-spike channels (`ch 0`, `ch 850`, `ch 177`) and
per-tap fusion spikes in FP16 with weighted-ALS full-Hessian GPTQ and sensitivity/tap-energy
bit allocation cut the drafter from `279.4 MB` to `166.0 MB` (−40.6% vs W1_M, −56.4% vs
DFlash Q4_K_M) with minimal offline acceptance loss after matched QAT polish.
[Result](results/weight-space-programming/result.md).

### F049: Can exact consistency-mode verification run faster, and do KV quantization or draft trees help?

Yes for exact consistency-mode verification; no for batch-1 KV quantization or wide draft trees.
`SAFE_FUSION`, `SPLIT_KV=8`, and `WIDE_MMVQ` in `bitdraft-runtime-v12` lifted exact W1_M greedy
decode (`GGML_CUDA_DECODE_CONSISTENT=32`) by +7.5% on mixed DEV and +22.2% on 4K–16K long prompts.
[Result](results/verification-and-trees/result.md).

### F048: How does BitDraft W1_M scale past batch one on the RTX 5080?

With `bitdraft-runtime-v11` (`multislot_dflash_v1` and 8-slot tiled `recovered_imma`), W1_M
passed 704/704 mixed-length stress runs, widens its lead over the 4-bit control at B=2 and B=4,
and beats target-only through B=6 on mixed 128-cap prompts and B=8 on decode-heavy 512-cap prompts.
[Result](results/multislot-scaling/result.md).

### F047: Does signed Hadamard improve drafting on the RTX 5080?

After 4,000 updates from BF16, rotated W1 accepted 46.1% versus ordinary W1 at 49.9% and
four-bit at 61.7%. Domain-specialized W1_M led its trained four-bit control by 9.1% on
64 llama.cpp code prompts. [Result](results/5080-research/result.md).

### F042: Does the retrained one-bit release beat Baseline on the frozen public gate?

Yes. After 825,000 updates on 100,000 licence-audited prompts, the 279 MB W1_M file
(65,536-row shortlist) ran 1.058× stock Baseline on the 880-prompt general scenario and
1.061× a same-data 4-bit control, with all five guardrails above 1.00.
[Result](results/release-retrain/result.md).

### F034: Does the leader's result come from one bit or from our training data?

Matched-data 4-bit controls accept more per round than one-bit, while one-bit stays ahead
or level in serving speed through cheaper feed-forward rounds and compact vocabulary scoring.
[Result](results/one-bit-attribution/result.md).
