# Findings

Established conclusions and scoped negative/inconclusive results. Historical
measurements were imported, not rerun. Read each result before reusing its claims.
See [closeout specification](docs/results.md).

## Agent tooling

Offline prerequisite resolution repaired 19 of 20 deliberately failing operations.
[Result and coverage limits](results/fleet-replay/result.md).

## Training and evaluation audits

### F055: What does WSP shortlist size buy on fresh DEV?

Deriving rows at startup saved 35.39 MB with matching per-request counts.
Increasing to 65,536 rows added about one acceptance point on both panels,
with flat speed. Reranking 24,576 rows reversed direction between panels.
[Measurements and provenance limits](results/wsp-dev-shortlists/result.md).

### F054: Do three-label windows improve four-bit acceptance?

Across two shuffles and 60 matched families, the expanded pass gained
0.11 percentage points at cap 512, adjusted interval −0.21 to +0.41.
Update time increased 24%. Keep full15 as the control.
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

## Experimental serving paths

### F050: Can weight-space programming compress the non-FFN weights of W1_M without losing acceptance?

Offline, yes—and natively, compact frequency-ranked Q4_K shortlists save 47–59 MB today with zero
new kernels. Using a calibrated PyTorch release simulator (97.53% exact slot top-1 agreement with
native `llama-server` on both the release GGUF and an exported 16K Q4_K GGUF) and protected
`PROBE / VAL / TEST` splits (131 `VAL` candidates; 27 preregistered finalists opened once on sealed
`WSP-TEST`, a WSP-withheld TRAIN subset; zero `heldout24` access), `WSP-PROBE` diagnostics found
two extreme activation-spike channels in attention (`ch 0`, `ch 850`, up to 154× median RMS),
per-tap channel-0 spikes plus a 53.0% Tap-7 energy skew in `fc.weight` (Taps 0–3 carry only 5.6%
combined), Layer-0 V/O sensitivity skew, and false-positive logit contamination from noisy 1-bit
vocab tails. Protecting those few spike columns in FP16 (~0.75 MB total) with weighted-ALS
full-Hessian GPTQ and sensitivity/tap-energy bit allocation cut the full drafter offline on sealed
`raw:test` (`73.17%` ref, `279.4 MB`) to **`166.0 MB` (−40.6% vs W1_M, −56.4% vs DFlash Q4_K_M)** at
**`71.70%` (−1.47 pts)** zero-QAT and **`71.95%` (−1.21 pts)** after 42 s of matched QAT polish
(vs `61.50%` uniform-2-bit control and `70.33%` QAT-polished control, non-overlapping 95% CIs),
and to **`136.9 MB` (−51.0%)** at **`69.10%` (−4.06 pts)**. On native `llama-server` (18 DEV tasks,
`v12` flags, `18/18` exact outputs), exported `32K` (`232.1 MB`, −47.3 MB) and `24K` (`220.3 MB`,
−59.1 MB) Q4_K shortlist GGUFs decoded at `346.15` and `345.22 tok/s` vs `347.08 tok/s` for 65K.
[Result](results/weight-space-programming/result.md).

### F049: Can exact consistency-mode verification run faster, and do KV quantization or draft trees help?

Yes for exact consistency-mode verification; no for batch-1 KV quantization or wide draft trees on
Qwen3.5-4B. Re-enabling safe non-MatMul fusions (`SAFE_FUSION`), fixed 8-block split-KV
FlashAttention (`SPLIT_KV=8`), and 8-column 4-warp MMVQ (`WIDE_MMVQ`) in `bitdraft-runtime-v12`
(`decode_consistent_opt_v1`) lifted `W1_M` exact greedy decode (`GGML_CUDA_DECODE_CONSISTENT=32`,
RTX 5080) by **+7.5%** on DEV-36 mixed (`351.7 → 378.2 tok/s`, 36/36 exact) and **+22.2%** on
DEV-10 long 4K–16K (`301.4 → 368.2 tok/s`, 10/10 exact), beating inexact `dc=0` (`360.9` and
`353.2 tok/s`) and removing the depth-4 cliff (+26.3% at `d=4`, 36/36 exact). Against `F16` KV
under `v12`, `Q8_0` KV tied short (`1.001×`) and lost long (`0.984×`), while `Q4_0` KV slowed both
(`0.921×` / `0.942×`) and lost 3.64 acceptance points on long prompts. Top-10 draft-tree simulation
across 2,204 aligned DEV-36 rounds showed 1-pass DDTree at verify width 8 adds only +11.9%
tokens/round (`2.574 → 2.881`) against a ~39% verification-latency increase, keeping linear depth-3
drafting fastest.
[Result](results/verification-and-trees/result.md).

### F048: How does BitDraft W1_M scale past batch one on the RTX 5080?

With zero retraining and `bitdraft-runtime-v11` (`multislot_dflash_v1`: recurrent rollback
`rs_max` swap, `states_extra` snapshot-plane copy, batched multi-slot feature handoff, and
8-slot tiled `recovered_imma` with `sm_80+` guard), `W1_M` passed 704/704 mixed-length `B=4, 8`
stress runs (where `v10` aborted on `seq_rm`) and `B=8` disjoint-companion isolation with
identical tokens and draft counts. On 6-layer FFN kernels (0 / 31.2M CPU float mismatches, locked
2812–2820 MHz), 8-slot `recovered_imma` leads `Q4_K` (`dc=0` MMVQ→MMQ) at `n=4` (2.27×), `n=8`
(1.93×) and `n=16` (1.24×) before `Q4_K` MMQ overtakes at `n=32` (0.76×) and `n=64` (0.54×);
under `dc=32` it peaks at 3.85× (`n=16`). In concurrent serving (`dc=0`, depth 3), `W1_M` widens
its lead over the same-data 4-bit control from +4.5–5.1% at `B=1` to +5.6–6.0% at `B=2`, keeps
+3.3–3.4% at `B=4`, and beats target-only through `B=6` on mixed 128-cap prompts (`B* ≈ 6.7`) and
through `B=8` on decode-heavy 512-cap prompts (`763.6` vs `737.9 tok/s`, 1.035× target, +2.8%
over 4-bit control; `B* ≈ 9.7`), before target-only continuous batching overtakes at higher `B`.
Enabling `GGML_CUDA_DECODE_CONSISTENT=32` compresses the crossover to `B* ≈ 2.6`. Batched feature
handoff added +5.98% at `B=4` and +3.26% at `B=8`.
[Result](results/multislot-scaling/result.md).

### F047: Does signed Hadamard improve drafting on the RTX 5080?

[Two-seed research screen](results/5080-research/result.md). After 4,000 updates from
BF16, rotated W1 accepted 46.1% versus ordinary W1 at 49.9% and four-bit at 61.7%.
Adapting the release also lost. Early extrapolation missed by 11 points. Keep rotation
experimental. Compact greedy selection gained 1.33% for W1 and 0.90% for four-bit.
The llama.cpp pack led its trained four-bit control by 9.1% on 64 prompts. Unmerged
LoRA trained faster but served slower than the full adaptations on two small panels.

### F046: Can BitDraft preserve greedy output on CPU and Metal?

Yes on a 36-prompt DEV screen with selective verification. Both drafters
matched the original target. Ryzen also needed the same attention reduction
and cache padding as single-token inference. General drafting helped Ryzen
but slowed M3 Max Metal. The ReAct pack beat matched four-bit on Metal in
both orders. The coding ranking reversed.
[Result](results/serving-followup/result.md).

### F045: Does Metal preserve target tokens during drafting?

On M3 Max, all three drafters matched 10/12 ReAct requests with default Metal.
Using the same vector kernel for short batches gave 12/12 against its own
target but changed one target response. Keep this path experimental.
[Result](results/metal-serving/result.md).

### F044: Which Apple projection path is worth integrating?

On M3 Max, packed Metal matched all 18 projections in 1.16 ms at four slots and
1.64 ms at eight. NEON also matched. The tested Core ML Neural Engine down projection
lost exactness. These are synthetic-input kernel timings only.
[Result](results/apple-projections/result.md).

### F043: Do domain Speed Packs justify deeper drafting?

Depth three remained fastest. The 1,000-prompt packs gained 11.8% on ReAct and
2.9% on llama.cpp over general W1_M in saved single-stream screens. The matched
coding 4-bit control finished on retry. The coding pack led it by 6.0% in
decode across separate sessions, with 320/320 exact control requests. [Result](results/pack-screen/result.md).

## Current candidate and retained controls

### F042: Does the retrained one-bit release beat Baseline on the frozen public gate?

Yes. After 825,000 updates on 100,000 licence-audited prompts, the 279 MB file (65,536-row
shortlist) ran 1.058× stock Baseline on the 880-prompt general scenario (95% 1.055–1.061) and
1.061× a 4-bit control fine-tuned on the same data with the same shortlist. All five guardrails
had lower bounds above 1.00 against both. Session drift was 0.9996. Against the control,
acceptance is within about a point, so the one-bit lead comes from cheaper drafting. On general
requests the shortlist gives stock 1.049×, so against shortlisted Baseline the release is only
1.009×. Against llama.cpp's `IQ1_S` of DFlash (real importance matrix, calibrated depth) it is
1.14–1.45× faster in every scenario (general 1.201×). The NVFP4 target gives 1.061× on general. A clean install reproduced the gate's tool-call
outputs exactly, and the published route with Unsloth's current target keeps exact outputs and
about the same lead (1.029× against 1.035× on 40 prompts). Exactness needs
`GGML_CUDA_DECODE_CONSISTENT=32`. RTX 5080, batch one only.
[Result](results/release-retrain/result.md).

### F041: Which Stage 2 screens change the release recipe?

Only data. Four times more distinct data at about one pass raised one-bit acceptance by 1.6 and
2.4 points, while repetition cost up to 21. Trained attention tables (also with rounding during
training), trained vocabulary rows and top-32 soft targets showed no resolved served advantage at
2,370 or 14,000 updates; one-bit attention could save at most 2.6% of round time.
[Result](results/release-stage2-screens/result.md).

### F040: Does the 284 MB file keep its speed on fresh Q4KM requests?

Yes. It was 1.9–5.6% faster than stock Baseline across six protected request
suites on the RTX 5080, with all six paired lower bounds above parity.
The protected agentic suite completed zero assignments in every arm. On DEV,
a JSON tool-call format reversed the lead's speed advantage over Baseline.
The 185 MB file matched the 284 MB file's draft counts and request throughput
on the 120-request DEV panel and added 5.6 seconds to startup.
[Result](results/release-qualification/result.md).

### F039: Does bypassing two gate/up input channels help after matched training?

After 21,000 updates, the bypass gained 0.58 points on the 32-request offline DEV
replay against the same-seed one-bit arm (95% interval −0.07 to +1.42). That falls
below the one-point threshold. An unchanged second seed differed by 0.14 points on
the served DEV panel. The bypass still has no native timing. Keep the current
release recipe. [Result](results/two-channel-bypass/result.md).

### F038: Do the leader and trained 4-bit control still tie when timed together?

Yes, within 1% on thinking-on, sampled and agentic DEV suites on the RTX 5080.
Both are roughly 11% ahead of Baseline on agentic tasks and complete 37 of 60.
The 4-bit control accepts more in every suite after 21,000 updates against the
full-head leader's 335,812. All twelve arm observations are registered.
[Result](results/fresh-native-references/result.md).

### F037: Which comparators does the leader's size and speed claim have to survive?

Three were measured on the panel, exact outputs, runtime-v10:
- stock low-bit files of Baseline do not match the leader: the publisher's 2-bit file
  (244 MB) accepts 39.3% and the 3-bit file (314 MB) 52.0%, against the leader's 50.8% at
  284 MB, and both are slower than Baseline;
- the target's built-in draft head needs no drafter file, accepts 57.9% against Baseline's
  53.4% and runs at 0.964× Baseline; every size or speed claim has to name it;
- with the same shortlist the leader's small file is 1.8% faster than the 4-bit control,
  and 1.1% slower in the matched full-table form; the control accepts 3.8 points more after
  21,000 updates against the leader's 335,812.

With no training, sign weights collapse the start (10.3% simulated acceptance against
60.8%), and two near-constant input channels carry most of it: sending them through
Baseline's own columns gives 30.5%, while 8-bit inputs alone give 13.0%. Whether that
survives training was checked in [F039](#f039-does-bypassing-two-gateup-input-channels-help-after-matched-training).
One run per tier, reused DEV data, stock conversions only.
[Result](results/claim-comparators/result.md).

### F036: Does the leader's file need to ship vocabulary rows at all?

No. Without them the file is 185 MB against Baseline's 381 MB (51.5% smaller). The server
rebuilds the 68,728 shortlisted rows from the target's table at start-up:
- the built rows equal the shipped ones byte for byte, and drafts are identical to the
  284 MB small file's on the 60-request screen and 8 pilot tasks;
- start-up takes 6.5 seconds against 0.85; GPU memory and speed are unchanged.

Screen and pilot only, one arm order; the file needs runtime-v11.
[Result](results/shortlist-derived-rows/result.md).

### F035: Can the leader's file be smaller than Baseline's with nothing else changed?

Yes. Carrying only the 68,728 shortlisted rows of its vocabulary table, the leader's file is
284 MB against Baseline's 381 MB (25.5% smaller) and the server uses 340 MiB less GPU memory:
- drafts are identical to the full-table file's on all 180 screen and panel requests;
- it passes the owner policy with no shortfall at 1.05–1.13× Baseline as released;
- against Baseline with the same shortlist it is about 1.03× on ordinary requests and 1.12×
  on agentic coding.

One arm order, reused DEV data; the small file needs runtime-v10.
[Result](results/shortlist-only-table/result.md).

### F034: Does the leader's result come from one bit or from our training data?

From the data. Baseline's own 4-bit architecture, fine-tuned on `train-final-02-fused` for
21,000 updates (66 minutes), runs as fast against Baseline as the one-bit leader does after
335,812 updates:
- agentic 1.110× against 1.108×, long 1.016× against 1.013×, short 1.011× against 1.010×,
  thinking-on 1.010× against 1.007×, sampled 1.004× against 1.011×;
- it passes the owner policy with no shortfall, with exact outputs;
- at equal data, order and updates it accepts 7.84 panel points more than one-bit
  (7.26, 8.39), down from 10.84 at 2,000 updates.

The leader stays level only through cheaper rounds, worth about 3.5 acceptance points;
about half of that is its smaller vocabulary table, not one bit. The control trained 16
times shorter than the leader, with one seed, on reused DEV data: a floor for 4-bit, not a
matched-length verdict. [Result](results/one-bit-attribution/result.md).

### F033: Does fused storage with more data and a longer run pass the release policy?

Yes, on reused DEV data. Fused F16 storage cost −0.18 acceptance points (−0.39, +0.03),
pooled over three seeds, so TRAIN grew to 13,394 fused records (142 GB). Two passes of
335,812 updates give export `ef068eba…`:
- +2.1 to +2.9 points over `ae6569f6…` on the three screens, every lower bound above 0;
- speed against Baseline: agentic 1.108× (1.091), long 1.013×, sampled 1.011×, short
  1.010× and thinking-on 1.007×;
- the owner policy passes with two tolerated shortfalls, at lower bounds of 1.000 and 0.998.

It is the provisional acceptance leader since 2026-11-19. A speed claim still needs
protected confirmation data. [Result](results/fused-data-expansion/result.md).

### F028: Does broader scenario coverage establish that final S4 is faster?

No. The joint seven-scenario reports include the registered agentic slice and suite:
Q4KM agentic is inconclusive against Baseline and NVFP4 narrowly leads, while thinking
and sampled requests trail Baseline on both formats. Ordinary request speeds against
saved controls remain historical, without fresh timing intervals. Both Level 2 reports
require Level 3 and neither full report establishes “faster.” The agentic slices complete
5/12 and 7/12 versus 37/60 in each full suite. The extended 160-window diagnostics preserved the original
120 metrics and passed a 73.4-second resident interruption; 120 fresh confirmation
requests remain frozen and unexecuted. [Result](results/scenario-benchmark-levels/result.md).

### F001: Which drafter is the incumbent?

The external DFlash Q4KM drafter is the Baseline. [Result](results/baseline-identity/result.md).

### F002: Do the retained W1_M and Csmallbroad states beat Baseline?

Neither beats the external baseline; retain the latency and memory tradeoffs. [Result](results/retained-drafter-tradeoffs/result.md).

### F003: Did continuing W1_M training on the same data help?

The fixed-data continuation worsened acceptance and request throughput. [Result](results/he4-fixed-data-continuation/result.md).

### F004: Did the November 8 forty-sequence HE4broad run beat Baseline?

It ended at 24.5658% acceptance and 174.113 tok/s, against 185.444 for target-only and 65.3257% and 249.662 tok/s for Baseline. [Result](results/he4broad-fresh-source-training/result.md).
2026-11-12: this is a historical run, not W1_M's current standing; see F014.

### F005: How many prompts did the null-topic deduplication bug drop?

The missing-topic bug rejected distinct prompts; an eight-prompt discrepancy remains unresolved. [Result](results/null-topic-deduplication/result.md).

### F006: Did the accepted Csmallbroad continuation help?

The continuation produced no consistent throughput improvement. [Result](results/csmallbroad-continuation/result.md).

### F007: Did the original DFlash2 Q4 and F16 native paths work?

No, both produced nonfinite logits. [Result](results/dflash2-native-logit-failure/result.md).

### F008: Can execution speedups compensate for model quality?

Not so far. [Result](results/execution-speed-and-model-quality/result.md).

### F009: Did any binary method beat the retained W1A8 pipeline?

No. [Result](results/binary-method-comparison/result.md).

### F010: Which retained training states survived the November 6 cleanup?

34 archives were retired and five survived November 6; those five obsolete states were
retired November 12 after compact evidence preservation. [Result](results/retained-training-states/result.md).

### F011: Does the retained modern index reconcile?

Yes. [Result](results/modern-index-reconciliation/result.md).

### F012: What did the activation-family comparison establish?

In the November 4 modern 4B/RTX 5080 campaign, learned-small G4/D8 was faster on complete heldout requests than the other retained trained activation-family endpoints, but remained slower than external DFlash Q4_K_M. [Result](results/activation-family-comparison/result.md).

### F013: Did the historical binary pipeline profile establish binary acceleration?

No general binary-acceleration claim followed. [Result](results/binary-pipeline-profile/result.md).

### F014: Where does the current 220,095-update HE4broad state stand?

On 600 Q4KM DEV prompts it reached 41.85% acceptance (0.84 of 2 drafts per round) and
180.9 tok/s: 1.07× target-only, 0.85× Baseline (65.77%, 213.5 tok/s). It does not beat
Baseline. [Result](results/he4broad-final-standing/result.md).
2026-11-13: measured under depth 2 and runtime-v5; F023 gives the protocol-v3 standing.

### F015: Does any drafter speed up the live tool tasks?

Not measurably. Over 36 task runs target-only took 7.40 s per assigned task, Baseline 7.49
and W1_M 7.99; each drafter doubled prompt processing, cancelling its decoding gain.
Twelve tasks from one project.
[Result](results/he4broad-final-standing/result.md).
2026-11-13: under protocol v3 Baseline is 1.48× faster than target-only on these tasks (F023).


### F016: Which step-size recipe should fresh grouped W1_M training use?

Over 7,800 fresh updates (the old 8-hour run's 3.3M labels), decaying the step size raised
60-request screen acceptance from 51.4% to 53.3%. A bounded clamped row latent scale needed
a 4× sign step to match it (53.3%; 50.4% at the old step). All arms beat the old state's
46.4% on that screen; Baseline scores 69.6%. Arm D's state is kept for continuation. One seed.
[Result](results/step-size-schedule-latent-scale/result.md).

### F017: What does exact speculative verification cost, and is it causing problems?

`GGML_CUDA_DECODE_CONSISTENT=32` costs every arm about 4–6% of decoding (19% for target-only
at 8K–16K inputs). It makes rounds jump 28% beyond depth 3, so exact Baseline decodes fastest
at depth 3: +6.6% over depth 2 on the 120-request panel (217.7 vs 204.3 tok/s), within 3% of
the best inexact setting. Without it, outputs differ only through near-tie flips (logit margin
≤0.40, always the target's second choice). Speculative runs differ from target-only in 55% of
panel requests at depth 4, and target-only itself changes in 62%. No wrongly accepted draft
occurred in 11,055 traced rounds. Keep exactness.
[Result](results/cuda-decode-consistency-cost/result.md).

### F018: Why does any drafter double prompt processing?

Runtime overhead around the drafter, the same for Baseline and W1_M. About 0.057 ms per
prompt token is the GPU idling while target features are copied through host memory.
Target kernels are unchanged and drafter kernels are about 2%. The drafters' 4,096-token
sliding window also grows each context checkpoint from 50 to 130 MiB, about 100–140 ms
per short cached call. Fixes that keep target outputs exact are proposed, not built.
[Result](results/speculative-prefill-overhead/result.md). Correction 2026-11-13: built
and measured in F020.

### F020: Do the exact prompt-overhead fixes work?

Yes. Runtime-v6 keeps target features on the GPU and copies checkpoints into reused,
pre-faulted host memory. Every output, token ID and proposed/accepted count matched
runtime-v5 on synthetic prompts, 60 DEV requests and 12 live DEV tasks. Drafter prompt
overhead fell 64–91%: at 16,000 tokens from 1,027 to 119 ms, and a 32-token cached call
from 210 to 55 ms. On live tasks Baseline took 70.1 s against target-only's 83.8 s
(v5: 84.6 against 89.5), and W1_M matched target-only.
[Result](results/drafter-prompt-overhead-fixes/result.md). 2026-11-13: adopted as the
benchmark runtime in protocol v3 (F023).

### F019: Does the fixed depth-2 exact protocol treat W1_M and Baseline fairly?

No. Depth 2 caps Baseline below its best exact depth (3) while W1_M loses nothing, so on the
120-request Q4KM panel W1_M's speed ratio to Baseline is 0.87 at depth 2 against 0.80 with each
drafter at its best exact depth (arm D: 0.88 vs 0.82), about 7–10% too favourable. Fixed depth
3 matches the best-depth ratios within 1%. Exact mode leaves acceptance on identical text
unchanged and does not systematically favour W1_M. Depth 3 is proposed as the shared default.
[Result](results/draft-depth-fairness/result.md). 2026-11-13: adopted in protocol v3 (F023).

### F021: Can a drafter's serving depth be chosen per deployment without a panel sweep?

Yes, on the measured Q4KM/runtime-v5 deployment. `benchmarks calibrate-depth` takes 2–4 GPU
minutes. It combines one depth-15 survival run with short cost sessions at depths 0–15 and
recommended each drafter's measured best panel depth: Baseline 3, W1_M 220,095 2 (3 within
2%), arm D 3 (2 within 2%). Predicted depth-3/depth-2 ratios were within 1.5% on the
complete-request clock and 2.5% on decode; screen decode ratios at depths 2–15 within 1–3%. Absolute speeds vary about ±5% between
sessions. Summing per-position acceptance instead of splitting deep rounds undercounts
shallow depths by up to 14%. [Result](results/draft-depth-calibration/result.md).

### F022: Should W1_M train on the block size it is served with?

Yes. At about equal optimizer time from arm D's start, training every update on 4-slot
blocks raised screen acceptance over 16-slot training by 6.6, 6.0 and 5.1 points at depths
2, 3 and 4 (60.0%, 49.1%, 40.7%). Random 3–16-slot blocks with reach-weighted positions
gained 4.1–5.0 points but trailed 4-slot blocks by 1.0–1.6 at every tested depth; they
keep deeper positions better on DEV, untested natively beyond depth 4. Baseline still
leads by about 10 points. The 4-slot state is kept. One seed.
[Result](results/block-size-and-reach-weights/result.md).

### F023: How do Baseline and S4 stand under benchmark protocol v3?

Protocol v3 (runtime-v6, exact depth 3, no RAM prompt cache) is the default; target
outputs and depth-3 draft counts match runtime-v5 exactly. Baseline runs 1.36–1.43× target-only
on the 60- and 120-request cohorts, 1.70–1.72× on the prefix harness and 1.34–1.48× on live
tool tasks, on both precisions. S4 reaches 0.88–0.93 of Baseline's request speed, 11–13
acceptance points lower; on live tasks with matching trajectories it ties Baseline
(Q4KM 47.3 vs 47.6 s, NVFP4 30.5 vs 30.0 s). The 220,095 export reaches 0.79 of Baseline on
the panel. S4's live trajectory diverged on 1–2 of 12 tasks through cached-prefix reuse after
a drafted end-of-turn token, so it has no live reference. Depth-2/runtime-v5 ratios are not
comparable. [Result](results/benchmark-protocol-v3/result.md).
Correction 2026-11-13: runtime-v7 removes the divergence; S4 now has live references (F024).

### F024: Can drafter arms stay exact on live tasks?

Yes. Runtime-v7 drops a stopping token that was an accepted draft from the session cache,
so the next call reuses the same prefix as target-only. S4 then matched target-only on all
12 live tasks of both precisions, call by call including cached counts. Target-only and
Baseline matched runtime-v6 everywhere, and every request output and draft count was
unchanged. Live, S4 ties Baseline: Q4KM 55.0 vs 55.4 s (target-only 78.1), NVFP4 38.2 vs
38.9 s (51.6). All 24 v3 references were re-recorded from the exactness panels, because a
reference binds its runtime; S4 is the prior leader on all four cohorts. No speed cost was
measured on a quiet host. [Result](results/stop-token-cache-exactness/result.md).

### F025: Does more training on more data still help S4, and where does it flatten?

Yes, up to about two passes. Continuing S4 on the 6K corpus plus 6,000 new natural prompts
from the original corpus raised screen acceptance from 49.1% to 55.2% by three
optimizer-hours (1.85 passes, 53,000 updates), then flat to the end (54.9% at 4.06 hours).
On the 120-request Q4KM panel the final state accepts 46.6%, 5.2 points above S4, and
trails Baseline by 6.8 instead of 12.0. Training loss kept falling and repeated groups score
0.6–0.75 lower than on first sight while DEV moved a few points: the drafter mostly memorizes
after two passes. The flattening coincides with the cosine tail, and no 6K-only control ran,
so the old prompts' own effect is unknown. [Result](results/s4-data-curve/result.md).
2026-11-16: a restart at a fresh step size on the same data gained nothing, so the flattening came from
the data; see F029.

### F029: Which quantizer or teacher features help S4 in short matched runs?

None clearly. In 30-minute runs matched to S4's control:
- three-valued feed-forward weights raised DEV prefix survival by 4.2 points and a second one-bit plane
  by 3.3; neither is servable yet;
- full precision gained only about 2 points, so weight precision is not the limit at this length;
- 2-bit weights and per-128-input scales showed nothing;
- matching a full-precision teacher's hidden values gave +0.2 acceptance points (−0.4, +1.0) at the
  normal memory setting on native Linux, and the owner rejected the teacher;
- one more optimizer-hour at a fresh step size on the data curve's own prompts gained +0.4 (−0.7, +1.4).

[Result](results/s4-feature-screen/result.md).

### F030: How fast is the candidate against Baseline on native Linux with the recovered kernel?

About even: the leader runs at 0.96–1.00 of Baseline's request speed on every routine panel
(broader Q4KM 0.965, 0.956–0.974) with acceptance 4.6–7.9 points lower. Native Linux shortens
every round by about 11% against WSL for both drafters, mostly CPU-side waiting. Target
verification is about 80% of a round, so the leader's 22% faster drafter saves only 4% per round,
and its lower acceptance cancels that. [Result](results/native-linux-references/result.md).

### F031: Does training the attention and fusion tables help in one-hour runs?

A little on the screen, not on DEV. Small-step trained tables gained +1.3 screen acceptance
points (+0.6, +2.0) over a matched frozen run and large-step +0.9 (+0.1, +1.7); DEV top-1 and
survival stayed within noise. All arms used `Q4_0` tables, whose speed cost is about the size
of that gain. [Result](results/trained-attention-tables/result.md).

### F032: Which recipe should the release candidate use, and how close is it to Baseline?

A calibrated start is the one feature that mattered: +7.4 screen acceptance points over two
seeds in 35-minute runs (+6.5, +8.3). Gradual precision, a larger clip step, fast trainer
arithmetic, fused F16 storage, round-state weighting and per-slot rounding all tied or lost
(fused storage pooled over two seeds −0.36, lower bound −1.07, just short of admission). One 3.1-hour run of the assembled recipe on the new 9,047-record TRAIN set
(about two-thirds of a pass, still rising) runs at 1.105× Baseline on agentic coding
(1.089, 1.120) and 0.978–1.003× on greedy, long, sampled and thinking-on requests, with exact
outputs: the owner's speed policy fails narrowly on thinking-on (lower bound 0.969). A native
vocabulary shortlist adds 3.3% speed with no acceptance change, but Baseline gains 4.4% from the
same change. Proposed release recipe: this one sized to about two passes, an extrapolation.
Its final export `ae6569f6…` was the provisional acceptance leader from 2026-11-18 (+2.41 points
over `5749a05f…`) until [F033](#f033-does-fused-storage-with-more-data-and-a-longer-run-pass-the-release-policy) superseded it on 2026-11-19.
[Result](results/release-candidate-screen/result.md).

## Earlier experiments and durable lessons

### Packed low-bit paths did not beat ordinary EAGLE in the Turing suite

[Result](results/turing-quantization/result.md).

### Changing activation precision alone did not close the W1Ax serving gap

[Result](results/turing-activation-policy/result.md).

### Scale fitting and selective precision rescue improved acceptance without earning promotion

[Result](results/scale-and-head-recovery/result.md).

### The combined A8 recipe lost to its reference and both trailed Q4_0

[Result](results/a8-equal-budget-recovery/result.md).

### Released seven-token DSpark and DFlash beat Q4_0 EAGLE on Turing

[Result](results/released-block-drafters/result.md).

### A large catch-up penalty was not inherent to DSpark

[Result](results/historical-dspark-cost/result.md).

### Better fusion reconstruction did not establish better native acceptance

[Result](results/fusion-fitting/result.md).

### Matching forward values did not guarantee matching learned-quantizer gradients

[Result](results/cpu-training-contracts/result.md).

### Exact bounded CPU replay required matching native arithmetic and cache history

[Result](results/native-parity-diagnostics/result.md).

### Verifier parity and runtime speed depend on the exact arithmetic contract

[Result](results/verifier-and-runtime-controls/result.md).

### Broader data and simple objective additions did not establish serving gains

[Result](results/data-and-objective-controls/result.md).

### Fixed clipping beat learned clipping in one matched held-out comparison

[Result](results/fixed-versus-learned-clipping/result.md).

### Remote input materialization dominated the audited HE4broad training clock

[Result](results/input-locality-and-clock/result.md).

### Historical results survived cleanup but many exact model states did not

[Result](results/artifact-retirement/result.md).

### Historical research proposals remain hypotheses rather than measured W1_M improvements

[Result](results/research-hypotheses/result.md).

### Skipping unused catch-up head work gave a small matched throughput gain

[Result](results/unused-head-pruning/result.md).

### The packed W1A1 head was slower than ordinary EAGLE on RTX 5080

[Result](results/packed-head-native-comparison/result.md).

## Evidence preservation

[Historical reports and committed source are independently recoverable](results/archive-preservation/result.md); raw-artifact limits remain explicit.

[Historical raw outputs are replaced by compact evidence](results/historical-output-retirement/result.md):
Windows archives and closed qualification payloads are retired after report/source
preservation, member authentication and comparison-total verification; current development
inputs and saved-control dependencies remain.

## Development benchmarks

[Saved controls and resident checks](results/reusable-acceptance-checks/result.md):
complete 60-request training pauses took 77–81 seconds including cold data materialization.
Candidate-only 120-request/18-prefix/12-live comparisons took 6–7 minutes per precision;
failure recovery preserved exact state and reused historical controls.

## Training throughput

[Grouped updates](results/grouped-updates/result.md): training one group of windows per
update raised RTX 5080 update throughput from about 90 to about 2,100 labels/s at typical
context within a 14 GiB device cap; before prefetching, disk loading limited end-to-end
training to about 970 labels/s, and step sizes still need retuning.

[Sequence prefetch](results/sequence-prefetch/result.md): loading the next group's sequence
in the background, hashing feature bytes in memory and converting FP16 to FP32 on the GPU
raised end-to-end throughput from 810 to 1,685 labels/s on real weights, within 9% of
update-only throughput, with bit-identical states.

## Capture storage

[The frozen 6K TRAIN bank is fully captured](results/frozen-train-bank-capture/result.md):
all 6,000 records passed product validation and metadata admission; FP16 arrays use about 230 GiB.

[The TRAIN expansion adds 2,633 records and 1.72M supervised positions](results/train-bank-expansion/result.md):
874 target-generated agentic tool sessions (one exact multi-span capture each, 0.27M labels)
plus longer-answer code, writing, conversation, maths and paper prompts, 194.9 GB FP16 in
4.9 GPU hours; the mixture with the 6K corpus admits 8,633 records. Learning value is unmeasured.

[Early rounding screen](results/fp16-feature-screen/result.md), followed by
[matched training/native adoption](results/fp16-storage-adoption/result.md).

- [HE4broad checkpoint migration](results/he4-checkpoint-migration/result.md): the final original checkpoint reproduces its next update exactly after correcting cache gradients.

- [Earlier bounded capture qualification](results/fp16-capture-qualification/result.md):
  superseded for adoption by the matched 1,024-update study above.

[Legacy artifact closeout](results/legacy-artifact-closeout/result.md): compact evidence
and independent source/WIP recovery replace obsolete large raw run trees. Current corpora
and the original HE4broad continuation parent remain intact. The old 5080 and 2080 Ti
checkouts and obsolete external artifacts have been removed after preservation checks.

### F026: Where does S4 spend a speculative round on WSL2?

Target work and host waiting dominate; one-bit feed-forward saves no time at depth 3.
The drafter counter excludes handoff. [Result](results/round-profile-baseline-s4/result.md).

### F027: Does the six-project agentic suite distinguish S4 from Baseline?

The frozen 60-task suite completes 37/60 on both target formats, with exact
Baseline/S4 agreement to target-only on all tasks. S4/Baseline task rate is
0.9952× [0.9605, 1.0226] on Q4KM and 1.0090× [1.0003, 1.0196] on NVFP4;
project-bootstrap intervals do not establish timing stability for that small
lead. The fixed 12-task slice and 15 unexecuted confirmation tasks are retained.
[Result](results/agentic-coding-suite/result.md).
