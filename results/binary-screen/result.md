# Lower the learning rate before crediting the larger update

The strongest 1.3 training lead is **half peak rates across all groups**.
Combine that with three-label admission and up to 116 windows per update
for the next screen. Doubling the peaks hurt. At the original rates the
larger update gained 1.02 acceptance points. At half rates its advantage
shrank to 0.21 points, with an interval spanning zero. Keep the larger
update for its speed. The best rate was at the low end of the sweep.

## What ran

December 26–27, 2026, RTX 5080, `f0c2fcf3`. See the [data, arithmetic and
restart tests](../binary-rehearsal/result.md) and [runtime and compression
tests](../runtime-screen/result.md). One pass on the same 192-prompt TRAIN
pilot in shuffles 8101 and 8102, reversing treatment order within batches
of fits. Fresh binary initialization, calibrated A4/A8, four slots, full
training head, AdamW, zero weight decay, cosine, 2% warmup rounded down,
global norm cap 1. Baseline peaks were 0.004 for signs and 1e-5 otherwise.
All rate factors scale every group. The primary screen used the guarded
arithmetic throughout. All 60 main fits matched the audited plans, live
update counts, labels, optimizer checks and physical-call counters.

Native v14 B1 used depth three, the same 65,536 released head rows and
codes plus request history, 32K context, F16 KV, decode consistency 32,
cache RAM zero and one warm-up. Every panel had a fresh target. Shuffles
used opposite draft orders. We checked individual requests, greedy tokens,
text, stop reasons, model hashes and live proposals. The controls repeated
exactly across panels at the same cap. The two caps reuse the same prompts.

The primary outcome is total accepted / total proposed on **48 general DEV
families**, averaged over two training shuffles. Twelve specialist families
are separate. Intervals resample families within category 10,000 times,
pairing the same draws across shuffles. We used two-sided 95% intervals
with Bonferroni tails for 32 contrasts per screen, increased from 24.
They describe this fixed bank and these shuffles. Additional comparisons
and adaptive follow-ups are exploratory. No independent general panel,
public gate, confirmation data or production run was used.

## Allocation, admission and rates

Seconds are mean training loop time, excluding setup, DEV and export.
HTTP is mean general complete-request tokens/s at cap 512, computed as
total tokens / total HTTP wall time per shuffle. Times are diagnostic.
Acceptance columns are percentages, with changes below in points.

| Arm | Loop s | Cap 128 | Cap 512 | HTTP |
| --- | ---: | ---: | ---: | ---: |
| A, legacy full15 | 224.5 | 37.35 | 40.18 | 319.6 |
| B, wider draw | 224.6 | 37.36 | 40.17 | 319.7 |
| C, redistributed A | 176.7 | 37.15 | 40.15 | 319.7 |
| D, redistributed B | 177.0 | 37.90 | 40.41 | 320.5 |
| Balanced full15, 58 | 162.5 | 37.41 | 40.43 | 320.7 |
| All min3, 58 | 198.9 | 38.02 | 40.92 | 322.5 |
| Matched halves, 58 | 200.8 | 37.56 | 40.44 | 320.5 |
| Same pieces, 116 | 180.2 | 38.91 | 41.45 | 324.4 |
| 116 at 1.4× | 180.3 | 37.44 | 40.42 | 320.5 |
| 116 at 2× | 180.2 | 35.85 | 38.72 | 313.8 |
| Packed 116 | 159.6 | 38.78 | 41.59 | 324.9 |
| Packed stride three | 155.8 | 38.64 | 41.54 | 324.8 |
| Matched 58 at 0.7× | 200.9 | 38.69 | 41.84 | 325.9 |
| Matched 58 at 0.5× | 201.0 | 39.51 | 42.40 | 328.2 |
| Matched 116 at 0.7× | 180.3 | 39.56 | 42.33 | 328.0 |
| Matched 116 at 0.5× | 180.4 | 40.05 | 42.61 | 329.0 |
| Packed 116 at 0.5× | 159.8 | 40.19 | 42.81 | 330.0 |

A–D held 65,362 windows, 196,086 labels and 1,417 steps constant. A single
SWE prompt had 65 legacy steps for 65 windows, 4.59% of steps on 0.10%
of windows. C and D redistributed steps by prompt length. B and D drew
from longer and shorter valid chains, replacing 5,706 / 5,739 anchors.
The primary D−A at cap 512 was +0.23 [−0.26, +0.77]. B−A was −0.01,
C−A −0.03, D−C +0.26 and D−B +0.24. The interaction was +0.27
[−0.56, +1.07]. Redistribution saved 21% of loop time. Packing, update
order and gradient covariance change together.

Balanced full15 used 1,221 steps. All min3 admitted 192 instead of 190
prompts, 80,241 windows and 240,723 labels in 1,468 steps. Sampled-origin
share rose from 12.9% to 27.0% and end labels from zero to 101. The extra
22% time bought +0.49 [−0.02, +0.97]. The matched four-bit comparison
gave +0.42 [−0.17, +0.98]. This is weak evidence for admission by itself.

The matched batch pair used the same physical pieces and order, with
1,586 vs 793 Adam steps. At cap 512 the 116 gain was +1.02 [+0.54, +1.49]
at 1×, +0.49 [+0.03, +0.96] at 0.7× and +0.21 [−0.27, +0.70] at 0.5×.
Halving the rates gained +1.96 [+1.49, +2.44] at 58 and +1.16
[+0.66, +1.68] at 116. The 116 half-rate gain over 116 at 1× was
+1.12 and +1.20 in the two shuffles. At 1×, coalescing to 955 physical
calls saved another 11% time with +0.14 [−0.37, +0.64]. Stride three
saved 2.4% more with −0.05 [−0.62, +0.50]. Keep ordinary shuffled order.

The combined fit used sign LR 0.002, all others 5e-6, 15 warmup steps
and 793 total. It ran 955 physical calls with up to seven per update,
peaking at 14.14 GiB allocated. Against balanced full15 it gained +2.78
[+1.69, +3.97] at cap 128 and +2.37 [+1.73, +3.00] at cap 512, or +2.20
and +2.55 separately at 512. The time difference was only 2.7 s while
processing 23% more labels. The lowest category gain was multilingual
(+0.88 at 512). These contrasts join repeated, verified greedy controls
across panels. In the same panel at 512 halving packed rates gained
+1.22 [+0.67, +1.76]. Packing the half-rate trial gained +0.20
[−0.24, +0.67] versus matched pieces. This is a screening candidate.
We have no lower-rate full15 control or equal-time learning curves.

Across both caps the audit joined 15,720 measured requests, including
repeated controls. There were 74 full binary fits in this comparison,
including the two repeated configurations per seed. The 14 follow-up
fits cover smaller rates, outlier refits and the combined setting.

## Other isolated changes

General changes against balanced full15, except tails against min3 and
mix against its matched control. The min3 repeat reproduced parameters,
per-step losses and native counts. Time is per shuffle.

| Treatment | Loop s | Δ128 | Δ512 | Adjusted interval at 512 |
| --- | ---: | ---: | ---: | ---: |
| All shorter tails | 212.2 | +0.09 | +0.11 | −0.47 to +0.72 |
| Tails at matched windows | 198.5 | −0.17 | +0.02 | −0.48 to +0.53 |
| Mix swaps | 153.2 | +0.20 | −0.22 | −0.82 to +0.35 |
| Position decay 2 | 162.6 | 0.00 | −0.19 | −0.63 to +0.27 |
| Position decay 0.75 | 162.5 | −0.24 | −0.44 | −0.96 to +0.06 |
| TRAIN prefix weighting | 162.6 | +0.16 | −0.27 | −0.88 to +0.32 |
| First miss, 20% floor | 176.3 | +0.44 | +0.28 | −0.16 to +0.72 |
| Split clipping 90/10 | 162.6 | +0.23 | +0.22 | −0.30 to +0.72 |
| Split clipping 50/50 | 162.6 | +0.46 | +0.11 | −0.37 to +0.60 |
| Down | 162.6 | −0.18 | 0.00 | −0.43 to +0.39 |
| Down, compensated | 162.6 | 0.00 | +0.08 | −0.40 to +0.59 |
| Down, wider refit | 162.8 | −0.13 | −0.23 | −0.79 to +0.33 |
| Gate/up | 162.7 | +0.49 | +0.36 | −0.06 to +0.75 |
| Gate/up, stronger | 162.7 | +0.20 | +0.13 | −0.32 to +0.60 |
| Gate/up, compensated | 162.7 | −0.11 | −0.49 | −0.94 to −0.05 |
| Gate/up, unclipped | 163.2 | +0.36 | +0.20 | −0.29 to +0.68 |
| Down and gate/up | 162.6 | +0.57 | +0.15 | −0.26 to +0.56 |

- All tails admitted 249,671 labels and 307 end visits. Matched windows
  reduced labels to 233,666 / 233,649. The mix pair kept 181,692 labels,
  1,133 steps and 38 active swaps of 40 intended (15 code, six revisions,
  11 real follow-ups, six reasoning). Two lacked valid full15 anchors.
  Code indicators were lexical. No tests were executed on those examples.
- The control used exp(−i/7). TRAIN prefix weights were 1, 0.227, 0.051.
  First miss discounted 44,096 / 43,968 later positions. Split clipping
  allocated squared norm to scale and midpoint vs other parameters. Both
  clips ran on every update. No change earned its cost convincingly.
- The two initial down floors gave identical parameters. Count them once.
  The stronger gate setting still clipped 10,240/10,240 selected values.
  Iterative refitting to 85% of the bound reduced those to zero, also
  392 to zero for 32 selected down channels per layer. Live gradients
  and gain drift were verified in all targeted layers. Neither solved
  general acceptance. Do not extrapolate to all outlier-training methods.

## WSP and limits

A separate matched pass used 2,126 updates of up to 32 windows, ordinary
FC, 23 fixed-code attention matrices with 2,499,584 tunable scalars and
frozen mixed layer-zero V. The existing WSP package supplied the codes.
The full pass reversed the initial 128-update preference for 3e-5.
Versus frozen WSP, 1e-5 gained 0.015 / 0.019 consecutive hits out of three
on 40 teacher-forced general DEV families, adjusted interval −0.020 to
+0.057. At 3e-5 it changed +0.003 / −0.037, at 1e-4 +0.008 / +0.002.
Ordinary attention gained +0.044 / +0.010. Joint updates took 242 s vs
223 frozen and 214 ordinary. This leaves a possible 1e-5 follow-up.
Fresh WSP code fitting, compressed FC and joint native export remain open.

On 72 additional disjoint specialist DEV prompts at cap 128 (24 per slice)
packed 116 at 0.5× vs balanced full15 gained +4.94 points on tools
[+2.35, +7.71], +1.99 agentic [−1.63, +6.08] and +2.35 structured
[+0.09, +4.80]. Against 116 at the same rate before coalescing, agentic
lost 1.52 [−3.59, +0.55], with losses in both shuffles. The same comparison
lost 1.59 on the four original agentic families at 512. Preserve both
forms for a larger agentic check.

The original 279 MB W1_M scored 48.80% at cap 512. Stock was 54.28%,
matched min3 four-bit 54.57%. These pilots measure early learning. They
do not establish the final ranking, task-level improvement, sampled behavior,
thinking quality or production throughput.

## Input integrity incident

Exclude both orders of `native/sp8-*` and `native/repeat-*`. In the first
attempt all 72 second-order target signatures changed and the runner stopped
on a greedy mismatch. Cached target bytes differed at 86 offsets from
the pinned direct disk read. On retry the target matched but one 8101
comparison drafter had 511 different cached bytes. Its direct read also
matched its original export. We saved both discrepancies and evicted clean
pages of only those files. No weight file was rewritten. Cause unknown.

The replacement `native/verified-*` matched all input pins before and
after each order. The repeated controls matched prior request counts
and all retained repeated target signatures matched. A closing rehash
verified 2,228 files (89.6 GB). This cannot exclude earlier transient
errors. See [the reliability record](../binary-rehearsal/result.md#input-integrity).
Investigate host stability before production.

## Artifact disposition

Philip owns `artifacts/broad-1227/`. Keep the pilot bank and dependencies,
`fits/`, `fourbit/`, `joint/`, `rates/`, `unclip/`, `native/`, fitted initializers
and local launchers through the next screening decision. See the
[December 28 raw layer retirement](../binary-rehearsal/result.md#artifact-disposition).
Use `experiments.broad_report` with `--adjust 32` on `fits/`, then the local
`review.py` per panel, `final_audit.py` and `metrics.py` with the checkout on
PYTHONPATH.
