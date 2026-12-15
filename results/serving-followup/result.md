# Short verification batches can preserve target output, at a cost on Metal

A four-token prompt tail and a four-token speculative verification have
different output requirements. Selecting vector products only when **every**
token has an output preserved the original M3 Max target on the 36-prompt
screen. General drafting was slower than the target alone. On Ryzen the
order of attention reductions also mattered.

## Outcome

2026-12-15. Greedy single-stream runs with Qwen3.5-4B Q4_K_M, speculative
depth three. Values give decode tokens/s followed by tokens/s including
prompt processing and local HTTP. Aggregate predicted tokens before dividing
by total time. The first six-arm Mac run followed the table down and back up.

| M3 Max on AC, 36 prompts | Forward | Reverse | Exact per pass |
| --- | ---: | ---: | ---: |
| Target only | 68.26 / 39.57 | 39.28 / 24.45 | 36/36 |
| General four-bit | 54.43 / 32.43 | 30.32 / 19.66 | 36/36 |
| General one-bit | 53.00 / 31.38 | 31.03 / 20.18 | 36/36 |

Each pass returned 2,238 tokens. Both speculative arms repeated their draft
and acceptance counts. The general one-bit model accepted 1,394/2,350 versus
1,393/2,352 for the control. The two original [failure cases](../metal-serving/result.md)
matched the prior unmodified target at 96 tokens with the selective switch
and both diverged again with the switch off. The traced one-bit pilot
recorded 14,442 vector dispatches and 1,062 packed projections. Neither
appeared on the target. The four-bit arm used vector verification without
the BitDraft projections.

### Domain packs on Metal

Each domain used 12 prompts at the same cap and the same 16k shortlist for
the 1,000-prompt pack and its domain-trained four-bit control. Each arm
matched 12/12 in each order.

| Domain | Arm | Forward | Reverse |
| --- | --- | ---: | ---: |
| ReAct | Target | 43.73 / 30.22 | 46.19 / 31.72 |
| ReAct | Four-bit | 47.53 / 32.30 | 50.16 / 33.75 |
| ReAct | One-bit pack | 52.06 / 34.46 | 52.55 / 34.69 |
| Coding | Target | 45.83 / 20.49 | 29.29 / 14.42 |
| Coding | Four-bit | 37.57 / 18.21 | 24.72 / 12.52 |
| Coding | One-bit pack | 33.79 / 16.19 | 28.54 / 13.82 |

The ReAct pack accepted 535/630 versus 523/667 for the control. It led
the matched control in end-to-end throughput by 6.7% and 2.8%. Coding
accepted 482/791 versus 471/828, yet both drafters lost to target-only
and their ranking flipped. Only ReAct cleared the 2% wall-rate screen.

### Target and drafter costs on Metal

In the traced pilot, one target token took a median 14.37 ms. Verifying four
positions took 36.28 ms for one-bit and 36.25 ms for four-bit. The one-bit
verification included 1.30 ms through submission and 34.99 ms waiting for
completion. Four-slot draft generation took 5.13 and 5.75 ms respectively.
These are separate synchronized graph medians, including warmup, with
logging enabled. Do not add them to reconstruct ordinary request latency.

A separate diagnostic inserted synchronization at layer boundaries. Median
intervals ending at feed-forward normalization were 416/419 microseconds
for one/four-bit, then 374/475 through the layer output. Scoring the fixed
shortlist took 757/800 microseconds and the final output interval took
1,764/1,760. The latter includes expanding back into the full vocabulary.
The barriers disrupt overlap. These measurements locate candidates for
optimization and do not isolate individual GPU kernel durations.

Interleaving the four verification columns in the Q4_K, Q5_K and Q6_K
Metal grid preserved arithmetic but did not help. The trace counted 2,814
grouped dispatches. On the two original prompts, one-bit decode was
41.64/41.34 tokens/s grouped against 41.97/42.52 ungrouped. Each arm
accepted 108/159. Drop this scheduling change.

### CPU verification

The original CPU backend rejected the operations. The experimental kernels
read row-major weights, retaining the affine gains, fixed clips and midpoint.
AVX2, Arm dot product and their scalar controls each matched all 1,806,336
activation codes and 2,644,992 projection outputs. The first short server
request produced identical tokens and draft counts under SIMD and scalar.
The respective traces show 198 vector calls with zero scalar calls and the
reverse under forced scalar.

On Ryzen 7 9850X3D the first six prompts matched only 4/6 with either
drafter. Disabling weight repacking alone still gave 4/6. Matching small
matrix products fixed the short failure but left a coding failure at
token index 31. Single-query attention splits long key/value histories
across workers. Repeating the split per verified query gave 6/6 in both
orders for both models. The trace recorded 312 split calls, absent in
the matrix-only control.

The 36-prompt expansion then matched 34/36 for both. The first differences
were at zero-based indices 25 and 50 on prompts of length 236 and 1,504.
When a speculative block crosses a 256-token cache boundary, earlier
queries may inherit the larger padded history. Trimming whole masked
trailing blocks before choosing the worker partition restored the original
outputs in a three-prompt replay. The trace showed 512 to 256 and 1,792
to 1,536 reductions. No such events appeared on target-only runs.

The corrected Ryzen binary repeated the 36-prompt screen with unchanged
target-only tokens. Both drafters matched 36/36 in both orders.
One-bit was 1.91× target in decode and 1.54× including prompt time.
Reversing the order gave the same 2.4% wall-rate lead over four-bit.
The preceding six-prompt screen had slightly favored four-bit.

| Ryzen, 36 prompts | Forward | Reverse | Accepted / drafted per pass |
| --- | ---: | ---: | ---: |
| Target | 19.88 / 14.92 | 19.87 / 14.91 | — |
| General one-bit | 38.02 / 22.92 | 38.04 / 22.91 | 1,399 / 2,281 |
| General four-bit | 36.64 / 22.38 | 36.58 / 22.38 | 1,389 / 2,312 |

On M3 Max CPU the four-bit server initially crashed during vocabulary
shortlist initialization. Disabling repacking on all arms allowed the
comparison to run. The original stack identifies the failing function,
without proving the exact cause. The first six mixed prompts at 48 tokens
matched 6/6 on each arm in each order. Target-only decoded 28.61/29.21
tokens/s versus 21.68/21.68 for one-bit and 22.85/22.69 for four-bit.
Including prompt processing, the target led with 8.42/8.52 versus
7.51/7.55 and 7.68/7.65 respectively. Stop here on Mac CPU.

### Vocabulary selection

The runtime already augments its fixed vocabulary with up to 512 tokens
from the prompt and generated history. We counted unscored next tokens
by replaying the 64 saved references in each domain, excluding the first
token and admitting new tokens only after observing them. With the 4,096
most frequent training labels, request rows reduced misses from 497 to
190 of 10,906 on ReAct and from 1,844 to 839 of 30,008 on coding.
The deployed 16k domain lists with request rows missed 64 and 120.

On the first eight ReAct prompts, the same general four-bit model with
4k fixed rows accepted 324/514 without request rows and 335/480 with
them. End-to-end rates rose from 24.55 to 26.53 forward and from 27.17
to 28.68 reverse. Using 16k plus request rows also gave 335/480 at
27.49 and 27.70. All requests matched. Retain request rows. The smaller
base did not consistently beat 16k and leaves more coding tokens uncovered.

### What to test in training

The most promising precision change was a randomized 128-wide Hadamard
rotation before four-bit activation rounding. The table gives the relative
Frobenius norm of output error for sampled gate weights. The reference uses
unrounded activations and the original BF16 control weights converted to F32.
Each entry averages six layers and two seeds. Smaller is better.

| Weight approximation | Observed | Observed, rotated | Gaussian | Gaussian, rotated |
| --- | ---: | ---: | ---: | ---: |
| Original weights, activation rounding only | .480 | .129 | .156 | .152 |
| One sign plane | .735 | .463 | .601 | .615 |
| Three values | .693 | .351 | .444 | .457 |
| Two sign planes | .646 | .299 | .370 | .385 |

Recorded inputs came from the general one-bit drafter, 56 vectors per
layer across a warmup and one ReAct request, with four slots per call.
Apply the same orthogonal transform to inputs and weights and require
relative error under 0.00001 before rounding. Each 128-weight group uses a
mean offset. One plane uses mean absolute residual magnitude, the second
fits the remaining residual, and ternary zeroes values below 0.7 times
the first magnitude before refitting. Activations use per-vector symmetric
A4 scaling. This approximates converting a separate control. It does not
measure the trained W1_M recipe with fixed clips and learned gains.
The synthetic control used 16 Gaussian inputs and 16 with every 128th
channel amplified tenfold. Rotation helped on the latter (.761 to .556 for
one plane), but slightly hurt one-bit Gaussian inputs.

Without activation rounding, two sign planes gave .297 error on attention
queries and .328 on the vocabulary head. Symmetric three-bit rounding
gave .207 and .116. Four-bit gave .091 and .050. The head reference was
already Q4_K. These are projection errors on 256 sampled rows per seed,
not acceptance or model size measurements. The test does not include
the cost of rotation, scale storage or fitting a new drafter.

### Neural Engine

A layer-zero down projection used 18 groups of 512 inputs and four
base-four digits per signed byte, with a signed high digit. Integer partial
sums are bounded by 1,536, exactly representable in FP16. Host FP32
reconstruction matched 81,920/81,920 sums including opposing maximal rows
and a zero column. The Core ML plan preferred Neural Engine for CPU+NE
and CPU for the other two configurations. Median prediction including
packing and reconstruction was 1,580 microseconds for CPU+NE versus 1,294
for CPU only and 1,298 for CPU+GPU. The plan cannot prove hardware residency.
This single down projection exceeded the previous [1.16 ms Metal budget](../apple-projections/result.md)
for all 18 synthetic projections. The comparison has different boundaries.

## Scope and limitations

The mixed screen interleaves 12 general DEV prompts (three each from
chat-writing, reasoning, multilingual and thinking-on), 12 ReAct and 12
llama.cpp prompts. It uses the first 12 evaluation rows of each domain
and a 64-token cap. CPU pilots use the first six at 48 tokens. The mixed
warmup is a separate coding row. Release confirmation data and heldout24
were excluded. These are small DEV screens with no confidence intervals.
AC power did not remove drift. Rates changed substantially in the same
session even for the target. Compare within order and retain both passes.
Greedy agreement here cannot guarantee arbitrary sampling, longer contexts,
deeper trees, multiple slots or compatibility with another runtime.

## Decision

Keep the backends experimental. The scalar comparison establishes arithmetic
coverage. On Ryzen the general one-bit drafter narrowly led matched four-bit on
the larger screen. The size of the lead depends on the workload. On
M3 Max favor target-only for mixed prompts and keep the ReAct pack
as a domain-specific candidate. Leave the
Neural Engine conversion out of the server. Prioritize a matched training
pilot for rotation over further reducing attention and vocabulary precision.
Keep ternary and a second plane as controls until their speed and acceptance
are measured after training.

## Evidence and reproduction

Philip authorized the cross-platform follow-up on 2026-12-15 and required
an explicit graphics handoff for the 5080. The handoff preceded the
[coding control](../pack-screen/result.md). The CPU experiments used
jobwatch tasks 641–647. Task 643 stopped at the failed matrix-only pilot
as intended. The Mac ran on AC with loopback servers and no persistent
service.

[Requests and token hashes](requests.csv), [diagnostics and identities](result.json).
Follow the [CPU](../../benchmarks/cpu/README.md), [Metal](../../benchmarks/metal/README.md)
and [verification](../../benchmarks/verification/README.md) instructions.
The measured source is the same experimental pack tree as the
[first Mac screen](../metal-serving/result.md). Published v10 was checked
for installer compatibility only. The local source also supports domain
overlays. Run a fresh loopback server per arm, one slot, 8192 context,
512 batch and microbatch, Flash Attention, F16 KV, no prompt caching,
temperature zero and one excluded 16-token warmup. Use eight CPU threads
for CPU-only runs and four on Metal. Unset tracing and profiling for timing.
On the Mac, panel.py disables the selective switch for every target-only
reference. The two selective profile probes insert extra synchronization.

The local directory artifacts/apple-serving-02 contains panel.py for
Metal, plain.py for CPU without repacking, macpilot.sh, metalpanel.sh,
trial.sh and cpu-mac.sh for run order. On Linux use linux.sh, cpu-plain.sh,
consistent-cpu.sh, flash.sh, confirm.sh and boundary.sh in order on a fresh
runtime for the historical ablations. The final installer includes the
matrix, split and padding changes together. The measured CPU code matched
the result of applying all three installers to the pack source. Profile
instrumentation in patch.py and stages.py was separate from the CPU run.
The reverse confirmation used plain.py with 36 64 four one target.
The final Mac rebuild removed the grid experiment and diagnostic graph
barriers. Its two original probes matched target tokens up to 96 tokens on
Metal and a 12-token CPU smoke test matched with both drafters. The earlier
CPU pilot stopped at the four-bit crash. The cpu-smoke panel has only the
three completed requests. The later plain-pilot completed all four arms.
The original CPU split pilot emitted a literal escape at the end of its
trace line. The confirmation corrected only that diagnostic newline.

For the precision probes use the numerical environment with one BLAS thread,
precision.py then observe.py on the samples from the instrumented server.
Seeds 1201 and 9401 draw 256 rows per table. Source weights live in
artifacts/phase1-speed-packs/control-4bit-init-bf16.gguf and
artifacts/models/he4-q4-head-basis.gguf. For the Neural Engine screen use
ane.py with Core ML Tools 9.0 and NumPy 2.4.6 on Python 3.11. The input
is the third packed matrix of artifacts/apple-cpu-01/signs.bin. Discard
four warmups, then use 16 timed predictions per configuration. The adaptive
vocabulary builder adapt.py ranks only the two domains' TRAIN answers.
Run finalize.py from the repository root to verify and extract the panels.
It invokes compact.py and capture.py. Profiles use stats.py. Requests with
tracing enabled include an excluded warmup in the dispatch counts.

## Artifact disposition

Retain the sources, run scripts, manifests, profiles, logs, local model inputs
and raw per-request records under artifacts/apple-serving-02 and the earlier
pack and release directories. Keep one idle working copy on the Mac under
~/BitDraft/artifacts/apple-serving-02, including the verified model inputs,
to avoid repeating a 25-minute transfer. Temporary listeners close at the
end of each arm. No published binaries or model files changed.
