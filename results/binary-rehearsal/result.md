# A full binary pass took 12% less time with identical training results

For the next 1.3 experiments, keep the verified single-slot data, the guarded
binary training path and the exact restart checks. Recompute signs where
memory is tight. The larger feature cache bought little. These measurements
used lab code. The [maintained modes](../local-qualification/result.md)
are opt-in. The default training recipe is unchanged.

Local screen on December 26–27, 2026. RTX 5080, PyTorch 2.14.0+cu130,
expandable segments, 15 GiB allocator ceiling. Started from `3f1f91e6`
with the changes recorded in `f0c2fcf3`. The training records bind source
files individually. We used v14, target Q4_K_M `00fe7986`, BF16 DFlash
`18cefa06`, frozen Baseline `83586a63` and Q4_K head `b8625205`.
The plain control uses the target Q6_K vocabulary. Export at update zero
reproduced the 381,456,064-byte Baseline exactly, including all 18 FFN tables.

## Inputs and repeatability

The corrected selection replaced the malformed ToolACE TRAIN row and the
SWE DEV row with a contact pattern. All 1,000 TRAIN and 1,081 curated DEV
records were recovered and retokenized. The bank digest starts `136bd0ac`.
Checks included 53,599 protected identities, group and turn checks and
two shingle screens. Historical exclusions remain incomplete. Semantic
overlap beyond those tests is possible.

Seed 9407 ordered the bank. Of the first 40 TRAIN rows, four failed
calibration isolation and four were unused. The other 32 provided eight
fixed calibration anchors each. The next 192 rows supplied the screening
fits, including 57 sampled generations, 15 thinking requests and 20 prompts
with at least 8,192 tokens. No diagnostic or evaluation source entered
selection of calibration anchors or training labels. DEV diagnostics
consisted of 937 three-label windows from 60 other families.

The single-slot writer generated 103,998 tokens on 232 records in 556 s.
Context checkpoints were off and decode consistency was 32. All eight
initial streams repeated exactly. Replay in chunks of 32 matched all
72,216 greedy tokens and 91 actual end decisions. Sampled streams differed
from greedy replay on 3,774 of 31,782 tokens and two of 30 end decisions.
Each supervised chain stops at disagreement or end. Conversion, checks
and fusion took about 212 s. Frozen FC fusion shrank features eightfold
with worst relative L2 0.000210. Raw features remain available for FC work.

On the same first 32 records, 24 greedy and eight sampled, this was the
cost of varying writer settings. Differences include stop changes. The
single-slot reference was the original capture. The multi-slot trials used
unified KV with a 131,072-token shared context. Timing includes startup.

| Slots | Batch | Seconds | Changed greedy | Changed sampled |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 76.6, 76.5 | 0, 0 | 0, 0 |
| 1 | 1,024 | 76.6, 76.7 | 0, 0 | 0, 0 |
| 16 | 512 | 45.1 | 20 | 8 |
| 16 | 1,024 | 44.1 | 20 | 8 |
| 32 | 512 | 58.9 | 21 | 8 |
| 32 | 1,024 | 57.3 | 20 | 7 |

## Independent screening roster

December 27 CPU follow-up. The separate 1,000 TRAIN prompts and 60
agentic DEV prompts matched all 1,060 source and token checks. The 100
TRAIN and 60 DEV SWE repositories are distinct. No overlap surfaced in
the available historical exclusions, protected sets or 3,952 SPEED-Bench
requests. Both agentic lengths reuse the same 60 repositories and measure
replay only. The 125 eight-record writer shards are planned. No responses
or training features were generated for this roster.

Reconstructing the older split added 42 possible historical DEV
repositories. It flagged one old calibration prompt, three pilot prompts,
one swap parent and ten reserved general DEV groups among others. The
split establishes eligibility only. Historical selections remain incomplete.
Keep the old pilot for reproducibility and use the new roster separately.
Retain `artifacts/data-followup-1227/` including manifest `e2092d19`,
validation `5e6c28c5`, source licenses and supplemental exclusions.

## Speed and memory

The combined experiment bounds the sign master, uses a straight-through
backward, defers finite checks to before Adam, and permits TF32 for the
integer-valued forward product. The surrogate stays IEEE. Invocation
counters establish the requested PyTorch path, without a hardware instruction
trace. The table measures full loops excluding initialization, DEV and
export, with identical 1,221 updates and 196,086 labels in each shuffle.

| Path | Seconds 8101 | Seconds 8102 | Peak allocated GiB |
| --- | ---: | ---: | ---: |
| Reference, 24 cache entries | 184.77 | 184.58 | 14.00 |
| Guarded, 24 | 162.50 | 162.49 | 14.00 |
| Guarded, 1 | 163.32 | 163.10 | 14.00 |
| Guarded, recompute signs, 24 | 168.90 | 168.85 | 12.51 |

The guarded path delivered 13.7% more labels per second. Recomputing
gave back 1.49 GiB and retained 9.4% higher throughput. Measured data wait
was under 0.18 s in every run. These cache counts are entry limits on local
warm data. A cold loader and byte-based eviction remain untested.

All eight runs matched their seed's physical splits, every step's recorded
loss and norm, final parameter digest and DEV diagnostics. The guarded
runs made 23,742 calls each to the selected forward path. Reference had
none. Separate reverse-order stress tests with telemetry measured +8.7%
throughput after two warm-up steps. They included a 16,409 anchor and up
to seven physical pieces. All gradient, parameter and Adam digests matched.
Bad bounds, mutation and deferred overflow were rejected.

Calibration on the actual 32 × 8 sample took 37.51 / 37.37 s in the
reference and 18.94 / 18.95 s with device-side error reduction in reverse
order. All four fitted-value digests and the cached initial state matched.
The optimized code processed 2,892 bounds in 2,892 batches at this size.
Credit the combined device implementation. Batching multiple bounds ran
only on the smaller 4 × 4 probe (2.64×). See `speed/actual.json` and the
calibration counters before extrapolating.

## Restart and export

The initial CPU negative control exposed a resume that accepted reordered
records. Exact resume now checks the dataset before copying model state.
New checkpoints also bind component digests, window rules, seed, grouping,
source, Baseline and vocabulary. Older checkpoints have only their recorded
dataset and recipe checks. The runtime builder also resolves relative output
paths before invoking the build.

A second rehearsal used the actual trainer sampler, full15, 116-window
logical groups, the fast path and sign recomputation. One run stopped at
update 254 of 674, wrote a 5,100,593,027-byte checkpoint and exited. A
fresh process with deliberately changed RNG state resumed immediately
before the 16,397 anchor. Both trajectories processed 196,086 labels in
794 physical calls, at most six per step, reserving at most 13.21 GiB.
They matched on every logged loss and gradient norm, final gradients,
425,033,228 parameter values, Adam and RNG digests, and full and 65K GGUF
hashes. All 60 native DEV cases matched target tokens and stops and gave
identical per-request counts (3,914 accepted of 9,559 proposed). This tested
a clean boundary stop. Power failure and arbitrary mid-write recovery were
outside the run.

## Input integrity

Near the end of screening, buffered reads of two GGUFs differed from
the recorded originals. Direct reads of both files still matched. The
target changed from `00fe7986` to `02b6943e` in cache, and the matched
half-rate 116 drafter for 8101 from `1616bfb7` to `cc2be517`. Only those
file pages were evicted. Retrying the target alone was insufficient
because the second discrepancy affected a comparator. See the
[excluded attempts and replacement](../binary-screen/result.md#input-integrity-incident).
The final checks covered both seeds and all five model files per order.

A regression test reproduced a successful panel despite a same-length
target change during the draft session. The comparison runner now verifies
the pinned inputs again before writing a successful result. The lab runner
also checks the writer target and original fit receipts where present.
The wrong cached drafter failed the new guard. A final six-prompt GPU
smoke check passed (193 accepted of 235 proposals). These guards detect
persistent changes between checks. They cannot establish hardware health.
Before production, diagnose host memory and I/O, repeat on a stable host,
and compare verified model and checkpoint hashes.

## Artifact disposition

On December 28 Philip approved retiring 1,856 raw layer arrays under
`artifacts/broad-1227/data/replay/` (21.6 GiB). All 232 retained fused
rows loaded with verification enabled, yielding 96,960 min3 windows.
Fresh fusion requires teacher replay from the 29 retained stream shards.
Keep the cleanup manifest and verification log under
`artifacts/foundation-1228/lead/replay-ver/storage-approved/` through
the next pipeline decision.

Philip owns the retained `artifacts/broad-1227/` tree through the next
1.3 screening decision. Keep `data/`, `writercheck/`, `helpers/`, `init/`,
`speed/`, `reference/`, `cache1/`, `recompute/`, `fits/`, `fourbit/`,
`restart/`, `native/resume/` and their source dependencies for verification
and restart. The bank's README describes the independent audits. Recheck
the full passes with `crosscheck.py` from this tree, using the project
environment with the checkout on PYTHONPATH. The stress report is
`speed/gpu1/speed-summary.json`. Keep the previous bank and source models
under `artifacts/overnight-1226/`. Keep `check-target/` including the byte
differences, direct and suspect cached copies, `target-audit.json`,
`rehash.json` and `special.json` through the stability investigation.
Do not load those diagnostic copies as model inputs.
