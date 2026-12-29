# NVFP4 writer throughput

2026-12-28. Use eight slots for this local screening bank. Real calibration
matched single-request generation on eight paired cases. All 2,321 screening streams
passed the [answer review](isolation.md#december-28-generated-answers). The initial synthetic
measurements below used HTTP completion and replay directly.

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

## Short writer and recovery pilot

December 28 follow-up, job 975. The maintained writer produced identical
streams for the same 16 synthetic inputs at B1, B8 and B8 after forced
interruption and resume. The pilot used every B8 slot with separate KV
and 4,096 tokens per slot. Eleven rows were greedy and five seeded sampled.
Thirteen reached EOS and three reached their cap. Two of three thinking
rows reached a final answer. The B1 W1_M kernel ran only on the drafted
arm and matched all 11 greedy token sequences and stops.

Replay agreed on 1,088 greedy transitions and 9/9 greedy natural stops.
The sampled answers differed from argmax at 93/763 positions. All 64
resumed tap files matched the clean replay. CPU fusion yielded 1,664
min3 windows and 1,140 full15 windows. The 39 rejection checks passed.

### Long synthetic inputs and capture parity

After the December 28 reboot, the updated writer reproduced all eight
long streams at B4, B8 and after B1 interruption and resume. Prompt lengths
ranged from 6,184 to 17,334 tokens at 18,432 tokens per slot. All eight
B8 slots ran. B4 delivered 138.5 answer tokens/s, B8 133.5 and B1 111.7.
One batch is too small to choose a long-context policy. Keep B4 available
and check the real mix before committing to a width.

Strict replay matched 1,989 greedy transitions and all six greedy EOS
stops. Direct capture and replay on four separate synthetic cases agreed
on 657 labels and all 32 FP16 feature arrays. CUDA and CPU fusion on the
short set differed at 59,658 of 14,638,080 values (0.408%, maximum absolute
difference 0.0625). Keep the CUDA-fused files for exact reproduction.

## Real calibration

Jobs 1028 and 1029 used the fourth [reviewed inventory](isolation.md#december-28-historical-exposure-and-fourth-inventory)
and maintained bank writer at BitDraft revision `a9bb92ce`. The fixed
NVFP4 runtime ran separate KV with 18,432 tokens per slot. The same eight
rows included four sampled answers, four greedy answers and two with
thinking enabled. Four stopped naturally and four hit their cap.

All 5,338 answer tokens and the complete stream records matched B1, at
B4 and B8 and again as the second shard of canonical B8 calibration.
Reconstructed slot lifetimes confirmed peak concurrency of 1, 4 and 8.
The three fresh writer sessions delivered 176.9, 231.3 and 291.1 answer
tokens/s respectively, including startup. Resident GPU memory readings
were 3,736, 5,614 and 8,136 MiB. One run per width establishes feasibility.
It leaves the best width for longer inputs open.

Canonical calibration wrote 32 rows in four shards, 17,039 answer tokens
in 48.7 seconds at 350.1 tokens/s. Sixteen answers reached their limit.
Three of four thinking rows exhausted 1,536 tokens before closing the
reasoning span. They contributed 4,608 tokens and no final answer. Audit
this separately on the actual fits before judging the thinking mix. Only
the canonical shards enter the next audit. No diagnostic duplicates,
replay approval or evidence of training quality.

## Seven screening banks

2026-12-28. The seven canonical NVFP4 B8 sessions generated 1,442,883
answer tokens in 2,734.3 summed launcher seconds (527.7 tokens/s).
Each session used all eight slots and began with zero completed shards.
This excludes the separate parity trials, review and replay. The six
banks after calibration took 44m52s in job 1030. All 293 shards passed
parent verification with 2,321 unique view IDs, 3,379,494 prompt tokens,
983 natural stops and 1,338 length stops. Recomputed provenance,
sampling, prompt, supervised span and cap checks passed. Each bank
rejected changes to the seed, temperature, top-p and output cap.
Only the paired pilot checks parity against B1.

In the 968 control rows, thinking was enabled for 70 (7.2%) and produced
96,074 of 443,355 answer tokens (21.7%). Of those 70, 47 reached the
1,536-token limit before closing the reasoning span. Only 6,224 tokens
(6.5% of thinking-mode output) followed the closing marker. Among 510
thinking alternatives, 246 reached that limit before closing and nine
ended naturally without a closing marker. Those nine were agentic tool
or code responses. The alternatives are a pool for paired comparisons.
Count scored windows after replay before judging the mixture.

Job 1032 scanned the answers without activating them. The parent compared
pair membership by original bank row ID. There were 43 additional pairs,
zero removed pairs and 5,585 existing pairs with an additional match
reason. The 24 gate links, 1,383 frozen DEV links and all non-generated
findings matched the earlier scan. The only three hard matches remain
historical. Job 1034 activated the independently reviewed answers.

The parent found 30 unexpected chat-start markers in 11 of 239 agentic
views. All 11 were SWE tool calls in fit streams. Ten used greedy
generation. From the first marker to the end, these spans account for
2,263 of 1,442,883 answer tokens. Retain the original streams and
measure affected windows separately. A one-token control answer cannot
supply even three labels including the next EOS position. Six control
and two greedy replacement rows cannot supply 15 labels. Account for
unusable windows across matched families before comparing fits.

## Calibration replay

Jobs 1035 and 1036 replayed 82,890 tokens across 32 calibration views
with the NVFP4 teacher, eight FP16 layers and CUDA fusion. The first
eight took 19.7 seconds for the replay and fusion command. A second
invocation verified and skipped the first shard, preserving the corpus
and result digests, then processed the remaining three. All raw and
fused feature arrays were finite. Measured payloads matched the expected
3,395,174,400 raw and 424,396,800 fused bytes.

Every greedy transition (10,011) and all nine greedy natural stops matched
the original writer. For sampled responses, 890 of 7,028 tokens differed
from the greedy prediction. The original tokens were preserved as
context. Independently reconstructing valid chains reproduced all
15,417 min3 and 11,568 full15 windows. Every calibration view reached
at least 12 min3 windows, above the required eight. One short response
had no full15 windows. These are calibration yields only.

## Matched window comparisons

On the 32 real calibration records, selecting eight windows per record
with seed 8100 yielded 256 windows at min3 and 248 at full15. Using
the existing `fused-replay-min3-v1` wrapper on calibration only gave
both settings the same 256 windows and selection digest. The private
recipe runner already requests min3 calibration. Check each actual
initializer before comparing fit results.

Matching the total number of training windows alone allowed a different
set of prompts and optimizer updates. A synthetic comparison assigned
85 windows to eight records over eight updates on min3 and five records
over seven updates on full15. The private recipe planner now samples
the full15 window count separately for each record from its min3 pool.
Both draws and two seeds reproduced the full15 record order, update
sizes and learning rate schedule while still selecting shorter windows.
A changed record assignment failed verification.

## Control replay and training exposure

2026-12-28. Resuming the eight-record GPU pilot preserved all 13 recorded
hashes, skipped exactly one verified shard and processed the other 120.
All 318,543 greedy predictions matched. Sampling differed from the greedy
teacher on 15,785 of 124,812 tokens. All raw and fused values were finite.
Independent checks reconstructed the eligible positions from token agreement.

| Control draw | Records with min3 / full15 | Windows with min3 / full15 | Matched updates at 116 |
| --- | ---: | ---: | ---: |
| First | 484 / 481 | 208,293 / 172,220 | 1,770 |
| Second | 483 / 475 | 205,744 / 171,175 | 1,754 |

The one-token answer in slot 116 of the second draw cannot supply three
labels. It contributes no updates and falls outside the human follow-up
comparison. Slot 35 supplied two min3 windows. Full15 lost four greedy and
eight sampled examples overall. All files remain available.

The 52 plans cover 13 recipes, two draws and two seeds. Every selected
window passed an independent admission check. Both matched arms used the
full15 counts per record, identical update order, rates and 256 calibration
windows. The unrestricted min3 arm added 70,642 windows (+20.6%). Sampled
answers supplied 62,153 of those additions. They account for 23.2% of
min3 windows and 9.9% of full15 windows. Use the matched contrast to
separate within-record selection from this change in training mix.

Thinking-enabled answers supplied 89,666 min3 windows and 816 of 4,075
planned packed-116 updates. Of these windows, 66,896 came from answers that
hit the token cap before closing their reasoning and 5,988 fell entirely
after the closing marker. Five agentic answers exposed unexpected chat
markers in the context or three scored positions of 1,054 windows (0.25%).
Keep these effects visible when evaluating the alternative banks.

The draw-specific shortlist builder requested 65,536 rows but found
only 20,222 and 21,375 distinct tokens. For this local comparison, use
the fixed 65,536 IDs shared by released W1_M and its trained control.
The sidecar matched both release hashes and the embedded token IDs.
All ten short and long DEV configurations passed offline verification
with stock as the test drafter. The launcher rejected a missing or
draw-specific list, and all five reserve panels stayed closed. Verify
the loaded rows in server logs before interpreting any score. These
checks cover planning and configuration only.

## Training data replay

2026-12-28. The RTX 5080 replayed and fused 4,739,487 tokens in 289
training shards, separate from the four calibration shards. All 1,090,665
greedy predictions and greedy stops matched. Sampled answers differed at
45,218 of 335,179 transitions. The GPU run verified all raw and fused
tensors for finite values. The parent rechecked file manifests, token
agreement, supervision yields and all 11 unexpected chat markers.

Of 2,289 training views, one had no min3 window and 19 had no full15
window. They remain on disk. At min3 the first draw retains all 484
families, the second retains 483, and the boosted human comparison
retains 484 in each. The boosted pair changes 250 families. The smaller
human comparison changes 56, the issue-only comparison 58 and the
greedy comparison 259. The thinking variants switch 220 or 510 families.

Training exposure below uses both draws at seed 8101. The first three
plans each schedule 409,331 windows and 4,036 updates. The weighting
pair separately schedules 108,270 windows and 1,717 updates per arm.
Each share is a percentage of all selected windows in that arm.

| Plan | Thinking enabled | Reasoning never closed | Entirely after close |
| --- | ---: | ---: | ---: |
| Control, about 7% thinking prompts | 21.81% | 16.34% | 1.44% |
| 30% thinking prompts | 58.71% | 39.45% | 6.33% |
| 60% thinking prompts | 84.09% | 52.84% | 10.28% |
| Natural weighting at reduced budget | 22.01% | 16.56% | 1.41% |
| Per-prompt cap and unfinished reasoning cap | 4.11% | 1.39% | 1.31% |

The boosted human comparison raises the share of windows from prompts
with conversation history from 0.98% to 23.17%. The thinking and
weighting comparisons also change the relative contribution of other
domains. Interpret them as whole recipes. No acceptance or speed effect
can be inferred from these counts.

Sorting calibration records by ID before drawing anchors kept just 14
of the 256 original positions. Restoring the writer's order exactly
reproduced the control selection digest. The sampled comparison
preflight also passed for the fixed sidecar and qualified CUDA sampler
on the existing 65 general-panel tasks at each cap. They reuse DEV
families. Score them separately from the greedy runs.

## Recipe restart pilot

2026-12-28. On draw one, seed 8101, two fresh CUDA calibrations selected
the same 256 windows and produced identical initial weights. The first
uninterrupted attempt ran out of memory requesting 931 MiB. Retrying with
`PYTORCH_ALLOC_CONF=expandable_segments:True` peaked at 14.06 GiB
allocated and 14.59 GiB reserved under a 15 GiB limit. Keep this setting
local to the training processes. Longer runs can still exceed the limit.

A real SIGTERM stopped the control at update 10 with exit 75. Scoring
refused the partial fit and five tamper checks passed. Resuming the
working checkpoint on CUDA reached update 20 with byte-identical
weights (116 tensors), AdamW state (312 tensors), CPU and CUDA random
states, and matching losses, gradients and exposure against the fresh
uninterrupted run. An independent CPU comparison checked the saved tensors
and plan. The 20 updates used 27 pieces, 486 guarded sign calls, 486 TF32
calls and zero recomputations. The uninterrupted updates processed 6,024
labels in 4.80 seconds excluding initialization, export and scoring.
This checks restart behavior only. The fit budget is 2,050 updates.

The separate backup on the same disk contains the checkpoint and two
metadata files. Restoring to an empty tree also requires the frozen plan
at its original relative path and access to the pinned training inputs.
The CPU restore drill copied the files, checked their hashes and loaded
all 104 optimizer entries at step 10. A wrong plan and a bad digest both
failed verification. The drill did not continue on GPU or test disk loss.

## First complete recipe fit

2026-12-28. Draw one, seed 8101, unrestricted min3 at the half rate.
The completed fit preserved the pilot's checkpoint hash and all 20
exposure rows. All 2,050 planned updates and 624,879 labels matched.
The 2,425 physical pieces produced 43,650 sign and TF32 calls each
with zero recomputations. Updates took 403.02 seconds in total. The
resuming process took 471.76 seconds including setup and export but
excluding the earlier pilot. Peak reserved memory was 14.69 GiB.

The private scorer now checks the GPU wrapper's nested final file
reference against the original six-field export and the actual file.
The parent verified both GGUFs and checked all 184 short DEV cases
offline with the final export, fixed drafter vocabulary and no shortlist
on the target. This provides no acceptance or serving speed result.

The interim at step 1,693 crossed the planned 516,660 labels by 207.
For an exact within-record comparison use the full15 and matched min3
final fits, both planned for 1,770 updates and 516,660 labels.

Both seeds completed all three fits. The parent verified all six direct
exports, identical calibrated initialization and matched per-update
record, window and label counts across the two restricted arms. Each
full15 run used 2,046 pieces and each matched min3 run used 2,048.
Across the six runs, updates took 35.7 minutes and peak reserved memory
reached 14.79 GiB. [Short DEV results](recipe-admission.md) cover all six fits.

## Artifact disposition

Keep all six fits under `recipe-live-v4/run/fits/`
in `artifacts/foundation-1228/`. The parent checks in `lead/score-review/`
are `fitcheck.py p116_r050-8101` and `first-export.py`. The scorer
and offline tests live in `recipe-score-v4/` under the same root.

Keep `artifacts/foundation-1228/recipe-live-v4/pilot/`, the step-10
backup and the pinned plan. Under `artifacts/foundation-1228/lead/pilot-review/`,
`verified.json` records the independent comparison at step 20 and
`backup-recovery.json` records the restored layout and external inputs.
Rerun `restore.py` for the local copy drill. The step-20 comparison
used the working resume metadata before continuation.

Retain the replay evidence in `artifacts/foundation-1228/fit-replay-v4/`.
Under `lead/shortfall-check/`, use `verify_all.py` for replay verification,
`cal-order.py` for the ordering check, `paired-proof.py` for the corrected
mix configs, `rollup.py` for the exposure table and `mix-sampled.py` for
the separate sampled panel. Original builder configs are audit inputs only.

Keep the control replay under the same integrated run and the GPU
checks in `artifacts/foundation-1228/fit-replay-v4/`. Parent evidence in
`lead/shortfall-check/` includes `prove_control.py`, `control-proof.json`,
the two live preflights and `fixed_serving.py`. Use the direct full
exports plus the fixed sidecar for both recipes and data comparisons.

Keep the private short-answer policies under
`artifacts/foundation-1228/shortfall-v4/`. In the neighboring `lead/`
directory, `shortfall-check/` retains prior scripts, exact predeclared
counts, calibration verification and the synthetic comparison test.
`replay-ver/cal-inputs/` holds the matched calibration manifest and
selection proof.

Keep the calibration replay, fusion and all approvals under the same
private run root. The parent checks and logs are in
`artifacts/foundation-1228/lead/replay-ver/`. With the repository on
the Python path, use `check_calibration.py all` to check both eligibility
thresholds and the array payloads against the active receipt.

Keep the private bulk job logs under `artifacts/foundation-1228/bulk-v4/`.
Under `artifacts/foundation-1228/lead/replay-ver/`, run `bind_answers.py all`
and `phase_tokens.py all` for the binding and phase counts. Keep the
generated scan and exact input specification in the sibling
`integrated-v4/` directory. Retain all new outputs through review.

The screening owner retains `artifacts/foundation-1228/runs/integrated-v4/`
and `artifacts/foundation-1228/writer/integrated-v4-staging/` through
screening. From the project root with `PYTHONPATH=.`, rerun
`validate_pilot.py calibration` and `cap_audit.py calibration` under
`artifacts/foundation-1228/lead/`. The earlier `streams_v4.py` check
requires the superseded prompt-only receipt. Keep the active receipt intact.

Keep the short pilot in `artifacts/foundation-1228/writer/` with its
synthetic-only isolation fixture. Parent verification of generated
streams, kernel logs, replay bytes and restored training exports lives
in `artifacts/foundation-1228/lead/writer_ops_audit.py` and its log.
Keep the long runs in the same writer directory under `pilot2a` and
`pilot2b`. The parent rechecked streams, capture equality and rounding
in `artifacts/foundation-1228/lead/long_check.py` and `long-check.log`.

Retain private scripts `proxy.py` and `proxyaudit.py` and runs
`proxy-small/` and `proxy-long/` under `artifacts/overnight-1228/lead/`.
Run `python "$D/proxyaudit.py" proxy-small proxy-long` after sourcing
the lead environment to replay the HTTP and label checks. These synthetic
runs used no TRAIN or protected benchmark inputs. No production artifacts changed.
