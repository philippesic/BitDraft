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
A changed record assignment failed verification. Confirm this on the
real draws before interpreting acceptance.

Keep the original examples. If an example cannot produce three labels,
omit its contribution symmetrically from the relevant comparison and
report the effect on coverage. For min3 the only known unavoidable loss
is the one-token control at slot 116 of the second draw. It does not
enter the human follow-up comparison. Only the four-token sampled
control at slot 35 of that draw may additionally yield zero under the
current plan, subject to checking the replayed predictions. Any other
loss requires review. Full15 eligibility for sampled answers depends on
the observed lengths of greedy prediction streaks.

## Artifact disposition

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
