# Test supervision and update weighting before scaling BitDraft

The current four-slot loss uses three predictions but the retrain writer requires
fifteen. On 987 audited TRAIN records, matching admission to three would recover
201,731 windows. The existing memory rule would also let **one prompt take nearly
5% of the optimizer steps**. Changing admission alone could magnify the weighting
problem. The [5080 plan](../../tasks/fresh-qat-screen-ideas.md) separates the two.

## Outcome

This 2026-12-25 audit combines historical observations, CPU reproductions, frozen
TRAIN diagnostics and bounded RTX 5080 tests. It did not train a new model.
Measurement tables (`result.json` in `archive/pre-cleanup`) accompany the conclusions.

### The actual training population

[The writer](../../bitdraft/data/writer.py) specifies `full15`.
[Supervision](../../bitdraft/train/dataset.py) stops a greedy chain at the first
disagreement or end token. [The four-slot loss](../../bitdraft/train/trainer.py)
uses at most three labels. The earlier 1,000-record result of 488,753 → 693,670
windows used the whole historical shard. The table below excludes the 13 GSM8K
IDs excluded by the WSP audit. Both populations show the same issue.

| Same 987 records | Require 15 | Require 3 | Include shorter tails |
|---|---:|---:|---:|
| Windows | 478,205 | 679,936 | 749,385 |
| Distinct label positions used by the four-slot loss | 499,011 | 734,524 | 749,385 |
| Records with a valid first prediction at the answer boundary | 680 | 895 | 987 |
| End-token label appearances, with repetitions | 0 | 618 | 1,912 |
| Steps under the historical 2 GiB rule | 8,286 | 11,787 | 12,949 |

The third label's mean replay probability was 85.3% on existing windows and 76.1%
on the additional windows. On sampled trajectories it was 93.2% versus 77.7%.
The filter favors easier examples. The sampled share of scored labels rises from
10.2% to 22.5% in the full three-label pool. The actual next token disagreed with
the replay argmax on 1.65% of greedy and 13.69% of sampled transitions. Keep the
conditional greedy chain intact. A partial tail is a separate weighting choice.

[The corpus counter](../../bitdraft/train/dataset.py) counts 623,847 distinct
positions across full windows, 25% above the 499,011 reachable under four slots.
The same 1,434,615 label appearances imply 2.30 or 2.87 visits respectively.
The separate admission bound is conservative. This discrepancy alone proves no
limit was exceeded.

[Group size](../../bitdraft/config.py) varies with context and memory.
[Loss weights](../../bitdraft/train/trainer.py) sum to one in each group.
One 14,518-token prompt provided 260 of 478,205 windows and 260 of 8,286 normalized
updates, about 58 times its equal-window share. The journal confirms the 260 steps.
At three-label admission it would get 585 of 11,787. In the **whole** historical
1,000-record passes the same prompt had 780 of 1,466,259 labels and 3.13% of the
summed cosine multipliers in both seeds. This measures exposure before clipping,
gradient direction and Adam history. It cannot assign a causal point loss.

The audited shard already spends about 54% of its scored labels on code and
reasoning together. Capped answers supplied 4,911 steps from 336 records.
Test follow-up, edit and difficulty coverage before increasing broad quotas.
The Stage 2 comparison (`../release-stage2-screens/result.md` in `archive/pre-cleanup`) favored 768 versus
192 distinct records by 1.64 and 2.45 points. Pass counts and calibration differed.
There is no measured return here for moving from 100K to 500K prompts.

### Can bad records make it through?

Yes, in synthetic CPU tests with a stub tokenizer and the actual admission
functions. These demonstrate paths to failure. There is no evidence here
that the historical release trained on protected examples.

| Test | What passed unexpectedly | What to verify |
|---|---|---|
| [Selector](../../bitdraft/data/bank.py) | Four rows for a quota of 20, an unlisted source and the same user text under different system messages in two roles | Approved files, revisions, row licences, quotas, normalized turns, grouping and rendered hashes |
| [Writer](../../bitdraft/data/writer.py) | An error became a limit stop. Repository aliases disappeared. A changed span passed the shard reuse check. | Native stop and truncation, source lineage, exact span and frozen shard digest |
| Stage (`archive/pre-cleanup`) and [replay](../../bitdraft/data/replay.py) | Rebuilt metadata accepted altered boundaries and a group protected by another shard. The altered span allowed eight synthetic windows to start before the answer. | Compare against the original bank, merge protections across shards first and enforce the supervision boundary |
| [Book adapter](../../bitdraft/data/sources.py) | All 100 long synthetic books produced the shortest 6,000-character excerpt | Sample the desired length band first and audit actual token lengths |

The short overlap alone was rejected. Explicitly checking the individual
user turn rejected it even behind a system prefix. Altered tokens, role and
protected fields failed other checks. Keep those controls when adding the
missing ones. See the [data card](../../release/DATA_CARD.md) for the release
audit. Its checks and the synthetic cases have different scopes.

### Matched pilot construction

A CPU reconstruction for seeds 8101 and 8102 fixes 977 nonempty records, 478,205
windows, 1,434,615 scored labels and 8,286 Adam steps per arm. The wider pool
replaced 104,037 and 104,053 windows under matched per-prompt counts. Keeping
overlapping anchors in the same slots preserves the comparison. The wider draws
reached 634,582 and 634,722 distinct positions, with 435 and 428 end labels.
That covers only 51.6% of newly available anchors. The sampled label share stays
10.19%, so keep the separate full expansion even on a tie.

Redistributing the same slots over 57–58-window steps reduced the long prompt's
nominal loss share from 3.14% to 0.0543%. At 3 GiB this plan needs 9,697 or
9,692 physical calls, with up to seven in one update. This is distinct from the
throughput test at roughly 116 windows below. The matched pilot remains untested
on GPU. Reordering changes gradient covariance. Use the same group resamples for
the four-way interaction, and treat the allocation change as a recipe.

For the larger 679,936-window population, a separate CPU comparison bisected
each planned update and kept the sequence of physical pieces identical.
Executing Adam after each half makes 11,722 steps of 51–64 windows.
Accumulating both halves makes 5,861 steps of 102–128. Both policies need
12,786 calls for seed 8101 and 12,789 for 8102. Joining the pieces again
reduces this to 6,938 calls but changes kernel shapes and summation order.
Use that third arm to measure speed and check numerical effects separately.

### Evaluation

Both [same-data release models](../release-retrain/result.md) scored about 52%
general acceptance against stock's 57.2%. They both gained more than 22 points
on agentic replay and tools. The shared deficit implicates the common recipe,
target interactions or forgetting. It does not identify which cause dominated.

The saved 96-request greedy DEV screen on target `38742092…` already exposed
the split. Rates pool accepted over proposed. Intervals use 2,000 paired
source-group draws stratified by category, conditional on these model files.

| Historical DEV subset | W1_M | Stock | Difference in points, nominal 95% interval | Cap hits |
|---|---:|---:|---:|---:|
| All 96 | 59.11% | 58.62% | +0.48 [−0.99, +2.04] | 68 |
| Code, reasoning, multilingual, conversation, documents, writing, 62 | 54.27% | 57.22% | −2.96 [−4.20, −1.67] | 58 |
| Tools, agentic and structured, 34 | 81.60% | 63.96% | +17.64 [+12.33, +23.84] | 10 |

The split is retrospective. Shortlist policies also differ. The 62 groups are a
warning about pooled selection, not a substitute for fresh general DEV. In an
older matched 59-request comparison, changing response caps alone moved stock
from 60.75% to 52.43%. A separate target-revision check had the same 40 IDs for
both drafters on both targets. Only the old target-only and four-bit control
arms had ten. Greedy text changed on 36/40. W1_M moved −2.03 points, but its gap
to DFlash moved only −0.32 [−1.41, +0.73]. Pin the target and regenerate controls.

Eight deliberately unsuitable inputs passed [the standalone verdict](../../bitdraft/eval/gate.py).
They substituted either comparator for the control, used incorrect or duplicated
drift, supplied a failed wrong-protocol diagnostic, turned off all candidate
proposals, supplied an incorrect target, or added matched repetitions.
The valid case passed and three other invalid cases failed. A stricter DEV
diagnostic rejected 12 negative fixtures. It does not replace the release gate.

**No corresponding corruption was found in v13.** Rechecking 66 saved sessions
reconciled 8,400 matched greedy drafter requests and all 14 paired comparisons.
The ten historical sampled DEV pilots lacked recorded qualification despite a
positive text label. The v14 sanity sample used 18 mixed and eight document-only
long requests, one order and no v14 target-only reference. Its four-slot concurrency
run used different consistency settings. Treat it as a smoke test. Keep fresh
target, drift and sampled qualification for [the public gate](../../docs/evaluation.md#public-release-gate).

The [runner](../../bitdraft/eval/compare.py) checks proposals against accumulated
rows for the whole arm. A good first session can hide a later fallback. Its
raw baseline uses the second arm and its sampled wording follows temperature
alone. Verify each session and pair immutable arm identities. Check that
[depth calibration](../../bitdraft/eval/calibrate.py) picks up the measured
arm's shortlist sidecar. The [gate builder](../../bitdraft/eval/gate.py)
sorts by category before splitting. Five categories were exclusive to each
half and only RAG spanned both. Reversing drafter order across those halves
leaves category and order entangled. Balance within category on a new version.

**How many general DEV groups?** A repeat with 100,000 paired stratified
bootstrap draws had a standard error of 0.655 points on the old 62 groups.
Linearizing each arm's accepted/proposed ratio inside the paired comparison
and applying the finite-sample variance correction within each category
gave 0.690. Using that latter estimate, the following assumes similar groups,
fixed training runs, independent source groups, a normal approximation and
two-sided 95% intervals with Bonferroni correction.

| Planned comparisons | Half-width at 144 groups | Groups for a 0.5 point half-width | Groups for 80% power against zero at +1 point |
|---:|---:|---:|---:|
| 1 | 0.89 | 455 | 232 |
| 3 | 1.08 | 678 | 310 |
| 6 | 1.20 | 823 | 358 |

For example, single-comparison power uses
`ceil(62 × (0.690416 × (1.960 + 0.842))²)`. This estimates the chance that
the lower bound clears zero. Requiring a point estimate of at least +1 and
agreement between seeds makes promotion harder. New target, cap, comparison
and workload can all change the variance. Re-estimate it on independent
pilot groups before fixing the final count. The same prompt repeated across
caps, runs or seeds still counts as one source group.

### Which speedups survived testing?

The integrated probe used full model geometry, synthetic F16 features and token
IDs, fixed random weights, zero learning rate and real forward, backward, clipping
and fused AdamW calls. Each row projects a pass from **72 stratified logical
updates** with actual TRAIN anchor geometry. Randomized order, ten warm-ups in
total, synchronized wall time inside `update`, no disk, admission, telemetry,
checkpoint, export, evaluation or data-generation time. The median-bin tests
below are separate. These estimates do not establish time to a trained model.

| Shape population and treatment | Windows | Adam steps | Projected update seconds | Scored labels/s |
|---|---:|---:|---:|---:|
| Legacy 15, 2 GiB reference | 478,205 | 8,286 | 1,329 | 1,080 |
| Require 3, 2 GiB reference | 679,936 | 11,787 | 1,920 | 1,062 |
| Require 3, 3 GiB pieces packed around 116 windows, reference | 679,936 | 5,861 | 1,380 | 1,478 |
| Same packed manifest, guarded dual calculation | 679,936 | 5,861 | 1,250 | 1,632 |
| Same counts, anchors spaced by three, guarded dual | 679,936 | 5,861 | 1,181 | 1,727 |

The last row is **1.63×** the three-label reference rate and 1.60× the old rate.
It changes optimizer history and order. All packed arms use 6,938 physical calls.
The 116-window rule gave 102–128 windows and at most two calls per step on this
shard. Changing the device limit must split logical work without redefining the
loss. Peak sampled allocation reached 14.07 GiB, with 14.52 GiB reserved across
the mixed test using expandable segments. Necessity of that setting was not
tested. Single-piece packed steps peaked at 12.61 GiB. Multi-piece steps
hold accumulated gradients during subsequent forwards. A full F32 gradient
set alone is 1.58 GiB. The probe did not apply the production allocator
fraction from [training admission](../../bitdraft/train/trainer.py).
Test worst lengths under the enforced limit, checkpoints and WSP memory. For the
same two 116-window manifests, lowering the physical limit to 2.5 GiB needs
12,268 and 12,277 calls. At 2 GiB it needs 14,957 and 14,958. The lower
8,271-call 2.5 GiB alternative regroups the updates. It changes the experiment.

The [capacity rule](../../bitdraft/config.py) clamps to at least one window.
Using its own cost equation, one window at four slots exceeds 2 GiB beyond
position 14,473. Three records supplied 711 such three-label anchors. The
longest was 16,388, versus a maximum 15,209 in the sampled integrated test.
This is a mismatch in the memory estimate. No production OOM is inferred.

At 2.5 GiB splitting the frozen spaced manifest takes 10,664 calls. An
alternative CPU plan takes the longest feasible prefix of each trajectory's
stride-three order using the chunk's actual maximum, then balances those
chunks across the same 5,861 steps. It needs 7,609 calls, 99–128 windows
per update and at most two calls in either seed. All 679,936 anchors occur
exactly once. This changes the grouping and has no measured GPU or quality
result. Select the memory policy before freezing a comparison.

- **Best compatibility candidate.** Under proven hard-phase bounds the sign
  derivative mask is all ones. Skip it, defer finite checks until before Adam,
  and use tensor cores only on the forward dot of integer codes and signs.
  Retain the reference's second product for gradients. On 17 shapes, every
  one of 425,033,228 post-clip gradient elements per shape matched bitwise,
  as did loss and norm. The same recipe reproduced 12 reduced CPU updates
  with nonzero LR and restore. The matched 72 packed pairs agreed on loss and
  norm. Treatment counters showed 1,944 guarded projection calls versus
  zero in the packed reference. All 72 matched updates and all 17 shape
  medians were faster. Projected speedup was 1.10× in the packed comparison
  and 1.11× across the 17 bins. Omitting one packed pair at a time yielded
  1.103–1.106×. This checks sensitivity to a single observation in one run.
  Require a bounded initializer or validation after restore. A raw-parent
  transition broke the shortcut in a negative control.
- **Rejected as equivalent.** Widening the head from 128 to 384 rows lost gradient
  parity on 6/17 shapes with no useful speedup. Reduced-precision head or
  aggressive single-product arithmetic failed all 17. Cropping masked context
  changed FFN activation codes on 4/6 long shapes and padding it back still
  changed 3/6. Sampled relative gradient error reached 30%. The existing
  single-product experiment (`../release-candidate-screen/result.md` in `archive/pre-cleanup`) also left
  a possible acceptance loss unresolved. These require independent recipes.
- **Memory candidate.** Recompute signs during backward from unchanged masters.
  At 95 windows and maximum anchor 2,152 the sampled peak fell from 12.31 to
  10.73 GiB. Projected update cost rose about 3%. Use only if it unlocks a
  larger useful group or a joint treatment. Version-check the masters.
- **Where to profile next.** In the 17-bin guarded calculation at three labels
  and 3 GiB, the forward body, backward body, head and Adam occupied about 351,
  422, 195 and 101 seconds respectively. Even eliminating the head cannot
  double throughput. Test grouped attention that shares K/V without repeating
  entire contexts per anchor. Preserve slot isolation, absolute positions,
  sliding and final global masks. Match counters, gradients and actual elapsed
  time before changing the implementation.
- **Stage economics.** Actual historical updates took 84.7–86.3% of training
  wall time. Even halving that component implies 1.73–1.76× stage speed at
  unchanged overhead. A twofold stage speedup would require 2.38–2.44× faster
  updates at those overheads. Hiding all data wait alone caps the gain at
  1.06–1.08×. A simulated 4 GiB cache cut process-level feature reloads
  from 173.13 to 41.95 GB on the 987-record order. File cache hits can
  mask those reads. Recheck loader wait on the new manifest first.
  Twofold training and the initial 3–5× estimate remain unsubstantiated.

### Generation, replay and benchmark costs

The old writer logged 763,066 generated tokens over 1,098.58 seconds, about
695 tokens/s. Concurrent shards overlap. Count verified usable labels over
end-to-end wall time rather than comparing individual shard joins. Roughly
75.20 GB of raw F16 taps produced 9.40 GB fused per 1,000 historical records.
The single-arm staged driver (`archive/pre-cleanup`) discards replay
features after fusion and fused features after training. Keep one immutable
pilot bank until the last paired consumer finishes. A 100K extrapolation
of even fused storage exceeds this host's available 268 GiB.

On the Ryzen 7 9850X3D, eight workers and 512 synthetic rows of width 248,320,
a one-pass AVX2 finite check and argmax took 7.76 versus 41.05 ms, 5.29×.
A repeat gave 5.50×. Top-32 reduction including the exponential sum took
57.38 versus 119.70 ms, 2.09×. Hard-label tests included 2,196 edge cases
per geometry. Soft-target outputs matched bytewise in the tested cases.
These are row reductions only. If native replay transfers all F32 logits,
764,066 rows amount to 759 GB, versus 6.11 MB for one ID and 32-bit validity
per row. Count actual bytes before investing in a GPU reduction.

Six historical sampled pilots had median wall 478.4 s, of which 148.5 s was
candidate time. Reusing newly qualified, authenticated references would leave
a **3.2× ceiling for subsequent exploratory screens** before overhead. None of
those old unqualified pilots is a reusable control. Preserve fresh opposite-order
timing and exactness checks. The v13 comparison sessions with drift occupied
11.01 hours. Keep that cost out of feature triage.

### Cost and storage

A planning model uses historical log birth-to-last-write intervals for writing,
top-32 replay and fusion (18.47, 9.17 and 2.61 minutes), the two logged training
walls and observed pilot evaluation costs. File intervals are proxies. Four
equal-cost fits with a shared bank and short greedy checks project to 2.43 h.
With fresh sampled checks the projection is 2.96 h. Running both seeds on all
four arms projects to 4.35 or 5.41 h respectively. These estimates exclude setup,
fresh workload controls, longer DEV, the separate four-bit arm and failures.
The CPU allocation simulation calls for more physical work on two arms.
Measure the first shard and update the price.

Repeating the historical mix 100 times gives 50.4 h for preparation and
46.4 h for one binary fit, or 96.8 h before external evaluation. Halving
only the update time would still take about 77 h total. This extrapolation
uses the earlier top-32 replay and stage overhead. Hard labels, different
lengths, extra DEV and the new grouping all change that budget.

The four-arm pilot projects to 118 GiB with shared frozen FC, verified conversion,
bounded state and the admission reserve. At 100 stages of 1,000 prompts, one
export per arm per stage and rotating verified features, the estimated loads
are 183 GiB for binary alone and 229 GiB for two shared hard-label arms.
Keeping top-32 sidecars for both raises that to 265 GiB. Cutting the training
stage length to 500 raises the hard-label estimate to 293 GiB because restart
needs more exports. These estimates exclude downloads and extra recovery
scratch. Split replay and fusion by token count, independently of stage length.
Check the quota and data cursor when changing logical batch size.

### Quantization and WSP

A simulator diagnostic ran the frozen released W1_M on 92 qualified fused TRAIN
records, 4,212 anchors, four slots, with Q8_1 activation simulation. In layers
0–4, gate/up inputs 0 and 850 exceeded the clip on all 16,848 rows per layer.
Their signs were constant, positive and negative respectively. The clamp blocks
local gain gradients there. It could also encode a useful bias. This cannot
establish zero gradient throughout the historical run. In particular, layer
0's exported gains are close to, but distinct from, one.

| Down layer | Inputs rounded to zero | Input energy there | Inputs clipped | Clipping share of squared input error | Top eight channels' share of clipping error |
|---|---:|---:|---:|---:|---:|
| 0 | 73.74% | 0.84% | 0.0028% | 65.0% | 29.6% |
| 1 | 46.90% | 0.24% | 0.0096% | 91.1% | 34.3% |
| 2 | 54.55% | 0.17% | 0.0139% | 98.4% | 86.0% |
| 3 | 66.38% | 0.19% | 0.0145% | 98.0% | 78.2% |
| 4 | 78.08% | 0.19% | 0.0154% | 98.5% | 81.2% |
| 5 | 68.22% | 0.04% | 0.0322% | 99.6% | 22.6% |

Measure error against the unrounded gained inputs. These trained scales may
compensate for clipping. A high zero rate alone does not diagnose collapse.
In layers 2–4, squared projection error divided by squared output norm of
the unrounded projection was 14.45%, 11.17% and 11.28%. Clipping alone
produced 14.15%, 10.87% and 10.82% on the same denominator. These ratios
are neither additive error contributions nor estimated acceptance losses.
Test the channel-gain initializer and refit before extra precision. The prior
two-channel bypass (`../two-channel-bypass/result.md` in `archive/pre-cleanup`) produced only +0.58
points [−0.07, +1.42] after matched training despite its large initial advantage.

Global norm clipping operated on 8,056 and 8,054 of 8,400 recorded steps per
seed. Scale and midpoint contributed 98.4% and 98.3% of squared gradient norm
at the 84 logged endpoints. The last 29 updates per seed lack a full interval.
Those statistics support an ablation. They do not prove sign updates were
starved after Adam normalization.

The [WSP release](../wsp-release/result.md) used 80 hidden-state matching steps
on 62 raw TRAIN records. Comparing packages confirmed 70 of 220 fields changed.
The FFN, FC, discrete codes and mixed first-layer V stayed frozen. The simulator's
ordinary rounding blocks the FFN branch derivative. Its residual path remains.
A clipped straight-through derivative preserved forward outputs in six small
layer slices and changed residual-block input gradients by 8.5–29.2%.

Fixed codes with trainable attention scales, offsets and corrections cost about
38.8 MiB of extra F32 parameters, gradients and moments for 2,543,616 scalars,
before scratch. Dense attention has 157,286,400 coefficients. Dense joint
attention and FC with raw 16K inputs projects 15.08 GiB before WSP scratch,
above the 15 GiB planning limit. Re-fuse for the chosen FC. Archived W1_M
fusion hashes to `bc5bcefc…`, expanded WSP to `75f3b814…`.

Dropping two early taps costs 11.04% relative encoder-output error and saves
2.06 MB. Dropping four costs 23.79% and saves **4.12 MB**, leaving about 11.08 MB
of FC. Fitting the removed signal into a retained tap and repacking lowered
errors to 10.51% and 18.26%, respectively. These are two-fold TRAIN diagnostics
on 1,984 positions. The base WSP was already calibrated on this pool. No
acceptance or latency follows from reconstruction error.

### Vocabulary and serving

The first 65,536 fixed rows plus all previously observed IDs still leave 12,314
of 2,039,808 three-slot labels unavailable (0.604%, multilingual 3.20%). A
request mask shared through a group's last anchor would expose **11,899 of
those missing labels through future text**. Use per-anchor masks. A separate
full-head pass for misses would handle 12,314 labels instead of 738,363 if
whole groups fell back. The current full softmax has no such masking bug.

The 24,576-row ranking misses 1.61% in-sample and 2.88% when refitted outside
each group fold. Adding 32,768 IDs to the released 65,536 lowers the missed
fraction to 0.30% overall and 1.65% multilingual, costing 45 MiB of Q4_K rows.
These measure availability, including a permissive history assumption. Neither
ranking nor reachability predicts distractors. Maximum distinct nonfixed IDs
were 377 with the released 65,536. Try 512 request rows against 2,048 with
long-context overflow and companion-isolation tests.

A CPU fixture extracted the v14 request-row update code before GPU copies.
Inserting 2,049 distinct nonfixed IDs into 2,048 slots omitted one yet reported
zero refused IDs. Batched touches could reverse eviction order. Shared tokens
could affect another sequence's recency. A synthetic top-ten distribution sampler
selected a non-maximum token in 108/128 trials, versus 0/128 with greedy selection.
Check backend activation and an intentionally disabled backend, tied global IDs,
overflow counts, companion isolation and restart. These probes do not establish
an incorrect v14 request in the field.

Both local targets yielded the same 248,320 Q6_K embedding rows. Requantizing
them reproduced all stored 65,536 and 24,576 Q4_K rows bytewise. The local
v14 derived 65,536-row WSP file is 130,710,240 bytes. Removing six identical
tokenizer fields would leave about **119,776,960 bytes** before a binding
header. This needs a loader or packaging change, target validation and explicit
padding, BOS, template and mask overrides. The 90 MiB of runtime shortlist
weights remain resident. There is no speed claim. At fixed overhead, dropping
one 2,560-wide bit plane saves 320 bytes per output row. All six Q matrices
would save 7.86 MB, and five K matrices another 1.64 MB. Combining those with
four dropped taps and shared tokenizer fields gives a rough 106 MB layout,
before new headers and any repairs. It is not an exported model.

The v14 unpack kernel writes positions 177 and 850 from different lanes before
lane 0 applies spike corrections. Add ordering or have each lane apply its own
correction. Three poisoned-buffer repetitions found zero original versus
synchronized differences over 283,115,520 values. All 86,016 checked corrections
agreed with an independent scalar calculation. This is a source hazard with
no demonstrated production miscalculation.

A standalone exact 12-position CUDA tile reduced the median sum for 12 K/V
projections from 174 to 137 µs and 12 Q/O projections from 530 to 409 µs.
FC slowed from 193 to 197 µs. At 16 positions the specialized FC slowed from
237 to 267 µs. All 325 matrix/shape comparisons at 4–16 positions matched
v14 bytewise on 7,121,920 synthetic output values. Four and eight use the
unchanged control path.

**First compare earlier half expansion for Q/O.** At 12 positions the expanded
path took 303 µs for Q/O, 149 µs for K/V and 203 µs for FC. At 16 the Q/O
comparison was 309 versus 519 µs direct. Test expansion above eight for Q/O
only after correcting the ordering hazard. At 12 positions relative L2
differences to direct were about 0.00025 for attention and 0.00029 for FC.
This needs native requalification. The 12-position tile remains useful when
strict arithmetic is required. Five to seven positions merit a separate
look on partially filled waves. The matrix timings do not establish how
often each path runs. FC and the attention matrices see different shapes.
Caching pre-expanded K/V and FC saved about 0.32 ms per synthetic 512-row
sweep at 160 MiB extra. Test request-level economics before carrying a cache.

The [earlier profile](../multislot-scaling/result.md) spent 5.54 of 7.42 ms per
round verifying the target. On the small v14 mixed sanity sample, even a third
less draft-generation time at fixed acceptance and all other costs implies only
about 2.6% more HTTP throughput. For [v13 long input](../wsp-release/result.md),
WSP needed 35,385 rounds against stock's 32,866. At the measured costs, about
2.34% lower decode time or 1.93 points more acceptance at fixed proposals would
tie stock. These are different workloads and bounds. Prioritize verification,
prefill and accepted tokens per round before a structural diet.

Upstream candidates for the shared target are [Gated DeltaNet convolution
and prologue fusion](https://github.com/ggml-org/llama.cpp/pull/33868),
[shared Q8_1 activation quantization](https://github.com/ggml-org/llama.cpp/pull/34122)
and [few-row quantized matmul](https://github.com/ggml-org/llama.cpp/pull/31533).
Check actual dispatch and one- versus four-column target equivalence before
timing each change. At eight slots [recurrent replay](https://github.com/ggml-org/llama.cpp/pull/31669)
could save about 1.14 GiB if per-slot storage falls from 201 to 55.52 MiB.
Verify restore and memory in this fork. In the FFN the current eight-position
loop revisits about 54 MB of sign bits twice at B4 and four times at B8.
Those are logical reads. Measure cache traffic and exactness on a wider tile.

### Feature evidence

- [Sample-and-match](../../docs/evaluation.md) uses greedy proposals. For a
  draft choice d and target probabilities p, the next match has probability
  p(d). For example, if p is (0.6, 0.4), a draft distribution (0.49, 0.51)
  is close in total variation but chooses the less likely token. Keep hard
  cross-entropy and test first-miss weighting first. If sampled results
  warrant it, add top-k plus residual total variation as an auxiliary loss.
  Merging tail tokens can hide discrepancies within that bucket.
- [Spec-AUF](https://arxiv.org/html/2607.01893v1) motivates weighting through
  the first miss. [D-PACE](https://arxiv.org/html/2605.18810v1) is a dynamic
  alternative. Those results do not establish a gain with only three predictions.
  The current optional refresh uses a DEV diagnostic with 16 slots. Use independent
  TRAIN calibration at four slots so the objective never consumes selection data.
  This requires a change to the current [intent contract](../../bitdraft/config.py)
  and update path. Switching on the existing setting would keep DEV feedback.
- The [vLLM training discussion](https://github.com/vllm-project/speculators/issues/979)
  reports sensitivity to anchor count. Its Muon, long blocks and multi-GPU conditions
  differ. [SmoothQuant](https://arxiv.org/abs/2211.10438) motivates channel scaling.
  With binary weights, gain changes need refitting and cannot assume exact rescaling.
  [QuEST](https://proceedings.mlr.press/v267/panferov25a.html) pairs a trust
  estimator with rotation. Isolating the estimator is a new experiment.
- [Qwen3.5-4B quantized drafting](https://arxiv.org/html/2607.04244v1) found
  smaller sliding windows useful at long input, with a medium-context trade-off.
  Keep the final global layer and compare 4,096 versus 2,048 only on matched
  native profiles. [DFlash](https://arxiv.org/html/2602.06036v1) provides reason
  to treat tap loss cautiously. [RaBiT](https://proceedings.mlr.press/v306/you26b.html)
  uses residual planes. The shipped attention path uses affine integer codes
  with one scale and offset per 128 weights. It cannot consume arbitrary residual
  planes. The existing runtime also hardcodes the six layers, width 9,216,
  32/8 heads, eight taps and supported strides. A one-bit Q/K path needs new code.
- Keep the existing negative results for [signed rotation](../5080-research/result.md),
  two-channel bypass (`../two-channel-bypass/result.md` in `archive/pre-cleanup`), low-bit tables and
  soft labels (`../release-stage2-screens/result.md` in `archive/pre-cleanup`), [low-rank corrections and
  SmoothQuant on binary Q/K](../weight-space-programming/result.md) and
  [wide trees and KV quantization at B1](../verification-and-trees/result.md).
  Defer A1/A2 activations, per-128 FFN scales, BF16 teacher substitution and
  repeated small corpora. No ternary FFN.

## Scope and limitations

The measurements cover one RTX 5080, one historical data shard and selected
archived comparisons. Timing probes use no real training samples. Activation
diagnostics use verified TRAIN features with a fixed simulator and never update
weights. CPU fixtures prove failure modes and local arithmetic properties.
No native candidate, new release score, new production data or causal assignment
of the five-point deficit was obtained. Positive historical effects are not
additive. The old full production streams and exact resume states are incomplete.

## Decision

Proposed order is admission and weight controls, matched recipe and source
comparisons, outlier calibration and fixed-code WSP training, then measured
size and runtime trades. Keep separate speed and size leaders if appropriate.
The existing gate and prior release standings are unchanged.

## Evidence and reproduction

BitDraft `94c79bff21251fe1c9cec7078bfcc71406fa8828`, local runtime
`76617d22ca59301272ccf8ca63f8987795e256d4`, Linux RTX 5080, driver 595.112.07,
PyTorch 2.14.0+cu130 for tensor probes and CUDA 13.1 for isolated kernels.
The local audit root is `artifacts/qat-readiness-20261225/`. Its `README.md`
indexes exact sources, input identities, negative controls and reproduction
commands. Verify the stored hashes with `sha256sum -c` in that directory using
`receipts.sha256`. From the project root run `python3 artifacts/qat-readiness-20261225/runtime/report.py`
to recompute synthetic projections and check underlying sources. Use
`python3 artifacts/qat-readiness-20261225/extract.py --check` to verify
result.json (`result.json` in `archive/pre-cleanup`). No extra GPU work is needed to check the reductions.

Jobwatch queues 771–779 each completed, taking 532.4 seconds in aggregate.
Per-job hashes, process IDs, births, boot and clocks are in the compact record.
The 17-bin study uses seven randomized repetitions per mode with a separate
numerical check. The 12-position test uses 11 randomized CUDA event trials of
eight sweeps per group after warm-up. Kernel trials use isolated projections,
real WSP weights and synthetic inputs. They exclude graph and server overhead.
The full-gradient comparison temporarily retained a second gradient set and
triggered recovered allocator retries. Timings exclude those comparisons.
No iteration failed and all model parameter digests were unchanged.

## Artifact disposition

Keep the local audit sources, frozen builds, logs, negative fixtures, selected
measurements, manifests and review notes together for reproduction. Retain
the existing model, TRAIN and evaluation inputs in place. No user assets or
historical evidence were retired and no new checkpoints or exports were made.
The missing original initialization and production histories predate this audit.
No replay or resume capability was lost here.
