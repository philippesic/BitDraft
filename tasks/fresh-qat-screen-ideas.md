# Which changes earn a fresh BitDraft QAT run?

## Goal

Use Qwen3.5-4B NVFP4 as the primary 1.3 target. Recover general-purpose
acceptance without giving up the tool and agentic gains.
Measure time to a useful model on the RTX 5080. Carry a speed candidate and a
compact WSP candidate separately if neither dominates. Keep the FFN binary.

## Authorized

2026-12-29 00:45 Pacific. Philip approved extending local work through
11 a.m. Complete the current data screen first. Check longer outputs,
benchmark repeatability, runtime isolation, trainer numerics and local
recovery. Audit writer exposure, benchmark reliability and portable
execution in parallel. Keep optimizations private and preserve all
checkpoints. No cloud use, production QAT or release decisions.

2026-12-29 00:18 Pacific. Philip requested Astra for new assignments,
medium effort for routine checks and high for deeper analysis. Let
existing work finish without interruption. Keep the current scope.

2026-12-28 21:05 Pacific. Philip approved lowering the Ubuntu ext4
root reserve from 5% to 2% and removing four Hugging Face model caches
(Qwen3 14B GGUF, 4B and 0.6B, plus Qwen2.5 0.5B Instruct). Keep all
screening checkpoints and raw layers. No repartitioning.

2026-12-28 17:01 Pacific. Philip approved removing the two older
screening runs' raw layer arrays and rebuildable dataset caches. This
supersedes the retention instructions below for those arrays only.
Preserve new raw layers and checkpoints. Keep the original streams,
metadata, fused features and exports.

2026-12-28 12:30 Pacific. Philip started the 1.3 data, pipeline and
training recipe screens and requested tested local and cloud recovery.
Keep runtime work in parallel. Defer model design and quantization.
No production QAT, upload, paid compute or host changes. Keep the
private overnight optimizer changes separate for review.

2026-12-28 12:21 Pacific. Philip requested Neon work on batched
throughput with active drafting. Prioritize batching and selective L2
reuse. Keep full residency open as a later option.

2026-12-28 10:40 Pacific. Philip authorized the short local recovery batch
covering GPU token selection, three v2 overlap probes and six runtime
experiments. Keep private work separate and long fits on hold.

2026-12-28 00:35 Pacific. Philip started local overnight screening
through about 11:00. Neon handles most lanes with parent verification.
One separate xhigh Neon optimization investigation is for Philip's
morning review only. Do not integrate its changes. No production,
cloud, publication, destructive cleanup or host configuration change.

2026-12-28 01:35 Pacific. Philip assigned architectural speed tests to
a second dedicated Neon while the first continues its general optimization
search. Keep both private pending his review. Test overlap, recurrent
refinement and twin alternatives without training. Measure verification
slowdown and fallback costs separately from any projected quality gain.

2026-12-28. Philip approved recognizing existing protected gate tasks as
evaluation inputs while retaining all training exclusions. Require an
exact link to the frozen record and independent review. Permit incidental
shared text only after inspection. Publish reproducible isolation evidence
subject to a license, attribution and privacy review. Flag unresolved
redistribution rights, personal information and secrets before release.
This decision does not activate a roster or authorize publication.

Philip wants five release arms. Include the NVFP4 target, stock DFlash,
BitDraft, a trained higher-precision control and a separately trained
one-bit competitor. Exact control formats are open. Keep the feature
shortlist open. Screening is provisional pending the external methods
review. Cloud use and production fits await separate instructions.

2026-12-27. Philip approved expanding the 342-case benchmark to 428
by increasing follow-ups to 48, long inputs to 48 and agentic tasks
to 60. Preserve all original cases and the independent reference.
The expansion still needs isolation review and independent validation.
Philip also requested a Neon review of generation and SoloSpec runtime
speedups, Colab CLI installation and live accelerator availability checks.
This does not authorize training in the cloud or uploading project data.

2026-12-27. Philip allows 14 RTX 5080 GPU-hours for dataset screening
with flexibility to extend if justified. Prioritize genuine human
multi-turn conversations and open redistribution where feasible. Flag
risks before deleting data or intermediate files. Thinking coverage is
part of the screen. Resolve isolation and host stability before it runs.
No production generation, QAT, upload or publication approved.

2026-12-27. Philip approved implementing and validating the compact
NVFP4 public benchmark locally. Use 342 requests per model (110 general,
24 thinking, 66 distinct sampled, 16 multi-turn, 24 long, 30 agentic,
72 native tool calls), plus a separate 32-prompt B1/B2/B4/B8 panel.
Audit tasks and exposure, study caps on disjoint DEV and validate against
a larger NVFP4 reference before freezing. Preserve the Q4_K_M v1 gate.
This authorization excludes production QAT and publication.

2026-12-27. Philip requested a local fix for stock DFlash concurrency,
including swapped slots and the existing B2/B4/B8 checks against B1.

2026-12-27. Philip approved two hours on the 5080 for fresh NVFP4
baselines, order and repeat checks, CUDA sampling qualification and
B2/B4/B8 correctness before concurrent timing. Use exposed DEV only.

2026-12-27. Philip provisionally approved dataset repair, verification
tooling and tests for later review. The [screening bank](../results/local-qualification/dataset-review.md)
replaces all 26 quarantined TRAIN families, reserves 32 for calibration
and splits the other 968 into two disjoint draws. The 56 human follow-ups
and 58 issue-only controls are paired alternatives. Both builds matched
byte for byte and all 140 shard bindings verified. No fresh generation
or GPU trial ran. The provisional recipe below supersedes the original
fixture proportions. Production training remains a separate decision.

2026-12-27. Philip authorized follow-up work on local foundation issues,
including NVFP4 installation and verification, corruption diagnosis,
batch correctness, data isolation, metrics and pipeline tests. Audit the
training data first, then discuss the benchmark workloads. Keep the
production mix and benchmark choices open.

2026-12-27. Philip requested immediate background work on local 1.3
prerequisites. Four Astra assignments cover non-disruptive host checks,
the training roster and exclusions, a short maintained trainer restart
rehearsal, and evaluation integrity. Model trials and cloud use remain
separate decisions.

2026-12-27. Philip requested local engineering follow-through on input
integrity, maintained trainer speedups and local v14 correctness. Use
short parity checks only. Additional screens remain a separate decision.

2026-12-26 22:49 PST. Philip chose a broad local first pass on the RTX
5080 through about 11:00 PST December 27. Prioritize quick comparisons and
sample the costlier ideas. Decide separately which ideas warrant more time.
The earlier allocation and both reviews are complete. The 25–40 hour
proposal below remains unapproved.

Keep runtime v14 local. No use of heldout24 or aliases in training, calibration
or selection. Keep public gates and confirmation material out of selection.
No production QAT, release, upload or shared infrastructure change.

## Done when

Philip selects any additional pre-QAT trials or retires the proposal.
The broad first pass is a separate bounded investigation. A production
decision needs larger independent comparisons and a complete rehearsal
of the chosen recipe.

## State

2026-12-29 01:38 Pacific. [Training capacity](../results/local-qualification/training-capacity.md)
projects 976–1,182 GiB of fused features at 100K, above the full 916 GiB
root filesystem. Production needs staging or larger storage. Recheck
actual cold reads and replay setup time before choosing a host. No change
to retention or the local screening budget. Verified all 11 scoring
tests and both 11-test longer-generation rehearsals on CPU.

2026-12-29 01:22 Pacific. [Weighting audit](../results/local-qualification/weighting-audit.md)
verified all 20 frozen schedules. The equal-budget natural arm is a weak
proxy for unthinned training. Keep both original scores and reconsider
allocation before retesting caps. No new fit or replacement data.
Prepared an optional 512-token sampled check on the same 65 DEV families
if the primary runs leave 50 or 80 minutes before the review buffer.
Choose solely by remaining time before seeing any of its results.

2026-12-29 00:57 Pacific. [Tool formatting](../results/local-qualification/swe-format.md)
and [short DEV sensitivity](../results/local-qualification/screen-sensitivity.md)
verified. Keep the locked scores. Report sampled thinking and general
separately as diagnostics. Removing history also removed examples of
JSON and Markdown calls. Test isolated rendering before scaling. Staged
the separator-aware identity guard privately. Five new synthetic
regressions reproduced, then 344 checks passed. No hits in 2,321 bank
views or 184 short tasks. Apply after pinned runs to preserve code identity.

2026-12-29 00:46 Pacific. The last eight fits have the 5080. Verify
all 12 core exports before the 5,306-request comparison. Morning
preparation is CPU only until the GPU handoff. Use the same short DEV
families for longer generations. Protect confirmation and heldout
panels. Budget up to 105 minutes for longer generations, 45 for timing,
90 for runtime, 75 for training and 60 for recovery. Reserve the final
45 minutes for independent checks and the report. Reprice after each
pilot and reduce lower-priority scope if the earlier work runs late.

2026-12-29 00:27 Pacific. [Human follow-ups](../results/local-qualification/human-followups.md)
verified 2,274 initial requests and 648 timing repeats. Follow-up
acceptance changed by −0.19 points with opposite signs across draws.
The 2.83% slowdown shrank to 0.37% with balanced launches. Keep the
current human mix. Agentic and multilingual checks remain unresolved.

Verified 12 of 20 data fits. Mixed and
greedy matched at 617,655 and 610,338 labels on the two draws.
Mixed used 93,251 sampled windows across both draws, greedy used
zero. All four fits passed the checkpoint, export and training checks.
All 1,934 training records matched their source tokens. Greedy covered
more distinct positions and more unfinished reasoning on draw two.
Finish the eight remaining fits before scoring all six core arms.
Preserve all outputs. At 88.5 GiB
free, the remaining fits should leave about 46 GiB before temporary
files. Maintain the 30 GiB floor.

2026-12-28 22:55 Pacific. [Weighting comparison](../results/local-qualification/prompt-weighting.md)
verified 2,274 requests. Reject the combined 128/32 caps for general use.
Keep natural weighting as the control. If revisiting caps, match reasoning
exposure. Long checks remain open. Verified all four human fits with
125 swapped pairs per draw, 359 unchanged records and matched learning
rate exposure. Only four swapped pairs used thinking.

2026-12-28 21:13 Pacific. [Short DEV admission comparison](../results/local-qualification/recipe-admission.md)
verified all six fits and all 1,472 measurements. Use min3 for the
paired data screens. At equal exposure it improved agentic acceptance
by 2.32 points with no reliable speed gain. Extra windows remain
unresolved.

2026-12-28 21:06 Pacific. Storage work complete. Available space rose
from 105.6 to 151.7 GiB. Root retains 18.6 GiB separately from the
30 GiB working floor. Verified the partition table, remaining cache
entries, replay and checkpoint inventory, and 145 input hashes.
The 20 primary data fits project to 105.1 GiB for final checkpoints
and exports, leaving 46.6 GiB before logs and temporary files.
Keep the per-fit disk checks. Receipts and budget are under
`artifacts/foundation-1228/lead/storage-1228-2105/`.

2026-12-28 20:00 Pacific. The [5080 restart pilot](../results/local-qualification/overnight-writer.md#recipe-restart-pilot)
passed. Keep expandable CUDA allocator segments on for the six draw-one
recipe fits. Verify each export and score the same DEV cases before
ranking. A separate local copy restored at step 10 with its frozen plan.
The GPU resumed from the working checkpoint. Off-host recovery remains
unverified. Keep new checkpoints and raw layers.

2026-12-28 19:46 Pacific. [All six fit banks](../results/local-qualification/overnight-writer.md#training-data-replay)
passed replay and fusion. Parent verified all greedy transitions, phase
counts, markers and both draws at seeds 8101 and 8102. Recipe pilot and
restart testing delegated to Neon. Score 184 approved DEV cases first
with the fixed 65,536 IDs. Keep all 243 reserve cases out of selection.
The mix builder sorts calibration IDs, changing the sampled positions.
Use only the corrected configs after verifying the 256-window digest.
Stage training in complete comparisons within available disk. No raw
or checkpoint cleanup authorized for this run. No winner yet.

2026-12-28 18:43 Pacific. [Control replay and exposure](../results/local-qualification/overnight-writer.md#control-replay-and-training-exposure)
passed restart, greedy agreement, strict eligibility, calibration and
real plan checks for both draws and both seeds. Only the expected
one-token control lost all min3 windows. Of the 20.6% extra windows
under min3, 88% came from sampled responses. Use the paired plan to
measure the admission change separately. Freeze the published 65,536
token list across all local comparisons. Each draw alone yields about
20–21K tokens. Check actual initialization, update and serving evidence
before drawing conclusions. No candidate has been trained or selected.

2026-12-28 17:54 Pacific. [Answer review](../results/local-qualification/isolation.md#december-28-generated-answers)
cleared local replay of 2,321 views. All 293 specifications match the
active streams. Parent rechecked review coverage, unchanged links,
historical quarantines, changed-token refusals and the 184-task recipe
panel. Keep all five historical conflicts blocked. No production use.

All 32 [calibration views](../results/local-qualification/overnight-writer.md#calibration-replay)
passed CUDA replay, fusion and restart checks. All 10,011 greedy
transitions matched. All 11 agentic tool responses with unexpected chat
markers remain visible in the exposure audit. Check the effect on
scored windows before adopting a data mix.

Local cleanup recovered 191.3 GiB. Both
[December 26](../results/four-slot-screen/result.md#artifact-disposition)
and [December 27](../results/binary-rehearsal/result.md#artifact-disposition)
fused corpora reloaded fully. The seven banks require about 207.35 GiB
for replay and fusion including overhead. Keep all new data and stage
training by contrast. Reserve 30 GiB and budget 4.75 GiB per checkpoint,
plus temporary saves, backups and exports. The private trainer bridge
passed nine CPU tests including seven synthetic fits. Its readiness
check refused the prompt-only receipt. No real fit has run on these banks.

Use the private `artifacts/foundation-1228/replay-v4-prep/replay_fuse_v4.py`
for replay. The original launcher loaded calibration as fit.
The parent reproduced 38 CPU cases including 27 refusals, and confirmed
that the first real calibration shard was rejected before Stage 2.
The optional reserve in
`artifacts/foundation-1228/lead/replay-ver/retention-proposal.json`
keeps all calibration separate and 192 control rows from 14 sources
for later WSP work. Test restart and provenance with synthetic data
first. No cleanup or recipe change follows from this proposal.

The [matched batch screen](../results/local-qualification/batch-throughput.md)
still favors target alone at four and eight requests. Keep the private
patches, builds and response evidence through Philip's integration review
and parity rerun. No promotion.

2026-12-28 16:33 Pacific. Historical review cleared 24 gate links but
found three more private DEV prompts related to earlier experimental fits.
The fourth [inventory](../results/local-qualification/isolation.md#december-28-historical-exposure-and-fourth-inventory)
excludes all 15 flagged DEV cases. Use 184 screening and 243 confirmation
cases with 12 thinking and 23/33 agentic cases per round. The parent
verified exposure, the exact retained pairs and all writer bindings.
Independent review passed. The answer review rechecked the five
borderline groups from the fourth prompt inventory.
Never use v1 through v3 for generation.

2026-12-28 15:59 Pacific. Private drafter packing passed its throughput
screen on 64 exposed NVFP4 DEV prompts at depth three, cap 128, in two
orders. With GPU top-1 active on both sides, WSP65 gained 6.94% at B2,
9.28% at B4 and 11.08% at B8. B8 combined up to 32 draft tokens instead
of four. WSP65 still trailed target alone by 21.76% at B4 and 38.04% at
B8. Keep the patch private. Test it with the verification changes and
matched attention settings before deciding on integration. B1 needs no
packing. No claim about continuous arrivals or long prompts.

Rechecked 5,120 measured and 192 stress outputs against the target and
the enabled and disabled runtime counters. Draft counts were invariant
across widths within the treatment. They changed on 29/64 WSP65 prompts
against the control, with 4,816 accepted tokens in both. Switching off
stream-K attention was part of the treatment. Evidence under
`artifacts/batch-1228/packing/` and `artifacts/foundation-1228/lead/packing_result.py`.

2026-12-28 15:50 Pacific. The first bank replaced 58 fit prompts, two
calibration prompts and 35 general DEV prompts. Four of the 60 agentic
prompts matched quarantined suite DEV exactly. Preserve the original,
use the 56 disjoint rows for screening and keep all 60 excluded from
training. [Semantic review](../results/local-qualification/isolation.md#december-28-combined-inventory)
blocked that inventory. The rebuild replaced eight control families and
one human conversation tree, including all variants. Both draws keep the
five shared WildChat address groups together. Rechecked 2,321 inputs,
293 shards and eight pre-clearance refusals. Fresh reviews cover current
prompts and historical exposure separately. Direct export checks passed
a tiny two-update CPU fit. No real writes, scores, activation or recipe
decision.

Preserve every training exclusion and keep shared agent templates
together. Keep replacement diagnostics separate. Compare B1,
B4 and B8 on matched calibration prompts. Recheck storage before replay.
Raw features alone could reach 202 GiB. Preserve original files.

2026-12-28 14:22 Pacific. Philip authorized resuming local screens after
the BIOS changes and deferred extended testing. Both DIMMs report 6000 MT/s.
The [restart](../results/local-qualification/host-diagnosis.md#december-28-restart)
supersedes the earlier queue hold. Serialize GPU work, verify inputs and
stop for a repeat outage or unexplained integrity failure. Production QAT
remains out of scope.

2026-12-28 13:41 Pacific. Philip confirmed both resets were manual after
loss of remote access. He requested hardware diagnosis and authorized
the spare Lexar USB image. Readback and signature verified. GPU work
paused for [offline testing](../results/local-qualification/host-diagnosis.md#offline-test-for-philip).

2026-12-28. Parent reproduced an incorrect healthy status on a corrupted
backup. Status now returns degraded and exits 1, and generation checks
verify saved progress against the manifest. See the before and after
logs under `artifacts/foundation-1228/lead/ops-status-*`.

Trainer pilot 977 completed sections 1–5 before a section 6 fixture error.
The fixed harness passed on CPU. Resume within each build matched. The
private trainer changed 10,846 of 11,010,048 binary signs after ten
synthetic CUDA steps relative to control. Keep it separate. Do not mix
builds across comparisons. Full-size GPU checks remain open. See
`artifacts/foundation-1228/trainer/REPORT.md` and `bd28ft_pilot3.log`.

2026-12-28. [Writer pilot](../results/local-qualification/overnight-writer.md#short-writer-and-recovery-pilot)
passed on short synthetic inputs before the second interruption. The
updated writer passed long synthetic, retry, strict replay and direct
capture checks. Compare real B1 and B8 calibration after clearance.
Keep the original proposal inactive. [Local recovery](../docs/architecture.md#operational-readiness)
reproduced the uninterrupted 36-update export after changing work roots.
CPU validation only. Cloud durability and cross-GPU replay remain open.

2026-12-28 13:23 Pacific. Second [interruption](../results/local-qualification/host-diagnosis.md#second-interruption).
The queue paused before packing ran. Exclude the incomplete cache
comparison and interrupted CPU run. Verified all 144 baseline responses
and counts. With eight slots WSP still used at most four tokens per
drafter microbatch. The post-reboot packing tests above supersede this hold.

The mix pilot passed 23 CPU checks but accepted invalid comparisons in
seven additional probes. Keep ranking blocked pending native receipt
verification, stronger paired human examples, consistent thinking caps
and independent DEV coverage. The recipe agent's clean post-reboot CPU
rehearsal passed. Parent reran four tests. Real NVFP4 fits remain open.
Receipts in `artifacts/foundation-1228/lead/`.

2026-12-28. Parent reproduced two recovery failures on CPU. A new shard
accepted a nonfinite Adam moment and an interrupted training command
returned success with a partial export. Both restore modes now reject
the damaged state. The interrupted CLI saved step 2, exited 75 and
resumed to an identical step 4 loss and GGUF digest. See
`artifacts/foundation-1228/lead/`. A full buffered, mapped and direct
read of the NVFP4 target matched its external pin on all 2,491 blocks
(`artifacts/host-diagnosis-1227/foundation_nv_1798489954/`). This does
not clear memory stability or cross-GPU recovery.

2026-12-28. Seven Neon assignments cover screening inputs, evaluation
exclusions, paired data mixes, writer and replay, trainer validation,
recipe comparisons and operational readiness. Private evidence goes
under `artifacts/foundation-1228/`. Parent owns independent checks and
admission. Keep the existing hold on sustained local fits pending memory
qualification or an explicit change. The later interruption paused all GPU work.

2026-12-28. Three private Neon investigations started under
`artifacts/batch-1228/`. The throughput agent owns scheduling and
verification, packing owns cross-request drafter work, and cache owns
selective retention. Allow up to 2.5, 2 and 1 local GPU-hours respectively
in short serialized tests after pilots. Look for repeatable 3% gains in
B4/B8 full-request throughput with exact greedy output and confirmed
drafting. Compare against matched drafting and target alone separately.
Keep changes private pending review. Long fits remain on hold.

2026-12-28. [GPU token selection](../results/local-qualification/gpu-token-selection.md)
passed the fresh 80-cell comparison. Job 965 gained 7.4–9.4% at B1 with
drafters on short DEV. Retest longer and mixed workloads with all arms.
[Incident checks](../results/local-qualification/host-diagnosis.md#december-28-interruption)
found no conclusive cause. Exclude split jobs 953 and 954. Keep long fits
on hold. No production training or combined WSP rebuild.

Both private Neon investigations ended early after the interruption.
The optimizer’s seven local commits through `398a40c6` remain separate.
At 11:21 PST all three v2 architecture screens, six kernel tests and
their 512-request follow-up finished. See private overlap and kernel reports.
Keep these results and implementations private for Philip’s review.
Receipts in `artifacts/overnight-1228/morning/`. No adoption.

2026-12-28 overnight screening interrupted. Parent owns local jobwatch GPU queue,
preflight and receipts in `artifacts/overnight-1228/lead/`. Test 929
failed exact greedy parity at width 8, depth 5 on all eight DEV prompts.
930 matched at the 32-token boundary. Keep larger verification blocks
out of ranking. 931 passed the short DFlash 2 pilot. [Depth screen](../results/local-qualification/overnight-depth.md)
932 passed 8,576 greedy checks. Follow up B2 depth two and B4/B8 target-only
routing. DFlash 2 trailed stock on 48 longer general cases. The
[control probes](../results/local-qualification/overnight-controls.md)
matched the target on all 112 requests. Compare a direct IQ1_S pack
with Q1_0 before choosing the one-bit training control. Keep the
NVFP4 format decision open. Job 937 never dispatched the wider kernel
at B4 depth three. Job 942 confirmed wide execution only at the larger tested depths
(nine and fifteen). Defer that kernel at current depths. The
[synthetic writer](../results/local-qualification/overnight-writer.md)
passed mixed B8 and greedy W1_M generation with exact greedy replay.
The extended review found six network metadata matches across both
suites. The 12- and 24-substitution proposals reproduce the independent
audits. Keep all candidates quarantined.
No TRAIN or protected suite inference. Keep both independent
optimization investigations private for Philip.

2026-12-28. The [independent review](../results/local-qualification/overnight-rights.md)
flagged six overlap risks plus twelve borderline views. Preserve the original
bank. The heldout24 checks now share identity fields with the isolation
audit, including nested families and message IDs. The alternatives cover both
exclusion ledgers. Three historical hard findings remain.
No automatic waivers.

2026-12-28. The [release runner](../bitdraft/eval/suite13_run.py) accepts
the opt-in five-model manifest for v2 batch, public and report. Synthetic CLI
and replay cover balanced scheduling, paired intervals, missing arms, model
and control tensor checks. Reconcile fit metadata with training records and
qualify the actual arms after isolation. No five-model release verdict.
The [1.0 IQ1_S comparison](../results/release-retrain/result.md) used
post-training quantization only. The December 192-prompt plain control
processed 80,241 windows in 162.29 and 162.70 seconds on the 5080
(`artifacts/broad-1227/fourbit/min3-{8101,8102}/result.json`). Reprice
on representative lengths before committing to full control fits.

2026-12-28. Neon reviewed writer and SoloSpec speedups. The opt-in greedy
writer and replay report have CPU coverage. On the saved December replay,
the report reproduced 0/72,216 greedy token differences and 91/91 stops.
The [726 tokens/s result](../results/local-qualification/nvfp4-baselines.md#concurrency)
is B8 short-request DEV only. After clearance, compare exact B1 target,
separate-KV B8 target on rows that fit, and B1 W1_M on greedy rows.
Include long outputs, compare usable windows per second, and retest seeded
sampling independently. Keep B1 target as default. For serving, prioritize
[GPU top-1 readback](../results/runtime-screen/result.md) with parity checks.
The [SoloSpec runner](https://huggingface.co/oneiron-dev/Qwen3.5-4B-SoloSpec-LoRA)
uses W4A16 on a 4090 with 64-token answers. The gap does not establish
a recoverable speedup on NVFP4.

2026-12-27. Generation budget correction. The November production run
used 32 concurrent sequences, shared KV and decode consistency off.
The rental speed test reached 839 tokens/s on the 5090. See the runbook
at `2154f07a:tasks/release-retrain.md` and the [data card](../release/DATA_CARD.md).
The local November 1,000-row rehearsal in
`artifacts/datasets/retrain-01/long/writer/result.json` produced 763,066
tokens in 1,098.6 seconds. The [December reference](../results/binary-rehearsal/result.md)
used one slot at 187 tokens/s. Keep that exact control. Qualify a separate
NVFP4 training writer before using batched rates for production planning.
Compare replay drift and usable labels, end decisions, rejection rates,
throughput and matched downstream acceptance. Preserve exact greedy
checks for evaluation.

2026-12-27. Philip provisionally locked the 1.3 data design. Revisit
individual choices on screening evidence. Select about 100K unique
families from roughly 200K candidates in balanced nested subsets. Use
NVFP4 target responses and one supervised turn per family initially.
Reserve calibration and freeze TRAIN-only ranking before comparisons.

Starting prompt shares in percent are code 20, conversation 15,
reasoning 15, agentic 12, documents 10, multilingual 8, writing 8,
tools 8 and structured 4. Across domains aim for 55% single turn,
30% ordinary human follow-ups including 10% longer conversations,
10% agent histories and 5% multi-step tool histories. Aim for 5–10%
at 8K+ input tokens. Treat quotas as provisional given source limits.

Compare thinking at the fixture rate (~7%), 30% and 60%. The provisional
domain-weighted mix gives about 42%. Check completed reasoning and final
answers separately. Compare the mixed sampler against greedy before
adding more sampled rows. Match exposure for training window comparisons
and recheck finalists during larger architecture screens.

The 192-prompt Q4 pilot contained 15 thinking requests. Twelve hit their
limit before the closing thinking tag. Those 15 supplied 19,303 of 80,241
three-label windows. Limiting each answer to 256 windows would give them
3,840 of 39,200. Repeat on NVFP4 and separate reasoning from final answers
before setting a production share.

The [isolation audit](../results/local-qualification/isolation.md) blocks
admission pending review. Keep the 52-case suite DEV panel out of selection.
Require two-way checks on training and benchmark imports. Audit generated
answers before replay and each future benchmark against prior exposures.
The current OpenAssistant TRAIN adapter yields 4,600
distinct families with reviewed follow-ups before exclusions. The pinned
SWE source covers 6,306 distinct issues. The writer accepts only the first
WildChat user turn. Check supply, privacy and redistribution before fixing
production quotas. Keep the frozen benchmark membership intact.

2026-12-27. Philip provisionally accepted staged feature screening.
Use direct measurements for runtime changes, matched short fits for
recipe changes and learning curves at multiple scales for architectures.
Treat 192–256, 1K, 5K and 15K–25K families as planning sizes only.
The dataset budget excludes architecture trials and production runs.
Include the separate 1.3 benchmark exclusions in future curation.

2026-12-28. The [428-case candidate](../results/local-qualification/suite13-candidate.md)
pins 86 additions. V2 runner and report replayed synthetic receipts.
V1 replay matched byte for byte. All 24 long additions match protected
gate tasks exactly, with no matching identity in retained writer data.
The [v2 audit](../results/local-qualification/overnight-isolation.md)
pins exactly those 24 public imports. Independent CPU rendering checked
every token digest and source group. Quarantine remains for 3 historical
suite DEV identity findings, lexical review including 3 long and 30
agentic cases, and all 32 follow-up histories pending clearance.
No generation, activation or release approved for this expansion.

2026-12-27. [Stock GPU sampling](../results/local-qualification/stock-sampling.md)
fixed in the isolated candidate. Reserving sampler outputs across slot
changes cleared all 127 count failures. Greedy and top-k slot swaps,
288 stock checks and 42 BitDraft controls passed. The shared serving
runtime is unchanged. Stock timings are standalone.

2026-12-27. [NVFP4 development baselines](../results/local-qualification/nvfp4-baselines.md)
closed after 85 minutes. W1_M led general DEV by 7.04% over stock.
The CUDA sampler passed. Under short synchronized load W1_M won at
B1/B2 and target-only won at B4/B8. All BitDraft models matched B1
outputs and counts. Stock's backend sampling changed counts in nonzero
slots. CPU draft selection with a low positive threshold restored counts
but costs speed. Keep B1 primary. No production or release-gate run.

2026-12-27. [NVFP4 installation and single-slot checks](../results/local-qualification/nvfp4.md)
passed. All three drafters matched the target on ten synthetic greedy
prompts each. Native NVFP4 kernels ran in both traces. Synthetic replay
matched all 346 labels and 145,510,400 feature values. All 1,060 prompt
token hashes survived the template change. Keep thinking explicit.
The original 125 shard bindings predate quarantine. Preserve them in
`artifacts/nvfp4-qualification-1227/` (manifest `df01da64`).

2026-12-27. [Host diagnosis](../results/local-qualification/host-diagnosis.md)
found both single-rank modules configured at 6400 MT/s against the CPU's
5600 MT/s specification. Test memory stability first. The cause remains
unresolved. The drafter incident changed counts on 38/72 requests with
no change in greedy output. Keep independent original model hashes.

2026-12-27. [Portable staging](../results/local-qualification/portable-smoke.md)
passed on two old TRAIN fixtures. Moving the NVFP4 inputs and checkpoint
preserved the resumed model, Adam state, RNG and exported GGUF. Repeat
with the chosen training recipe before scaling.

Keep original fused files for exact resume. CPU re-fusion changed 1,207
of 302,080 values compared with CUDA.

2026-12-27. All six foundation follow-ups have reported. The
[isolated runtime candidate](../results/local-qualification/batch-fix.md)
matched B1 greedy outputs and draft counts on 222 Q4_K_M entries across
B2/B4/B8, 16 mixed-length and 24 slot-reuse entries, and 16 NVFP4 B4
entries. The NVFP4 panel reused six prompts. Keep official serving and
the training writer at B1. No speed measurement or shared runtime change.

The repaired 1,000-prompt screening bank contains
1,602,587 input tokens. Agentic and document prompts supply 82.6% of
those tokens. Only 61 prompts contain an earlier assistant message, all
agentic. Measure scored labels and update weights separately after replay.

2026-12-27. Philip selected NVFP4 as the main 1.3 target. Use the
[November target](https://huggingface.co/FreedomAISVR/Qwen3.5-4B-MTP-NVFP4-GGUF/blob/40d7da0f7f9ad67fb21e4d6b699064fbcaf63a34/qwen35-4b-mtp-nvfp4.gguf)
for new teacher responses, replay features, calibration, selection and
primary measurements. Its published SHA-256 matches the archived pin
`5447bdb8596601fa20f41e849da0a15fca7da389d3ffdab6d0aeb64634064fa5`.
Keep built-in MTP off for target-only and external drafter comparisons.
Carry Q4_K_M as a secondary transfer check with the same drafter.
Keep the existing Q4_K_M rehearsal as pipeline evidence only.
Preserve the frozen v1 release gate and historical results. Before 1.3
qualification, version the gate for the new primary target and produce
fresh target-specific controls and sampled receipts.

2026-12-27. The [full-file split audit](../results/local-qualification/split-audit.md)
quarantined 26 of 1,000 fresh TRAIN prompts and 24 of 320 reserved general
DEV groups, including all ten old split flags. Preserve the original files.
Use the role-specific lists in `artifacts/split-audit-1227/eligibility.json`
for exclusion checks. Keep all 60 new agentic DEV repositories separate.
The mix and calibration sample remain open. No fresh generation or replay ran.

2026-12-27. All four local prerequisite assignments returned results.
Both accelerated modes passed the [trainer restart and export rehearsal](../results/local-qualification/result.md#trainer)
on 16 Q4_K_M pilot records. Repeat with the chosen NVFP4 recipe and
verify native serving. [Pinned reads](../results/local-qualification/result.md#host-integrity)
passed during GPU training. The 94 lifetime unsafe shutdowns have no
timestamps connecting them to the incidents. The runtime test now
isolates its temporary Git repository during path-specific commits.

2026-12-27. [Evaluation checks](../docs/evaluation.md) cover the eight
archived verdict failures, drift, sampled receipts, paired groups and
native request and verification counters. The [CPU audit](../results/local-qualification/metrics.md)
reproduced 19 arm summaries and 17 paired speed ratios. Exact depth
calibration now checks every prompt and cap against target-only output.
Opt into `bitdraft-1.3-nvfp4` for new primary
comparisons and collect fresh sampler library receipts. No live release
gate ran. The frozen v1 gate is separate.

2026-12-27. Philip deferred specialist parameter packs and selected the
[SpaceB-Lab DFlash 2 conversion](https://huggingface.co/oneiron-dev/Qwen3.5-4B-DFlash2-GGUF)
for a future comparison against the target and stock DFlash. Its six-layer
checkpoint and 98K head differ from the November five-layer screen.
Measure exact greedy agreement separately from throughput. Keep specialist
evaluation in scope. The rest of the 1.3 feature list is still under
discussion. No new run, cloud transfer or spending approved.

2026-12-27. [Local engineering checks](../results/local-qualification/result.md)
cover host diagnostics, opt-in guarded updates, sign recomputation, device
calibration and a separate patched v14 build. The trainer still defaults to
reference arithmetic. Keep serving at one slot.

2026-12-27. Broad local pass closed. GPU work ended at 10:51 PST.
The combined trial and replacement specialist comparisons are complete.
No production QAT or publication. See
`artifacts/broad-1227/preflight.md` for the budget and extensions.

- Before long QAT on this host, arrange a maintenance window for four
  offline MemTest86 passes at stock settings, then compare the intended
  configuration. Repeat a deterministic rehearsal with pinned inputs.
  The signed image and recurrence detector are in
  `artifacts/host-diagnosis-1227/`. No USB write or reboot has occurred.
  [Both cache incidents](../results/local-qualification/result.md#host-integrity)
  share the same two line offsets. The cause is unknown. Both direct reads
  matched. Keep `check-target/` under the current run and
  exclude `sp8-*` and `repeat-*`. The verified replacement reproduced
  control counts. No shared infrastructure change was made.
- [F058](../results/binary-screen/result.md) covers the two-shuffle binary
  screen. Start the next comparison around half the original peak rates,
  min3 and 116 windows. Keep the original control. Lower rates explained
  much of the batch-size effect. The best tested rate is at the low end.
- [F057](../results/binary-rehearsal/result.md) covers the rebuilt bank,
  exact writer and replay, plain zero-update parity, guarded arithmetic
  and fresh-process restart. Preserve 32 separate calibration records.
  The existing 192 pilot and 40 swap records overlap the full TRAIN roster.
  Preserve the parent group identities before making an extension.
- [F056](../results/runtime-screen/result.md) found exactness failures at
  four slots. Keep B1, normal serving checkpoints and consistency 32.
  Original WSP weights remain the size reference. Cache and unpack
  corrections passed the local single-slot checks. Wider integer tiles
  still need native qualification.
- The 320 general DEV families remain reserved. Keep the 60-family
  diagnostic, 60-family triage and extra 72 specialist families marked
  as seen, including aliases and other views of each source. Historical
  exclusions are incomplete. Do not use the original F053 bank for new fits.
- Retain `artifacts/broad-1227/`, `artifacts/overnight-1226/` and
  `artifacts/review-1226/` through Philip's next screening decision.
  The old work supports [F053](../results/fresh-bank/result.md),
  [F054](../results/four-slot-screen/result.md) and
  [F055](../results/wsp-dev-shortlists/result.md). Retain both the original
  and rebuilt source streams. Check disk before expanding raw captures.

## Next

2026-12-28. Check source terms and privacy before selecting production
inputs and recheck the exact release files, generated answers, audit
examples and logs. Keep flagged records private. Prepare reproducible
manifests and aggregate results where raw examples cannot be shared.
Audit prompts, teacher responses, calibration, WSP fitting, shortlists
and selection. Preserve fixed benchmark membership and gate v1.

Record early decisions before longer fits and advance a sample of
borderline losses. Track rank reversals by feature type, following
[DataDecide](https://proceedings.mlr.press/v267/magnusson25a.html).
Use matched examples with tuning by precision
([ParetoQ](https://arxiv.org/abs/2502.02631)). Check actual serving speed
and accepted tokens per verification at fixed depth, then tune depth
on separate DEV by concurrency for finalists
([DFlash](https://arxiv.org/abs/2602.06036),
[SPEED-Bench](https://arxiv.org/abs/2604.09557)).
Reprice after measuring writer throughput, replay, fit rates and peak
disk for a representative shard shared by three training runs. Only
174 GiB free at planning time. No deletion or cloud transfer approved.

Review the paired screen and agree on evaluation criteria before generation.
Do not run either original 1,000-row writer manifest. Keep the screening
calibration set separate. Preserve the original Q4_K_M and NVFP4 inputs.
Check real writer and replay streams before scaling. Qualify sampled
generation separately and compare target quality independently.

Settle the remaining screens with Philip. The highest-value replication is a
larger fresh bank, testing rates below and around 0.5× at equal exposure
and equal elapsed time. Include a low-rate full15 control to separate
admission from learning rate. Compare packed and matched pieces at 116
and a 58-window control. Resolve the possible agentic loss from coalescing
at half rates. Check the winner on untouched groups and repeat
the 16K restart with the exact candidate. No further GPU allocation is
assumed. Consider a native joint WSP check at 1e-5 if size is a priority.

Open beyond the broad pass, in priority order:

1. Verify the reviewed manifest and check disk before capture. Rebuild
   and rebind if the roster changes. Only 38 prior matched mix swaps contributed. Recheck the winner
   against four-bit and remove each costly change in turn at larger scale.
2. Keep the 320 general DEV groups reserved. Only 296 passed the wider
   split audit. Resolve or replace the 24 quarantined groups before
   using the proposed 320-group design.
   Include long, thinking, sampled and coding tasks. Requalify sampling
   if runtime or target changes. Reprice full training and validation.
3. For compact WSP, refit codes on representative TRAIN, compare frozen,
   joint, polish and ordinary paths, check FC, export, memory and serving.
   The shared-tokenizer prototype only tested reconstruction.
4. For serving speed, retest GPU top-1 on longer prompts and mixed
   sampling. Defer the 16-position FFN until dispatch changes. Profile
   target prefill. Use the fixed sampler for future concurrent comparisons.
   Retest all arms together before ranking serving throughput.

The remaining text preserves the original proposal for reference.
Use the latest findings above to distinguish completed first passes
from larger experiments and deployment requirements.

**Suggested ceiling for screening on one 5080.** Price each stage again after
the first rehearsal. These are spending limits to consider, not measured costs
or permission to start. Stop early on broken controls or poor value.

| Cumulative GPU hours | What to decide before spending more |
|---:|---|
| 4 | Reproducible start, small integrated rehearsal, bank and two four-bit passes. Does the mixture need work first? |
| 10 | Binary A–D and replication of the primary comparison. Which data change matters? |
| 16 | Full expansion, update size, short tails and targeted quantization. Which gains survive? |
| 22 | Fixed-code WSP, loss and serving finalists selected by measured headroom. |
| 25 | Integrated candidate, restart, native export and preliminary paired results. |
| 40 | Conditional reserve for mix swaps, larger fresh bank, leave-one-out runs, more DEV groups and second seeds. |

Stop at the ceiling and reprice any unfinished comparison. Defer lower-ranked
work first. Full QAT, a formal speed claim and a public release are separate
decisions. Run timing-sensitive work serially on this GPU.

### 0. Make a result trustworthy

1. **Rebuild one reproducible start.** Use the pinned NVFP4 target throughout.
   Older Q4_K_M captures bind `00fe7986…` or `38742092…` and stay separate.
   Recover and hash-check the original BF16 drafter
   [18cefa06…](https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF/blob/a79bafa7f383f8627f925250f547fe1ebbc43ff6/qwen35-4b-dflash-bf16.gguf).
   Regenerate the authenticated Q4_K vocabulary, initializer and independent DEV
   diagnostics. Verify all rows, token IDs, masks, prompts and gold logits.
   For the [plain control](../docs/model.md#w1_m-architecture),
   build and authenticate `python -m bitdraft build-helpers` against this runtime.
   Require a zero-update export matching the Baseline tensors, including all
   18 FFN tables. Use raw latents, `baseline-k` and verify the target vocabulary format.
   Keep binary-only initialization, calibration and arithmetic flags off. A
   converted fine-tuned control is a separate warm start. If old captures are used
   for debugging, keep them in a wholly old-target lane.
2. **Make ingestion fail closed.** Freeze the audited sources, licences, filters,
   revisions, group IDs, normalized individual turns and full rendered hashes
   before sampling. Include all shards' protections, repository and variant
   identities. Reject short quotas or unexpected skips, prompt-side supervision,
   stale or substituted shards, changed spans, invalid stops and lost provenance.
   Prove retry and interruption recover exactly. Audit caps, genuine EOS, repeated
   answers, skipped rows and sampled seed reuse per stratum. Verify the book-length distribution,
   whole-tree exclusions and per-prompt seeds on the new inputs. Version stage-specific shuffle seeds in the
   manifest and share them across arms. Audit reuse against positions reachable
   at four slots, alongside the separate conservative storage bound.
3. **Require positive and negative controls.** Pin the target, build, GPU, template,
   policy, proposal depth, shortlist, row capacity, context, KV, seeds and stop rules.
   Validate exact roster multiplicity, separate comparator and target identities,
   opposite-order drift, live counters and sampled qualification. Reject the eight
   bad verdict fixtures in [the audit](../results/qat-readiness/result.md#evaluation).
   Match greedy tokens and stop reasons to the same-build target. Verify sampled
   distributions with the native tests. Require live proposals in each eligible
   session in [the runner](../bitdraft/eval/compare.py), join arms by name and hash,
   and require a matching receipt before labeling sampled results qualified.
   Match the actual arm's sidecar in [depth calibration](../bitdraft/eval/calibrate.py).
   Counterbalance categories within both orders before chunking the next
   [versioned workload](../bitdraft/eval/gate.py). Preserve frozen gates.
4. **Validate the selection workload.** Replay stock DFlash, stock with the same
   shortlist, same-data four-bit, released W1_M and WSP as applicable. Keep the
   as-shipped comparison separate. Freeze the triage groups before training.
   Time only the needed triage controls initially. Reserve disjoint sources for
   the larger paired runs and build their references when finalists exist.
   Report general, thinking, sampled, long, tools, structured and agentic results
   separately. Pair short and longer caps on the same prompts. Investigate any
   reversal of the historical general versus specialist split without selecting a
   panel to force it back. Validate B1 with consistency 32 and F16 KV. Qualify
   concurrency separately against the identical target policy.
5. **Run a small integrated rehearsal.** Start with fresh licensed TRAIN records
   spanning EOS, sampled disagreement, rare IDs, awkward lengths and 16K contexts.
   Exercise capture, replay, fusion, calibration, a real update, interrupted resume,
   export, reload and native verification. Inspect counters proving each treatment
   ran and was off in controls. Fail on silent fallback, nonfinite values, changed
   identities, wrong tokens, resume drift or memory overruns. Measure actual free
   and reserved VRAM, disk peak and per-stage time. Run the guarded calculation
   with sign recomputation on multi-piece updates under the actual trainer's
   `device_bytes` limit. Include the 15 GiB historical limit, the largest
   permitted anchor and the highest piece count. Reprice all later work here.

### 1. Isolate data and optimizer effects

Proposed first budget unit is one nested bank of approximately 1,000 new TRAIN
prompts, with a disjoint calibration slice and independent DEV. One historical
writer session needed 18.3 minutes for 1,000 prompts. A historical 8,429-update
training arm took 27.5–28.1 minutes. Replaying the historical clocks gives
roughly **2.4 hours** for the bank, four similar fits and short greedy DEV,
**3.0 hours** including the old sampled pilot costs. This excludes setup,
new controls, the four-bit arm, failures and longer DEV. Reprice after measuring
the first shard, including its worst accumulation shape. Use
[the run protocol](../docs/training.md) and preflight for costly work.

Generate and replay this bank once. Keep immutable streams and validated fused
features until **all** arms, replicates and the four-bit control have consumed
them. Keep a separate raw subset for WSP. The current single-arm driver (`archive/pre-cleanup`)
discards raw features after fusion and fused data after that arm. It also retires
prior states. Give each arm its own state chain and verify restart before any
retirement. Do not point that driver at shared inputs. Preserve cumulative
scheduled exposure and the exact per-stage manifest length. Reusing the
historical 8,250-step quota on a 5,861-step stage would repeat work. Budget
both the state admission reserve and all exports needed to restart. Subdivide
replay and fusion independently of the logical training stages. At historical
lengths the 2,300-prompt mix would exceed the old 120 GB replay cap. Enforce a
token budget per capture chunk. Stop if measured stage growth plus all remaining
required history, recovery copies, scratch and admission reserves exceed free
space. The [cost model](../results/qat-readiness/result.md#cost-and-storage)
puts a four-arm pilot near 118 GiB before extra raw WSP retention. Initially
reserve at most 20 GB for eight-tap F16 TRAIN features from 128–256 stratified
prompts including 16K. Enforce bytes first. Keep the rest fused. Re-capture
from authenticated streams if a later FC test outgrows this subset.

**Four-bit check completed in [F054](../results/four-slot-screen/result.md).** On the same target, bank and head,
compare untouched stock, a single pass of A and a single pass of the full
three-label pool with balanced updates near 58 windows. Start at the
[prior control's](../results/one-bit-attribution/result.md#control-step-size)
3e-5 peak FFN rate, norm rate 1e-5, cosine and 2% warmup. Match serving
head and shortlist to stock in this comparison. The shared Q6_K control
head differs from the private Q4_K binary head. Keep that distinction visible.
Fix the schedule in advance over each pass. Add one read near a quarter pass
to detect early gains that fade. Report the different label and update counts.
If both fits lose general DEV while gaining specialists, bring the matched
mix swap and a lower-rate check forward. A regression could reflect forgetting
or the schedule. A win here still needs binary replication.

For binary arms keep four training slots and depth three at serving, hard greedy-chain labels,
exponential position decay, full training head, 65,536 serving rows plus request
history, calibrated binary FFN, row multiplier 3, sign LR 0.004, other existing
groups 1e-5, zero weight decay, cosine with 2% warmup and global norm
cap 1. Use the original recipe's trainable families. Use reference arithmetic
until the exactness qualification below passes. Freeze the exact calibration IDs,
anchor positions, slots, fitted parameters and initialization digest including
gains. For A–D, match total steps, scored labels and the update-indexed LR curve.
Intermediate label clocks can differ. Report both.

| Arm | Eligible anchors | Loss and Adam step |
|---|---|---|
| A | Legacy 15-label admission | Legacy normalized groups, frozen from A |
| B | At least three valid labels, sampled without replacement | A's per-record window counts, update order and logical group sizes |
| C | Exactly A's anchor multiset | Redistribute into similarly sized logical updates at A's step count |
| D | Exactly B's anchor multiset | Same packing rule and step count as C |

- For each seed save A's ordered (record, window slot) manifest. For each record
  with k original anchors draw k uniformly from the wider valid pool. Keep overlap
  in the same slots and shuffle the replacements into the displaced slots. Reuse
  that exact mapping in D. Exclude newly nonempty records from this factorial.
  Never bridge a replay disagreement or EOS. Split a matched pair to the smaller
  feasible physical limit. Equal seeds alone do not freeze calibration or sampling.
- Both historical seeds support 8,286 logical steps on 977 nonempty records.
  C and D can use 2,383 steps of 57 windows and 5,903 of 58. At 3 GiB the CPU
  simulation needs up to seven physical calls per step. Test that case on CUDA.
  These arms isolate allocation at equal steps. They are expensive by design.
  Pack the same (record, slot) groups in C and D before substituting anchors. Normalize
  each window once, divide by total logical windows, accumulate physical pieces,
  then clip, step, clamp and advance cosine once. Persist the manifest. Checkpoint
  at logical boundaries or save the unfinished gradients and cursor. Check two
  physical splits of identical logical work against the same reference.
- Use D−A on general DEV as the proposed primary comparison. Read B−A and
  D−C for eligibility, C−A and D−B for allocation, and D−C−B+A for the
  interaction, with the same paired group draws across all arms. Allocation
  changes order and gradient covariance. Also show acceptance at equal time.
  Preserve the same domain and sampler quotas in the manifest.
  Record prompts, admitted and visited distinct positions, per-slot weights, label
  exposures, steps and summed LR by stratum. Keep end labels and caps separate.
- **Even if B and D tie their controls**, test the full three-label pool once,
  including newly reachable prompts. The matched design used just 51.6% of
  recovered anchors and held sampled labels at 10.2% on the old shard. Full
  expansion raises that to 22.5%. Test shorter tails separately at matched exposure,
  tracking the extra weight of their earlier slots.
- For the **full** three-label pool, make a separate comparison at about 58
  versus 116 windows. Use the same ordered physical pieces. Cut each larger
  update into two near-equal halves. Step after each half in one arm and after
  the pair in the other. The [simulation](../results/qat-readiness/result.md#matched-pilot-construction)
  gives 11,722 versus 5,861 steps. Only then coalesce pieces for speed.
  Derive the packing target again from the actual length distribution. Test
  stride-three order separately. Compare at equal label exposure and equal
  time. Retune warmup and decay in labels for changed update counts.
  Compare the larger batch at the original peak rate and one
  prespecified alternative (1.4×, holding warmup fixed in labels) before
  blaming the batch for a loss. Avoid repeatedly cycling a small bank.
- Check the winning recipe against the four-bit control again before scaling.
  Binary and four-bit learning curves have crossed late. Record mid-pass and
  end-of-pass slope, and require a longer check for any fading initial advantage.
- Only after the batching comparison, test separate clipping of scale and
  midpoint versus other families under a comparable total cap. Log pre/post
  norms, update-to-parameter RMS, sign flips, Adam moments and family saturation.
  Retain global clipping unless a served benefit repeats. Do not start with an
  optimizer replacement.

### 2. Screen features one change at a time

| Lane | First tests | Conditional follow-up |
|---|---|---|
| Plain features | Keep `exp(−i/7)` as control. Test `exp(−i/2)`, fixed four-slot prefix reach from independent TRAIN calibration, then a detached first-miss loss with a nonzero baseline. Disable the existing DEV-based reach refresh. | Measure conditional slot accuracy and emitted tokens per round. If sampled acceptance lags, add top-k plus residual total variation to cross-entropy as an auxiliary objective. Full reverse KL needs valid support. |
| Data mix | Expand to about 2,000 base prompts plus 300 matched alternatives. Swap roughly 120 code, 140 writing or conversation and 40 reasoning cases within their strata. | Prefer edits with tests, real follow-ups, revisions and varied difficulty. Match realized scored labels. Keep tool, agentic, multilingual, thinking and long-context checks. Test larger nested unique banks only after a repeatable gain. |
| Quantization | First try bounded channel gains for down-projection outliers in layers 2–4. Separately try gate/up channels 0 and 850. Refit bounds and row scales on TRAIN. Combine only after ablation. | Check saturation, active gain gradients, projected output error, learned channel drift and native acceptance. If necessary test a leaky clamp gradient or higher gain/clip LR separately. Keep binary weights and A4/A8. |
| WSP | Recalibrate on representative TRAIN lengths. Match packed rounding, activation precision and spike residuals. Start with frozen WSP, then jointly train the binary FFN with fixed attention codes and trainable group scales, offsets and spike corrections. | Try refreshing codes in sensitive matrices, then train FC from raw taps if justified. First hold FC identical across arms, or re-fuse each capture against the frozen WSP FC. Compare against ordinary W1_M and the prior polish. |
| WSP size | First share the target tokenizer by hash. Six identical fields account for 10.93 MB of the 130.71 MB file. Verify overrides, mask, full vocabulary and wrong-target rejection. Then try six taps before four, fitting discarded signal into retained taps. | Repack and measure handoff. Probe Q layer by layer, then selected K. Protect sensitive V/O. New layouts and changed spike indices require a versioned header, loader, pack/unpack and CUDA dispatch. Re-select spikes on TRAIN only. Try one-bit retained FC or fewer heads only if justified. |

For the WSP polish control, reproduce the frozen-FFN derivative first. Then test
the clipped straight-through derivative alone before comparing hidden-state MSE
against three-position cross-entropy. Keep FC, calibration and codes fixed.
Use the winning binary model's activations on the same TRAIN IDs for WSP
recalibration. Log update norms separately for the 2.54 million active WSP
scalars. Keep stock-activation calibration as the comparison.
Refresh codes only with a timed batched fit, given the earlier iterative
quantizer slowdown. For shared-tokenizer packaging, measure standalone and
paired bytes, load time and memory separately. The 90 MiB head still lives on
device and the new binding header still costs bytes.

Keep the next tier in reserve. A trust-gradient ablation without rotation and a
brief dense or soft-to-hard warm start need the same hard-phase budget and a
separate total-time comparison. Slot-specific clipping needs native support.
A 98,304-row derived head is a multilingual challenger.
Test a 2,048-token sliding window against 4,096 with the final layer still global
only if long-context profiling justifies it. A second target is a
transfer test until there is evidence to mix it into training. Consider five
layers or FFN width 6,144 only after measuring round economics. Four layers,
width 4,096, aggressive head removal and residual multi-plane redesigns are
separate runtime projects. See [the prior evidence](../results/qat-readiness/result.md#feature-evidence)
for the tests to leave retired.

### 3. Work on speed in parallel with the controlled comparisons

- **Training.** First qualify bounded sign backward, deferred checks and an integer
  tensor-core forward while keeping the reference surrogate. Validate bounds after
  restore and hardening. Check all gradients, Adam state, losses, checkpoints and
  nonfinite rejection with nonzero LR on CUDA. Batch calibration on device and
  cache a verified initializer keyed by the complete inputs, settings and source.
  If loader wait matters, test a 2–4 GiB byte-bounded cache without changing
  order. Treat changed matrix shapes, arithmetic, precision, batch size, anchor
  ordering and reduced softmax support as new recipes.
- **Memory.** Test recomputing signs from unchanged masters at 3 GiB and about
  116 windows, then again with fixed-code joint WSP. Verify tensor versions.
  Log the allocator configuration. The synthetic probe used
  `PYTORCH_ALLOC_CONF=expandable_segments:True` and reserved 14.52 GiB.
  Qualify the longest actual anchor plus 16K, export and restart first.
  If short on memory, split the same logical updates at 2.5 GiB and reprice.
  Below that, check the minimum single-window cost explicitly. At 2 GiB,
  711 historical anchors exceed even that modeled limit. The code always
  returns at least one. Require demonstrated headroom or rematerialization.
  If 2.5 GiB is needed routinely, test a new manifest chosen up front using
  each chunk's own maximum anchor. The [CPU simulation](../results/qat-readiness/result.md#which-speedups-survived-testing)
  needs 7,609 calls at 5,861 steps. Treat the new grouping as a new recipe.
  If long contexts dominate, try an explicit block mask or combine shared
  context and private slot attention using their log-sum-exp normalizers.
  Verify which backend actually ran in `Layer.group`. Check slot isolation, window/global masks,
  absolute positions, codes and gradients. Requalify any arithmetic change.
- **Head.** If worth the measured head time, use each anchor's causal history
  and fixed rows. Route missing positives to full-vocabulary loss with the same
  denominator. Count unavailable IDs, fallback labels and compact/full GEMMs by
  language. No future IDs. Give up if full-pass time or rare-token quality loses.
- **Data production.** Measure generated and eligible labels per wall second.
  Compare 16/32 writer slots and 512/1,024 logical batches on the same slice.
  Avoid repeated full-bank parsing and sorting in the writer. Keep hard labels
  by default. Trial the checked CPU reduction, then on-device
  top-1 plus all-finite validation. Stream verified F16 chunks into fixed FC
  fusion. Keep raw taps for any FC experiment and retain authenticated streams
  for regeneration. Rotate shards within disk limits under the storage policy.
- **Evaluation.** Reuse fully qualified, authenticated, policy-identical controls
  only on exploratory DEV. Recheck drift and spot-rerun controls. Use fresh,
  interleaved runs in both orders for speed and final decisions.
- **Target and prefill.** Profile one- versus four-column verification. Compare
  [three upstream candidates](../results/qat-readiness/result.md#vocabulary-and-serving)
  individually across all applicable arms, including target-only. Keep `-bs`
  off for greedy. Compare GPU top-1 with compact readback against up to 3.79 MiB
  of logits per four rows. Preserve ties and fall back on penalties, constraints,
  biases or requested logprobs. Qualify sampling separately. Time the synchronous
  feature getter. Test `--ctx-checkpoints 0` only on uncached one-shot prefill.
- **Draft kernels.** Fix the cross-lane WSP unpack hazard before changing
  dispatch. First compare Q/O expansion above eight positions to v14's cutoff
  of 16. Sweep K/V and FC separately. Half expansion changes arithmetic.
  Check draft errors and overlap, exact greedy target outputs and stops,
  sampled validity and actual HTTP. Keep the exact 12-position tile as a
  fallback. Only specialize 5–7 positions if traces justify it. Compare an
  N=16 integer tensor-core FFN kernel in `w1a1.cu` against the repeated
  eight-position path at 16 and 32 positions with dispatch and traffic counters.
- **Concurrency.** Correct silent overflow, batched touch order and cross-request
  eviction interference before scaling out. Qualify derived rows and smaller
  row capacity with explicit overflow fallback. Measure B1 through B8, crossing
  the current WSP cutoff at B5. Repeat fixed B4 waves with consistency 32 on the
  same target, plus default dispatch separately. Record prompt and response
  hashes, time to first token, inter-token gaps, queue delay and wave throughput.
  Test recurrent replay with rollback and slot-isolation checks. At B6+ compare
  occupancy and length routing at admission to a true target-only server.
  Keep the chosen mode fixed within a wave. Credit shared gains to every arm.

### 4. Decide what survives

Predeclare one comparator and primary metric per family. Use paired, source-group
resampling with seeds and repeated requests kept together, plus independent
training seeds 8101 and 8102. Report each seed. Keep model choice blind to the
final public gate.

1. Use one seed and Level 1 to reject clear failures. Keep the 60 requests,
   120 + 20 + 20 diagnostic windows and 120-second total training-pause limit.
   Run the end-of-fit multi-slice triage separately from that pause.
   Use an independent, matched short/long pilot to estimate paired variance.
   A short-screen tie can still merit replication after a large distribution
   change, or if a slower-learning feature is gaining ground.
2. Reserve independent general DEV groups for finalists, separate from triage.
   Pair a 128-token cap with a fixed 512 or 1,024 per scenario. Make the longer
   cap primary. Plan roughly **240 groups for one comparison or 320 for three**
   given [historical variance](../results/qat-readiness/result.md#evaluation).
   A 144-group pool is a useful diagnostic but underpowered for a one-point
   effect. Fix the final count from pilot variance and family size before
   scoring either seed. For each shared group draw compute the mean of the
   two per-seed effects. Use the family-adjusted interval on that mean, show
   each seed and require agreement in direction. Use at least 10,000 draws
   for more than four comparisons. This interval conditions on the two fits.
3. Require Level 2 for a development decision. Run the four routine cohorts
   including broader120, 12 thinking requests, 12 sampled requests with two
   seeds and 12 coding tasks. Escalate to Level 3 on a clear slice regression
   versus Baseline or the prior leader, or speed direction at odds with
   broader120. Missing coverage, invalid outputs or task-completion losses
   block clearance. Saved timing cannot qualify speed.

I propose these filters for deciding which screens merit replication. They can
change with the deployment priorities.

- **Quality.** Aim for at least +1 acceptance point on general DEV, same direction
  in both training seeds and an adjusted interval above zero. Check for losses
  greater than one point on high-priority slices. A sparse or inconclusive slice
  needs more coverage. Inspect emitted tokens per round, task completion and HTTP.
- **Speed.** For engineering changes require unchanged semantics and repeated
  wall gains beyond drift. Treat changed arithmetic as a quality comparison too.
  Prefer at least 5% less stage time or 2% more request throughput before carrying
  complex code. Small correctness fixes stand independently.
- **Size.** Look for at least 5 MB less disk or a material measured memory gain
  with at most 0.5 point general loss and 2% HTTP regression relative to the same
  compact control. Track startup and residency. Keep non-dominated alternatives
  separate until the deployment priority is decided.

Only combine winners after isolated comparisons. Repeat the integrated candidate
against the unchanged recipe on a larger fresh bank with a leave-one-out check for
each costly change. Require an interrupted and resumed 16K train → export → native
serve trial with every surviving feature active, compared with an uninterrupted
run. Reprice the full bank from measured useful labels/s, storage and validation
overhead. Follow [the existing evaluation levels and public gate](../docs/evaluation.md#comparisons)
for qualification. A speed claim needs Level 3 and fresh confirmation.
The [public gate](../docs/evaluation.md#public-release-gate) remains separate.
