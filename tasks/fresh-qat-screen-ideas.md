# Which changes earn a fresh BitDraft QAT run?

## Goal

Choose the 1.3 recipe, drafter and serving settings for Qwen3.5-4B NVFP4.
Keep the FFN binary. Recover general acceptance while protecting tools and
agentic performance. Measure complete-request speed, size and time to train.
Carry fast and compact WSP options separately if neither dominates.

## Authorized

All dates are Pacific. Philip's latest decisions supersede earlier holds.

- **2026-12-29, 00:18 and 00:45.** Use Astra at medium or high effort
  for new work. Continue local foundation qualification through 11 a.m.
  Complete the data screen, longer outputs, identical-model timing,
  runtime isolation, trainer numerics, local recovery, exposure and
  benchmark audits. Keep optimizations private until Philip's review.
- **2026-12-28, 12:21 and 12:30.** Investigate active batching and
  selective cache reuse. Run the data, pipeline and recipe screens.
  Validate safe local and portable execution. Defer architecture and
  quantization work. Earlier overnight optimization and draft verification
  probes remain private, including the seven changes through `398a40c6`.
- **2026-12-28, 13:41 and 14:22.** Both resets were manual after losing
  remote access. Philip approved the spare Lexar image and then resumed
  work after BIOS changes, deferring extended testing. [Both DIMMs report
  6000 MT/s](../results/local-qualification/host-diagnosis.md#december-28-restart).
  The outage and earlier corruption remain unexplained. Stop on recurrence.
- **2026-12-28, 17:01 and 21:05.** Approved space recovery freed
  191.3 GiB and then 46.1 GiB, including superseded Dec 26–27 raw layers,
  rebuildable caches and four older model downloads. Keep every new
  raw layer, token stream, fused bank, export, log and checkpoint.
  Maintain 30 GiB free above the 2% root reserve. No repartitioning.
- **2026-12-28.** Five release arms comprise target alone, stock DFlash,
  BitDraft, a trained higher-precision control and a separately trained
  one-bit competitor. Formats are open. Preserve frozen gate membership.
  Exact gate links require independent review. Clear licenses, attribution,
  privacy, secrets and redistribution before publishing anything.
- **2026-12-27.** Use the [pinned NVFP4 target](../results/local-qualification/nvfp4.md)
  for teaching, replay, calibration, selection and primary measurements.
  Keep built-in MTP off. Preserve Q4_K_M for secondary transfer and the
  v1 gate unchanged. Expand the [342-case benchmark to 428](../results/local-qualification/suite13-candidate.md)
  with 48 follow-ups, 48 long inputs and 60 agentic tasks. Preserve
  the independent reference and separate 32-prompt concurrency panel.
- **2026-12-27.** Philip provisionally accepted staged screening and
  around 14 local GPU-hours for data, flexible if justified. Favor genuine
  human turns and open sources. Select about 100K unique families from
  200K candidates in nested subsets with one supervised turn per family.
  Reserve calibration and freeze TRAIN-only ranking. Check source supply.
  The feature list remains open. Defer specialist packs. Keep DFlash 2
  and specialist evaluation in scope. The first broad pass closed Dec 27.

Provisional prompt percentages are code 20, conversation 15, reasoning 15,
agentic 12, documents 10, multilingual 8, writing 8, tools 8 and structured 4.
Aim for 55% single turn, 30% human follow-ups including 10% longer exchanges,
10% agent histories and 5% multi-step tools. Target 5–10% at 8K+ input.
The tentative domain-weighted thinking share of 42% needs review.

Keep the 5080 serialized with jobwatch. No production generation or QAT,
cloud use, uploads, publication, new cleanup or shared infrastructure changes.
Keep heldout24 and aliases out of training, calibration and selection.
Keep confirmation, public gates and reserve cases out of selection.

## Done when

Philip selects additional pre-QAT trials or retires the proposal. Production
requires independent comparisons, a complete rehearsal and a separate go.

## State

2026-12-29, 04:10. The [20 training fits](../results/local-qualification/fit-health.md)
and all 11,326 short requests verified. Keep [min3](../results/local-qualification/recipe-admission.md),
[mixed teaching](../results/local-qualification/core-data.md) and
[natural weighting](../results/local-qualification/prompt-weighting.md) as controls.
[Thinking exposure](../results/local-qualification/training-exposure.md)
rose much faster than prompt share. History changes include [format](../results/local-qualification/swe-format.md).
The [longer runs](../results/local-qualification/long-greedy.md) verified
3,328 requests including the amended pilot and another 162 for
[human follow-ups](../results/local-qualification/human-followups.md).
Keep caps for a full-exposure retest and 60% thinking out of default selection.

Next measure identical-launch variation. Confirm the runtime, trainer
numerics, allocator warnings and local recovery, then use spare capacity
for the separate sampled checks. Reserve the final 45 minutes for review.
Two staged fixes protect source identities and checkpoint publication.
Recheck the actual inventory and recovery after the pinned runs.

**Data boundary.** Use only [v4](../results/local-qualification/isolation.md#december-28-generated-answers)
with clearance `7e450230f298`, 2,321 answer streams including 32 calibration
views, six fit banks and 184 approved DEV families. Preserve 243 confirmation
cases, the 256-window calibration digest and the 65,536 fixed IDs. Use
[verified replay](../results/local-qualification/overnight-writer.md#training-data-replay).
Older writer manifests and unrevised banks are ineligible. Five historical
suite groups remain unresolved. Separately keep all 15 affected DEV cases,
the 52-case suite DEV panel and the original F053 bank outside comparisons.
Keep the 320 general groups reserved, including 24 still quarantined.
The 60 diagnostic, 60 triage and 72 extra specialist families are seen.

**Release boundary.** [Candidate v2](../results/local-qualification/overnight-isolation.md)
is inactive. Preserve its 24 exact public gate links and resolve lexical
review, 32 histories and [rights](../results/local-qualification/overnight-rights.md)
before activation. Re-audit both directions against actual TRAIN, generated
answers, calibration, WSP, shortlists and historical exposures. Repeat on
the final release files. Keep sensitive examples private.

**Retention.** Preserve `artifacts/foundation-1228/`, `batch-1228/`,
`overnight-1228/`, `broad-1227/`, `overnight-1226/` and `review-1226/`
through Philip's decision. Keep historical Q4 and NVFP4 inputs. The
[100K fused bank](../results/local-qualification/training-capacity.md)
exceeds local disk capacity. Price durable storage and measure I/O beyond
the page cache before committing to training.

## Next

1. Review the training mix and controls with Philip. Distinguish prompt
   share, optimized labels, completed reasoning and final-answer exposure.
   Establish production rights and human-turn supply. Qualify a faster
   writer against the B1 control on long outputs and seeded sampling.
   The November 32-slot generator used different exactness settings.
2. For further [binary recipe work](../results/binary-screen/result.md)
   match exposure and elapsed time. Test rates around and below 0.5×,
   a low-rate full15 control, 58 vs 116 windows and agentic coalescing.
   Protect the 32 separate calibration records. Recheck the selected recipe
   against four-bit, remove expensive changes individually and repeat the
   16K restart. Keep original fused features for exact resume.
3. Settle the feature shortlist. Test losses before channel gains and WSP.
   Compare representative frozen, joint and polish WSP against ordinary
   W1_M at fixed FC before trying refusion. Check native round cost,
   export and residency. [DFlash 2](../results/local-qualification/overnight-depth.md)
   trailed stock on 48 longer cases. Compare direct IQ1_S and Q1_0 before
   selecting [control formats](../results/local-qualification/overnight-controls.md).
4. Use paired family estimates with seeds kept together. Lock early
   calls before longer tests and revisit borderline losses. Use learning
   curves for architecture changes. Keep adjustments for multiple tests,
   separate thinking, sampled, agentic and long inputs, and require fresh
   launches for timing. Reserve unseen families for confirmation.
5. Requalify the [fixed stock sampler](../results/local-qualification/stock-sampling.md)
   and all arms together. Keep B1 primary, consistency 32, cache RAM zero
   and verification blocks within 32 positions. Check B2 depth two and
   matched target-only routing at B4/B8 on the intended serving runtime.

The full original trial designs, unapproved 25–40 GPU-hour proposal and
superseded handoffs are preserved at `ca8a46b2:tasks/fresh-qat-screen-ideas.md`.
Use the [findings index](../FINDINGS.md) for measured outcomes.
