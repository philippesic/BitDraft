# NVFP4 TRAIN bank for review

2026-12-27. Philip provisionally authorized dataset repair and verification.
**All 26 quarantined TRAIN rows have replacements.** The resulting 1,000
families comprise 968 fit and 32 calibration families. This is a screening
fixture. Production size, mix, validation workloads and certification remain
open. No fresh responses, GPU run, model comparison or inspection of reserved
outcomes. The [split audit](split-audit.md) and [target checks](nvfp4.md)
remain the starting evidence.

## Population and controls

All 974 retained rows reproduced from the pinned source adapters and native
NVFP4 CPU vocabulary. Every replacement matches the old row's category,
thinking mode and sampler. Of the 26, 23 kept the same source. One Nemotron
code row moved to OSS Instruct, one chat document to PG-19 and one chat
writing request to OpenAssistant. The agent replacement is an opening issue.
The repaired control retains the historical quotas, 272 sampled prompts,
74 thinking prompts and the 888 native, 58 JSON and 54 Markdown conventions.

| Domain | Families | Input tokens |
| --- | ---: | ---: |
| Code | 180 | 59,383 |
| Conversation | 175 | 18,597 |
| Reasoning | 150 | 24,149 |
| Agentic | 100 | 835,885 |
| Documents | 100 | 487,874 |
| Multilingual | 100 | 5,753 |
| Writing | 95 | 5,302 |
| Tools | 80 | 55,057 |
| Structured | 20 | 110,587 |

Of 1,602,587 input tokens, 82.6% are agentic or documents. Input lengths
below 128, 128–511, 512–2,047, 2,048–8,191 and 8,192+ number 433, 238,
135, 134 and 60. The longest is 15,992. Answer caps sum to 634,368.
Only 61 rows have prior assistant turns, all agentic. No production target
for a history share or bank size follows from these counts.

| Fixture | Draw 1 | Draw 2 | Contrast |
| --- | ---: | ---: | --- |
| Clean control | 32 | 26 | Existing agent histories |
| Human follow-up | 54 | 60 | Replace 22 and 34 OASST roots with a reviewed branch |
| Issue only | 0 | 0 | Cut the same 32 and 26 SWE tasks before the first assistant |

Counts show prompts with assistant history in each disjoint 484-family
draw. The variants are paired alternatives. Never concatenate them with
their parents. The 56 human branches retain a rank-zero human reply and
its actual next user turn. The tree, all three TRAIN message IDs, parents,
review results, PII labels, deletion and synthetic flags must agree.
WildChat retains only the first user turn on unflagged rows. No imported
assistant response or dependent follow-up is spliced into a regenerated
exchange. The human contrast changes the request and context together.
The SWE contrast also changes task stage. Neither isolates context length.

## Verification and limits

- Preserved the 105,092 exclusions including all F057 rows, new DEV, the
  entire reserved general roster, heldout aliases, gate and confirmation
  protection. Fit and swap banks block 105,442 identities including
  calibration. Calibration blocks 117,112 including both fit variants.
- Compared 667 proposed inputs with each other, original and archived
  source views, historical DEV candidates and retained writer records.
  Replayed the two digest-pinned November adapter files for the 876,663
  non-SWE candidates. Checked all 67,074 trajectories for 6,306 distinct
  issues, 8,739 protected texts and 3,952 SPEED-Bench rows. Used the
  [audit's shingle thresholds](split-audit.md#checks-and-limits), exact
  aliases, repository and function families, both split seeds and native
  prompt hashes. Blocked 98 prospective IDs across the two scans.
  A preliminary pass flagged all 14 proposed later SWE turns against
  prior material, including tool output. Kept those proposals out and
  used issue openings. Repeated scaffolding can create false positives.
- The two full builds reproduced the screening manifests, protection,
  bank bytes and plans exactly. All 1,114 prompt views passed native CPU
  rendering. The original exclusion set failed writer admission before
  launch. The current control reached the deliberately oversized slice
  check. No prior bindings were overwritten. Missing historical receipts,
  opaque aliases and unknown repository forks still limit independence.
- On the archived 192-row Q4_K_M TRAIN pilot, 91 answers hit their cap.
  The CPU exposure audit reproduced 66,600 distinct four-slot positions
  at minimum 15 and 84,819 at minimum three. Sampled labels rose from
  25,335 of 196,086 to 65,112 of 240,723. With up to 58 windows per
  logical update, capped answers supply 1,047 of 1,468 planned min3 steps
  and 531.16 of 735 summed cosine multipliers. This is historical accounting.
  Fresh usable positions, realized caps, replay agreement and weights are
  unknown until generation and replay.
- CPU seam tests cover positive and corrupted writer, replay, ranking,
  calibration and anchor selection. A five-record staging check used real
  prompt views with synthetic token continuations and zero feature fixtures.
  All three plans gave 30 windows and two updates, yet 46, 39 and 41
  distinct scored positions. The tiny CPU model separately ran one update
  with disjoint calibration. Neither test qualifies native replay or a fit.

## Reproduction

From the checkout with the project Python on PATH, run on CPU. Use a fresh
directory for a rebuild. The dated source receipts use original absolute
paths on this host. Preserve the source files and both legacy adapter blobs.

```sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A=/home/philip/BitDraft/artifacts
D=$A/dataset-review-1227
B=$D/review
H=36adacfd7cae1366c26c47be8846291fe3a623beb6a043de312d5cba77a3a97e
python -m experiments.dataset_screen verify "$A" "$B" "$H"
R=$(mktemp -d "$D/rebuild-XXXXXX")
python -m experiments.dataset_screen prepare "$A" "$R/scan"
python -m experiments.dataset_screen legacy "$A" "$R/scan"
python -m experiments.dataset_screen boundaries "$A" "$R/scan"
python -m experiments.dataset_screen build "$A" "$R/scan" "$R/bank"
python -m experiments.dataset_screen verify "$A" "$R/bank" "$H"
python -m experiments.dataset_exposure historical "$A" "$R/exposure.json"
```

## Qualification after separate approval

1. Freeze this manifest and the parent evaluation plan before generation.
   Resolve host stability and recheck runtime, teacher and independent model
   hashes. Use preflight, jobwatch, B1 and the existing restart protocol.
   Restore normal GPU visibility for queued commands. Stop on storage,
   memory, budget or provenance failures. Rehearse sampled and longest
   inputs and exact restart before scaling.
2. Set S to a new staging directory. For each T in control, calibration
   and swaps, queue `python -m bitdraft write-bank "$B/$T/writer.json" "$S/$T/writer"`.
   The three plans bind 121, 4 and 15 shards. Run
   `python -m experiments.dataset_exposure replay-specs "$A" "$S" "$B" "$H"`
   on CPU. For each three-digit index I in each T's specs directory, queue
   `python -m bitdraft replay-tokens "$S/$T/specs/$I.json" "$S/$T/raw/$I"`
   then `python -m bitdraft fuse "$S/$T/raw/$I/corpus.json" "$A/models/dflash-4b-q4km.gguf" "$S/$T/fused/$I"`.
   Keep writer receipts, original fused bytes and restart inputs. Stop on
   greedy token or EOS disagreement. Count sampled disagreements separately.
3. On CPU run `python -m experiments.dataset_exposure match "$A" "$S" "$B" "$H"`.
   It requires complete, pinned, finite fused records, a common FC and
   eight eligible calibration anchors per row. Reject an empty member
   of any fit triple. Sample min3 anchors without replacement down to the
   smallest eligible count per family. Compare the same ordered logical
   groups, three scored slots per window, step count and cosine curve in
   each draw and seed. Audit distinct positions and per-stratum weights.
   Keep the 32 × 8 calibration selection, seed 8100 and initializer fixed.
   A difference in calibration or logical exposure invalidates the trial.
4. After inspecting the generated plans, queue `python -m bitdraft train CONFIG`
   for each selected `matched/*-train.json`. Cross draws 1 and 2 with seeds
   8101 and 8102. Pair human minus control and control minus issue within
   each cell. Use the identical serving head and fixed TRAIN-only ranking.
   Report each cell and cost. Short triage may stop a clear failure.
   Require independent validation using the predeclared parent protocol,
   paired source-group intervals and adjustment for both contrasts.
   Missing coverage, seed or draw reversals, or insufficient precision
   are inconclusive. Task failures or regressions beyond the agreed limits
   block promotion. Freeze the chosen recipe before separate sealed
   confirmation. Never tune from confirmation or public gate outcomes.

## Artifact disposition

Philip owns the private `artifacts/dataset-review-1227/` evidence. Keep
`review/` (manifest `36adacfd`), `v2/` candidate inputs and conflict receipts,
the rejected first-pass evidence, repeat builds, CPU checks and logs through
review. Preserve the original [split audit](split-audit.md), [NVFP4 inputs](nvfp4.md)
and linked source snapshots. No data uploaded or retired.
