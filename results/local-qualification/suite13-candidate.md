# NVFP4 candidate v2 preparation and measurement protocol

December 28, 2026. **Quarantined.** The [candidate manifest](../../bitdraft/eval/suite13-candidate.json)
extends the [original roster](../../bitdraft/eval/suite13-roster.json)
by 86 public source groups. It pins the historical roster and input hashes,
the isolation snapshot, the additional source and the private preparation
files. Keep the [342-case measurements](suite13.md) historical. The
428-case design has no measured precision, throughput or release verdict.

| Public workload | Original | Added | Candidate | Separate reference |
| --- | ---: | ---: | ---: | ---: |
| General | 110 | 0 | 110 | 176 |
| Thinking | 24 | 0 | 24 | 40 |
| Sampled | 66 | 0 | 66 | 132 |
| Follow-up | 16 | 32 | 48 | 32 |
| Long context | 24 | 24 | 48 | 48 |
| OpenHands | 30 | 30 | 60 | 60 |
| Native tools | 72 | 0 | 72 | 144 |
| Total | 342 | 86 | 428 | 632 |

The 32 concurrent requests and 52 DEV sources remain separate. No case
from either panel or the reference moved. The original 1,058 records are
held fixed, including caps, sampling seeds, target histories and cut points.
The [builder](../../bitdraft/eval/suite13_candidate.py) checks the entire
roster before extending it. It checks IDs, source groups, message and token
digests, normalized and near-duplicate text, retained bank and review
identities and repository aliases. The existing agentic rule uses repository
separation because the histories share OpenHands scaffolding. No response
scores, speeds or acceptance counts entered selection.

## Sources and limits

- Of the 880 SPEED qualitative rows, just 24 unused IDs had two or more
  turns before checking topic continuity. None were coding or extraction.
  The 32 new conversations come from AllenAI's [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M/tree/c827c6df8fcf008219ffaffa4d1dd77491099367/data)
  shard 0, separate from the local training source shards 2 and 11.
  The manifest pins the exact file. The builder lists the reviewed
  zero-based indices and preserves the conversation IDs. Use only the
  first two user turns of unflagged English conversations. They request
  revisions, added constraints, structured transformations, explanations
  or new evidence in context. No original assistant answer enters the
  prompt. One proposed pair failed the protected first-turn token check
  before the roster was fixed. The additions comprise eight writing and
  six each of code, extraction/formatting, reasoning and science/math.
  This changes the source mix. Report SPEED and WildChat separately too.
- Long inputs add four per length and entropy cell in the existing
  SHA-256 order from the frozen 180-case pool. The additions span
  8,207–17,660 native tokens. Seven continue books, five use needle
  retrieval, four each use code completion and sorting, three use math
  and one uses creative writing.
- The first 2,500 eligible cuts from the pinned SWE adapter supply
  30 further repositories at 7,312–21,728 native tokens. Apply the
  split ledger, bank, repository and sensitive-text exclusions before
  filling in seed 1301227 order. Each request replays one turn.

## CPU reproduction

Use a new private destination and the retained artifact tree. Place
`data/train-00000-of-00086.parquet` from the revision above in
`artifacts/suite13-inputs/`. The command verifies its SHA-256. It never
launches a model, sampler or measurement.

```sh
umask 077
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1
.venv/bin/python -m bitdraft suite13 candidate artifacts artifacts/suite13-428
```

Two CPU preparations reproduced all six files byte for byte. The
candidate hash is `05c62fcfcd3d99f8265efddcfc20e4372edba9aa221c5bda9f96510825c75cf6`.
The original preparation from the saved histories and sampler also
reproduced the original tasks. Offline replay of all 5,328 historical
responses reproduced the [original report](suite13.md#artifact-disposition).

- `additions.json` contains 54 rendered long and agentic inputs.
  Including the historical tasks, 396 of 428 public requests have
  final tokens. `history-plan.json` contains 32 first-turn requests
  with greedy seed 8101 and cap 1,024. All **32 intervening NVFP4
  answers are missing**. The second turns are fixed in `workloads.json`.
  Its pending rows bind first-turn tokens and expose the follow-up text
  to isolation. Keep both expanded protection files alongside the
  existing inputs. They contain 7,799 identities and 1,052 text rows.

## V2 execution after clearance

These stages are blocked locally. Each generation or measurement also
requires separate compute authorization. Use fresh private directories.
Keep the original prepared tree and sampler at `ARTIFACTS/suite13`.

1. The active review must cover the pending `workloads.json` and clear
   suite-public. Run `suite13-v2 histories ARTIFACTS PENDING --run H`
   for the 32 target responses. Keep cap stops. H binds the review,
   inputs, request plan, launch, raw session and completion receipt.
2. On CPU, `suite13 candidate ARTIFACTS READY --histories H` repeats
   deterministic preparation, verifies that archived review and session,
   renders the follow-ups at cap 512 and writes `READY/assembled/`.
   Keep all history inputs and audit dependencies available. A bare
   session or historical v1 run cannot supply these answers.
3. Independently audit both pending and assembled workload files together.
   Every v2 measurement and report checks both registrations, current
   stage clearance, the history receipt, regenerated follow-ups, full
   roster and protection. Repeat requires public clearance. Run
   `suite13-v2 STAGE ARTIFACTS READY --run R` for batch, public, repeat,
   reference and then report. Use the same reviewed inventory throughout.
   Keep each arm's 32 batch cases at widths 1, 2, 4 and 8 separate.
   The 44 repeats use one public case per stratum. DEV stays out.
4. `report-v2.json` separates SPEED and WildChat follow-ups and shows
   paired intervals, observed reference gaps and descriptive resampling.
   Omit finite-population estimates wherever a stratum exhausts or
   exceeds its reference. Never top up public from reference. Optional
   `--release MODELS` restricts comparison to public and batch plus
   report. Neither path issues a release verdict or validates sizes.

Synthetic CLI replay exercised every stage and all four arms, including
rejection of changed launches, tasks and protection. On the real tree
all six actions refused missing active clearance before creating a run.
The v1 runner remains separate. Replaying the recorded v1 sessions gave
the identical report SHA-256
`54f91994b2b07e71f6c5294e91f8a26be6cf78dbf83ad6c578e58a755d203500`.

## Isolation remains blocking

The [original isolation plan](isolation.md#reproduce-on-cpu) with the new
`workloads.json` appended under `workloads` audited all 86 imports against
the unchanged snapshot and 1,114 review views. It exited 2. The 27 hard
groups include the three existing historical links on DEV and 24 reserved
long inputs. Each long ID and message digest already occurs in the TRAIN
exclusion ledger as protected SPEED material. No new hard group linked a
writer stream to an addition. The import policy blocks reserved identities
even for an existing gate source. Keep the flags and protection intact.
Resolving that admission issue needs explicit isolation review. A lexical
review alone cannot clear a hard match.

The offline trace joined each of the 24 source IDs to exactly one of the
180 frozen gate-v1 long confirmation tasks and its resolved 8K or 16K
SPEED row. All message bytes, ancestry, tools, thinking flags and
512-token caps agreed with the gate. Each hard hit comprised the ID
and canonical message hash. Both occur in the protection records from
December 26, the follow-up ledger and the 105,092-entry TRAIN exclusion
ledger. The original reconstruction reserved the entire SPEED pool.
The ledger records exclusion from training. It cannot establish actual
training use.

There were zero matching identities or prompt token hashes across
5,120 retained streams, 1,040 prior bank rows, 1,114 review rows and
1,141 DEV rows. Stream prompt hashes were recomputed. This bounds the
claim to retained data. The longest exact contiguous normalized spans
for the three flagged long rows in the pending workload were as follows.

| Row (one-based) | Prior links | Shared passage | Tokens |
| --- | ---: | --- | ---: |
| 22 | 20 streams, 6 bank rows | Table separators | 24–68 |
| 25 | 1 stream | HTTP Accept header | 34 |
| 85 | 1 stream | MDN JavaScript reference URL prefix | 24 |

Current policy rejects every reserved import and forbids clearing an
identity hit by review. Future options require a separately approved
design. A versioned snapshot could register the frozen gate pool as
evaluation tasks and let the candidate reference those exact records.
Alternatively use a new pinned pool of independently sourced long tasks
and rerun deterministic selection and isolation as a new candidate.
Preserve every TRAIN exclusion and screen against all writer records
in either design. No exception or snapshot change was made here.

Three long and all 30 OpenHands additions had lexical hits. No pending
follow-up had a hit. These checks do not cover the missing target answers.
Recheck the completed inputs, obtain independent review and measure
independently before drawing conclusions. The original reference informed
the size estimate. Its 32 follow-ups cannot support a 48-case draw without
replacement. Do not use the old finite-sample analysis to validate v2.

## Artifact disposition

Keep the private candidate in `artifacts/suite13-428/`, the pinned source
and CPU reconstruction evidence under `artifacts/suite13-inputs/`, and
the original inputs and reports intact for Philip's review. The isolation
plan under `probe2/` used the same pinned workload bytes. Its report hash
is `c6dc1704cbfce8856f54c16b2610e9719895f36f4507d74180d82a1463df172d`.
Private trace scripts, row evidence, CLI refusal logs and v1 replay are
under `artifacts/suite13-428-checks/`. The trace SHA-256 is
`69b6acb38def311d7c358c244ce96d63e3940b4c4ede685430cdb09a538bcb91`.
No generation, activation, upload or publication.
