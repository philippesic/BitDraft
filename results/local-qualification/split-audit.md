# Split audit for the 1.3 decision

December 27, 2026. Local CPU audit. **Hold back 26 of the 1,000 fresh TRAIN
prompts and 24 of the 320 reserved general DEV groups.** The original files
are unchanged. These are conservative exclusions. A matching source group,
shared function or text fragment alone cannot demonstrate prior model exposure.

| Role | Reviewed | Quarantine | Passed these checks |
| --- | ---: | ---: | ---: |
| Fresh TRAIN | 1,000 | 26 | 974 |
| New agentic DEV | 60 | 0 | 60 |
| Reserved general DEV | 320 | 24 | 296 |

Keep DEV out of all training, calibration and ranking. Keep all 320 general
groups reserved. The 296 remaining groups fall short of the proposed 320-group
design for three comparisons. The two agentic lengths reuse the same 60
repositories. The audit did not read reserved scores, select a mix, assign
calibration, choose benchmarks or generate responses.

## Why the earlier checks missed these links

The [first audit](../binary-rehearsal/result.md#independent-screening-roster)
checked historical split assignments over the source prefixes used for
selection. This pass ran the November adapters from `e8c53fbd` on **all
15 available source files**, yielding 943,737 candidate rows including
repeated trajectories. These are the files pinned for the December screen.
The original November input set, file order, limits and full selections
are unavailable. An old bucket below 30 out of 1,000 establishes the DEV
side of the split under seed 9301. Quotas, filtering and ranking still apply.

- **Reserved general DEV.** All ten original flags reproduced by ID and
  group with the old adapters. Their buckets range from 6 to 25. None
  appeared in the available 2,638 earlier TRAIN IDs or recovered DEV
  exclusions. Their earlier use remains unknown. Another four have identical
  messages under a different DEV-side ID, eight more have shingle matches
  and one more resembles fresh TRAIN. One additional Orca-Math ID,
  `orca-math-0b7a94f0cc2ce3a9b5635d9d`, occurs in the November
  `gen-speed/d-c32-512` writer shard. That proves generation. We found no
  evidence that this ID reached Adam or the WSP ranking.
- **Fresh TRAIN.** Twelve exact message aliases (11 Nemotron code, one
  WildChat), six additional near copies and four shared tool functions
  link to possible historical DEV. One more ToolACE function occurs in
  the earlier 987-record WSP ranking input. Two near copies match F057
  directly, one each in TRAIN and reserved DEV. Another SWE issue matches
  three unselected issues in F057 repository families.
- **Order matters.** All 16 exact message aliases occur later than the
  corresponding current row in the same file. The old selector discarded
  later duplicate text once an earlier row entered its pool. This reduces
  the chance of a DEV collision. Missing selection receipts prevent
  establishing that the earlier row entered that pool. The conservative
  list retains both sides of each flag.
- **Earlier controls.** Recovered 25 writer shards and the WSP lists for
  ranking (987), fused calibration (92) and raw calibration (62). Five F057
  DEV rows link by ID, repository or function to WSP ranking material.
  No F057 DEV link to the two WSP calibration lists surfaced. The F057
  calibration retains one old DEV-side flag. The pilot has nine flags and
  the mixed pilot also has nine. These counts include family and near
  matches. Keep all old controls for historical analysis only.

## Checks and limits

Recovered and re-rendered all 1,060 fresh prompts from 36,200 adapter
outputs with the pinned Q4_K_M CPU tokenizer. Verified all 125 planned
eight-record shard bindings, role separation, 103,726 protected identities,
1,450 supplemental identities and both agentic workloads. The original
writer plan includes quarantined rows. Rebuild and bind the approved
roster separately before any run.

The [NVFP4 roster](nvfp4.md) passed the same ID and shard binding checks.
The 26 exclusions touch 25 of the 125 shards and include 15 code prompts,
five tool prompts, three writing prompts, two documents and one agentic
prompt. Applying the expanded exclusions to a temporary copy rejected
the full roster and admitted exactly 974 TRAIN rows after filtering. All
60 agentic DEV records were protected. No writer configuration was replaced.

No fresh internal duplicate or protected text hit surfaced against 8,739
indexed texts, the retained SWE tasks or all 3,952 SPEED-Bench rows. The
scan used NFKC, case folding and word/punctuation tokens. It required 12
shared 13-grams at 35% containment of the smaller set, or 12 shared 5-grams
at 65%. Shorter texts of 8–23 tokens used four shared 5-grams at 80%.
The wider pass compared non-SWE fresh and reserved prompts to available
November DEV candidates and recovered TRAIN text. SWE checks included
all 6,306 issue identities across 67,074 trajectories, comparing fresh issue
bodies against the protected repository families. Repeated templates can
flag unrelated tasks. The old 600-row DEV roster still lacks 479 exact
records. Opaque heldout protections, missing confirmations, unknown forks
and lost release rosters limit any stronger independence claim.

On the retained Q4_K_M data, all 34 writer receipts, 272 replay records,
60 diagnostic captures and 2,988 raw and fused feature files passed.
The feature checks covered 34,623,544,320 bytes by digest, shape and
finiteness. An independent chain reconstruction agreed at minimum lengths
1, 3 and 15, including the final next-token prediction. Greedy replay had
zero differences in 85,033 generated tokens. Sampled replay differed on
4,184 of 34,968 tokens and two EOS decisions. All 256 fixed calibration
anchors and 937 diagnostic anchors were valid in their separate pools.
The new bank has no replay shards yet.

Regression cases exposed incomplete exclusion propagation through direct
capture, mixtures and shortlist ranking, duplicate tokenized prompts, a
missing first-span offset check, direct supervision that crossed a
disagreement and a receipt that could lose its content pin. The maintained
paths now reject these cases or truncate the chain. Rechecking the retained
replay and corpus summaries gave byte-identical results.

## Artifact disposition

Keep `artifacts/split-audit-1227/` through Philip's next screening decision.
`eligibility.json` (SHA-256 prefix `7e43e2e5`) binds each role's eligible
IDs and quarantine reasons to the original manifests. `train-exclusions.json`
(`dc75941f`) contains 105,092 identities for TRAIN exclusion, including all
F057 rows and new DEV. `historical-flags.json` retains the ten original
flags and the other historical controls. The scripts, digests, receipt
links, scan results, failed controls and check logs are local. Preserve
`data-followup-1227/`, `broad-1227/`, `overnight-1226/` and the historical
inputs referenced by the audit. No inputs were replaced or retired.
