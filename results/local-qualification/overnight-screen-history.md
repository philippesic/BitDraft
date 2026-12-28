# How well did the short DEV screens predict longer ones?

December 28, 2026. Use the 128-token screen to prioritize follow-up.
A strict one-point cutoff at this stage would have dropped five of
twelve opportunities to investigate gains that survived the longer
comparison. These are two readings per positive comparison on shared data.

## Backtest

Replayed the [December binary study](../binary-screen/result.md) on
48 exposed general DEV families and two training seeds. Removed two
duplicate treatments and excluded the corrupted orders. Across 34 paired
comparisons, the 128- and 512-token caps agreed in direction on 29.
All seven comparisons with a 512-token effect of at least half a point
in either direction agreed. Twice as many measurements on the same
prompts and two training seeds do not establish generalization.

We treated each seed in turn as the short screening run. The retrospective
reference was a positive lower bound on the mean of both training seeds'
paired acceptance changes at cap 512. The 95% family bootstrap used
10,000 draws with seed 31701 and a Bonferroni adjustment. Repeating the
original adjustment of 32 with 34 comparisons preserved these counts.

| Short screen acceptance cutoff | Positive reference advanced | Positive reference missed | Other advances | Other stops |
| --- | ---: | ---: | ---: | ---: |
| +0.25 points | 12 | 0 | 19 | 37 |
| +0.50 points | 10 | 2 | 9 | 47 |
| +1.00 point | 7 | 5 | 0 | 56 |

The six positive comparisons each contribute twice. The shorter evaluation
reuses the beginning of the longer answers. Subtracting aggregate counts at
128 from those at 512 as a rough tail diagnostic reduced rank correlation
from 0.864 to 0.734. The two caps can end inside different verification
rounds. These differences do not isolate individual later proposals.
Shared controls, post hoc thresholds and correlated short and long answers
make these estimates optimistic for choosing future candidates.

## Implications

- Trial +0.25 points as a follow-up priority. It also advanced 19 of 56
  readings without a resolved longer-run improvement. Record decisions
  prospectively and retest a sample below the cutoff.
- Confirm using longer served responses, another seed and fresh families.
  Do not eliminate a different architecture on early scores alone. W1_M
  trailed the higher-precision control at all seven interim checkpoints
  on all four DEV workloads in the [1.0 run](../release-retrain/result.md#training-and-selection-screens).
  Training schedules and replay hardware also differed.
- Among three joint WSP rates, steps 32 and 128 favored different settings.
  Steps 531 and 2,126 favored 1e-5. These were offline prefix scores.
  A native comparison remains necessary.

## Artifact disposition

Keep Philip's private scripts, 199 input digests and receipts in
`artifacts/overnight-1228/screen-history/` through the 1.3 screening review.
Neon's full working report is in commit `0a606b8b`. Run
`.venv/bin/python artifacts/overnight-1228/lead/check34.py` with
`OPENBLAS_NUM_THREADS=1` for the 34-comparison sensitivity check.
The rerun with the original adjustment reproduced all non-metadata
sections of the original receipt. Keep the exposed historical source
files intact. No new GPU fits or protected evaluations enter this result.
