# Glimmer prompt qualification

2026-12-31 Pacific. CPU only. [Replay instructions](../../docs/glimmer.md#prompt-qualification).
The qualifying input is the reconstructed 500K candidate pool, SHA-256
`df160b4a5eed689e20027448f20a166b80ff8b58cd4eb2a60e3caa28cd466b4f`.

## Evidence

All 500,000 candidate rows and 64 old calibration records matched adapter
replay from the 114 pinned shards in the reconstructed spec. The original
118-file restoration included companions and an unused shard. We replayed
canonical key ordering before rendering tool conventions. The initial replay
without that step failed on JSON and Markdown tools. No data was edited.

Tokenizing the entire pool found 216 render or round-trip failures and 490
inputs over 16,384 tokens. The eligible length budget preserves the full
answer allowance up to 18,432 total tokens. The 32K memory limit on a 16 GB
GPU does not determine the training distribution.

The first overlap screen withheld 143,003 candidates. The second review
retains the pinned ledger and rechecks three specific causes of false matches.
Each row keeps its original content.

- For 23,906 synthetic terminal histories, the original flags pointed exclusively
  to the six terminal calibration records. Require the exact protocol prefix,
  alternating turns and a single task and state boundary. Compare the isolated
  task and issue text against the protected index and block identical histories.
  Full-history similarities to the same calibration protocol can remain.
- For 16,474 structured prompts, detach only the source adapter's exact
  instruction and compare the underlying document. Unknown formats stay out.
- For 6,380 tool histories, separate the call type field from its payload.
  Match names, argument values, outputs, schemas and complete serialized
  calls. Topic voting on serialized call envelopes can match JSON field names.
  Keep exact, template, passage and near-match checks there.

The resulting 403,757 rows include 356,997 originally unflagged records.
This count precedes token limits, within-bank checks and selection. The other
96,243 remain excluded. Loss of private evaluation references precludes
historical clearance. Keep heldout24, its aliases, GSM8K, MBPP, Dolly and
all previous blocked sources out. No equivalence to lost historical panels
or protection against every paraphrase or mirror is claimed.

## Selection

Reserve 64 new TRAIN calibration rows before fitting. Bind each side's
exclusions to the other. Preserve the previous 64 solely as exclusions.
Allow repeated tool functions within fitting while excluding repeated bundles
and task families. Check normalized task duplicates and shared 24-word spans.
A first build missed cross-split code-token matches. Rebuild with the
calibration passage index active during selection, then check it again on
the completed files. All agentic prompts are synthetic terminal tasks.
Repository-level software issue trajectories remain quarantined.

Within domain, thinking and sampling cells, order by source, subtype,
convention, tool history, turn depth and prompt length. Take evenly spaced
ranks recursively from 100K to 10K, 3K and 1K. Shuffle each addition
deterministically. The smaller sets are exact byte prefixes of TRAIN.
Use 3K for architecture screens and keep external quality evaluation separate.

The prompt gate requires exact domain counts, output-cap shares and mode
quotas. Allow at most two percentage points of drift per input-token domain,
source, history indicator or length bin, and 3% relative mean-length drift.
Output caps only bound supervision. Actual target answers, label masks,
sampled training windows and gradients have not been measured here.

## Frozen inputs

The selected files are in `artifacts/glimmer/bank-v2/qualified/`. Use the
independent manifest pin below for the verification CLI.

```sh
digest=350516683877203d5bd8dd922eb5b1b3036f18ba48bd86bea17c59eefcde3489
```

The fit file SHA-256 is
`49cd1326fc80587a7cf205cd50aa5541b24bbe726af980c9fe099f86b48e9ebd`.
Selection skipped 647 prospective rows for similarity to the new reserve
and another 7,867 for repeated task spans. The fit set includes 82,091
originally unflagged prompts, 12,000 terminal tasks, 3,468 structured
document prompts and 2,441 tool histories from the second review.

| TRAIN prompts | Input tokens | Median | P95 | Inputs ≥8,192 | Prior assistant | Tool result | Output cap sum |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,614,862 | 377 | 7,745 | 45 | 243 | 22 | 900,608 |
| 3,000 | 4,799,758 | 371 | 7,670 | 133 | 730 | 71 | 2,701,824 |
| 10,000 | 15,945,562 | 370 | 7,644 | 432 | 2,435 | 244 | 9,006,080 |
| 100,000 | 159,302,602 | 370 | 7,644 | 4,297 | 24,336 | 2,441 | 90,060,800 |

Every size includes 20% thinking and 25% sampled prompts. The 3K screen's
largest absolute deviations from the main bank are below 0.595 percentage points
for input token share by domain, 0.416 for length bins, 0.074 for source
share and 0.075 for history and mode shares. Domain counts and output cap
shares scale exactly. Synthetic terminal histories account for 46.87% of
input tokens, so the result cannot establish repository-agent performance.

## Verification

All 100,064 selected rows matched the pinned source and token ledgers and
passed strict bank audit and writer loading. The native helper matched every
token ID sequence on Unsloth NVFP4 using the pinned Glimmer renderer.
An earlier native helper inserted a second BOS, and its template comparison
rejected a missing final newline. Regression tests cover both cases.
The final check found zero protected task or calibration matches under the
recovered reference set and the task-level policy above. The full 500K pool
remains an input to selection only.

- `qualified-parity/receipt.json` SHA-256 `a1c27db8b45567ec37bb9f758b5739f83032c3b1da21cc6aa618e8bde3274e52`
- `qualified-report.json` SHA-256 `2f65ab382f74ad83fcb2a7f335ef0d2cb24067c66e487af52ff1349fb2834a78`

## Artifact disposition

Retain `artifacts/glimmer/bank-v2/` privately with the recovered inputs,
token ledger, decisions, source replay and native helper. The earlier
`main/`, `parity/` and `verified.json` in that directory are superseded.
The original provisional 10K omits every agentic task. Keep it only for
replay. Do not publish raw data, run bulk generation or train based on
a build success marker.
