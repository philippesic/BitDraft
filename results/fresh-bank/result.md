# Prompt batching changed greedy training answers on the RTX 5080

Repeating an eight-slot writer with the same prompts and seeds changed **19 of
25 greedy answers**. This matters because replay stops a training window when
the next token differs from the target's greedy prediction. On the pilot,
single-slot writing with context checkpoints disabled and 32-token replay
matched all 15,818 generated greedy tokens. The smaller window experiment
still recovers some supervision, particularly on sampled answers.

## Outcome

These are new measurements on 2026-12-26. Each row below used the same 32
TRAIN prompts, 25 greedy and seven sampled. Only the first two rows use the
same answers. A transition compares a generated token to the replayed target
argmax at the preceding position. End decisions are checked separately.

| Writer slots | Server checkpoints | Replay chunk | Greedy disagreements | Sampled disagreements | Greedy 15-label windows |
|---:|---|---:|---:|---:|---:|
| 8 | Default | 512 | 279 / 15,765 | 395 / 2,670 | 12,206 |
| 8 | Default | 32 | 145 / 15,765 | 386 / 2,670 | 13,658 |
| 1 | Default | 32 | 109 / 15,697 | 400 / 2,692 | 13,957 |
| 1 | Off | 32 | 0 / 15,818 | 411 / 2,637 | 15,493 |

All eight greedy stops at end tokens agreed in the last row. All 32 records
repeated exactly with the maintained writer option, including the seven
seeded samples. Sampled tokens can legitimately differ from greedy predictions.
Turning server checkpoints off changed 17 greedy and five sampled answers
compared with the single-slot default. Serving benchmarks retain their own
settings. The pilot does not establish equivalence to every serving path.

The eight-slot repeat changed all seven sampled answers too. Doubling slots
from eight to sixteen took 49.0 versus 52.0 seconds and changed 28 answers.
The two single-slot runs without context checkpoints took 95.8 and 97.3
seconds including startup, generation, verification and writing. Pay the
additional time once and use the same authenticated streams for each fit.

The final 32-row rehearsal with 32-token replay illustrates why the training
question changes after fixing generation. Recomputing a four-slot pass at
3 GiB of activations gave 15,944 windows under the fifteen-label minimum and
17,685 under a three-label minimum. The latter covered 31 first answers and 12
distinct end-token labels, compared with 28 and zero. The respective pass
lengths were 169 and 190 Adam steps. These are CPU counts. A larger number of
labels alone cannot establish an acceptance improvement.

### Larger training slice

With the chosen writer, all 928 TRAIN prompts in positions 32 through 959
of the frozen order (seed 9401) completed in 116 shards. Replay matched
**279,284 of 279,284 greedy transitions and 306 of 306 greedy end decisions**
on 622 prompts. This checks the stored streams once. The repeatability check
above covered 32 prompts. Of 141,805 sampled transitions on the remaining
306 prompts, 18,197 differed from the greedy token. The replay predicted
a stop for 127 of 138 sampled end decisions.

| Required consecutive labels | Greedy windows | Sampled windows | First answer tokens covered | Distinct end labels covered |
|---:|---:|---:|---:|---:|
| 15 | 271,218 | 37,921 | 736 | 0 |
| 3 | 278,662 | 108,739 | 866 | 432 |

Each window scores its first three positions. A mismatch or end token
terminates a chain, so those newly reachable terminal labels occur in
the third position only. The two policies cover 315,069 and 412,837
distinct label positions respectively. The step counts in the replay audit
use physical grouping before optional accumulation.

Direct fusion converted 928 arrays to 10,762,280,960 bytes with maximum
relative L2 error 0.000210 rounded up. The first admission attempt rejected
three shared function definitions across five distinct ToolACE bundles.
The bank selector had treated them as split families while the trainer
treated them as prompt identities. After aligning those checks, all 1,000
TRAIN identities and the original 928 captures passed. No rows were removed
or regenerated. The writer checks training identities before generation now.

### Data and development workloads

The selector filled 1,000 TRAIN and 1,081 DEV slots from pinned source slices.
It checked exact rendered token IDs, user turns, protected identities, text
overlap and split families. All 182 OpenHands traces were reconstructed from
the original source. Shared system instructions and two forms of a logged
thought acknowledgement would otherwise obscure task-level overlap checks.
Hermes and ToolACE reserve each complete function definition across roles.
The [data contract](../../docs/training.md#data-pipeline) describes the checks.

The 948 curated DEV groups allocated to panels include 60 triage, 320 general,
100 each for coding, reasoning, multilingual and tools, 60 agentic, 80 documents
and 28 structured requests. A further 100 authored developer requests form a
separate diagnostic. Repeated caps and sampling or thinking variants contribute
no additional groups. General covers conversation, writing, reasoning, code,
languages and documents. Its mix is a design choice. These workloads are
development inputs, separate from the public gate.

### Follow-up review on 2026-12-26

Rebuild this bank before further training. Two rows fail the corrected
checks. The historical measurements and the original receipts stand.

- One sampled ToolACE TRAIN prompt used a nested parameter as a function.
  The old parser searched inside a malformed tool description after it
  failed to find a valid function list. This affected one of 609 function
  definitions across 203 distinct selected Hermes and ToolACE prompts.
  The writer used that row. Its [exposure in both fits](../four-slot-screen/result.md#review-on-2026-12-26)
  was below 0.06% of scored training labels per pass.
- One SWE-rebench DEV trace contained an email pattern in a tool argument.
  The message-only filter missed it before conversion. It reached the
  agentic and short agentic workloads. None of the 11 scored panels used it.

The corrected checks left 999 TRAIN and 1,080 curated DEV rows before
refilling quotas. This was a check of the previously selected rows. It
did not produce a new bank. Refill and freeze the bank and affected
workloads together, then recheck separation and writer agreement.

All 2,081 selected prompts matched their saved final token hashes. The
three exclusion lists supplied to selection contained 53,599 distinct
identities in total. No checked identity matched an exclusion or crossed
TRAIN and DEV. Of 468 prompts needing an additional native non-thinking
rendering, 352 rendered and the template refused 116 ToolACE requests.
The latter retained the original message and final rendering checks.

An additional case-folded check compared curated TRAIN and DEV text using
sets of consecutive tokens. It found no pairs sharing at least 12 sequences
of 13 tokens and 35% of the smaller set. For shorter texts of 8 to 23
tokens, no pair shared at least four sequences of five tokens and 80% of
the smaller set. This check excluded the separate authored diagnostics.
Semantic overlap and missing historical identities remain possible.

### Training and conversion checks

The first 32-response rehearsal used the eight-slot writer and chunk 512.
Native replay and F16 fusion processed all 32 records. Starting with the
original BF16 drafter, Baseline frozen tables and target Q6_K head, the
plain four-bit export at zero updates matched all 69 stock tensors.
After a planned stop at one update and resume to four, the run matched an
uninterrupted fit on 1,083 label exposures, 44 model and 132 optimizer tensors,
CPU and CUDA random state, cursor and all 69 exported tensors. The native reload
produced 413 proposals and exactly the target's 379 greedy output tokens on
six original fixtures. This checks the path and a clean restart. It does not
measure general acceptance or recovery from a hard kill.

Directly loading the frozen fusion operand reduced elapsed conversion time
on those 32 records. Four serial fresh processes ran in the order below.
The clock includes Python startup through process exit, excludes the subsequent
independent file comparison and uses the same 512-row CUDA conversion.

| Run order | Loader | Seconds |
|---:|---|---:|
| 1 | Full | 27.28 |
| 2 | Direct | 17.13 |
| 3 | Direct | 17.27 |
| 4 | Full | 27.03 |

Both paths produced the same fusion operand digest, all 32 F16 feature payloads
and rounding errors. Maximum relative L2 was 0.000209 or less. The direct path
still checks source identities, geometry and finite values. The savings include
a fixed setup cost. A whole-pipeline speedup cannot be inferred from this test.

## Scope and limitations

The sources are deterministic prefixes of pinned files. The generated bank is
a pilot mix. The contact and secret filter can miss sensitive text. The
protection reconstruction covered 21,458 retained opaque exclusions and
reserved sources, families and text. Some historical non-screen DEV identities
were unavailable. CommitPack, GSM8K and Glaive were omitted. The editing quota
went to code generation. Keep the release gate frozen, particularly the long
input selection. The original developer tasks are authored examples and need
independent validation against real use. The checks found no overlap with
the available protected identities. Missing histories limit that conclusion.

## Decision

Keep the single-slot checkpoint-free writer and 32-token replay as the control
when rebuilding this bank.
Check agreement on each new batch before fitting. Retain the direct loader
for supported frozen Baseline inputs. Keep the three-label view opt-in and
the benchmark server policy unchanged. No model is promoted or discarded by
these checks.

## Evidence and reproduction

Measurements and identities (`result.json` in `archive/pre-cleanup`) record the model, GPU, runtime,
source snapshots, input receipts and counts. The local root is
`artifacts/overnight-1226/`. `bank1/select.json` binds file and exclusion
hashes. `bank1/checked.json` and `bank1/panels2/manifest.json` bind the bank
and development workloads. The setup uses target `00fe7986`, BF16 source
`18cefa06`, native runtime `76617d22` and the rebuilt Q4_K vocabulary payload
`1cc326b9`. The runtime file inventory cannot prove the entire build history.

The first writer and replay controls use their saved source trees under
`writer32/sources/`. The flag-only trial is under `ctx-test/`, the writer
replica under `pilot-source/`, and the conversion pair under `speed1/`.
`rehearsal/plain-parity.json` records both final states and exports. Recheck
the compact measurements from the repository root with the numerical Python
environment and `PYTHONPATH=.` using
`artifacts/overnight-1226/extract.py --large --check`.
The larger slice uses `writer928/` and `screen/`. Replay and fusion used
the frozen pre-admission-fix code. The read-only supervision audit was
repeated with the updated ledger in b3b02bc5. The recheck reads retained
evidence without rerunning training.

The review record (`review.json` in `archive/pre-cleanup`) binds the three original result files,
the selector snapshot and the local verification scripts and logs. The
follow-up checked 19,667 input and output files, 20 source snapshots and
184 result receipts. No hashes differed. From the repository root,
`PYTHONPATH=. .venv/numerical-clean/bin/python -B artifacts/review-1226/summarize.py --check`
verifies the aggregate record against the retained logs, workloads and
journals. The individual scripts in that directory perform the underlying
checks. The corrected code is `daf7c714`. No new GPU measurements were made.

## Artifact disposition

Retained pinned inputs, exclusions, final and diagnostic banks, templates,
private run scripts, local helper and runtime receipts, stream shards,
replay metadata, fusion data, benchmark records and planned restart states
under the local root for review and further screening. Failed selector,
source-check and pilot attempts are diagnostic only. No original TRAIN,
release model or public gate was retired. Keep `artifacts/review-1226/`
through the next training decision. The temporary protection round trip
created no replacement dataset or trained state. See the
[December 28 retirement](../four-slot-screen/result.md#artifact-disposition)
of the screening raw layer arrays before attempting a new fusion.
