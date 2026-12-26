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

### Data and development workloads

The selector filled 1,000 TRAIN and 1,081 DEV slots from pinned source slices.
It checked exact rendered token IDs, user turns, protected identities, text
overlap and split families. All 182 OpenHands traces were reconstructed from
the original source. Shared system instructions and two forms of a logged
thought acknowledgement would otherwise obscure task-level overlap checks.
Hermes and ToolACE reserve each complete function definition across roles.
The [data contract](../../docs/data.md#retrain-bank) describes the checks.

The 948 curated DEV groups allocated to panels include 60 triage, 320 general,
100 each for coding, reasoning, multilingual and tools, 60 agentic, 80 documents
and 28 structured requests. A further 100 authored developer requests form a
separate diagnostic. Repeated caps and sampling or thinking variants contribute
no additional groups. General covers conversation, writing, reasoning, code,
languages and documents. Its mix is a design choice. These workloads are
development inputs, separate from the public gate.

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
independent validation against real use. No protected content was used to
train or select a model.

## Decision

Use the single-slot checkpoint-free writer and small replay chunks for the
larger pilot. Verify agreement again before fitting. Retain the direct loader
for supported frozen Baseline inputs. Keep the three-label view opt-in and
the benchmark server policy unchanged. No model is promoted or discarded by
these checks.

## Evidence and reproduction

[Measurements and identities](result.json) record the model, GPU, runtime,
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
environment and `PYTHONPATH=.` using `artifacts/overnight-1226/extract.py --check`.
This checks retained evidence without rerunning training.

## Artifact disposition

Retained pinned inputs, exclusions, final and diagnostic banks, templates,
private run scripts, local helper and runtime receipts, stream shards,
replay captures, fusion data, benchmark records and planned restart states
under the local root for review and further screening. Failed selector,
source-check and pilot attempts are diagnostic only. No original TRAIN,
release model or public gate was retired.
