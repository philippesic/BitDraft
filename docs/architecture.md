# Architecture

## Layout

| Path | Holds |
| --- | --- |
| `bitdraft/` | Product: data admission, intent, supervision, lifecycle, CPU/CUDA training |
| `bitdraft/numerical/` | Torch and GGUF code: captures, corpus, worker, weights, export |
| `bitdraft/checkpoints/` | The state store |
| `tools/` | Checks, doctor and the metadata snapshot tool |
| `policy/` | Rule registry, boundaries, commands, pins, exceptions, evidence registry |
| `tests/` | CPU tests; `tests/numerical/` runs in the numerical interpreter |
| `tests/cases/` | One bad and one control specimen per rule |
| `results/` | Durable conclusions and small supporting data |
| `evidence/` | Existing immutable execution and provenance receipts |
| `skills/close-results/` | Reusable investigation closeout procedure |
| `native/` | Authored tokenizer, capture, kernel-harness and table-quantizer helpers for the pinned runtime |
| `benchmarks/` | Frozen-source native comparisons, live tools, harness panels and campaign coordination |
| `typings/` | Minimal typed interfaces for untyped external APIs |
| `artifacts/` | Ignored project inputs, outputs, archives and caches; [storage map](storage.md) |
| `tasks/` | Open multi-session work; context, resumed only when asked |

The [model](model.md) describes the current numerical graph and trainable state.
[Research context](research.md) explains the development direction and historical
sources. The [support boundary](support.md) distinguishes implemented behavior from unqualified
execution paths.

## Boundaries

From [boundaries](../policy/boundaries.toml), enforced by the architecture stage:

- `bitdraft` never imports `tools`, `tests` or `benchmarks`; `tools` never imports `tests`.
- `bitdraft.contracts` and `tools.contracts` use only the standard library.
- `bitdraft.model`, `bitdraft.training` and the contracts do no file or process IO.
- Only the owners below write durable state.

| Owner | State |
| --- | --- |
| `bitdraft.data` | Prompt roles and consumption |
| `bitdraft.checkpoints.store` | Tensor states, manifests, latest pointer |
| `bitdraft.lifecycle` | Event journal and controller identity |
| `tools.retention` | Explicit artifact retirement journal |

`bitdraft.storage` owns checkout discovery, historical locator translation and public
output containment. New execution roots stay inside ignored `artifacts/`. Archived records
retain their byte identities; [storage](storage.md) describes the physical locations.

Environment variables are read only in `bitdraft/config.py` and `tools/config.py`.
Operational time comes from `bitdraft/clock.py`; benchmark request timing is owned
by `benchmarks/measurement.py`.

## Entries and flows

| Flow | State | Path | Symbol | Trigger |
| --- | --- | --- | --- | --- |
| setup | active | pyproject.toml | check | `uv sync --locked --only-group check --no-build` |
| check | active | tools/check.py | main | Developer; `--full` from `.githooks/pre-commit` |
| doctor | active | tools/doctor.py | diagnose | Developer |
| selftest | active | tools/self_test.py | run_corpus | Proof stage and `--self-test` |
| policy | active | tools/policy_review.py | verification_report | Passing full check |
| cli | active | bitdraft/__main__.py | main | `python -m bitdraft` |
| benchmark | active | benchmarks/__main__.py | main | `python -m benchmarks` |
| conversion | active | bitdraft/numerical/conversion.py | main | Explicit bounded feature conversion |
| fusing | active | bitdraft/numerical/fusing.py | main | Explicit fused feature conversion |
| precision | active | bitdraft/numerical/precision.py | main | Explicit CPU/CUDA screen |
| round diagnostics | active | bitdraft/numerical/round_diagnostics.py | main | Explicit drafter diagnostic run |
| round-state map | active | bitdraft/numerical/round_state_map.py | main | Explicit TRAIN round-start map build |
| retirement | active | tools/retention.py | execute | Explicit authorized closeout |
| snapshot | active | tools/snapshot_metadata.py | pack | `python -m tools.snapshot_metadata` |
| admission | active | bitdraft/index.py | IndexReader | Preflight and run |
| sampling | active | bitdraft/numerical/corpus.py | Corpus | Worker |
| supervision | active | bitdraft/supervisor.py | execute | Run |
| restore | active | bitdraft/numerical/worker.py | restore | Resume and branch |
| export | active | bitdraft/numerical/export.py | export_w1m | End of run |
| journal | active | bitdraft/lifecycle.py | Journal | Every run event |

Public commands are declared in [commands](../policy/commands.toml).

## Benchmark interfaces

The [benchmark package](benchmarks.md) owns source preparation, capture orchestration,
native requests, live tools, statistics and campaign coordination. Product contracts
remain independent. Execution freezes source and authenticates models/runtime/data;
GPU ownership and result provenance survive checkout edits. Data formats and ancestry
belong to [data](data.md); training/recovery contracts belong to [execution](execution.md).

## Reserved benchmark interfaces

A model plug-in registry is not implemented. Existing extension guards require declared
IDs, protocol/schema/digest metadata and discovery-owned dispatch for files ending in
`_adapter.py`, `_workload.py` or `_dataset.py`. They constrain software organization,
not neural architectures. New family support needs its own numerical/native evidence.
