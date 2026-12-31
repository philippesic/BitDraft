# Architecture

## Layout

| Path | Owns |
| --- | --- |
| `bitdraft/glimmer/` | [Glimmer](glimmer.md) DFlash 2 model, calibration, QAT, GGUF, data, hybrid export, replay and CLI |
| `native/glimmer/` | Pinned runtime builds, CUDA patches and parity probes |
| `glimmer/workflows/` | Frozen historical scripts with exact source and dependency pins |
| `bitdraft/model/` | W1_M 1-bit FFN & 4-bit control graph, weights, calibration, GGUF export, shortlists |
| `bitdraft/wsp/` | Weight-space programming (WSP v1) formats, GPTQ quantization, QAT polish, export |
| `bitdraft/supervision.py` | Shared capture windows, prompt identities and label boundaries for training and ranking |
| `bitdraft/train/` | Single-process trainer, 8-tap/fused dataset loader, prefetch, fusing, DEV diagnostics |
| `bitdraft/data/` | Prompt curation (`retrain-sources-v1.json`), contamination guards, writer, replay |
| `bitdraft/runtime/` | Local `llama.cpp` runtime & helper builds, `llama-server` lifecycle, `child.py` |
| `bitdraft/eval/` | Paired comparisons, metrics, stratified bootstrap, depth calibration, verifiers, release gate, live sandbox |
| `bitdraft/ops/` | Provider-independent run staging, explicit artifact selection, atomic generational backups, cross-root resume, and `jobwatch` command generation |
| `bitdraft/cli.py` | Unified CLI (`python -m bitdraft <command>`) |
| `bitdraft/config.py`, `io.py`, `clock.py` | Typed configs, JSON/hash IO helpers, monotonic/CUDA clock |
| `experiments/` | Tracked low-friction lab lane for short-lived probes/ablations (≤ 8 files; exempt from `mypy`/owner rules) |
| `native/` | C++ helpers compiled against the runtime (`capture`, `quantize-table`, `tokenize`, `verifier-test`, `verifier-trace`) |
| `release/` | Public external publishing artifacts (HuggingFace model card, data card, notice, `wsp/expand.cpp`) |
| `docs/`, `FINDINGS.md`, `results/`, `tasks/` | Current truth (`docs/`), research memory (`FINDINGS.md`, `results/`), active multi-session work (`tasks/`) |
| `check`, `tools/check.py`, `tests/` | Verification gate (`./check`), invariants, CPU, seam, numerical and opt-in runtime suites |
| `artifacts/` | Gitignored datasets, model weights, compiled runtimes and run outputs |

## Boundaries

Enforced mechanically by [tools/check.py](../tools/check.py):

- `bitdraft` never imports `tools`, `tests` or `experiments`; `tools` never imports `tests` or `experiments`.
- `bitdraft.model` never imports `train`, `eval` or `runtime`; `bitdraft.train` and `bitdraft.wsp` never import `eval` or `runtime`.
- `bitdraft/model/w1m.py` stays free of file and process IO.
- `bitdraft.ops` stays provider-independent and stdlib-only above `bitdraft.{config,io,clock}`, driving BitDraft through its CLI entrypoints without mutating trainer/data/runtime modules.
- Environment variables are read only in `bitdraft/config.py`; clocks and CUDA sync live in `bitdraft/clock.py`; RNG calls inside `bitdraft/` take explicit seeds/generators.

## Entries and flows

| Flow | State | Path | Symbol | Trigger |
| --- | --- | --- | --- | --- |
| check | active | tools/check.py | main | `./check`, `./check --full` (`.githooks/pre-commit`), `./check --runtime` |
| cli | active | bitdraft/cli.py | main | `python -m bitdraft <command>` |
| glimmer | active | bitdraft/glimmer/cli.py | run | `python -m bitdraft glimmer` |
| glimmer-fit | active | bitdraft/glimmer/trainer/dflash2_trainer.py | DFlash2Trainer | Width-bound training and restart |
| glimmer-data | active | bitdraft/glimmer/data/packed.py | PackedCorpus | Sealed grouped INT8 data |
| model | active | bitdraft/model/w1m.py | W1M | Model graph and forward pass |
| weights | active | bitdraft/model/weights.py | load_w1m | Weight loading and `load_fc` |
| calibration | active | bitdraft/model/calibration.py | calibrate | Calibrated binary start |
| export | active | bitdraft/model/export.py | export_w1m | W1_M and 4-bit control GGUF export |
| a8 | active | bitdraft/model/a8.py | export_a8_gguf | Inference-only A8 GGUF export, verification, and shared W1Ax/shortlist contract |
| shortlist | active | bitdraft/model/shortlist.py | build_shortlist | Shortlist and derived-row GGUFs |
| wsp | active | bitdraft/wsp/export.py | export_wsp_gguf | WSP v1 quantization, polish, export |
| train | active | bitdraft/train/trainer.py | run_training | Single-process QAT training loop |
| dataset | active | bitdraft/train/dataset.py | TrainingCorpus | 8-tap/fused loader and supervision |
| fusing | active | bitdraft/train/fusing.py | fuse_corpus | Streaming GPU 8-tap to fused F16 |
| diagnostics | active | bitdraft/train/diagnostics.py | evaluate_dev | Fixed DEV eval and replay agreement |
| data | active | bitdraft/data/bank.py | select_retrain | Retrain prompt bank curation |
| isolation | active | bitdraft/data/isolation.py | audit | Bidirectional NVFP4 admission and review |
| writer | active | bitdraft/data/writer.py | write_bank | Target answer generation |
| replay | active | bitdraft/data/replay.py | replay_tokens | Teacher feature capture and replay |
| runtime | active | bitdraft/runtime/server.py | launch_server | Native `llama-server` lifecycle |
| compare | active | bitdraft/eval/compare.py | run_comparison | Paired multi-arm evaluation |
| suite13 | active | bitdraft/eval/suite13_run.py | stage_rows | Compact NVFP4 validation and release measurements |
| gate | active | bitdraft/eval/gate.py | gate_verdict | Public release gate v4 verdict |
| live | active | bitdraft/eval/live.py | run_live | Sandboxed multi-turn coding eval |
| ops-cli | active | bitdraft/ops/cli.py | main | `python -m bitdraft.ops <command>` |
| ops-stage | active | bitdraft/ops/manifest.py | stage_workspace | Verifiable staged inputs, code fingerprint, workspace checks |
| ops-backup | active | bitdraft/ops/backup.py | BackupStore | Explicit artifact selection, atomic durable backups, cross-root restore |
| ops-run | active | bitdraft/ops/runner.py | run_workspace | Staged workflow execution, checkpoint backup, interruption/resume, `jobwatch-cmd` |

## Operational readiness

`python -m bitdraft.ops` provides a small, provider-independent execution and durability layer for BitDraft training, generation (`write-bank`, `replay-tokens`, `capture`, `fuse`), and evaluation (`compare`, `eval-dev`, `suite13`, `suite13-v2`, `shortlist`, `wsp-*`) across local GPU hosts (`jobwatch` / `pueue` group `gpu`) and ephemeral cloud runtimes (Colab, GPU rentals).

### Workflow and guarantees

1. **Verifiable staging (`stage`, `fingerprint`, `verify`):** `bitdraft-ops-plan-v1` declares an immutable `run_id`, explicit inputs (`copy`, `hardlink`, `tree`, or read-only `external` SHA-256 pins for large cached weights), allowlisted BitDraft steps, and explicit backup selection. `stage` seals `ops/stage-manifest.json` with a deterministic code/lockfile fingerprint (`source_sha256`, `uv_lock_sha256`, Python version, optional clean-git enforcement) and refuses non-empty roots, symlinks, mismatched pins, or secret-like files/env vars.
2. **Explicit artifact selection:** `ArtifactSelection` requires explicit `include` patterns plus optional `exclude`, `required`, `latest_only`, and `max_bytes` caps; temporary files (`.tmp-*`, `.pending-*`, `*.lock`), escaping symlinks, and credential patterns are always refused.
3. **Atomic durable checkpoints (`backup`):** `BackupStore` requires a backup root strictly separate from `work_root`, binds `(run_id, plan_sha256)` in `store.json` under `flock`, enforces monotonic `(completed_steps, train_updates)` progress, copies into `generations/.staging-*` with per-file `fsync` and read-back SHA-256 verification, atomically renames to `gen-XXXXXX-<digest>`, and atomically updates `previous.json` and `current.json`. `keep_generations >= 2` always preserves the previous known-good generation.
4. **Interruption and cross-root resume (`run`, `restore`, `status`):** `run` forwards `SIGTERM`/`SIGINT` cleanly (handling `bitdraft train` exit 75 / `signal-stop` and exiting 75 after a durable backup), polls atomic training checkpoints (`step-*.pt`) for live backups, writes append-only `ops/events.jsonl`, human-readable `ops/ops.log`, and atomic `ops/status.json`, and skips verified completed steps on repeat. `restore` verifies the target generation before creating a fresh working root (rebinding `external` inputs via `--input NAME=PATH` with exact SHA-256 checks), then `run` synthesizes a relative-ref `resume` config and continues without referencing the old working root. Any corruption, identity mismatch, code drift, or progress regression fails closed; when `current` is corrupted, `restore` reports any intact `previous` generation for explicit `--generation` recovery.
5. **Local `jobwatch` and cloud usage:** `jobwatch-cmd WORK_ROOT --backup BACKUP_ROOT` emits a `jobwatch start` invocation for `pueue` group `gpu` aligned to `ops/ops.log` (`updates=([0-9]+)`, `RUN_COMPLETE`, `RUN_FAILED|Traceback`). Cloud/Colab runs point `--backup` at any separate mounted/synced POSIX directory without embedding credentials in plans or backups.

### Verified locally vs. requires cloud rehearsal

`python -m bitdraft.ops status --backup BACKUP_ROOT` checks the saved
generations against their manifests and the current and previous
pointers. Both JSON and `--human` return a nonzero exit code on an
uninitialized or degraded store. Use `verify --backup BACKUP_ROOT
--generation ID` before an explicit rollback. Temporary staging
directories from interrupted copies do not count as backups.

- **Verified locally (CPU, limited threads):** code fingerprinting, input pinning/rebinding, explicit artifact selection, secret/symlink/mismatch refusals, torn backups at all atomic commit boundaries, post-commit corruption and explicit rollback to `previous`, cross-root restore after deleting the original root, real `write-bank` + `compare` CLI seams, and a real tiny W1_M `train` → `eval-dev` → `shortlist` pipeline with `SIGTERM` preemption and bit-identical resumed GGUF export.
- **Requires live cloud/GPU rehearsal:** network/FUSE mount durability quirks (e.g., Google Drive latency and non-POSIX fsync behavior), multi-GB checkpoint upload bandwidth under active CUDA training, provider-specific preemption warning windows (Colab disconnects, Vast.ai/RunPod stop signals), and cross-GPU numerical/throughput parity.
