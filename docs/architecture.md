# Architecture

## Layout

| Path | Owns |
| --- | --- |
| `bitdraft/model/` | W1_M 1-bit FFN & 4-bit control graph, weights, calibration, GGUF export, shortlists |
| `bitdraft/wsp/` | Weight-space programming (WSP v1) formats, GPTQ quantization, QAT polish, export |
| `bitdraft/supervision.py` | Shared capture windows, prompt identities and label boundaries for training and ranking |
| `bitdraft/train/` | Single-process trainer, 8-tap/fused dataset loader, prefetch, fusing, DEV diagnostics |
| `bitdraft/data/` | Prompt curation (`retrain-sources-v1.json`), contamination guards, writer, replay |
| `bitdraft/runtime/` | Local `llama.cpp` runtime & helper builds, `llama-server` lifecycle, `child.py` |
| `bitdraft/eval/` | Paired comparisons, metrics, stratified bootstrap, depth calibration, verifiers, release gate, live sandbox |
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
- Environment variables are read only in `bitdraft/config.py`; clocks and CUDA sync live in `bitdraft/clock.py`; RNG calls inside `bitdraft/` take explicit seeds/generators.

## Entries and flows

| Flow | State | Path | Symbol | Trigger |
| --- | --- | --- | --- | --- |
| check | active | tools/check.py | main | `./check`, `./check --full` (`.githooks/pre-commit`), `./check --runtime` |
| cli | active | bitdraft/cli.py | main | `python -m bitdraft <command>` |
| model | active | bitdraft/model/w1m.py | W1M | Model graph and forward pass |
| weights | active | bitdraft/model/weights.py | load_w1m | Weight loading and `load_fc` |
| calibration | active | bitdraft/model/calibration.py | calibrate | Calibrated binary start |
| export | active | bitdraft/model/export.py | export_w1m | W1_M and 4-bit control GGUF export |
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
