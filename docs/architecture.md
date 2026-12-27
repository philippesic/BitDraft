# Architecture

## Layout

| Path | Owns |
| --- | --- |
| `bitdraft/model/` | W1_M 1-bit FFN & 4-bit control graph, weights, calibration, GGUF export, shortlists |
| `bitdraft/wsp/` | Weight-space programming (WSP v1) formats, GPTQ quantization, QAT polish, export |
| `bitdraft/train/` | Single-process trainer, 8-tap/fused dataset loader, prefetch, fusing, DEV diagnostics |
| `bitdraft/data/` | Prompt curation (`retrain-sources-v1.json`), contamination guards, writer, replay |
| `bitdraft/runtime/` | Local `llama.cpp` runtime & helper builds, `llama-server` lifecycle, `child.py` |
| `bitdraft/eval/` | Paired comparisons, metrics, stratified bootstrap, depth calibration, verifiers, release gate, live sandbox |
| `bitdraft/cli.py` | Unified CLI (`python -m bitdraft <command>`) |
| `bitdraft/config.py`, `io.py`, `clock.py` | Typed configs, JSON/hash IO helpers, monotonic/CUDA clock |
| `native/` | C++ helpers compiled against the runtime (`capture`, `quantize-table`, `tokenize`, `verifier-test`, `verifier-trace`) |
| `release/` | Public model cards, data card, notice, and `wsp/expand.cpp` reference decoder |
| `results/` | Active and published December findings (earlier history in git tag `archive/pre-cleanup`) |
| `tasks/` | Active multi-session work (`fresh-qat-screen-ideas.md`) |
| `tools/`, `policy/`, `tests/` | Check gate (`tools/check.py`), rules, CPU & numerical test suites |
| `artifacts/` | Gitignored datasets, model weights, compiled runtimes, and run outputs |

## Boundaries

Enforced by [boundaries](../policy/boundaries.toml) and `import-linter`:

- `bitdraft` never imports `tools` or `tests`; `tools` never imports `tests`.
- `bitdraft.model` never imports `bitdraft.train` or `bitdraft.eval`; `bitdraft.train` never imports `bitdraft.eval`.
- `bitdraft.model.w1m` and `tools.contracts` do no file or process IO.
- Environment variables are read only in `bitdraft/config.py` and `tools/config.py`.
- Clocks and CUDA sync live in `bitdraft/clock.py`.

## Entries and flows

| Flow | State | Path | Symbol | Trigger |
| --- | --- | --- | --- | --- |
| setup | active | pyproject.toml | check | `uv sync --locked --group check --extra numerical --no-build` |
| check | active | tools/check.py | main | Developer; `--full` from `.githooks/pre-commit` |
| doctor | active | tools/doctor.py | diagnose | Developer |
| selftest | active | tools/self_test.py | run_corpus | Proof stage and `--self-test` |
| policy | active | tools/policy_review.py | verification_report | Passing full check |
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
| writer | active | bitdraft/data/writer.py | write_bank | Target answer generation |
| replay | active | bitdraft/data/replay.py | replay_tokens | Teacher feature capture and replay |
| runtime | active | bitdraft/runtime/server.py | launch_server | Native `llama-server` lifecycle |
| compare | active | bitdraft/eval/compare.py | run_comparison | Paired multi-arm evaluation |
| gate | active | bitdraft/eval/gate.py | gate_verdict | Public release gate v4 verdict |
| live | active | bitdraft/eval/live.py | run_live | Sandboxed multi-turn coding eval |

## Reserved benchmark interfaces

Extension guards require declared IDs, schema/digest metadata and discovery-owned dispatch for files ending in `_adapter.py`, `_workload.py` or `_dataset.py`.
