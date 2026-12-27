# Setup, data and training

## Setup

Requires Linux x86-64, Python 3.11.15 and `uv 0.11.32`. BitDraft uses a **single unified Python environment** (`.venv`) containing both check tools and numerical dependencies (`torch`, `gguf`, `numpy`, `pyarrow`):

```sh
uv sync --locked --group check --extra numerical --no-build
git config core.hooksPath .githooks
```

Model weights, datasets, compiled runtimes and run outputs live under gitignored `artifacts/`.

## Prompt identity and roles

Every prompt has one role: `train`, `dev`, `confirmation`, or `heldout`. `heldout24` and its aliases never enter training, calibration, shortlist ranking, or selection. [protection.py](../bitdraft/data/protection.py) enforces split separation across prompt IDs, repository aliases, tool-bundle schemas/functions, 13-token code shingles, and obvious credential/contact patterns (with the system-only `openhands@all-hands.dev` exception).

## Counts

Retrain bank selection (`python -m bitdraft select-retrain SPEC OUT`) draws only from the 15 audited permissive sources in [retrain-sources-v1.json](../bitdraft/data/retrain-sources-v1.json) and rejects missing quotas, duplicate keys, or cross-role collisions. Unique supervised positions are keyed by `(record_id, logit_position)`.

## Data pipeline

1. **Curate bank**: `python -m bitdraft select-retrain SPEC OUT` → `bank.jsonl` + `protection.json`.
2. **Generate target answers**: `python -m bitdraft write-bank SPEC OUT` → `token-stream-bank-v1` shards (use single-slot and `--ctx-checkpoints 0` for exact repeatability; see [F053](../results/fresh-bank/result.md)).
3. **Replay teacher features**: `python -m bitdraft replay-tokens SPEC OUT` (or `capture` for DEV 8-tap captures) via `native/capture.cpp`. Verify parity with `python -m bitdraft replay-agreement REF REPLAY`.
4. **Pre-fuse frozen FC**: `python -m bitdraft fuse CORPUS BASELINE OUT` streams 8-tap FP16 features through Baseline's `fc.weight` into `fused.f16` (8× smaller).

## Intent

Training runs take a JSON config parsed by [TrainConfig](../bitdraft/config.py): model paths (`source`, `baseline`, `vocabulary`), `corpus` (`corpus-v1`, `fused-corpus-v1`, `corpus-mixture-v1`, `fused-mixture-v1`, or `fused-replay-min3-v1`), `mode` (`fresh`, `resume`, `continue`, `branch`), `slots` (default 4), `min_labels` (`15` for `full15`, `3` for 3-label admission, or `allow_tails: true`), `grouping` (`max_windows`, `activation_bytes`, `device_bytes`, optional `logical_windows`), `optimization` (AdamW group step sizes, cosine/constant schedule, `latent_scale`), `features`, optional `calibration`, and optional `plain: true` for the 4-bit control.

## Exposure

Supervision (`capture_supervision`) builds greedy chains stopping at the first disagreement or end-of-generation token (`logit[p]` predicts `token[p + 1]`). Each optimizer step processes one sequence group bounded by `Grouping.windows()` (with multi-piece gradient accumulation when `logical_windows` exceeds the physical memory limit) and chunks the vocabulary head in 128-row slices.

## Owners

- `bitdraft.train.trainer` owns single-process training, atomic checkpoints (keep-last-K), `metrics.jsonl`, `Telemetry`, and final GGUF export (`python -m bitdraft train CONFIG [OUT]`).
- `bitdraft.model.calibration` owns the deterministic TRAIN activation calibration pass (+7.4 pts, F032).
- `bitdraft.model.shortlist` owns TRAIN-only frequency shortlists (`python -m bitdraft shortlist EXPORT CORPUS OUT`).
- `bitdraft.wsp` owns WSP quantization, polish (`wsp-polish`), export (`wsp-export`), and verification (`wsp-verify`).
- Long GPU jobs on the 5080 host are serialized through `pueue` group `gpu` via `jobwatch`.

## Limits

CPU tests in `tests/numerical/` run on reduced geometry and do not certify RTX 5080 throughput, memory headroom, or native CUDA kernel parity. Qualify full-size changes on the target GPU with `GGML_CUDA_DECODE_CONSISTENT=32` and the native runtime.
