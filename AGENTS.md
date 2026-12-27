# BitDraft

Trains, compresses (WSP v1), exports and benchmarks W1_M drafters (W1A4/A8 FFN, Q4K head) for Qwen3.5-4B on `llama.cpp`.
`heldout24` and its aliases never enter training, calibration, shortlist ranking, or selection.

Checkout: `~/BitDraft` on the RTX 5080 host. Remote: `git@github.com:philippesic/BitDraft.git` (`origin`, Apache-2.0).
Large datasets, model weights, compiled runtimes and run outputs live in ignored `artifacts/`.
Single Python environment: `uv sync --locked --group check --extra numerical --no-build`.

## Navigation

- [README](README.md): public overview, headline W1_M/WSP results and quick start.
- [Architecture](docs/architecture.md): unified `bitdraft/` tree, layer boundaries and CLI entries.
- [Model](docs/model.md): W1_M 1-bit FFN, 4-bit control and WSP v1 layout.
- [Training](docs/training.md): setup, data curation/replay/fusing, QAT training, calibration and shortlists.
- [Evaluation](docs/evaluation.md): local runtime, paired comparisons, stats, depth calibration, release gate and live sandbox.
- [Checks](docs/checks.md): `tools/check.py`, comment ban and repair table.
- [FINDINGS](FINDINGS.md): active and published research conclusions (`archive/pre-cleanup` holds earlier history).
- [Tasks](tasks/README.md): active multi-session work convention.

## Code and checks

- Unified package under `bitdraft/{model,wsp,train,data,runtime,eval}/` with one CLI (`python -m bitdraft`).
- Strict typing (`mypy --strict`, `disallow_any_expr = true`), zero comments/docstrings (`policy/exceptions.toml` for machine directives), clean imports (`policy/boundaries.toml`).
- Quick check: `uv run --locked --no-sync --offline python tools/check.py`.
- Full commit gate: add `--full` (run by `.githooks/pre-commit`, enabled with `git config core.hooksPath .githooks`).

## Experiments

- Serialize RTX 5080 GPU jobs through `pueue` group `gpu` using `jobwatch`.
- Keep greedy comparisons exact with `GGML_CUDA_DECODE_CONSISTENT=32` and `--cache-ram 0`; report complete-request throughput (total tokens / total HTTP wall seconds) and keep general, specialist, thinking, sampled and agentic scenarios separate.
- Keep `docs/` current, `tasks/` for open work, and `results/` for compact durable conclusions (with `## Artifact disposition`).
