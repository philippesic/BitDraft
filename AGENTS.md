# BitDraft

Glimmer 1.5 30B is the active development target. Read [Glimmer](docs/glimmer.md).
Keep all new source, patches and tests in Git. The pinned files in glimmer/workflows are for historical replay.
The Qwen3.5-4B fallback trains, compresses (WSP v1), exports and benchmarks W1_M speculative drafters (W1A4/A8 FFN, Q4K head) for Qwen3.5-4B on `llama.cpp`.
`heldout24` and its aliases never enter training, calibration, shortlist ranking, or selection.

Checkout: `~/BitDraft` on the RTX 5080 host (`git@github.com:philippesic/BitDraft.git`, Apache-2.0).
Weights, datasets, compiled runtimes and run outputs live in ignored `artifacts/`.
Single Python environment: `uv sync --locked --group check --extra numerical --no-build` (run CLI as `.venv/bin/python -m bitdraft <command>`).

## Task routing

| Work | Read first | Entry / check |
| --- | --- | --- |
| Code or architecture edit | [Architecture](docs/architecture.md) | `./check` (fast), `./check --full` (commit) |
| W1_M model, export or WSP | [Model](docs/model.md) | `python -m bitdraft wsp-export` / `wsp-verify` |
| Data curation, replay or QAT | [Training](docs/training.md) | `python -m bitdraft train` / `select-retrain` |
| Runtime, benchmarks or gate | [Evaluation](docs/evaluation.md) | `python -m bitdraft compare` / `gate-verdict` |
| Checks, budgets or tests | [Checks](docs/checks.md) | `./check --full`, `./check --runtime` |
| Prior findings or open work | [FINDINGS](FINDINGS.md), [Tasks](tasks/README.md) | Update `FINDINGS.md` in place; tag + delete old runs |

## Code, tests and docs

- **Core vs. lab:** keep strict code in `bitdraft/` (`ruff`, `mypy --strict`, layer boundaries, tests). Put throwaway probes/ablations in `experiments/` (exempt from `mypy` and owner rules; capped at 8 files — promote winners to `bitdraft/` or delete).
- **Comments:** rely on clear names and types; a comment should exist only if it answers a non-obvious `why` (e.g., bit-packing layout, numerical or hardware quirk).
- **Tests:** when fixing a bug or changing a boundary/file format, add or extend a seam test through public entrypoints (using shared fixtures in `tests/conftest.py`) rather than mocking internal helpers. Never skip tests.
- **Verification:** `./check` (fast, partial), `./check --full` (commit gate via `.githooks/pre-commit`, enabled with `git config core.hooksPath .githooks`), `./check --runtime` (opt-in C++ & real-GGUF parity).

## Experiments

- Serialize RTX 5080 GPU jobs through `pueue` group `gpu` via `jobwatch`.
- Keep greedy comparisons exact with `GGML_CUDA_DECODE_CONSISTENT=32` and `--cache-ram 0`; report complete-request throughput (total tokens / total HTTP wall seconds) and keep general, specialist, thinking, sampled and agentic scenarios separate.
- Keep `docs/` current, `tasks/` short and rewritten in place, and `results/` compact markdown only (with `## Artifact disposition`); never commit new raw JSON/CSV/SVG dumps.
