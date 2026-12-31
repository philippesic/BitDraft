# Checks and Tests

## Commands

| Command | Runs | When |
| --- | --- | --- |
| `./check` | `ruff` (format + lint), cached `mypy`, repo/architecture/doc invariants, fast CPU `pytest` (`PARTIAL PASS`) | While editing |
| `./check --full` | Same + uncached `mypy` + full portable `pytest` including `tests/numerical/` (run by `.githooks/pre-commit`) | Before commit / handoff |
| `./check --runtime` | `./check --full` + opt-in `pytest -m runtime` (C++ `expand.cpp` & real GGUF parity against local `artifacts/`) | Before big GPU runs or releases |

Enable the pre-commit hook once per clone: `git config core.hooksPath .githooks`.
Parallel invocations across linked worktrees queue automatically via a shared lock in `.git/`.

## Two-speed policy

- **`bitdraft/`, `tools/`, `tests/`:** checked by `ruff`, `mypy --strict` (`disallow_untyped_calls = false` for PyTorch stubs), architecture boundaries (layer DAG, cycles, single env/clock owners, seeded RNG, pure `w1m.py`), and `pytest` with zero skips/xfails allowed.
- **`experiments/`:** checked by `ruff check` and safety guards (`heldout24`, secrets, binaries), exempt from `ruff format`, `mypy` and architecture owner rules so exploration stays inside Git instead of escaping to `artifacts/`.

The [Glimmer workflows](../glimmer/README.md) are byte-pinned historical
inputs. Hashes, Python compilation, shell parsing, Ruff syntax and control-flow
rules, and repository safety checks cover those exact scripts. Their standalone
import roots and receipt hashes preclude combining or reformatting them.
Changing, deleting or adding a workflow fails the pin check. Maintained
Glimmer code and tests follow the same strict policy as the rest of BitDraft.

## Anti-devolution budgets

Enforced mechanically by [tools/check.py](../tools/check.py); every failure prints its exact fix:

| Surface | Budget |
| --- | --- |
| `AGENTS.md` / `CLAUDE.md` | Root only; ≤ 80 lines & ≤ 4 KB; `CLAUDE.md` == `@AGENTS.md\n` |
| `docs/` | ≤ 6 files, ≤ 250 lines each; all relative links/anchors and `docs/architecture.md` AST symbols must resolve |
| `results/` | ≤ 15 active dirs, ≤ 200 lines for new `result.md` (with `## Artifact disposition`), no new raw JSON/CSV/SVG/scripts |
| `experiments/` | ≤ 8 files (promote winners to `bitdraft/` with tests, delete finished probes) |
| `tasks/` | ≤ 5 active files, ≤ 150 lines for new tasks, 5-section template (`Goal`, `Authorized`, `Done when`, `State`, `Next`) |
| Safety | No `heldout24` leaks (and explicit guards preserved), no secrets, no tracked binaries or files > 300 KB (1 MB for `uv.lock`) |

## Writing tests

- Prefer tight oracle tests for math/binary formats (`tests/numerical/`) and thin real-IO seam tests through public entrypoints (`tests/test_seams.py`) using `tests/conftest.py` fixtures (`fake_llama_server`, `fake_tokenizer`, `fake_nvidia_smi`).
- All tests run inside one unified `.venv` (`uv sync --locked --group check --extra numerical --no-build`) with `CUDA_VISIBLE_DEVICES=""` by default.
