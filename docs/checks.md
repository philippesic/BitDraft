# Checks

## Commands

| Command | Use |
| --- | --- |
| `uv run --locked --no-sync --offline python tools/check.py` | Quick partial check while editing |
| `uv run --locked --no-sync --offline python tools/check.py --full` | Full commit gate (run by `.githooks/pre-commit`) |
| `uv run --locked --no-sync --offline python tools/check.py --self-test` | Rule proof corpus only |
| `uv run --locked --no-sync --offline python -m tools.doctor` | Environment, hook and receipt check |

Enable the local commit hook once per clone with `git config core.hooksPath .githooks`.

## Stages

| Stage | Covers |
| --- | --- |
| bootstrap | Python, tool and lock pins; configuration invariants; executable full-gate hook |
| repository | Tracked outputs, file size caps, secrets, ignored escapes, instruction files, diary names, task sections |
| comments | Comment/docstring ban and `policy/exceptions.toml` |
| ruff | Format and selected lint codes |
| mypy | Strict typing across the unified environment (`tests/numerical` relaxes `disallow_any_expr`) |
| architecture | Import direction, pure modules, owners, environment and clock access, entries |
| dependencies | Deptry, Vulture and declared tool use |
| documentation | Relative links/anchors, pinned evidence links, architecture symbol table |
| cpu | CPU pytest suite; `--full` also runs `tests/numerical/` and required test rosters |
| proofs | With `--full`: each rule in `policy/rules.toml` rejects its bad specimen and accepts its control |

## Comment ban

Python, shell, TOML, YAML, C/C++/CUDA, Dockerfile, ignore-file comments and docstrings fail. Markdown prose is allowed; fenced code blocks are checked. Necessary machine directives require an exact entry in `policy/exceptions.toml`.

## Adding things

New source files, tests, and docs are discovered automatically. `tests/numerical/test*.py` runs each `unittest.TestCase` class in parallel. Add critical tests to `policy/cpu-tests.toml` or `policy/numerical.toml`, and declare new `__main__` entries in `policy/commands.toml`.

## Configuration and evidence

`pyproject.toml` and `uv.lock` own dependency versions; `policy/toolchain.toml` pins Python and `uv`. The single unified `.venv` contains both `check` tools and the `numerical` extra (`uv sync --locked --group check --extra numerical --no-build`).

## Fixes

| Diagnostic | Fix |
| --- | --- |
| `COMMENT_*` | Delete the comment; move rationale to the topic doc |
| `LINT` | `.venv/bin/ruff format PATH` and fix the printed lint errors |
| `TYPES` | Fix the printed mypy errors; do not add `Any` or `type: ignore` |
| `ENV_OWNER` | Read environment variables only in `bitdraft/config.py` or `tools/config.py` |
| `TIMING_OWNER`, `SEEDED_RANDOM` | Use `bitdraft.clock` or pass an explicit seeded generator |
| `ARCH_*`, `IMPORTS` | Move code so imports follow `policy/boundaries.toml` |
| `OWNER_*` | Write through the owner module listed in [architecture](architecture.md) |
| `PUBLIC_ENTRY` | Declare the entry in `policy/commands.toml` or remove the main guard |
| `DOC_LINK`, `MAP_ENTRY` | Fix the link, anchor or architecture symbol |
| `EVIDENCE_PIN` | Use the pinned revision URL and register it in `policy/evidence.toml` |
| `REPO_DIARY` | Put conclusions in results, present behavior in docs, unfinished work in tasks |
| `REPO_TASK` | Start with `# ` title and keep `## Goal`, `## Authorized`, `## Done when`, `## State`, `## Next` in order |
| `INSTRUCTIONS_BUDGET` | Shorten AGENTS.md to 80 lines and 4,000 bytes |
| `REQUIRED_TESTS` | Read the pytest output above it; a test failed, was skipped or disappeared |
| `CHECK_CONFIG`, `PIN_*`, `STAGE_GATE`, `TYPE_CONFIG` | Restore the required configuration properties or resync the locked environment |
| `TYPE_*` | Fix the type error in the tool output; preserve strict typing |
| `FORMAT`, `F401`, `F821`, `I001`, `B006`, `UP006` | Run `.venv/bin/ruff check PATH` and `.venv/bin/ruff format --check PATH` |
| `DEP*`, `DEAD_CODE`, `UNUSED_TOOL` | Declare direct dependencies or remove unused imports, code or declarations |
| `EXCEPTION_*` | Remove a broad, stale or duplicate exception in `policy/exceptions.toml` |
| `INSTRUCTIONS_ROOT`, `CLAUDE_POINTER` | Keep sole authority in root AGENTS.md and make CLAUDE.md contain `@AGENTS.md\n` |
| `REPO_OUTPUTS` | Keep raw outputs outside tracked source; each result page needs `## Artifact disposition` |
| `REPO_LARGE` | Keep large artifacts outside tracked source |
| `REPO_SECRET` | Remove the credential from authored source without printing it |
| `REPO_IGNORED` | Remove the ignore or symlink escape hiding authored source |
| `RULE_PAIR`, `PROOF_*` | Inspect the named specimen and actual diagnostic; repair the validator |
| `POLICY_REVIEW` | Run the full check for a current CPU receipt |
| `VERIFY_*` | Supply matching finite token, label and mechanism evidence from the qualified runtime |
| `DISCOVERY_*` | Follow the declared discovery protocol and unique IDs in `policy/boundaries.toml` |
| `NULL_TOPICS`, `TOPIC_*`, `GROUP_PROPERTIES` | Preserve distinct missing topics and namespaced relationships |
| `HELDOUT_ROLE`, `UNKNOWN_ANCESTRY` | Never admit protected evaluation data into training, calibration or selection |
| `COUNT_*`, `CAPTURE_*`, `EXPOSURE_*` | Reconcile source counts, label boundaries and exposure against the declared intent |
| `DISK_*` | Supply separate current filesystem observations and satisfy the declared capacity |
| `SELECTION_*` | Preserve the earlier durable valid serving best until a complete comparable result improves it |
| `COMPARE_*` | Match machine, target, workload, controls and evidence before computing a comparison |
