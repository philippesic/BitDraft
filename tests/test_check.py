from pathlib import Path

from tools.check import (
    MAX_DOC_FILES,
    MAX_DOC_LINES,
    MAX_EXPERIMENT_FILES,
    MAX_RESULT_DIRS,
    MAX_RESULT_LINES,
    MAX_TASK_FILES,
    check_architecture,
    check_invariants,
    inventory,
)


def _minimal_tree() -> dict[str, bytes]:
    return {
        "AGENTS.md": b"# BitDraft\n",
        "CLAUDE.md": b"@AGENTS.md\n",
        ".githooks/pre-commit": b"#!/bin/sh\nexec ./check --full --staged\n",
        "docs/architecture.md": (
            b"# Architecture\n\n| Flow | State | Path | Symbol | Trigger |\n"
            b"| --- | --- | --- | --- | --- |\n"
            b"| cli | active | bitdraft/cli.py | main | CLI |\n"
        ),
        "bitdraft/cli.py": b"def main() -> int:\n    return 0\n",
        "bitdraft/data/bank.py": b"PROTECTED = {'heldout24'}\n",
        "bitdraft/data/protection.py": b"PROTECTED = {'heldout24'}\n",
        "bitdraft/model/shortlist.py": b"PROTECTED = {'heldout24'}\n",
        "bitdraft/train/dataset.py": b"PROTECTED = {'heldout24'}\n",
    }


def _codes(tree: dict[str, bytes], *, hook_executable: bool = True) -> set[str]:
    return {issue.code for issue in check_invariants(tree, hook_executable=hook_executable)}


def test_real_repo_passes_invariants() -> None:
    tree = inventory(Path.cwd())
    assert check_invariants(tree, hook_executable=True) == []


def test_architecture_boundaries_cycles_and_owners() -> None:
    assert {
        i.code for i in check_architecture({"bitdraft/model/x.py": "import bitdraft.eval.stats\n"})
    } == {"ARCH_BOUNDARY"}
    assert {
        i.code
        for i in check_architecture(
            {
                "bitdraft/model/x.py": "import bitdraft.bridge\n",
                "bitdraft/bridge.py": "import bitdraft.train.trainer\n",
            }
        )
    } == {"ARCH_BOUNDARY"}
    assert {
        i.code
        for i in check_architecture(
            {"bitdraft/a.py": "import bitdraft.b\n", "bitdraft/b.py": "import bitdraft.a\n"}
        )
    } == {"ARCH_CYCLE"}
    assert {
        i.code for i in check_architecture({"bitdraft/x.py": "import os\nx = os.getenv('A')\n"})
    } == {"ENV_OWNER"}
    assert check_architecture({"bitdraft/config.py": "import os\nx = os.getenv('A')\n"}) == []
    assert {
        i.code for i in check_architecture({"bitdraft/x.py": "import time\nx = time.monotonic()\n"})
    } == {"CLOCK_OWNER"}
    assert check_architecture({"bitdraft/clock.py": "import time\nx = time.monotonic()\n"}) == []
    assert {
        i.code
        for i in check_architecture({"bitdraft/x.py": "import random\nx = random.random()\n"})
    } == {"UNSEEDED_RNG"}
    assert (
        check_architecture({"bitdraft/x.py": "import random\nx = random.Random(7).random()\n"})
        == []
    )
    assert {
        i.code
        for i in check_architecture({"bitdraft/model/w1m.py": "def f():\n    open('x', 'w')\n"})
    } == {"PURE_MODEL"}
    assert {
        i.code for i in check_architecture({"bitdraft/x.py": "import sys\nsys.path.append('a')\n"})
    } == {"ARCH_SYSPATH"}
    assert {i.code for i in check_architecture({"bitdraft/x.py": "eval('1+1')\n"})} == {
        "ARCH_DYNAMIC"
    }


def test_experiments_lane_exempt_from_strict_owners() -> None:
    tree = _minimal_tree()
    tree["experiments/scratch.py"] = (
        b"import os, random, time\n"
        b"def main():\n"
        b"    return os.getenv('FOO'), time.time(), random.random()\n"
    )
    assert _codes(tree) == set()


def test_heldout_leak_and_guard_protection() -> None:
    tree = _minimal_tree()
    tree["bitdraft/train/trainer.py"] = b"NAME = 'heldout24'\n"
    assert "HELDOUT_LEAK" in _codes(tree)

    exp_tree = _minimal_tree()
    exp_tree["experiments/leak.py"] = b"PATH = 'artifacts/heldout24.json'\n"
    assert "HELDOUT_LEAK" in _codes(exp_tree)

    weak_tree = _minimal_tree()
    weak_tree["bitdraft/train/dataset.py"] = b"PROTECTED = set()\n"
    assert "HELDOUT_GUARD" in _codes(weak_tree)


def test_safety_secrets_binaries_hook_and_diary() -> None:
    tree = _minimal_tree()
    tree["bitdraft/bad.py"] = ("KEY = '-----BEGIN " + "RSA PRIVATE KEY-----'\n").encode()
    assert "SECRET_LEAK" in _codes(tree)

    bin_tree = _minimal_tree()
    bin_tree["weights.gguf"] = b"GGUF"
    assert "TRACKED_BINARY" in _codes(bin_tree)

    big_tree = _minimal_tree()
    big_tree["big.txt"] = b"a" * 300_001
    assert "FILE_TOO_LARGE" in _codes(big_tree)

    assert "HOOK_INVALID" in _codes(_minimal_tree(), hook_executable=False)

    diary_tree = _minimal_tree()
    diary_tree["STATUS.md"] = b"# Status\n"
    assert "DIARY_FILE" in _codes(diary_tree)


def test_doc_links_and_architecture_symbols() -> None:
    tree = _minimal_tree()
    tree["docs/guide.md"] = b"# Guide\n\nSee [missing](missing.md) and [bad](#nope).\n"
    assert "DOC_LINK" in _codes(tree)

    sym_tree = _minimal_tree()
    sym_tree["bitdraft/cli.py"] = b"def other() -> int:\n    return 0\n"
    assert "DOC_SYMBOL" in _codes(sym_tree)


def test_devolution_budgets() -> None:
    agents_tree = _minimal_tree()
    agents_tree["AGENTS.md"] = b"line\n" * 81
    assert "AGENTS_BUDGET" in _codes(agents_tree)

    mirror_tree = _minimal_tree()
    mirror_tree["CLAUDE.md"] = b"wrong\n"
    assert "CLAUDE_MIRROR" in _codes(mirror_tree)

    nested_tree = _minimal_tree()
    nested_tree["bitdraft/AGENTS.md"] = b"# Nested\n"
    assert "AGENTS_ROOT" in _codes(nested_tree)

    doc_count_tree = _minimal_tree()
    for i in range(MAX_DOC_FILES):
        doc_count_tree[f"docs/d{i}.md"] = b"# Doc\n"
    assert "DOC_BUDGET" in _codes(doc_count_tree)

    doc_len_tree = _minimal_tree()
    doc_len_tree["docs/long.md"] = b"line\n" * (MAX_DOC_LINES + 1)
    assert "DOC_BUDGET" in _codes(doc_len_tree)

    res_raw_tree = _minimal_tree()
    res_raw_tree["results/new-run/raw.json"] = b"{}\n"
    assert "RESULTS_RAW" in _codes(res_raw_tree)

    res_disp_tree = _minimal_tree()
    res_disp_tree["results/new-run/result.md"] = b"# Summary\n"
    assert "RESULTS_DISPOSITION" in _codes(res_disp_tree)

    res_len_tree = _minimal_tree()
    res_len_tree["results/new-run/result.md"] = (
        b"# Summary\n\n## Artifact disposition\n\nNone.\n" + b"x\n" * MAX_RESULT_LINES
    )
    assert "RESULTS_BUDGET" in _codes(res_len_tree)

    res_dirs_tree = _minimal_tree()
    for i in range(MAX_RESULT_DIRS + 1):
        res_dirs_tree[f"results/r{i}/result.md"] = (
            b"# Summary\n\n## Artifact disposition\n\nNone.\n"
        )
    assert "RESULTS_BUDGET" in _codes(res_dirs_tree)

    exp_tree = _minimal_tree()
    for i in range(MAX_EXPERIMENT_FILES + 1):
        exp_tree[f"experiments/e{i}.py"] = b"x = 1\n"
    assert "EXPERIMENTS_BUDGET" in _codes(exp_tree)

    task_fmt_tree = _minimal_tree()
    task_fmt_tree["tasks/bad.md"] = b"# Bad\n\n## Only\n"
    assert "TASK_FORMAT" in _codes(task_fmt_tree)

    task_cnt_tree = _minimal_tree()
    good_task = b"# T\n\n## Goal\nx\n## Authorized\nx\n## Done when\nx\n## State\nx\n## Next\nx\n"
    for i in range(MAX_TASK_FILES + 1):
        task_cnt_tree[f"tasks/t{i}.md"] = good_task
    assert "TASK_BUDGET" in _codes(task_cnt_tree)
