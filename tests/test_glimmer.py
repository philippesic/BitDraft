from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bitdraft.cli import main
from bitdraft.glimmer.evaluation import prefix_metrics
from bitdraft.glimmer.workspace import CATALOG, sources
from bitdraft.io import Record
from tools.check import check_invariants, pinned_workflows


def test_serving_audit_rejects_greedy_drift(tmp_path: Path) -> None:
    root = tmp_path / "artifacts/glimmer/serving/test"
    probe = Path(__file__).resolve().parents[1] / "native/glimmer/probes/serving.py"
    arm = "down-8-q4_0-gpu"
    cmd = [sys.executable, "-B", str(probe), "--audit", "test", arm]
    response = dict(tokens=[7], content="ok", stop=True, stop_type="limit", stopping_word="")
    for case in ("target-8-q4_0-gpu", arm):
        (root / case).mkdir(parents=True)
        for key in ("warm", "code", "lookup"):
            (root / case / f"{key}.json").write_text(json.dumps(dict(ids=[1], response=response)))
    subprocess.run(cmd, cwd=tmp_path, check=True)
    for field, value in (("tokens", [8]), ("stop_type", "eos")):
        row = dict(ids=[1], response={**response, field: value})
        (root / arm / "lookup.json").write_text(json.dumps(row))
        result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode and f"lookup {field} differ" in result.stderr


def test_stage_preserves_existing_assets_and_refuses_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    existing = root / "unrelated"
    existing.write_text("mine")
    args = ["glimmer", "stage", str(root)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["created"] == len(sources())
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["created"] == 0
    target = root / "recovery/candidate-replay/queue"
    assert target.stat().st_mode & 0o100
    assert (root / "recovery/fast-writer/inputs.py").is_file()
    assert (root / "recovery/official-run/env").is_file()
    target.write_text("local edits")
    with pytest.raises(ValueError, match="conflict"):
        main(args)
    assert target.read_text() == "local edits" and existing.read_text() == "mine"
    target.unlink()
    target.symlink_to(existing)
    with pytest.raises(ValueError, match="symlink"):
        main(args)
    assert existing.read_text() == "mine"


def test_immutable_workflows_compile_and_reject_changes() -> None:
    manifest = "glimmer/workflows.sha256"
    tree = {manifest: (CATALOG / "workflows.sha256").read_bytes()}
    for entry in sources():
        path = CATALOG / "workflows" / entry.path
        body = path.read_bytes()
        tree["glimmer/workflows/" + str(entry.path)] = body
        if path.suffix == ".py":
            compile(body, str(path), "exec")
        if body.startswith((b"#!/bin/bash", b"#!/usr/bin/env bash")) or path.suffix == ".sh":
            subprocess.run(["bash", "-n", path], check=True)
    assert pinned_workflows(tree) == set(tree) - {manifest}
    key = "glimmer/workflows/recovery/fast-writer/main.py"
    tree[key] += b"\n"
    assert key not in pinned_workflows(tree)
    assert any(e.code == "GLIMMER_SOURCE" for e in check_invariants(tree))


def test_selector_uses_ordered_prefix_and_coverage() -> None:
    row: Record = {
        "width": 4,
        "selector": [0, 1, 2],
        "unary": [1, 1, 2],
        "candidates": [list(range(16))] * 3,
        "decisions": [[int(i == slot) for i in range(16)] for slot in range(3)],
    }
    assert prefix_metrics(row, [0, 2, 3]) == dict(
        starts=1, selected=1, unary=0, ceiling=3, covered_miss=1, absent_miss=0, full=0
    )
    assert prefix_metrics(row, [0, 17, 2])["absent_miss"] == 1
    assert prefix_metrics(row, [0, 1, 2])["full"] == 1
    with pytest.raises(ValueError, match="walk"):
        prefix_metrics({**row, "selector": [1, 1, 2]}, [0, 1, 2])
    with pytest.raises(ValueError, match="top-16"):
        prefix_metrics({**row, "candidates": [[0] * 16] * 3}, [0, 1, 2])


def test_incomplete_replay_rejected(tmp_path: Path) -> None:
    (tmp_path / "receipt.json").write_text(json.dumps({"candidate": "a", "index": "changed"}))
    (tmp_path / "pin").write_text("a")
    with pytest.raises(ValueError, match="receipt"):
        main(["glimmer", "score", str(tmp_path)])
