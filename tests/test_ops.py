from __future__ import annotations

import errno
import fcntl
import http.server
import json
import os
import shutil
import signal
import subprocess
import textwrap
import threading
from pathlib import Path
from typing import Any, cast

import pytest

from bitdraft.clock import now
from bitdraft.config import TrainConfig
from bitdraft.data.protection import canonical_identity
from bitdraft.data.sources import ADAPTERS, TRAINING_FILES
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    integer,
    read_json,
    record,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)
from bitdraft.ops import manifest as ops_manifest
from bitdraft.ops import runner as ops_runner
from bitdraft.ops.backup import (
    BackupStore,
    collect_replay_local_refs,
    compute_progress,
    select_artifacts,
)
from bitdraft.ops.cli import main as ops_main
from bitdraft.ops.cloud import (
    COLAB_CHUNK_SCHEMA,
    GCP_LAUNCH_SCHEMA,
    GcpPreemptionWatcher,
    validate_colab_chunk_spec,
    validate_gcp_launch_spec,
)
from bitdraft.ops.manifest import (
    PLAN_SCHEMA,
    ArtifactSelection,
    ConcurrentWriteError,
    ShutdownDeadline,
    StepSpec,
    code_fingerprint,
    copy_file_durable,
    stage_workspace,
    verify_workspace,
)
from bitdraft.ops.remote import (
    REMOTE_POINTER_KEY,
    REMOTE_POINTER_SCHEMA,
    GcsCliTransport,
    PreconditionFailedError,
    RemoteConflictError,
    RemoteObject,
    RemoteSyncer,
    RemoteSyncError,
    RemoteSyncTimeoutError,
)
from bitdraft.ops.runner import jobwatch_command, run_workspace, workspace_status


def _fake_repo(tmp: Path) -> Path:
    repo = tmp / "fake-repo"
    (repo / "bitdraft").mkdir(parents=True)
    (repo / "bitdraft" / "__init__.py").write_text("VERSION = 1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname = "bitdraft"\n', encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    return repo


def _minimal_plan(
    *,
    run_id: str = "ops-unit-01",
    inputs: list[Record] | None = None,
    steps: list[Record] | None = None,
    backup: Record | None = None,
    policy: Record | None = None,
) -> Record:
    return {
        "schema": PLAN_SCHEMA,
        "run_id": run_id,
        "description": "Unit test plan",
        "inputs": inputs or [],
        "steps": steps
        or [
            {
                "id": "step-a",
                "kind": "bitdraft",
                "command": "replay-agreement",
                "args": ["{work_root}/a", "{work_root}/b"],
                "output": "out-a",
            }
        ],
        "backup": backup
        or {
            "artifacts": {
                "include": ["inputs/**", "out-a/**"],
                "exclude": ["**/*.f16"],
                "required": ["ops/stage-manifest.json"],
            },
            "keep_generations": 2,
            "on_checkpoint": True,
            "poll_seconds": 0.1,
        },
        "policy": policy or {"threads": 2, "grace_seconds": 5.0},
    }


def test_fingerprint_stage_verify_and_mismatch_refusals(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    fp1 = code_fingerprint(repo)
    fp2 = code_fingerprint(repo)
    assert fp1 == fp2
    assert fp1["file_count"] == 3

    src_file = tmp_path / "src-model.bin"
    src_file.write_bytes(b"model-payload-v1")
    ext_file = tmp_path / "ext-cache.bin"
    ext_file.write_bytes(b"external-weights-v1")
    tree_dir = tmp_path / "src-tree"
    tree_dir.mkdir()
    (tree_dir / "a.json").write_text('{"a": 1}\n', encoding="utf-8")
    (tree_dir / "sub").mkdir()
    (tree_dir / "sub" / "b.txt").write_text("hello\n", encoding="utf-8")

    plan_path = write_json(
        tmp_path / "plan.json",
        _minimal_plan(
            inputs=[
                {
                    "name": "model",
                    "source": str(src_file),
                    "mode": "copy",
                    "dest": "inputs/model.bin",
                    "sha256": sha256_file(src_file),
                    "bytes": src_file.stat().st_size,
                },
                {
                    "name": "corpus",
                    "source": str(tree_dir),
                    "mode": "copy",
                    "kind": "tree",
                    "dest": "inputs/corpus",
                },
                {
                    "name": "base",
                    "source": str(ext_file),
                    "mode": "external",
                    "sha256": sha256_file(ext_file),
                },
            ]
        ),
    )

    work = tmp_path / "work-a"
    staged = stage_workspace(plan_path, work, repo_root=repo)
    assert staged["status"] == "staged"
    assert staged["staged_inputs"] == 2
    assert staged["external_pins"] == 1

    verified = verify_workspace(work, repo_root=repo)
    assert verified["status"] == "verified"
    assert verified["verified_files"] == 3
    assert verified["external_inputs"] == 1

    # Refuses staging into non-empty root.
    with pytest.raises(ValueError, match="non-empty"):
        stage_workspace(plan_path, work, repo_root=repo)

    # Fails closed on wrong pinned sha256 during stage.
    bad_pin = write_json(
        tmp_path / "bad-pin.json",
        _minimal_plan(
            inputs=[
                {
                    "name": "model",
                    "source": str(src_file),
                    "mode": "copy",
                    "dest": "inputs/model.bin",
                    "sha256": "0" * 64,
                }
            ]
        ),
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        stage_workspace(bad_pin, tmp_path / "work-bad-pin", repo_root=repo)

    # Refuses disallowed command, secret env vars, and keep_generations < 2.
    bad_cmd = write_json(
        tmp_path / "bad-cmd.json",
        _minimal_plan(
            steps=[
                {
                    "id": "s",
                    "kind": "bitdraft",
                    "command": "rm-rf",
                    "args": [],
                    "output": "o",
                }
            ]
        ),
    )
    with pytest.raises(ValueError, match="disallowed"):
        stage_workspace(bad_cmd, tmp_path / "w1", repo_root=repo)

    bad_env = write_json(
        tmp_path / "bad-env.json",
        _minimal_plan(
            steps=[
                {
                    "id": "s",
                    "kind": "bitdraft",
                    "command": "replay-agreement",
                    "args": [],
                    "output": "o",
                    "env": {"HF_API_KEY": "nope"},
                }
            ]
        ),
    )
    with pytest.raises(ValueError, match="secret-like"):
        stage_workspace(bad_env, tmp_path / "w2", repo_root=repo)

    bad_keep = write_json(
        tmp_path / "bad-keep.json",
        _minimal_plan(
            backup={
                "artifacts": {"include": ["inputs/**"]},
                "keep_generations": 1,
            }
        ),
    )
    with pytest.raises(ValueError, match="keep_generations"):
        stage_workspace(bad_keep, tmp_path / "w3", repo_root=repo)

    # Refuses sensitive files and symlinks.
    secret_file = tmp_path / ".env"
    secret_file.write_text("X=1\n", encoding="utf-8")
    sec_plan = write_json(
        tmp_path / "sec.json",
        _minimal_plan(
            inputs=[{"name": "s", "source": str(secret_file), "mode": "copy", "dest": "inputs/x"}]
        ),
    )
    with pytest.raises(ValueError, match="sensitive"):
        stage_workspace(sec_plan, tmp_path / "w4", repo_root=repo)

    # Fails closed on staged file corruption.
    model_copy = work / "inputs" / "model.bin"
    original_bytes = model_copy.read_bytes()
    model_copy.write_bytes(b"model-payload-v2")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_workspace(work, repo_root=repo)
    model_copy.write_bytes(original_bytes)

    # Fails closed on external file corruption.
    ext_orig = ext_file.read_bytes()
    ext_file.write_bytes(b"external-weights-XX")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_workspace(work, repo_root=repo)
    ext_file.write_bytes(ext_orig)

    # Hardlink staging mode works on same filesystem and pins exact sha256.
    hl_plan = write_json(
        tmp_path / "hl-plan.json",
        _minimal_plan(
            inputs=[
                {
                    "name": "model",
                    "source": str(src_file),
                    "mode": "hardlink",
                    "dest": "inputs/model.bin",
                    "sha256": sha256_file(src_file),
                }
            ]
        ),
    )
    hl_work = tmp_path / "work-hardlink"
    assert stage_workspace(hl_plan, hl_work, repo_root=repo)["status"] == "staged"
    assert verify_workspace(hl_work, repo_root=repo)["status"] == "verified"

    # require_clean_git fails closed when repository has no clean git metadata.
    clean_git_plan = write_json(
        tmp_path / "clean-git.json",
        _minimal_plan(policy={"require_clean_git": True}),
    )
    with pytest.raises(ValueError, match="require_clean_git"):
        stage_workspace(clean_git_plan, tmp_path / "work-clean-git", repo_root=repo)

    # Fails closed on code fingerprint drift unless explicitly allowed.
    (repo / "bitdraft" / "__init__.py").write_text("VERSION = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="code fingerprint mismatch"):
        verify_workspace(work, repo_root=repo)
    assert verify_workspace(work, repo_root=repo, allow_code_change=True)["status"] == "verified"


def test_explicit_artifact_selection_and_safety(tmp_path: Path) -> None:
    work = tmp_path / "work"
    (work / "ops").mkdir(parents=True)
    (work / "ops" / "stage-manifest.json").write_text("{}\n", encoding="utf-8")
    (work / "train" / "checkpoints").mkdir(parents=True)
    for step in (1, 2, 3):
        (work / "train" / "checkpoints" / f"step-{step:07d}.pt").write_bytes(b"ckpt-" * 10)
    (work / "train" / "checkpoints" / ".tmp-partial.pt").write_bytes(b"tmp")
    (work / "raw").mkdir()
    (work / "raw" / "layer-2.f16").write_bytes(b"huge-ephemeral")

    sel = ArtifactSelection(
        include=("train/checkpoints/step-*.pt", "raw/**"),
        exclude=("**/*.f16",),
        required=("train/checkpoints/step-*.pt", "ops/stage-manifest.json"),
        latest_only={"train/checkpoints/step-*.pt": 2},
    )
    picked = [p.as_posix() for p in select_artifacts(work, sel)]
    assert "train/checkpoints/step-0000001.pt" not in picked
    assert "train/checkpoints/step-0000002.pt" in picked
    assert "train/checkpoints/step-0000003.pt" in picked
    assert "train/checkpoints/.tmp-partial.pt" not in picked
    assert "raw/layer-2.f16" not in picked

    # Fails closed if required artifact is missing or empty.
    with pytest.raises(ValueError, match="required backup artifact missing"):
        select_artifacts(
            work, ArtifactSelection(include=("raw/**",), required=("train/result.json",))
        )
    empty_file = work / "train" / "empty.json"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        select_artifacts(
            work,
            ArtifactSelection(include=("train/empty.json",), required=("train/empty.json",)),
        )

    # Fails closed on max_bytes cap.
    with pytest.raises(ValueError, match="exceed max_bytes"):
        select_artifacts(
            work,
            ArtifactSelection(include=("train/checkpoints/step-*.pt",), max_bytes=10),
        )

    # Fails closed on sensitive content or escaping symlink.
    (work / "train" / "leak.txt").write_text(
        "-----BEGIN " + "RSA PRIVATE KEY-----\nabc\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="secret material"):
        select_artifacts(work, ArtifactSelection(include=("train/leak.txt",)))

    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    os.symlink(outside, work / "train" / "escape.txt")
    with pytest.raises(ValueError, match="symlink refused"):
        select_artifacts(work, ArtifactSelection(include=("train/escape.txt",)))


def test_atomic_backup_torn_faults_corruption_mismatch_and_restore(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "input.txt"
    src.write_text("pinned-input-v1\n", encoding="utf-8")
    ext = tmp_path / "ext-a" / "base.gguf"
    ext.parent.mkdir()
    ext.write_bytes(b"external-model-bytes")

    plan_path = write_json(
        tmp_path / "plan.json",
        _minimal_plan(
            run_id="durable-01",
            steps=[
                dict(
                    id="step-a",
                    kind="bitdraft",
                    command="replay-agreement",
                    output="out-a",
                    expected_outputs=["out-a/ckpt.bin"],
                )
            ],
            inputs=[
                {"name": "in1", "source": str(src), "mode": "copy", "dest": "inputs/in1.txt"},
                {"name": "base", "source": str(ext), "mode": "external"},
            ],
            backup={
                "artifacts": {
                    "include": ["inputs/**", "out-a/**"],
                    "required": ["ops/stage-manifest.json", "inputs/in1.txt"],
                },
                "keep_generations": 2,
            },
        ),
    )
    work = tmp_path / "work-a"
    stage_workspace(plan_path, work, repo_root=repo)

    # Refuses non-separate backup roots.
    with pytest.raises(ValueError, match="strictly separate"):
        BackupStore(work / "nested-backup").backup(
            work, selection=ArtifactSelection(include=("inputs/**",))
        )

    backup_root = tmp_path / "separate-storage"
    store = BackupStore(backup_root)
    sel = ArtifactSelection(
        include=("inputs/**", "out-a/**"),
        required=("ops/stage-manifest.json", "inputs/in1.txt"),
    )

    # Gen 1: initial staged backup.
    r1 = store.backup(work, selection=sel, reason="initial")
    assert r1["status"] == "backed_up"
    gen1 = string(r1["gen_id"])

    # Repeat unchanged backup is idempotent.
    r1_rep = store.backup(work, selection=sel, reason="repeat")
    assert r1_rep["status"] == "unchanged"
    assert r1_rep["gen_id"] == gen1

    # Advance progress and simulate preemption / torn backup at EVERY atomic phase.
    (work / "out-a").mkdir()
    (work / "out-a" / "ckpt.bin").write_bytes(b"step-2-weights")
    state = read_json(work / "ops" / "state.json")
    record(state["steps"])["step-a"] = {"status": "running", "updates": 2}
    write_json(work / "ops" / "state.json", state)

    for stage_name in (
        "mid_copy",
        "after_copy_before_manifest",
        "after_manifest_before_rename",
        "after_rename_before_pointer",
    ):

        def _boom(phase: str, _path: Path, target: str = stage_name) -> None:
            if phase == target:
                raise RuntimeError(f"simulated preemption at {phase}")

        with pytest.raises(RuntimeError, match="simulated preemption"):
            store.backup(work, selection=sel, reason=f"fault-{stage_name}", _fault_hook=_boom)

        # Previous known-good gen1 MUST still verify cleanly after every torn backup!
        verified_after = store.verify()
        assert verified_after["gen_id"] == gen1
        if stage_name != "after_rename_before_pointer":
            assert len(sequence(store.inspect()["orphaned_staging"])) >= 1

    # Clean backup sweeps abandoned staging dirs under lock and commits with monotonic seq.
    r2 = store.backup(work, selection=sel, reason="ckpt-2")
    assert r2["status"] == "backed_up"
    gen2 = string(r2["gen_id"])
    assert integer(r2["seq"]) > integer(r1["seq"])
    info = store.inspect()
    assert info["status"] == "ok"
    assert info["current"] == gen2
    assert info["previous"] == gen1
    assert sequence(info["orphaned_staging"]) == []

    # Identity mismatch (different run_id) fails closed.
    other_plan = write_json(
        tmp_path / "other.json",
        _minimal_plan(
            run_id="other-run-99",
            inputs=[{"name": "in1", "source": str(src), "mode": "copy", "dest": "inputs/in1.txt"}],
        ),
    )
    other_work = tmp_path / "work-other"
    stage_workspace(other_plan, other_work, repo_root=repo)
    with pytest.raises(ValueError, match="identity mismatch"):
        store.backup(other_work, selection=sel, reason="wrong-run")

    # Progress regression (stale work root behind backup) fails closed.
    stale_work = tmp_path / "work-stale"
    stage_workspace(plan_path, stale_work, repo_root=repo)
    with pytest.raises(ValueError, match="progress regression"):
        store.backup(stale_work, selection=sel, reason="stale-host")

    # Gen 3 prunes gen1 while preserving gen2 as previous known-good.
    (work / "out-a" / "ckpt.bin").write_bytes(b"step-4-weights")
    record(state["steps"])["step-a"] = {
        "status": "completed",
        "updates": 4,
        "outputs": [file_ref(work / "out-a/ckpt.bin", base=work)],
    }
    write_json(work / "ops" / "state.json", state)
    r3 = store.backup(work, selection=sel, reason="ckpt-4", keep_generations=2)
    gen3 = string(r3["gen_id"])
    assert not (backup_root / "generations" / gen1).exists()
    assert (backup_root / "generations" / gen2).is_dir()
    assert (backup_root / "generations" / gen3).is_dir()

    status_args = ["status", "--backup", str(backup_root)]
    assert ops_main(status_args) == 0
    current = backup_root / "current.json"
    pointer = read_json(current)
    previous = backup_root / "previous.json"
    fallback = read_json(previous)
    write_json(previous, pointer)
    assert store.inspect()["status"] == "degraded"
    write_json(previous, fallback)
    for broken in (
        {"generation_sha256": "0" * 64},
        {"progress": {"completed_steps": 0, "train_updates": 0}},
        {"seq": 0},
        {"gen_id": "gen-999999-missing"},
    ):
        write_json(current, pointer | broken)
        assert store.inspect()["status"] == "degraded"
        with pytest.raises(ValueError):
            store.verify()
        with pytest.raises(ValueError):
            store.backup(work, selection=sel)
        assert store.verify(generation=gen2)["gen_id"] == gen2
    current.unlink()
    assert ops_main(status_args) == 1
    with pytest.raises(ValueError, match="missing current"):
        store.backup(work, selection=sel)
    write_json(current, pointer)
    assert ops_main(status_args) == 0

    # Corrupt latest generation gen3 -> default verify & restore FAIL CLOSED and name intact gen2!
    corrupt_target = backup_root / "generations" / gen3 / "files" / "out-a" / "ckpt.bin"
    corrupt_target.write_bytes(b"CORRUPTED-BITS")
    assert store.inspect()["status"] == "degraded"
    assert ops_main(status_args) == 1
    assert ops_main([*status_args, "--human"]) == 1
    with pytest.raises(ValueError, match="corrupted file"):
        store.verify()
    with pytest.raises(ValueError, match=gen2):
        store.restore(tmp_path / "dest-fail", repo_root=repo)
    assert not (tmp_path / "dest-fail").exists()

    # Also corrupt current.json itself -> explicit restore of previous known-good gen2 STILL works!
    (backup_root / "current.json").write_text("{corrupt", encoding="utf-8")
    ext_b = tmp_path / "ext-b" / "relocated-base.gguf"
    ext_b.parent.mkdir()
    ext_b.write_bytes(b"external-model-bytes")

    # Missing or wrong external binding fails closed before creating dest.
    with pytest.raises(ValueError, match="requires explicit --input"):
        store.restore(tmp_path / "dest-no-ext", generation=gen2, repo_root=repo)
    wrong_ext = tmp_path / "wrong.gguf"
    wrong_ext.write_bytes(b"wrong-bytes-same-len")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        store.restore(
            tmp_path / "dest-bad-ext",
            generation=gen2,
            external_bindings={"base": wrong_ext},
            repo_root=repo,
        )
    assert not (tmp_path / "dest-bad-ext").exists()

    # Explicit restore of preserved previous known-good gen2 into a brand-new working root succeeds!
    dest_b = tmp_path / "brand-new-root-b"
    restored = store.restore(
        dest_b,
        generation=gen2,
        external_bindings={"base": ext_b},
        repo_root=repo,
    )
    assert restored["status"] == "restored"
    assert restored["gen_id"] == gen2
    assert (dest_b / "out-a" / "ckpt.bin").read_bytes() == b"step-2-weights"
    assert verify_workspace(dest_b, repo_root=repo)["status"] == "verified"


def _checkpoint_run(
    tmp_path: Path,
    *,
    interrupt_at: int | None = None,
    backup_after: bool = True,
    first: int = 1,
) -> tuple[Path, Path, BackupStore]:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, os, signal, sys
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            cfg = json.loads(config.read_text())
            checkpoints = out / "checkpoints"
            checkpoints.mkdir(parents=True, exist_ok=True)
            if cfg.get("mode") == "resume":
                parent_bytes = (config.parent / cfg["parent"]["path"]).read_bytes()
                assert parent_bytes in (b"update-1", b"update-2")
                (out / "resumed").write_bytes(parent_bytes)
            else:
                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
                (out / "pid").write_text(str(os.getpid()))
                for update in range(cfg["first"], 3):
                    tmp = checkpoints / ".tmp-checkpoint"
                    tmp.write_text(f"update-{update}")
                    tmp.replace(checkpoints / f"step-{update:07d}.pt")
                    (checkpoints / f"step-{update-1:07d}.pt").unlink(missing_ok=True)
                    assert signal.sigtimedwait({signal.SIGUSR1}, 10)
            (checkpoints / "step-0000002.pt").write_bytes(b"update-2")
            exp_bytes = b"GGUF-export"
            (out / "model.gguf").write_bytes(exp_bytes)
            import hashlib
            (out / "result.json").write_text(json.dumps({
                "outcome": "budget-reached", "updates": 2,
                "checkpoint": "checkpoints/step-0000002.pt",
                "export": {
                    "path": "model.gguf",
                    "bytes": len(exp_bytes),
                    "sha256": hashlib.sha256(exp_bytes).hexdigest(),
                },
            }))
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "config.json", {"budget": {"updates": 2}, "first": first})
    plan = _minimal_plan(
        inputs=[{"name": "cfg", "source": "config.json", "dest": "inputs/config.json"}],
        steps=[
            {
                "id": "fit",
                "kind": "train",
                "output": "out-a",
                "config": "inputs/config.json",
                "backup_after": backup_after,
            }
        ],
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    seen: list[int] = []

    def release(_step: str, update: int, path: Path) -> None:
        seen.append(update)
        if interrupt_at is not None and update == interrupt_at:
            signal.raise_signal(signal.SIGTERM)
        else:
            os.kill(int((path.parents[1] / "pid").read_text()), signal.SIGUSR1)

    result = run_workspace(
        work, backup_root=store.root, repo_root=repo, _on_checkpoint_hook=release
    )
    if interrupt_at is not None:
        assert result["status"] == "interrupted"
        assert result["exit_code"] == 75
        assert seen == list(range(first, interrupt_at + 1))
    else:
        assert result["status"] == "completed"
        assert seen == list(range(first, 3))
    return repo, work, store


def test_checkpoint_fallback_can_finish_after_newest_is_lost(tmp_path: Path) -> None:
    repo, work, store = _checkpoint_run(tmp_path)
    current = store.verify()
    assert current["progress"] == {"completed_steps": 1, "train_updates": 2}
    previous = string(store.inspect()["previous"])
    (store.generations_dir / string(current["gen_id"]) / "files/out-a/model.gguf").write_bytes(
        b"broken"
    )
    dest = tmp_path / "restored"
    with pytest.raises(ValueError, match=previous):
        store.restore(dest, repo_root=repo)
    assert not dest.exists()
    store.restore(dest, generation=previous, repo_root=repo)
    assert verify_workspace(dest, repo_root=repo)["completed_steps"] == 0
    work.rename(tmp_path / "offline")
    assert (
        run_workspace(dest, repo_root=repo, backup_root=tmp_path / "new-store")["status"]
        == "completed"
    )
    assert (dest / "out-a/resumed").read_bytes() == b"update-2"
    assert store.verify(generation=previous)["progress"] == {
        "completed_steps": 0,
        "train_updates": 2,
    }


@pytest.mark.parametrize("first", [1, 2])
def test_checkpoint_interruption_at_budget_recovers_and_guards_corruption_and_overshoot(
    tmp_path: Path, first: int
) -> None:
    repo, work, store = _checkpoint_run(tmp_path, interrupt_at=2, first=first)
    # C02: checkpoint at step_num == target_updates (without result.json) is backed up as incomplete.
    assert store.verify()["progress"] == {"completed_steps": 0, "train_updates": 2}
    final = work / "out-a/checkpoints/step-0000002.pt"
    orig_bytes = final.read_bytes()

    # Corrupted checkpoint at target_updates still fails closed.
    final.write_bytes(b"update-X")
    with pytest.raises(ValueError, match="sha256 mismatch for checkpoint"):
        run_workspace(work, repo_root=repo)

    # Missing checkpoint at target_updates still fails closed.
    final.unlink()
    with pytest.raises(ValueError, match="missing recorded checkpoint"):
        run_workspace(work, repo_root=repo)

    # Overshoot (step_num > target_updates) still fails closed.
    final.write_bytes(orig_bytes)
    overshoot = work / "out-a/checkpoints/step-0000003.pt"
    overshoot.write_bytes(b"update-3")
    with pytest.raises(ValueError, match="exceeds target updates"):
        run_workspace(work, repo_root=repo)
    overshoot.unlink()

    # Intact authenticated checkpoint at target_updates recovers via exact resume finalization!
    recovered = run_workspace(work, repo_root=repo, backup_root=store.root)
    assert recovered["status"] == "completed"
    assert (work / "out-a/resumed").read_bytes() == b"update-2"
    assert read_json(work / "out-a/result.json")["outcome"] == "budget-reached"
    assert store.verify()["progress"] == {"completed_steps": 1, "train_updates": 2}


def test_checkpoint_backup_rechecks_selection_on_live_retry(tmp_path: Path) -> None:
    repo, _, store = _checkpoint_run(tmp_path, interrupt_at=1)
    before = store.verify()
    assert before["progress"] == {"completed_steps": 0, "train_updates": 1}
    before_seq = integer(before["seq"])
    dest = tmp_path / "retry"
    store.restore(dest, repo_root=repo)
    overshoot = dest / "out-a/checkpoints/step-0000003.pt"

    def publish(phase: str, _staging: Path) -> None:
        if phase == "mid_copy" and not overshoot.exists():
            overshoot.write_bytes(b"update-3")
            raise FileNotFoundError("checkpoint rotated")

    selection = ArtifactSelection(
        include=("inputs/**", "out-a/**"), latest_only={"out-a/checkpoints/*.pt": 1}
    )
    with pytest.raises(ValueError, match="exceeds target updates"):
        store.backup(dest, selection=selection, live_retry=1, _fault_hook=publish)
    assert overshoot.exists()
    assert store.verify()["seq"] == before_seq


def test_backup_validates_copied_state_plan_and_completed_pins(tmp_path: Path) -> None:
    repo, work, store = _checkpoint_run(tmp_path, interrupt_at=1)
    before_seq = integer(store.verify()["seq"])
    # Complete work locally without touching store so store remains at (0, 1).
    assert run_workspace(work, repo_root=repo)["status"] == "completed"
    selection = ArtifactSelection(include=("inputs/**", "out-a/**"))
    dest = tmp_path / "manual"
    store.restore(dest, repo_root=repo)
    state_path = dest / "ops/state.json"
    original = read_json(state_path)
    completed = read_json(work / "ops/state.json")
    fit = record(record(completed["steps"])["fit"])
    plan_path = dest / "ops/plan.json"
    drift = read_json(plan_path)
    record(sequence(drift["steps"])[0])["output"] = "other"

    def advance(phase: str, _path: Path) -> None:
        if phase == "mid_copy":
            write_json(state_path, completed)

    def change_plan(phase: str, _path: Path) -> None:
        if phase == "mid_copy":
            write_json(plan_path, drift)

    with pytest.raises(ValueError, match="missing recorded checkpoint"):
        store.backup(dest, selection=selection, _fault_hook=advance)
    write_json(state_path, original)
    with pytest.raises(ValueError, match="plan.json"):
        store.backup(dest, selection=selection, _fault_hook=change_plan)
    with pytest.raises(ValueError, match="plan.json"):
        ops_main(["backup", str(dest), str(store.root)])

    outputs = fit.pop("outputs")
    write_json(work / "ops/state.json", completed)
    with pytest.raises(ValueError, match="outputs receipt"):
        store.backup(work, selection=selection)
    fit["outputs"] = outputs
    write_json(work / "ops/state.json", completed)
    (work / "out-a/model.gguf").write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupted pinned"):
        store.backup(work, selection=selection)
    assert store.verify()["seq"] == before_seq


def test_backup_rotation_requires_pinned_or_strictly_newer_checkpoint(tmp_path: Path) -> None:
    repo, _, store = _checkpoint_run(tmp_path, interrupt_at=1)
    work = tmp_path / "rotate"
    store.restore(work, repo_root=repo)
    state_path = work / "ops/state.json"
    newer_state = read_json(state_path)
    older_state = read_json(state_path)
    fit = record(record(older_state["steps"])["fit"])
    new = work / "out-a/checkpoints/step-0000001.pt"
    old = new.with_name("step-0000000.pt")
    old.write_bytes(b"update-0")
    fit.update(updates=0, latest_checkpoint=file_ref(old, base=work))
    write_json(state_path, older_state)
    selection = ArtifactSelection(
        include=("inputs/**", "out-a/**"), latest_only={"out-a/checkpoints/*.pt": 1}
    )
    candidate = BackupStore(tmp_path / "candidate")
    first = candidate.backup(work, selection=selection)
    assert first["progress"] == {"completed_steps": 0, "train_updates": 1}
    restored = tmp_path / "newer"
    candidate.restore(restored, repo_root=repo)
    assert verify_workspace(restored, repo_root=repo)["status"] == "verified"
    assert record(workspace_status(work_root=restored)["work"])["progress"] == first["progress"]

    def advance(phase: str, _staging: Path) -> None:
        if phase == "mid_copy":
            write_json(state_path, newer_state)

    result = candidate.backup(work, selection=selection, _fault_hook=advance)
    assert result["progress"] == {"completed_steps": 0, "train_updates": 1}
    write_json(state_path, older_state)
    new.unlink()
    with pytest.raises(ValueError, match="progress regression"):
        candidate.backup(work, selection=selection)
    with pytest.raises(ValueError, match="behind backup store"):
        run_workspace(work, repo_root=repo, backup_root=candidate.root)
    attempts = []

    def rotate(phase: str, _staging: Path) -> None:
        if phase == "mid_copy":
            attempts.append(phase)
        if phase == "mid_copy" and old.exists():
            new.write_bytes(b"update-1")
            old.unlink()
            write_json(state_path, newer_state)

    result = candidate.backup(work, selection=selection, live_retry=1, _fault_hook=rotate)
    assert result["status"] == "unchanged"
    assert len(attempts) == 2
    assert candidate.verify()["seq"] == 2
    new.write_bytes(b"update-X")
    with pytest.raises(ValueError, match="corrupted pinned"):
        candidate.backup(work, selection=selection)
    new.unlink()
    with pytest.raises(ValueError, match="missing recorded checkpoint"):
        candidate.backup(work, selection=selection, live_retry=1)
    assert candidate.verify()["seq"] == 2
    assert (
        run_workspace(restored, repo_root=repo, backup_root=candidate.root)["status"] == "completed"
    )
    assert (restored / "out-a/resumed").exists()


def test_missing_or_changed_staged_inputs_never_rotate(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree/rows").write_bytes(b"rows")
    (tmp_path / "config").write_bytes(b"cfg")
    plan = _minimal_plan(
        inputs=[
            {"name": "cfg", "source": "config", "dest": "inputs/config"},
            {"name": "data", "source": "tree", "kind": "tree", "dest": "inputs/tree"},
        ]
    )
    work = tmp_path / "work"
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    store = BackupStore(tmp_path / "store")
    selection = ArtifactSelection(include=("inputs/**",))
    seed = store.backup(work, selection=selection)
    for rel in ("inputs/config", "inputs/tree/rows"):
        path = work / rel
        payload = path.read_bytes()
        path.unlink()
        with pytest.raises(ValueError, match="missing staged input"):
            store.backup(work, selection=selection)
        path.write_bytes(payload.upper())
        with pytest.raises(ValueError, match="sha256 mismatch for staged input"):
            store.backup(work, selection=selection)
        path.write_bytes(payload)
    assert store.verify()["gen_id"] == seed["gen_id"]
    assert store.inspect()["previous"] is None
    dest = tmp_path / "restored"
    store.restore(dest, repo_root=repo)
    assert verify_workspace(dest, repo_root=repo)["verified_files"] == 2


@pytest.mark.parametrize("capture", [True, False])
def test_completed_command_needs_its_receipt(tmp_path: Path, capture: bool) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft/__main__.py").write_text(
        "from pathlib import Path\nimport sys\nout = Path(sys.argv[-1])\n"
        "out.mkdir()\n(out/'body').write_text('ok')\nprint('{\"ok\": true}')\n"
    )
    step: Record = dict(
        id="cmd", kind="bitdraft", command="replay-agreement", args=["{step_out}"], output="out-a"
    )
    if capture:
        step.update(
            capture_stdout="out-a/result.json",
            expected_outputs=["out-a/body"],
            completion_check=dict(file="out-a/result.json", field="ok", equals=True),
        )
    work = tmp_path / "work"
    plan = _minimal_plan(steps=[step], policy={"threads": 1})
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    store = BackupStore(tmp_path / "store")
    assert run_workspace(work, repo_root=repo, backup_root=store.root)["status"] == "completed"
    dest = tmp_path / "restored"
    store.restore(dest, repo_root=repo)
    assert run_workspace(dest, repo_root=repo, backup_root=store.root)["status"] == "completed"
    selection = ArtifactSelection(include=("out-a/**",))
    state_file = dest / "ops/state.json"
    state = read_json(state_file)
    receipt = record(record(state["steps"])["cmd"])
    pins = sequence(receipt["outputs"])
    for bad in ([], [file_ref(dest / "out-a/body", base=dest)]):
        receipt["outputs"] = bad
        write_json(state_file, state)
        with pytest.raises(ValueError, match="outputs receipt"):
            store.backup(dest, selection=selection)
        with pytest.raises(ValueError, match="outputs receipt"):
            run_workspace(dest, repo_root=repo)
    receipt["outputs"] = pins
    write_json(state_file, state)
    if capture:
        result = write_json(dest / "out-a/result.json", {"ok": False})
        pins[-1] = file_ref(result, base=dest)
        write_json(state_file, state)
        with pytest.raises(ValueError, match="completion_check"):
            store.backup(dest, selection=selection)
    else:
        (dest / "logs/cmd-attempt-001.log").unlink()
        with pytest.raises(ValueError, match="missing pinned"):
            store.backup(dest, selection=selection)
    assert store.verify()["seq"] == 1


def test_real_write_bank_and_compare_cli_workflow_restore_and_repeat(
    tmp_path: Path,
    fake_llama_server: Path,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Build real write-bank + compare inputs in an immutable staging source tree.
    src_root = tmp_path / "staging-src"
    src_root.mkdir()
    target = src_root / "target.gguf"
    target.write_bytes(b"fake-target-weights")
    drafter = src_root / "drafter.gguf"
    drafter.write_bytes(b"fake-drafter-weights")

    # Copy fake binaries into src_root so staged tree is 100% self-contained & portable across roots!
    bin_dir = src_root / "bin"
    bin_dir.mkdir()
    srv_bin = bin_dir / "llama-server"
    tok_bin = bin_dir / "fake-tokenizer"
    shutil.copy2(fake_llama_server, srv_bin)
    shutil.copy2(fake_tokenizer, tok_bin)

    bank_dir = src_root / "bank"
    bank_dir.mkdir()
    write_json(
        bank_dir / "protection.json",
        {"schema": "bank-protection-v1", "identities": ["heldout24", "dev-secret"]},
    )
    repo_name, lic, rev, _adapter = ADAPTERS["wildchat"]
    approved_sha = next(iter(TRAINING_FILES["wildchat"]))
    rows: list[Record] = []
    with Tokenizer(tok_bin, target, tmp_path / "prep-tok.log") as tok:
        for i in range(2):
            msgs: list[Record] = [{"role": "user", "content": f"Explain ops test item {i}."}]
            rendered = tok.render(msgs, [], thinking=False)
            toks = tok.tokenize(rendered)
            rows.append(
                {
                    "id": f"train-{i}",
                    "group": f"grp-{i}",
                    "source": "wildchat",
                    "source_key": f"sk-{i}",
                    "source_sha256": approved_sha,
                    "source_license": lic,
                    "repository": repo_name,
                    "license": lic,
                    "revision": rev,
                    "category": "general",
                    "subtype": "conversation",
                    "convention": "native",
                    "role": "train",
                    "ancestry": "verified",
                    "split": f"sp-{i}",
                    "aliases": [f"al-{i}"],
                    "messages": msgs,
                    "tools": [],
                    "thinking": False,
                    "sampling": None,
                    "output_cap": 12,
                    "input_tokens": len(toks),
                    "token_sha256": canonical_identity({"tokens": list(toks)}),
                    "template_sha256": tok.template_sha256,
                }
            )
    (bank_dir / "bank.jsonl").write_text(
        "".join(canonical_json(row).decode("utf-8") for row in rows), encoding="utf-8"
    )

    write_json(
        src_root / "write-spec.json",
        {
            "schema": "bank-writing-v1",
            "binary": file_ref(srv_bin, base=src_root),
            "tokenizer": file_ref(tok_bin, base=src_root),
            "target": file_ref(target, base=src_root),
            "bank": file_ref(bank_dir / "bank.jsonl", base=src_root),
            "eog_ids": [99],
            "role": "train",
            "first": 0,
            "count": 2,
            "seed": 8101,
            "concurrency": 1,
            "slot_context": 1024,
            "shard_records": 1,
            "context_checkpoints": False,
        },
    )

    lib_file = bin_dir / "libggml.so"
    lib_file.write_bytes(b"fake-lib")
    runtime_build = write_json(
        src_root / "runtime-build.json",
        {
            "verification_trace": False,
            "artifacts": [
                file_ref(srv_bin, base=src_root),
                file_ref(lib_file, base=src_root),
            ],
        },
    )
    write_json(
        src_root / "workload.json",
        {
            "schema": 1,
            "tasks": [
                {
                    "id": f"dev-task-{i}",
                    "group": f"dev-grp-{i}",
                    "role": "dev",
                    "category": "code" if i < 2 else "math",
                    "messages": [{"role": "user", "content": f"Compare item {i}"}],
                    "output_cap": 8,
                }
                for i in range(4)
            ],
        },
    )
    write_json(
        src_root / "compare-spec.json",
        {
            "schema": "native-comparison-v1",
            "source": file_ref(runtime_build, base=src_root),
            "binary": file_ref(srv_bin, base=src_root),
            "libraries": [file_ref(lib_file, base=src_root)],
            "target": file_ref(target, base=src_root),
            "arms": [
                {"name": "target", "drafter": None},
                {"name": "cand", "drafter": file_ref(drafter, base=src_root)},
            ],
            "workload": file_ref(src_root / "workload.json", base=src_root),
            "repeats": 1,
            "warmups": 1,
            "context": 1024,
            "depth": 3,
            "role": "dev",
            "tier": "screen",
        },
    )

    plan_path = write_json(
        tmp_path / "ops-plan.json",
        {
            "schema": PLAN_SCHEMA,
            "run_id": "gen-bench-01",
            "description": "Real write-bank + compare workflow via bitdraft.ops",
            "inputs": [
                {
                    "name": "bundle",
                    "source": str(src_root),
                    "mode": "copy",
                    "kind": "tree",
                    "dest": "inputs/bundle",
                }
            ],
            "steps": [
                {
                    "id": "write",
                    "kind": "bitdraft",
                    "command": "write-bank",
                    "args": ["{input:bundle}/write-spec.json", "{step_out}"],
                    "output": "written",
                    "expected_outputs": [
                        "written/result.json",
                        "written/shards/streams-00000.json",
                        "written/shards/streams-00001.json",
                    ],
                    "completion_check": {
                        "file": "written/result.json",
                        "field": "status",
                        "equals": "complete",
                    },
                },
                {
                    "id": "compare",
                    "kind": "bitdraft",
                    "command": "compare",
                    "args": ["{input:bundle}/compare-spec.json", "{step_out}"],
                    "output": "compared",
                    "expected_outputs": ["compared/result.json"],
                },
            ],
            "backup": {
                "artifacts": {
                    "include": [
                        "inputs/**",
                        "written/result.json",
                        "written/specification.json",
                        "written/shards/**",
                        "compared/result.json",
                    ],
                    "required": ["ops/stage-manifest.json"],
                },
                "keep_generations": 2,
                "poll_seconds": 0.05,
            },
            "policy": {"threads": 2, "grace_seconds": 5.0},
        },
    )

    work_a = tmp_path / "host-a" / "run-root"
    backup = tmp_path / "separate-backup"

    assert ops_main(["stage", str(plan_path), str(work_a)]) == 0
    capsys.readouterr()

    # Emit jobwatch command without touching host/pueue.
    jw = jobwatch_command(work_a, backup_root=backup)
    assert "bitdraft.ops run" in string(jw["shell"])
    assert "--done RUN_COMPLETE" in string(jw["shell"])
    assert "--group gpu" in string(jw["shell"])

    # Execute both real BitDraft entrypoints with durable backups after each step.
    assert ops_main(["run", str(work_a), "--backup", str(backup)]) == 0
    run_out = record(json.loads(capsys.readouterr().out))
    assert run_out["status"] == "completed"
    assert sequence(run_out["completed_steps"]) == ["write", "compare"]

    # Both generations (after write, after compare) exist in separate backup store.
    st = workspace_status(work_root=work_a, backup_root=backup)
    bk_info = record(st["backup"])
    assert bk_info["current"] is not None
    assert bk_info["previous"] is not None
    assert ops_main(["status", "--work", str(work_a), "--backup", str(backup), "--human"]) == 0
    human_txt = capsys.readouterr().out
    assert "gen-bench-01" in human_txt
    assert "OK" in human_txt

    # Restore into a completely different working root and verify idempotent repeat skips both steps.
    work_b = tmp_path / "host-b" / "different-root"
    assert ops_main(["restore", str(backup), str(work_b)]) == 0
    capsys.readouterr()
    assert ops_main(["verify", "--work", str(work_b), "--backup", str(backup)]) == 0
    capsys.readouterr()

    repeat = run_workspace(work_b, backup_root=backup)
    assert repeat["status"] == "completed"
    events = [
        record(json.loads(line))
        for line in (work_b / "ops" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    skipped = [e["step"] for e in events if e.get("event") == "step_skipped"]
    assert skipped == ["write", "compare"]

    # Corrupting a completed output in restored root fails closed on repeat (both size & bit-flip).
    res_file = work_b / "compared" / "result.json"
    orig_bytes = res_file.read_bytes()
    res_file.write_bytes(orig_bytes + b" ")
    with pytest.raises(ValueError, match="size mismatch"):
        run_workspace(work_b, backup_root=backup)
    flipped = bytearray(orig_bytes)
    flipped[0] ^= 0x01
    res_file.write_bytes(bytes(flipped))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        run_workspace(work_b, backup_root=backup)


def test_c10_run_lock_acquired_before_verify_and_state_reads(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    plan_path = write_json(tmp_path / "plan.json", _minimal_plan())
    work = tmp_path / "work"
    stage_workspace(plan_path, work, repo_root=repo)

    # Even if stage-manifest.json and store.json are broken, lock contention MUST fail first!
    (work / "ops" / "stage-manifest.json").write_text("{corrupt", encoding="utf-8")
    backup_root = tmp_path / "broken-store"
    backup_root.mkdir()
    (backup_root / "store.json").write_text("{corrupt", encoding="utf-8")

    with (work / "ops" / ".run.lock").open("ab") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(ValueError, match="already holds lock"):
                run_workspace(work, backup_root=backup_root, repo_root=repo)
        finally:
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)


def test_c07_config_pins_validation_dev_corpus_rebase_and_obsolete_parent_skip(
    tmp_path: Path,
) -> None:
    # StepSpec.parse rejects unknown config_pins keys and accepts development.corpus.
    with pytest.raises(ValueError, match="unsupported config_pins keys"):
        StepSpec.parse(
            {
                "id": "fit",
                "kind": "train",
                "config": "inputs/train.json",
                "config_pins": {"bogus_field": "{input:x}"},
                "output": "out-a",
            }
        )
    parsed_step = StepSpec.parse(
        {
            "id": "fit",
            "kind": "train",
            "config": "inputs/train.json",
            "config_pins": {"development.corpus": "{input:dev}"},
            "output": "out-a",
        }
    )
    assert parsed_step.config_pins == {"development.corpus": "{input:dev}"}

    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, os, signal, sys
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            cfg = json.loads(config.read_text())
            dev_path = Path(cfg["development"]["corpus"]["path"])
            assert dev_path.is_file(), f"missing rebased dev corpus: {dev_path}"
            checkpoints = out / "checkpoints"
            checkpoints.mkdir(parents=True, exist_ok=True)
            if cfg.get("mode") == "resume":
                parent_path = config.parent / cfg["parent"]["path"]
                assert parent_path.read_bytes() == b"ckpt-step-1"
                (checkpoints / "step-0000002.pt").write_bytes(b"ckpt-step-2")
                exp_bytes = b"GGUF-export-ok"
                (out / "model.gguf").write_bytes(exp_bytes)
                import hashlib
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000002.pt",
                    "export": {
                        "path": "model.gguf",
                        "bytes": len(exp_bytes),
                        "sha256": hashlib.sha256(exp_bytes).hexdigest(),
                    },
                }))
                sys.exit(0)
            # Initial continue attempt: verify original parent exists, write step-1, exit 75.
            assert Path(cfg["parent"]["path"]).read_bytes() == b"host-a-parent"
            (checkpoints / "step-0000001.pt").write_bytes(b"ckpt-step-1")
            (out / "result.json").write_text(json.dumps({
                "outcome": "signal-stop",
                "updates": 1,
                "checkpoint": "checkpoints/step-0000001.pt",
            }))
            sys.exit(75)
            """
        ),
        encoding="utf-8",
    )

    host_a_dir = tmp_path / "host-a-ext"
    host_a_dir.mkdir()
    dev_a = host_a_dir / "dev-corpus.json"
    dev_a.write_text('{"records": []}\n', encoding="utf-8")
    init_parent_a = host_a_dir / "obsolete-parent.pt"
    init_parent_a.write_bytes(b"host-a-parent")

    train_cfg = write_json(
        tmp_path / "train.json",
        {
            "mode": "continue",
            "parent": str(init_parent_a),
            "budget": {"updates": 2},
            "development": {"corpus": str(dev_a), "cadence_updates": 1},
        },
    )
    plan = _minimal_plan(
        inputs=[
            {"name": "cfg", "source": str(train_cfg), "dest": "inputs/train.json"},
            {"name": "dev", "source": str(dev_a), "mode": "external"},
        ],
        steps=[
            {
                "id": "fit",
                "kind": "train",
                "config": "inputs/train.json",
                "config_pins": {"development.corpus": "{input:dev}"},
                "output": "out-a",
            }
        ],
        policy={"threads": 1},
    )
    work_a = tmp_path / "work-a"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work_a, repo_root=repo)

    res1 = run_workspace(work_a, backup_root=store.root, repo_root=repo)
    assert res1["status"] == "interrupted"
    assert res1["exit_code"] == 75

    # Destroy Host A AND its obsolete initial parent checkpoint!
    shutil.rmtree(work_a)
    shutil.rmtree(host_a_dir)

    host_b_dir = tmp_path / "host-b-ext"
    host_b_dir.mkdir()
    dev_b = host_b_dir / "relocated-dev-corpus.json"
    dev_b.write_text('{"records": []}\n', encoding="utf-8")

    work_b = tmp_path / "work-b"
    store.restore(work_b, external_bindings={"dev": dev_b}, repo_root=repo)
    res2 = run_workspace(work_b, backup_root=store.root, repo_root=repo)
    assert res2["status"] == "completed"
    # effective-config.json rebased development.corpus to Host B and replaced obsolete parent.
    eff = read_json(work_b / "ops/steps/fit/effective-config.json")
    assert Path(string(record(record(eff["development"])["corpus"])["path"])) == dev_b.resolve()
    assert eff["mode"] == "resume"

    # Also verify dev_corpus alias updates nested development.corpus and verifies SHA.
    rebased_alias = ops_runner._rebase_train_config(
        {"development": {"corpus": str(dev_b), "cadence_updates": 2}},
        source_dir=host_b_dir,
        dest_dir=work_b / "ops/steps/fit",
        work_root=work_b,
        config_pins={"dev_corpus": "{input:dev}"},
        staged_inputs={},
        external_inputs={"dev": dev_b},
        step_outputs={},
        step_out=work_b / "out-a",
    )
    assert record(record(rebased_alias["development"])["corpus"])["sha256"] == sha256_file(dev_b)


def test_c09_stale_signal_stop_result_cleaned_and_rc0_signal_stop_rejected(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, sys
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            out.mkdir(parents=True, exist_ok=True)
            # C09: runner MUST have archived/unlinked stale result.json before launching!
            assert not (out / "result.json").exists(), "stale result.json was not removed"
            mode = (out / "behavior").read_text().strip()
            (out / "checkpoints").mkdir(exist_ok=True)
            (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
            (out / "result.json").write_text(json.dumps({
                "outcome": "signal-stop",
                "updates": 1,
                "checkpoint": "checkpoints/step-0000001.pt",
            }))
            sys.exit(0 if mode == "bad-rc0" else 75)
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "cfg.json", {"budget": {"updates": 2}})
    plan = _minimal_plan(
        inputs=[{"name": "cfg", "source": "cfg.json", "dest": "inputs/cfg.json"}],
        steps=[{"id": "fit", "kind": "train", "config": "inputs/cfg.json", "output": "out-a"}],
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    (work / "out-a").mkdir(parents=True)
    # Plant a pre-existing stale signal-stop result.json.
    write_json(work / "out-a/result.json", {"outcome": "signal-stop", "updates": 0})
    (work / "out-a/behavior").write_text("bad-rc0", encoding="utf-8")

    # rc == 0 with outcome == "signal-stop" MUST fail closed (never treated as interrupted!).
    with pytest.raises(ValueError, match="stopped unexpectedly"):
        run_workspace(work, repo_root=repo)
    assert (work / "logs/fit-prior-result-attempt-001.json").is_file()

    # rc == 75 with outcome == "signal-stop" is accepted as clean interruption.
    (work / "out-a/behavior").write_text("good-rc75", encoding="utf-8")
    res = run_workspace(work, repo_root=repo)
    assert res["status"] == "interrupted"
    assert res["exit_code"] == 75


def test_c14_run_complete_sync_and_interrupted_first_publication_recovery(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        "from pathlib import Path\nimport sys\nout = Path(sys.argv[-1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n(out / 'done.txt').write_text('ok')\n",
        encoding="utf-8",
    )
    plan = _minimal_plan(
        steps=[
            {
                "id": "s1",
                "kind": "bitdraft",
                "command": "replay-agreement",
                "args": ["{step_out}"],
                "output": "out-a",
                "expected_outputs": ["out-a/done.txt"],
                "backup_after": False,
            }
        ],
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    manifest = read_json(work / "ops/stage-manifest.json")

    # Simulate an interrupted first publication: store.json exists, NO current.json / previous.json!
    store_root = tmp_path / "interrupted-first-store"
    store_root.mkdir()
    write_json(
        store_root / "store.json",
        {
            "schema": "bitdraft-ops-store-v1",
            "run_id": manifest["run_id"],
            "plan_sha256": manifest["plan_sha256"],
            "created_utc": "2026-12-30T00:00:00Z",
        },
    )
    # Even with backup_after=False and unpointed store.json, run_workspace recovers and runs run-complete-sync!
    out = run_workspace(work, backup_root=store_root, repo_root=repo)
    assert out["status"] == "completed"
    store = BackupStore(store_root)
    verified = store.verify()
    assert verified["reason"] == "run-complete-sync"
    assert verified["gen_id"] == out["latest_backup"]

    # Repeating against a brand-new empty backup store when all steps are already completed also syncs!
    fresh_store_root = tmp_path / "fresh-store"
    out2 = run_workspace(work, backup_root=fresh_store_root, repo_root=repo)
    assert out2["status"] == "completed"
    assert BackupStore(fresh_store_root).verify()["reason"] == "run-complete-sync"


def test_c01_no_duplicate_host_bindings_and_external_corpus_manifest_out_of_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, sys
            from pathlib import Path

            corpus_path, out = Path(sys.argv[-2]), Path(sys.argv[-1])
            raw = json.loads(corpus_path.read_text(encoding="utf-8"))
            for item in raw["records"]:
                for ref in item["files"]:
                    target = (corpus_path.parent / ref["path"]).resolve()
                    data = target.read_bytes()
                    if len(data) != ref["bytes"]:
                        raise ValueError(f"size mismatch for {target}")
                    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
                        raise ValueError(f"sha256 mismatch for {target}")
            out.mkdir(parents=True, exist_ok=True)
            (out / "ok.json").write_text(json.dumps({"verified": len(raw["records"])}))
            """
        ),
        encoding="utf-8",
    )

    # Create an external immutable corpus tree (simulating 1 TB payload outside work_root).
    host_a_corpus = tmp_path / "host-a-external-corpus"
    (host_a_corpus / "records").mkdir(parents=True)
    payload_a = host_a_corpus / "records" / "chunk-000.bin"
    payload_a.write_bytes(b"HUGE-CORPUS-PAYLOAD-DO-NOT-COPY-INTO-BACKUP" * 64)
    manifest_a = write_json(
        host_a_corpus / "corpus.json",
        {
            "records": [
                {
                    "id": "rec-0",
                    "files": [file_ref(payload_a, base=host_a_corpus)],
                }
            ]
        },
    )

    plan = _minimal_plan(
        inputs=[{"name": "corpus", "source": str(manifest_a), "mode": "external"}],
        steps=[
            {
                "id": "check_corpus",
                "kind": "bitdraft",
                "command": "replay-agreement",
                "args": ["{input:corpus}", "{step_out}"],
                "output": "out-a",
                "expected_outputs": ["out-a/ok.json"],
            }
        ],
        policy={"threads": 1},
    )
    work_a = tmp_path / "work-a"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work_a, repo_root=repo)

    # Verify load_host_bindings is called ONCE (no duplicate hashing in run_workspace).
    calls = 0
    orig_loader = ops_manifest.load_host_bindings

    def _counting_loader(work_root: Path, external_pins: Record) -> dict[str, Path]:
        nonlocal calls
        calls += 1
        return orig_loader(work_root, external_pins)

    monkeypatch.setattr(ops_manifest, "load_host_bindings", _counting_loader)
    res_a = run_workspace(work_a, backup_root=store.root, repo_root=repo)
    assert res_a["status"] == "completed"
    assert calls == 1

    # Verify the external corpus payload NEVER entered BackupStore generations!
    verified_gen = store.verify()
    backed_paths = [string(record(f)["path"]) for f in sequence(verified_gen["files"])]
    assert not any("chunk-000.bin" in p or "corpus.json" in p for p in backed_paths)

    # Relocate external corpus tree to Host B and destroy Host A completely.
    host_b_corpus = tmp_path / "host-b-external-corpus"
    shutil.copytree(host_a_corpus, host_b_corpus)
    shutil.rmtree(work_a)
    shutil.rmtree(host_a_corpus)

    work_b = tmp_path / "work-b"
    store.restore(
        work_b,
        external_bindings={"corpus": host_b_corpus / "corpus.json"},
        repo_root=repo,
    )
    # Reset step completion so Host B actually re-runs against the rebound external corpus!
    st = read_json(work_b / "ops/state.json")
    st["steps"] = {}
    write_json(work_b / "ops/state.json", st)
    assert run_workspace(work_b, repo_root=repo)["status"] == "completed"

    # Corrupt external payload file on Host B -> restored step MUST fail closed!
    st["steps"] = {}
    write_json(work_b / "ops/state.json", st)
    (host_b_corpus / "records" / "chunk-000.bin").write_bytes(b"TAMPERED" * 64)
    with pytest.raises(ValueError, match="failed with exit code"):
        run_workspace(work_b, repo_root=repo)
    log_text = (work_b / "logs/check_corpus-attempt-001.log").read_text(encoding="utf-8")
    assert "mismatch" in log_text.lower() or "size" in log_text.lower()


def test_c08_live_concurrent_log_write_defers_and_enospc_fails_closed_without_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, os, signal, sys
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            checkpoints = out / "checkpoints"
            checkpoints.mkdir(parents=True, exist_ok=True)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
            (out / "pid").write_text(str(os.getpid()))
            (out / "metrics.jsonl").write_text('{"step": 1}\\n')
            (checkpoints / "step-0000001.pt").write_bytes(b"ckpt-1")
            assert signal.sigtimedwait({signal.SIGUSR1}, 10)
            (checkpoints / "step-0000002.pt").write_bytes(b"ckpt-2")
            exp_bytes = b"GGUF-export"
            (out / "model.gguf").write_bytes(exp_bytes)
            import hashlib
            (out / "result.json").write_text(json.dumps({
                "outcome": "budget-reached",
                "updates": 2,
                "checkpoint": "checkpoints/step-0000002.pt",
                "export": {
                    "path": "model.gguf",
                    "bytes": len(exp_bytes),
                    "sha256": hashlib.sha256(exp_bytes).hexdigest(),
                },
            }))
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "cfg.json", {"budget": {"updates": 2}})
    plan = _minimal_plan(
        inputs=[{"name": "cfg", "source": "cfg.json", "dest": "inputs/cfg.json"}],
        steps=[{"id": "fit", "kind": "train", "config": "inputs/cfg.json", "output": "out-a"}],
        backup={
            "artifacts": {"include": ["inputs/**", "out-a/**"]},
            "keep_generations": 2,
            "on_checkpoint": True,
            "poll_seconds": 0.05,
        },
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    orig_backup = BackupStore.backup
    race_injected = 0

    def _racy_backup(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        nonlocal race_injected
        if kwargs.get("reason", "").startswith("checkpoint:") and race_injected == 0:
            race_injected += 1
            raise ConcurrentWriteError(
                work / "out-a/metrics.jsonl",
                f"source file changed during copy: {work / 'out-a/metrics.jsonl'}",
            )
        return orig_backup(self, *args, **kwargs)

    monkeypatch.setattr(BackupStore, "backup", _racy_backup)

    def _release(_step: str, update: int, path: Path) -> None:
        if update == 1:
            # Delay slightly so the retry poll runs while child is still alive!
            def _wake() -> None:
                import time as _t

                _t.sleep(0.15)
                os.kill(int((path.parents[1] / "pid").read_text()), signal.SIGUSR1)

            threading.Thread(target=_wake, daemon=True).start()

    res = run_workspace(work, backup_root=store.root, repo_root=repo, _on_checkpoint_hook=_release)
    assert res["status"] == "completed"
    assert race_injected == 1
    log_txt = (work / "ops/ops.log").read_text(encoding="utf-8")
    assert "reason=live-log-concurrent-write" in log_txt

    # Now verify ENOSPC fails closed immediately AND secondary OSError in except BaseException does not mask it!
    work2 = tmp_path / "work-enospc"
    store2 = BackupStore(tmp_path / "store-enospc")
    stage_workspace(write_json(tmp_path / "plan2.json", plan), work2, repo_root=repo)

    enospc_hit = False
    orig_write_status = ops_runner._write_status
    orig_append_event = ops_runner._append_event
    orig_append_log = ops_runner._append_log

    def _enospc_backup(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        nonlocal enospc_hit
        enospc_hit = True
        raise OSError(errno.ENOSPC, "No space left on device")

    def _guarded_write_status(*args: Any, **kwargs: Any) -> None:
        if enospc_hit:
            raise OSError(errno.ENOSPC, "secondary status write failed")
        orig_write_status(*args, **kwargs)

    def _guarded_append_event(*args: Any, **kwargs: Any) -> None:
        if enospc_hit:
            raise OSError(errno.ENOSPC, "secondary event write failed")
        orig_append_event(*args, **kwargs)

    def _guarded_append_log(*args: Any, **kwargs: Any) -> None:
        if enospc_hit:
            raise OSError(errno.ENOSPC, "secondary log write failed")
        orig_append_log(*args, **kwargs)

    monkeypatch.setattr(BackupStore, "backup", _enospc_backup)
    monkeypatch.setattr(ops_runner, "_write_status", _guarded_write_status)
    monkeypatch.setattr(ops_runner, "_append_event", _guarded_append_event)
    monkeypatch.setattr(ops_runner, "_append_log", _guarded_append_log)

    with pytest.raises(OSError) as exc_info:
        run_workspace(work2, backup_root=store2.root, repo_root=repo)
    assert exc_info.value.errno == errno.ENOSPC
    assert "No space left on device" in str(exc_info.value)
    # Failed step state is preserved in state.json!
    st2 = read_json(work2 / "ops/state.json")
    assert record(record(st2["steps"])["fit"])["status"] == "failed"


def test_c11_temp_sweep_and_strict_keep_generations_pruning(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "in.txt"
    src.write_text("v1\n", encoding="utf-8")
    plan = _minimal_plan(
        inputs=[{"name": "in1", "source": str(src), "dest": "inputs/in1.txt"}],
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    r1 = store.backup(work, selection=sel, reason="g1", keep_generations=2)
    gen1 = string(r1["gen_id"])

    # Plant abandoned temp dirs in BOTH work/ops/.tmp-snap-* and store/generations/.staging-*.
    abandoned_snap = work / "ops" / ".tmp-snap-abandoned"
    abandoned_snap.mkdir()
    (abandoned_snap / "junk").write_bytes(b"x")
    abandoned_stage = store.generations_dir / ".staging-000099-abandoned"
    abandoned_stage.mkdir()
    (abandoned_stage / "junk").write_bytes(b"x")

    # Plant an unreferenced committed generation sitting between gen1 (previous) and gen3 (current).
    orphan_gen = store.generations_dir / "gen-000002-000000000000"
    orphan_gen.mkdir()
    (orphan_gen / "marker").write_text("orphan", encoding="utf-8")

    (work / "out-a").mkdir()
    (work / "out-a/file.txt").write_text("v2\n", encoding="utf-8")
    r3 = store.backup(work, selection=sel, reason="g3", keep_generations=2)
    gen3 = string(r3["gen_id"])

    assert not abandoned_snap.exists()
    assert not abandoned_stage.exists()
    # Strictly honors keep_generations=2 by deleting orphan_gen while preserving gen1 & gen3!
    remaining = sorted(p.name for p in store.generations_dir.iterdir() if p.is_dir())
    assert remaining == sorted([gen1, gen3])
    assert not orphan_gen.exists()


class _FakeInMemoryTransport:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.write_log: list[tuple[str, str | None]] = []
        self._counter = 0
        self.pre_put_hook: Any = None

    def _next_gen(self) -> str:
        self._counter += 1
        return str(self._counter)

    def stat(self, key: str) -> RemoteObject | None:
        entry = self.objects.get(key)
        if entry is None:
            return None
        data, gen = entry
        return RemoteObject(key=key, generation=gen, size=len(data), sha256=sha256_bytes(data))

    def read_bytes(self, key: str) -> tuple[bytes, str]:
        entry = self.objects.get(key)
        if entry is None:
            raise FileNotFoundError(key)
        return entry

    def put_bytes(
        self,
        payload: bytes,
        key: str,
        *,
        if_generation_match: str | None = None,
    ) -> RemoteObject:
        if self.pre_put_hook is not None:
            self.pre_put_hook(key, payload, if_generation_match)
        existing = self.objects.get(key)
        if if_generation_match is not None:
            if if_generation_match == "0":
                if existing is not None:
                    raise PreconditionFailedError(f"object already exists: {key}")
            elif existing is None or existing[1] != if_generation_match:
                raise PreconditionFailedError(
                    f"generation mismatch for {key}: expected {if_generation_match}"
                )
        gen = self._next_gen()
        self.objects[key] = (bytes(payload), gen)
        self.write_log.append((key, if_generation_match))
        return RemoteObject(
            key=key, generation=gen, size=len(payload), sha256=sha256_bytes(payload)
        )

    def put_file(
        self,
        local_path: Path,
        key: str,
        *,
        if_generation_match: str | None = None,
    ) -> RemoteObject:
        return self.put_bytes(local_path.read_bytes(), key, if_generation_match=if_generation_match)

    def list_prefix(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))


def test_c03_remote_syncer_ordering_faults_duplicates_out_of_order_prune_protection_and_gcs_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "in.txt"
    src.write_text("seed\n", encoding="utf-8")
    plan = _minimal_plan(inputs=[{"name": "in1", "source": str(src), "dest": "inputs/in1.txt"}])
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    g1 = string(store.backup(work, selection=sel, reason="g1", keep_generations=2)["gen_id"])
    transport = _FakeInMemoryTransport()
    syncer = RemoteSyncer(store, transport)

    # Before sync: remote_lag reports unsynced, teardown is BLOCKED!
    lag0 = syncer.remote_lag()
    assert lag0["synced"] is False
    assert lag0["seq_lag"] == 1
    with pytest.raises(RemoteSyncError):
        syncer.require_synced_before_teardown()

    # Interrupted uploads at EVERY phase keep remote uncorrupted and retry idempotently.
    for phase in (
        "before_payload",
        "before_manifest",
        "before_committed",
        "before_store",
        "before_pointer",
    ):

        def _fail_at(cur_phase: str, _key: str, target: str = phase) -> None:
            if cur_phase == target:
                raise RuntimeError(f"interrupted at {cur_phase}")

        with pytest.raises(RuntimeError, match="interrupted at"):
            syncer.sync_generation(g1, _fault_hook=_fail_at)
        with pytest.raises(RemoteSyncError):
            syncer.require_synced_before_teardown()

    # Clean completion of g1 verifies strict upload ordering and succeeds.
    r1 = syncer.sync_generation(g1)
    assert r1["status"] == "synced"
    keys_order = [k for k, _ in transport.write_log]
    idx_manifest = keys_order.index(f"generations/{g1}/generation.json")
    idx_committed = keys_order.index(f"generations/{g1}/COMMITTED")
    idx_store = keys_order.index("store.json")
    idx_pointer = keys_order.index(REMOTE_POINTER_KEY)
    payload_indices = [
        i for i, k in enumerate(keys_order) if k.startswith(f"generations/{g1}/files/")
    ]
    assert max(payload_indices) < idx_manifest < idx_committed < idx_store < idx_pointer
    assert syncer.require_synced_before_teardown()["status"] == "teardown_safe"

    # Delayed upload of g1 protects g1 against local BackupStore._prune() while g2 and g3 land!
    (work / "out-a").mkdir()
    (work / "out-a/f.txt").write_text("v2\n", encoding="utf-8")
    g2 = string(store.backup(work, selection=sel, reason="g2", keep_generations=2)["gen_id"])

    # Simulate duplicate concurrent upload race on a g2 payload file.
    raced_once = False

    def _simulate_dup_race(key: str, payload: bytes, match: str | None) -> None:
        nonlocal raced_once
        if not raced_once and key.startswith(f"generations/{g2}/files/") and match == "0":
            raced_once = True
            transport.objects[key] = (payload, transport._next_gen())

    transport.pre_put_hook = _simulate_dup_race
    r2 = syncer.sync_generation(g2)
    transport.pre_put_hook = None
    assert r2["status"] == "synced"
    assert raced_once
    ptr_doc = record(json.loads(transport.objects[REMOTE_POINTER_KEY][0].decode("utf-8")))
    assert record(ptr_doc["current"])["gen_id"] == g2
    assert record(ptr_doc["previous"])["gen_id"] == g1
    assert "updated_at" in ptr_doc
    assert "current.json" not in transport.objects and "previous.json" not in transport.objects

    # Out-of-order upload: re-syncing older g1 after g2 is already current MUST NOT regress current.json!
    stale = syncer.sync_generation(g1)
    assert stale["status"] == "stale_skipped"
    assert syncer.verify_remote()["gen_id"] == g2

    # In-flight protection prevents local _prune from deleting g2 even when g3 & g4 commit with keep=2!
    def _prune_during_delayed_upload(phase: str, _key: str) -> None:
        if phase == "before_manifest":
            (work / "out-a/f.txt").write_text("v3\n", encoding="utf-8")
            store.backup(work, selection=sel, reason="g3", keep_generations=2)
            (work / "out-a/f.txt").write_text("v4\n", encoding="utf-8")
            store.backup(work, selection=sel, reason="g4", keep_generations=2)
            # g2 MUST still exist on disk while syncer holds protection!
            assert (store.generations_dir / g2).is_dir()

    # Create fresh transport to test delayed g2 sync while local advances to g3/g4.
    transport2 = _FakeInMemoryTransport()
    syncer2 = RemoteSyncer(store, transport2)
    assert (
        syncer2.sync_generation(g2, _fault_hook=_prune_during_delayed_upload)["status"] == "synced"
    )
    assert g2 not in store.protected_generations()

    # GcsCliTransport command construction & precondition failure parsing.
    seen_cmds: list[list[str]] = []

    class _FakeGcsPopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            seen_cmds.append(list(argv))
            out_sink = kwargs.get("stdout")
            err_sink = kwargs.get("stderr")
            if argv[2] == "cp":
                self._rc = 1
                if err_sink is not None:
                    err_sink.write(b"ERROR: PreconditionFailed (412)")
            elif argv[2] == "objects":
                self._rc = 0
                if out_sink is not None:
                    out_sink.write(b'{"generation": "42", "size": "12"}')
            else:
                self._rc = 0

        def poll(self) -> int:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
            return self._rc

    monkeypatch.setattr(subprocess, "Popen", _FakeGcsPopen)
    gcs = GcsCliTransport("gs://bitdraft-checkpoints/run-01")
    with pytest.raises(PreconditionFailedError):
        gcs.put_bytes(b"hello", "current.json", if_generation_match="0")
    assert "--if-generation-match=0" in seen_cmds[0]
    assert "gs://bitdraft-checkpoints/run-01/current.json" in seen_cmds[0]
    st_obj = gcs.stat("current.json")
    assert st_obj is not None and st_obj.generation == "42" and st_obj.size == 12


def test_c06_interruptible_wait_and_gcp_preemption_watcher(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import signal, sys, time
            from pathlib import Path

            out = Path(sys.argv[-1])
            out.mkdir(parents=True, exist_ok=True)
            stop = False
            def _h(_s, _f):
                global stop
                stop = True
            signal.signal(signal.SIGTERM, _h)
            (out / "ready").write_text("1")
            deadline = time.monotonic() + 30.0
            while not stop and time.monotonic() < deadline:
                time.sleep(0.05)
            sys.exit(75 if stop else 0)
            """
        ),
        encoding="utf-8",
    )
    # Huge poll_seconds=30.0 proves wait_or_stop wakes immediately on signal / watcher!
    plan = _minimal_plan(
        steps=[
            {
                "id": "long-step",
                "kind": "bitdraft",
                "command": "replay-agreement",
                "args": ["{step_out}"],
                "output": "out-a",
            }
        ],
        backup={
            "artifacts": {"include": ["out-a/**"]},
            "keep_generations": 2,
            "poll_seconds": 30.0,
        },
        policy={"threads": 1, "grace_seconds": 5.0},
    )
    work = tmp_path / "work-sig"
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    def _send_term() -> None:
        deadline = now() + 5.0
        while not (work / "out-a/ready").exists() and now() < deadline:
            threading.Event().wait(0.02)
        os.kill(os.getpid(), signal.SIGTERM)

    t0 = now()
    threading.Thread(target=_send_term, daemon=True).start()
    res = run_workspace(work, repo_root=repo)
    dt = now() - t0
    assert res["status"] == "interrupted"
    assert res["exit_code"] == 75
    assert dt < 5.0, f"expected prompt interruptible wakeup, took {dt:.2f}s"

    # Now test GcpPreemptionWatcher against a local mock Metadata Server HTTP endpoint!
    hits = {"count": 0, "header_ok": False}

    class _MetaHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits["count"] += 1
            if self.headers.get("Metadata-Flavor") == "Google":
                hits["header_ok"] = True
            body = b"FALSE" if hits["count"] == 1 else b"TRUE"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return None

    server = http.server.HTTPServer(("127.0.0.1", 0), _MetaHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        work2 = tmp_path / "work-preempt"
        store2 = BackupStore(tmp_path / "store-preempt")
        stage_workspace(tmp_path / "plan.json", work2, repo_root=repo)
        watcher = GcpPreemptionWatcher(
            metadata_url=f"http://127.0.0.1:{port}/computeMetadata/v1/instance/preempted?wait_for_change=true",
            timeout_seconds=2.0,
            retry_seconds=0.05,
        )
        t1 = now()
        res2 = run_workspace(
            work2,
            backup_root=store2.root,
            repo_root=repo,
            preemption_watcher=watcher,
        )
        dt2 = now() - t1
        assert res2["status"] == "interrupted"
        assert res2["exit_code"] == 75
        assert res2["preemption_reason"] == "gcp-metadata-preempted"
        assert hits["header_ok"] is True
        assert dt2 < 5.0
        assert store2.verify()["gen_id"] == res2["latest_backup"]
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


def test_c12_datagen_shard_progress_heartbeats_and_periodic_shard_backup(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, os, signal, sys
            from pathlib import Path

            out = Path(sys.argv[-1])
            shards = out / "shards"
            raw_dir = out / "raw"
            shards.mkdir(parents=True, exist_ok=True)
            raw_dir.mkdir(parents=True, exist_ok=True)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
            (out / "pid").write_text(str(os.getpid()))
            for idx in range(2):
                (raw_dir / f"bulk-{idx}.f16").write_bytes(b"BIG-RAW" * 100)
                (shards / f"streams-{idx:05d}.json").write_text(json.dumps({"idx": idx}))
                assert signal.sigtimedwait({signal.SIGUSR1}, 10)
            (out / "result.json").write_text(json.dumps({"status": "complete"}))
            """
        ),
        encoding="utf-8",
    )
    plan = _minimal_plan(
        steps=[
            {
                "id": "write",
                "kind": "bitdraft",
                "command": "write-bank",
                "args": ["{step_out}"],
                "output": "written",
                "expected_outputs": [
                    "written/result.json",
                    "written/shards/streams-00000.json",
                    "written/shards/streams-00001.json",
                ],
            }
        ],
        backup={
            "artifacts": {"include": ["written/**"]},
            "keep_generations": 3,
            "on_shard": True,
            "shard_backup_every": 1,
            "poll_seconds": 0.05,
        },
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    seen_shards: list[int] = []

    def _on_shard(_step: str, count: int) -> None:
        seen_shards.append(count)
        os.kill(int((work / "written/pid").read_text()), signal.SIGUSR1)

    res = run_workspace(work, backup_root=store.root, repo_root=repo, _on_shard_hook=_on_shard)
    assert res["status"] == "completed"
    assert seen_shards == [1, 2]
    assert compute_progress(work) == (1, 0, 2)
    ws = workspace_status(work_root=work, backup_root=store.root)
    assert record(record(ws["work"])["progress"])["completed_shards"] == 2

    # Check shard_progress heartbeats in events.jsonl and ops.log!
    events = [
        record(json.loads(line))
        for line in (work / "ops/events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    shard_events = [e for e in events if e.get("event") == "shard_progress"]
    assert [e["completed_shards"] for e in shard_events] == [1, 2]
    assert "shards=2" in (work / "ops/ops.log").read_text(encoding="utf-8")

    # Verify the periodic shard backup generation excluded bulk .f16 corpora!
    prev_gen_id = string(store.inspect()["previous"])
    prev_gen = store.verify(generation=prev_gen_id)
    assert string(prev_gen["reason"]).startswith("shard:write:count-")
    prev_files = [string(record(f)["path"]) for f in sequence(prev_gen["files"])]
    assert "written/shards/streams-00000.json" in prev_files
    assert not any(p.endswith(".f16") for p in prev_files)

    # Also verify compute_progress() on replay-tokens progress.json and replay-fuse progress.jsonl!
    replay_plan = _minimal_plan(
        steps=[
            {
                "id": "rep_tok",
                "kind": "bitdraft",
                "command": "replay-tokens",
                "args": [],
                "output": "rep-tok",
            },
            {
                "id": "rep_fuse",
                "kind": "bitdraft",
                "command": "replay-fuse",
                "args": [],
                "output": "rep-fuse",
            },
        ]
    )
    work_r = tmp_path / "work-replay"
    stage_workspace(write_json(tmp_path / "plan-replay.json", replay_plan), work_r, repo_root=repo)
    (work_r / "rep-tok").mkdir()
    write_json(
        work_r / "rep-tok/progress.json", {"records": [{"id": "a"}, {"id": "b"}, {"id": "c"}]}
    )
    (work_r / "rep-fuse").mkdir()
    (work_r / "rep-fuse/progress.jsonl").write_text('{"id":"1"}\n{"id":"2"}\n', encoding="utf-8")
    assert compute_progress(work_r) == (0, 0, 5)


def test_c15_validate_cloud_gcp_and_colab_specs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    valid_gcp: Record = {
        "schema": GCP_LAUNCH_SCHEMA,
        "name": "bitdraft-rehearsal-1",
        "machine_type": "g4-standard-48",
        "zone": "us-central1-b",
        "instance_count": 1,
        "provisioning_model": "SPOT",
        "max_run_duration_seconds": 3600,
        "instance_termination_action": "DELETE",
        "preemption_notice_duration_seconds": 120,
        "disks": [
            {
                "name": "data-hdb",
                "disk_type": "hyperdisk-balanced",
                "size_gb": 2000,
                "provisioned_iops": 10000,
                "provisioned_throughput_mbps": 500,
                "auto_delete": True,
            }
        ],
        "budget": {
            "spot_usd_per_hr": 2.10,
            "max_spend_usd": 3.0,
        },
        "remote_backup_uri": "gs://bitdraft-checkpoints/rehearsal",
    }
    res_48 = validate_gcp_launch_spec(valid_gcp)
    assert res_48["status"] == "valid"
    assert res_48["vram_gb"] == 96
    assert res_48["fractional"] is False
    assert "--preemption-notice-duration=120s" in sequence(res_48["gcloud_flags"])

    # CLI validate-cloud subcommand works offline.
    spec_file = write_json(tmp_path / "gcp-spec.json", valid_gcp)
    assert ops_main(["validate-cloud", str(spec_file)]) == 0
    cli_out = record(json.loads(capsys.readouterr().out))
    assert cli_out["status"] == "valid"

    # g4-standard-48 allowed in us-central1-{b,c,f}.
    for zone in ("us-central1-b", "us-central1-c", "us-central1-f"):
        assert validate_gcp_launch_spec(valid_gcp | {"zone": zone})["status"] == "valid"

    # Fractional g4-standard-24 (48 GB VRAM) allowed ONLY in us-central1-b!
    frac = valid_gcp | {"machine_type": "g4-standard-24", "zone": "us-central1-b"}
    assert validate_gcp_launch_spec(frac)["vram_gb"] == 48
    for bad_zone in ("us-central1-c", "us-central1-f", "us-east1-b"):
        with pytest.raises(ValueError, match="not allowed"):
            validate_gcp_launch_spec(frac | {"zone": bad_zone})

    # Mandatory Spot, DELETE, 120s notice, hyperdisk-balanced, explicit IOPS/throughput, disposable label.
    with pytest.raises(ValueError, match="Spot"):
        validate_gcp_launch_spec(valid_gcp | {"provisioning_model": "STANDARD"})
    with pytest.raises(ValueError, match="DELETE"):
        validate_gcp_launch_spec(valid_gcp | {"instance_termination_action": "STOP"})
    with pytest.raises(ValueError, match="120s"):
        validate_gcp_launch_spec(valid_gcp | {"preemption_notice_duration_seconds": 60})
    with pytest.raises(ValueError, match="hyperdisk-balanced"):
        validate_gcp_launch_spec(
            valid_gcp
            | {
                "disks": [
                    {
                        "name": "d1",
                        "disk_type": "pd-ssd",
                        "size_gb": 500,
                        "provisioned_iops": 5000,
                        "provisioned_throughput_mbps": 250,
                    }
                ]
            }
        )
    with pytest.raises(ValueError, match="bitdraft-disposable"):
        validate_gcp_launch_spec(
            valid_gcp
            | {
                "disks": [
                    {
                        "name": "d1",
                        "disk_type": "hyperdisk-balanced",
                        "size_gb": 500,
                        "provisioned_iops": 5000,
                        "provisioned_throughput_mbps": 250,
                        "auto_delete": False,
                    }
                ]
            }
        )

    # Quota overrun fails closed (tightening below approved live quotas allowed; exceeding rejected).
    with pytest.raises(ValueError, match="CPUS_ALL_REGIONS"):
        validate_gcp_launch_spec(
            valid_gcp
            | {
                "quotas": {"cpus_all_regions": 32},
                "budget": {"spot_usd_per_hr": 2.0, "max_spend_usd": 10.0},
            }
        )
    with pytest.raises(ValueError, match="approved live quota"):
        validate_gcp_launch_spec(
            valid_gcp
            | {
                "instance_count": 2,
                "quotas": {"preemptible_rtx_pro_6000_gpus": 2},
                "budget": {"spot_usd_per_hr": 2.0, "max_spend_usd": 10.0},
            }
        )
    with pytest.raises(ValueError, match="PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS"):
        validate_gcp_launch_spec(
            valid_gcp
            | {
                "instance_count": 2,
                "machine_type": "g4-standard-24",
                "budget": {"spot_usd_per_hr": 1.0, "max_spend_usd": 10.0},
            }
        )
    with pytest.raises(ValueError, match="HDB-TOTAL-GB"):
        validate_gcp_launch_spec(
            valid_gcp
            | {
                "disks": [
                    {
                        "name": "d1",
                        "disk_type": "hyperdisk-balanced",
                        "size_gb": 5000,
                        "provisioned_iops": 5000,
                        "provisioned_throughput_mbps": 250,
                    },
                    {
                        "name": "d2",
                        "disk_type": "hyperdisk-balanced",
                        "size_gb": 4000,
                        "provisioned_iops": 5000,
                        "provisioned_throughput_mbps": 250,
                    },
                ]
            }
        )

    # Spend envelope > max_spend_usd or > $390 hard credit ceiling fails closed!
    with pytest.raises(ValueError, match="conservative spend envelope"):
        validate_gcp_launch_spec(
            valid_gcp | {"budget": {"spot_usd_per_hr": 3.0, "max_spend_usd": 2.0}}
        )
    with pytest.raises(ValueError, match="must be in"):
        validate_gcp_launch_spec(
            valid_gcp | {"budget": {"spot_usd_per_hr": 2.0, "max_spend_usd": 400.0}}
        )

    # Colab ephemeral chunk validation.
    valid_colab: Record = {
        "schema": COLAB_CHUNK_SCHEMA,
        "chunk_id": "colab-shard-001",
        "max_scratch_gb": 80.0,
        "estimated_chunk_bytes": 40 * 1024 * 1024 * 1024,
        "max_runtime_minutes": 180,
        "remote_durability_target": "gs://bitdraft-checkpoints/colab-001",
        "checkpoint_every_minutes": 15,
    }
    assert validate_colab_chunk_spec(valid_colab)["status"] == "valid"
    assert (
        validate_colab_chunk_spec(
            valid_colab | {"remote_durability_target": "/content/drive/MyDrive/bitdraft"}
        )["status"]
        == "valid"
    )
    with pytest.raises(ValueError, match="bounded"):
        validate_colab_chunk_spec(valid_colab | {"max_scratch_gb": 500.0})
    with pytest.raises(ValueError, match="exceeds bounded scratch"):
        validate_colab_chunk_spec(valid_colab | {"estimated_chunk_bytes": 90 * 1024 * 1024 * 1024})
    for bad_target in (
        "/content/local-dir",
        "/tmp/ephemeral",
        "/content/drive/../ephemeral",
        "/content/drive/MyDrive/../../ephemeral",
        "",
    ):
        with pytest.raises(ValueError):
            validate_colab_chunk_spec(valid_colab | {"remote_durability_target": bad_target})


def test_w2_c03_remote_upload_verify_streaming_sha_and_atomic_pointer_cas(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "in.txt"
    src.write_text("seed-payload\n", encoding="utf-8")
    plan = _minimal_plan(inputs=[{"name": "in1", "source": str(src), "dest": "inputs/in1.txt"}])
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    g1 = string(store.backup(work, selection=sel, reason="g1", keep_generations=2)["gen_id"])

    # 1) Wrong-length upload is rejected IMMEDIATELY before publishing pointers!
    class _TruncatingTransport(_FakeInMemoryTransport):
        def put_bytes(
            self,
            payload: bytes,
            key: str,
            *,
            if_generation_match: str | None = None,
        ) -> RemoteObject:
            truncated = payload[:-1] if key.endswith("inputs/in1.txt") and payload else payload
            return super().put_bytes(truncated, key, if_generation_match=if_generation_match)

    trunc_transport = _TruncatingTransport()
    with pytest.raises(RemoteSyncError, match="size mismatch"):
        RemoteSyncer(store, trunc_transport).sync_generation(g1)
    assert REMOTE_POINTER_KEY not in trunc_transport.objects

    # 2) Missing remote custom SHA-256 metadata triggers bounded-streaming SHA-256 check!
    class _NoMetadataShaTransport(_FakeInMemoryTransport):
        def __init__(self) -> None:
            super().__init__()
            self.streamed_keys: list[str] = []

        def stat(self, key: str) -> RemoteObject | None:
            obj = super().stat(key)
            if obj is None:
                return None
            return RemoteObject(key=obj.key, generation=obj.generation, size=obj.size, sha256=None)

        def iter_chunks(self, key: str, *, chunk_size: int = 1024) -> Any:
            self.streamed_keys.append(key)
            data, _ = self.read_bytes(key)
            for idx in range(0, len(data), min(chunk_size, 4)):
                yield data[idx : idx + min(chunk_size, 4)]

    no_sha_transport = _NoMetadataShaTransport()
    no_sha_syncer = RemoteSyncer(store, no_sha_transport)
    assert no_sha_syncer.sync_generation(g1)["status"] == "synced"
    assert no_sha_syncer.require_synced_before_teardown()["status"] == "teardown_safe"
    payload_key = f"generations/{g1}/files/inputs/in1.txt"
    assert payload_key in no_sha_transport.streamed_keys

    # Corrupt payload with SAME length -> verify_remote and teardown MUST REJECT!
    orig_bytes, orig_gen = no_sha_transport.objects[payload_key]
    corrupted = bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:]
    assert len(corrupted) == len(orig_bytes)
    no_sha_transport.objects[payload_key] = (corrupted, orig_gen)
    with pytest.raises(RemoteSyncError, match="content mismatch"):
        no_sha_syncer.verify_remote()
    with pytest.raises(RemoteSyncError, match="content mismatch"):
        no_sha_syncer.require_synced_before_teardown()

    # 3) Delayed/racy publisher cannot mutate previous or current when pointer.json CAS fails!
    race_transport = _FakeInMemoryTransport()
    syncer = RemoteSyncer(store, race_transport)
    assert syncer.sync_generation(g1)["status"] == "synced"

    (work / "out-a").mkdir()
    (work / "out-a/f.txt").write_text("v2\n", encoding="utf-8")
    g2 = string(store.backup(work, selection=sel, reason="g2", keep_generations=3)["gen_id"])
    (work / "out-a/f.txt").write_text("v3\n", encoding="utf-8")
    g3 = string(store.backup(work, selection=sel, reason="g3", keep_generations=3)["gen_id"])

    # Publisher A starts syncing g2; right before pointer CAS, Publisher B publishes g3!
    def _race_publish_g3(phase: str, _key: str) -> None:
        if phase == "before_pointer":
            assert syncer.sync_generation(g3)["status"] == "synced"

    with pytest.raises(PreconditionFailedError):
        syncer.sync_generation(g2, _fault_hook=_race_publish_g3)
    # pointer.json MUST still have current=g3 and previous=g1 (NEVER corrupted by delayed g2)!
    final_ptr = record(json.loads(race_transport.objects[REMOTE_POINTER_KEY][0].decode("utf-8")))
    assert record(final_ptr["current"])["gen_id"] == g3
    assert record(final_ptr["previous"])["gen_id"] == g1
    assert syncer.verify_remote()["gen_id"] == g3


def test_w2_c03_c11_backup_leases_and_workspace_snapshot_lock(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "in.txt"
    src.write_text("v1\n", encoding="utf-8")
    plan = _minimal_plan(inputs=[{"name": "in1", "source": str(src), "dest": "inputs/in1.txt"}])
    work = tmp_path / "work"
    store_a = BackupStore(tmp_path / "store-a")
    store_b = BackupStore(tmp_path / "store-b")
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    g1 = string(store_a.backup(work, selection=sel, reason="g1", keep_generations=2)["gen_id"])

    # Two distinct upload leases on g1: releasing lease1 keeps g1 protected until lease2 releases!
    lease1 = store_a.protect_generation(g1)
    lease2 = store_a.protect_generation(g1)
    assert lease1 != lease2
    store_a.unprotect_generation(g1, lease1)
    # Duplicate release of lease1 must not drop lease2!
    store_a.unprotect_generation(g1, lease1)
    assert g1 in store_a.protected_generations()

    (work / "out-a").mkdir()
    (work / "out-a/f.txt").write_text("v2\n", encoding="utf-8")
    store_a.backup(work, selection=sel, reason="g2", keep_generations=2)
    (work / "out-a/f.txt").write_text("v3\n", encoding="utf-8")
    store_a.backup(work, selection=sel, reason="g3", keep_generations=2)
    assert (store_a.generations_dir / g1).is_dir()

    store_a.unprotect_generation(g1, lease2)
    assert g1 not in store_a.protected_generations()

    # Workspace snapshot lock prevents Store B from sweeping Store A's active .tmp-snap-*!
    store_a_in_copy = threading.Event()
    allow_store_a_finish = threading.Event()
    store_b_done = threading.Event()
    store_b_error: list[BaseException] = []

    def _hold_snap_a(phase: str, _staging: Path) -> None:
        if phase == "mid_copy":
            store_a_in_copy.set()
            assert allow_store_a_finish.wait(timeout=5.0)
            # Active snapshot dir must still exist while Store A holds .ops-snapshot.lock!
            snaps = [p for p in (work / "ops").iterdir() if p.name.startswith(".tmp-snap-")]
            assert len(snaps) == 1

    def _run_store_b() -> None:
        try:
            store_b.backup(work, selection=sel, reason="store-b", keep_generations=2)
        except BaseException as exc:
            store_b_error.append(exc)
        finally:
            store_b_done.set()

    t_a = threading.Thread(
        target=lambda: store_a.backup(
            work, selection=sel, reason="store-a", _fault_hook=_hold_snap_a
        )
    )
    t_a.start()
    assert store_a_in_copy.wait(timeout=5.0)
    t_b = threading.Thread(target=_run_store_b)
    t_b.start()
    # Store B MUST block on <workspace>/.ops-snapshot.lock while Store A is mid-copy!
    assert not store_b_done.wait(timeout=0.2)
    assert (work / ".ops-snapshot.lock").is_file()
    allow_store_a_finish.set()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)
    assert not store_b_error
    assert string(store_b.verify()["gen_id"]).startswith("gen-")


def test_w2_c14_reconcile_local_and_remote_before_advancing_and_teardown(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        "from pathlib import Path\nimport sys\nout = Path(sys.argv[-1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n(out / 'ok.txt').write_text('done')\n",
        encoding="utf-8",
    )
    plan = _minimal_plan(
        steps=[
            {
                "id": "s1",
                "kind": "bitdraft",
                "command": "replay-agreement",
                "args": ["{step_out}"],
                "output": "out-1",
                "expected_outputs": ["out-1/ok.txt"],
                "backup_after": True,
            },
            {
                "id": "s2",
                "kind": "bitdraft",
                "command": "replay-agreement",
                "args": ["{step_out}"],
                "output": "out-2",
                "expected_outputs": ["out-2/ok.txt"],
                "backup_after": True,
            },
        ],
        backup={"artifacts": {"include": ["out-1/**", "out-2/**"]}, "keep_generations": 2},
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    # Complete s1 locally WITHOUT remote sync (simulating remote failure after local backup).
    transport = _FakeInMemoryTransport()
    syncer = RemoteSyncer(store, transport)
    fail_once = True

    def _fail_first_pointer(key: str, _payload: bytes, _match: str | None) -> None:
        nonlocal fail_once
        if fail_once and key == REMOTE_POINTER_KEY:
            fail_once = False
            raise RemoteSyncError("simulated remote outage after s1 local backup")

    transport.pre_put_hook = _fail_first_pointer
    with pytest.raises(RemoteSyncError, match="simulated remote outage"):
        run_workspace(work, backup_root=store.root, repo_root=repo, remote_syncer=syncer)
    transport.pre_put_hook = None
    # s1 is completed locally and locally durable in store, while remote still has no pointer!
    assert store.verify_if_committed() is not None
    assert syncer.remote_lag()["synced"] is False
    assert not (work / "out-2/ok.txt").exists()

    # Track remote syncs relative to s2 execution: s1's local gen MUST publish BEFORE s2 starts!
    s1_gen = string(store.verify()["gen_id"])
    events_before = len((work / "ops/events.jsonl").read_text(encoding="utf-8").splitlines())
    res = run_workspace(work, backup_root=store.root, repo_root=repo, remote_syncer=syncer)
    assert res["status"] == "completed"
    assert syncer.require_synced_before_teardown()["status"] == "teardown_safe"

    new_events = [
        record(json.loads(line))
        for line in (work / "ops/events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[events_before:]
    ]
    idx_s1_remote = next(
        i
        for i, e in enumerate(new_events)
        if e.get("event") == "remote_sync"
        and e.get("step") == "s1"
        and record(e["receipt"]).get("gen_id") == s1_gen
    )
    idx_s2_start = next(
        i
        for i, e in enumerate(new_events)
        if e.get("event") == "step_start" and e.get("step") == "s2"
    )
    assert idx_s1_remote < idx_s2_start

    # Also verify: if all steps completed locally & backed up locally, a fresh empty remote
    # reconciles the existing local generation BEFORE teardown verification!
    fresh_remote = _FakeInMemoryTransport()
    fresh_syncer = RemoteSyncer(store, fresh_remote)
    assert fresh_syncer.remote_lag()["synced"] is False
    res2 = run_workspace(work, backup_root=store.root, repo_root=repo, remote_syncer=fresh_syncer)
    assert res2["status"] == "completed"
    assert fresh_syncer.require_synced_before_teardown()["status"] == "teardown_safe"


def test_w2_c01_c07_no_double_hash_external_manifest_and_completed_train_rebind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, sys
            from pathlib import Path

            cmd = sys.argv[1]
            if cmd == "train":
                cfg_path, out = Path(sys.argv[-2]), Path(sys.argv[-1])
                cfg = json.loads(cfg_path.read_text())
                assert Path(cfg["corpus"]["path"]).is_file()
                (out / "checkpoints").mkdir(parents=True, exist_ok=True)
                (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
                exp_bytes = b"GGUF-export-1"
                (out / "model.gguf").write_bytes(exp_bytes)
                import hashlib
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 1,
                    "checkpoint": "checkpoints/step-0000001.pt",
                    "export": {
                        "path": "model.gguf",
                        "bytes": len(exp_bytes),
                        "sha256": hashlib.sha256(exp_bytes).hexdigest(),
                    },
                }))
            else:
                cfg_path, out = Path(sys.argv[-2]), Path(sys.argv[-1])
                cfg = json.loads(cfg_path.read_text())
                corpus_p = Path(cfg["corpus"]["path"])
                assert corpus_p.is_file(), f"effective-config still points to deleted host: {corpus_p}"
                out.mkdir(parents=True, exist_ok=True)
                (out / "eval.json").write_text(json.dumps({"corpus": str(corpus_p)}))
            """
        ),
        encoding="utf-8",
    )

    host_a_dir = tmp_path / "host-a-ext"
    host_a_dir.mkdir()
    corpus_a = host_a_dir / "corpus.json"
    corpus_a.write_text('{"records": []}\n', encoding="utf-8")
    train_cfg = write_json(tmp_path / "train.json", {"budget": {"updates": 1}})
    plan = _minimal_plan(
        inputs=[
            {"name": "cfg", "source": str(train_cfg), "dest": "inputs/train.json"},
            {"name": "corpus", "source": str(corpus_a), "mode": "external"},
        ],
        steps=[
            {
                "id": "fit",
                "kind": "train",
                "config": "inputs/train.json",
                "config_pins": {"corpus": "{input:corpus}"},
                "output": "fit",
            },
            {
                "id": "downstream",
                "kind": "bitdraft",
                "command": "eval-dev",
                "args": ["{work_root}/ops/steps/fit/effective-config.json", "{step_out}"],
                "output": "eval",
                "expected_outputs": ["eval/eval.json"],
            },
        ],
        backup={
            "artifacts": {"include": ["inputs/**", "fit/**", "eval/**"]},
            "keep_generations": 2,
        },
        policy={"threads": 1},
    )
    work_a = tmp_path / "work-a"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work_a, repo_root=repo)

    # Count sha256_file calls on external corpus_a across verify_workspace + _prepare_train_config!
    import bitdraft.io as bd_io

    corpus_hashes = 0
    orig_io_sha = bd_io.sha256_file

    def _counting_sha(path: Path) -> str:
        nonlocal corpus_hashes
        if path.resolve() == corpus_a.resolve():
            corpus_hashes += 1
        return orig_io_sha(path)

    monkeypatch.setattr("bitdraft.io.sha256_file", _counting_sha)
    monkeypatch.setattr("bitdraft.ops.manifest.sha256_file", _counting_sha)
    monkeypatch.setattr("bitdraft.ops.runner.sha256_file", _counting_sha)

    # Interrupt immediately after 'fit' completes (BEFORE 'downstream' runs)!
    def _stop_after_fit(step_id: str) -> None:
        if step_id == "fit":
            os.kill(os.getpid(), signal.SIGTERM)

    res_a = run_workspace(
        work_a,
        backup_root=store.root,
        repo_root=repo,
        _on_step_complete_hook=_stop_after_fit,
    )
    assert res_a["status"] == "interrupted"
    assert res_a["step"] == "downstream"
    assert corpus_hashes == 1, f"expected external corpus hashed once, got {corpus_hashes}"

    monkeypatch.undo()

    # Destroy Host A completely, relocate corpus to Host B, restore & run downstream!
    host_b_dir = tmp_path / "host-b-ext"
    host_b_dir.mkdir()
    corpus_b = host_b_dir / "relocated-corpus.json"
    corpus_b.write_bytes(corpus_a.read_bytes())
    shutil.rmtree(work_a)
    shutil.rmtree(host_a_dir)

    work_b = tmp_path / "work-b"
    store.restore(work_b, external_bindings={"corpus": corpus_b}, repo_root=repo)
    res_b = run_workspace(work_b, backup_root=store.root, repo_root=repo)
    assert res_b["status"] == "completed"
    eval_out = read_json(work_b / "eval/eval.json")
    assert Path(string(eval_out["corpus"])) == corpus_b.resolve()


def test_w2_c02_c09_shared_train_receipt_validator_rejects_mismatched_and_bare_receipts(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, sys
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            out.mkdir(parents=True, exist_ok=True)
            (out / "checkpoints").mkdir(exist_ok=True)
            mode = (out / "mode").read_text().strip()
            if mode == "complete-step-mismatch":
                (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
                (out / "model.gguf").write_bytes(b"export")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000001.pt",
                    "export": "model.gguf",
                }))
                sys.exit(0)
            if mode == "complete-bad-pattern":
                (out / "checkpoints/latest.pt").write_bytes(b"ckpt-2")
                (out / "model.gguf").write_bytes(b"export")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/latest.pt",
                    "export": "model.gguf",
                }))
                sys.exit(0)
            if mode == "bare-signal-stop":
                (out / "result.json").write_text(json.dumps({"outcome": "signal-stop"}))
                sys.exit(75)
            if mode == "signal-stop-step-mismatch":
                (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "signal-stop",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000001.pt",
                }))
                sys.exit(75)
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "cfg.json", {"budget": {"updates": 2}})
    plan = _minimal_plan(
        inputs=[{"name": "cfg", "source": "cfg.json", "dest": "inputs/cfg.json"}],
        steps=[{"id": "fit", "kind": "train", "config": "inputs/cfg.json", "output": "out-a"}],
        policy={"threads": 1},
    )
    plan_path = write_json(tmp_path / "plan.json", plan)

    for case, expected_err in (
        ("complete-step-mismatch", "disagrees with checkpoint step"),
        ("complete-bad-pattern", "invalid checkpoint filename pattern"),
        ("bare-signal-stop", "missing updates"),
        ("signal-stop-step-mismatch", "disagrees with checkpoint step"),
    ):
        work = tmp_path / f"work-{case}"
        stage_workspace(plan_path, work, repo_root=repo)
        (work / "out-a").mkdir(parents=True)
        (work / "out-a/mode").write_text(case, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_err):
            run_workspace(work, repo_root=repo)
        st = record(record(read_json(work / "ops/state.json")["steps"])["fit"])
        assert st["status"] == "failed"


def test_w2_c06_immediate_preemption_during_blocking_backup_and_shutdown_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, signal, sys, time
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            ckpts = out / "checkpoints"
            ckpts.mkdir(parents=True, exist_ok=True)
            stopped = False
            def _h(_s, _f):
                global stopped
                stopped = True
                (out / "term_ts").write_text(f"{time.monotonic():.6f}")
            signal.signal(signal.SIGTERM, _h)
            (ckpts / "step-0000001.pt").write_bytes(b"ckpt-1")
            deadline = time.monotonic() + 30.0
            while not stopped and time.monotonic() < deadline:
                time.sleep(0.01)
            (out / "result.json").write_text(json.dumps({
                "outcome": "signal-stop",
                "updates": 1,
                "checkpoint": "checkpoints/step-0000001.pt",
            }))
            sys.exit(75)
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "cfg.json", {"budget": {"updates": 5}})
    plan = _minimal_plan(
        inputs=[{"name": "cfg", "source": "cfg.json", "dest": "inputs/cfg.json"}],
        steps=[{"id": "fit", "kind": "train", "config": "inputs/cfg.json", "output": "out-a"}],
        backup={
            "artifacts": {"include": ["inputs/**", "out-a/**"]},
            "keep_generations": 2,
            "on_checkpoint": True,
            "poll_seconds": 0.02,
        },
        policy={"threads": 1, "grace_seconds": 5.0, "shutdown_budget_seconds": 4.0},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    in_blocking_backup = threading.Event()
    backup_unblock_ts: list[float] = []
    preempt_cb: list[Any] = []

    class _ManualWatcher:
        def start(self, on_preempt: Any) -> None:
            preempt_cb.append(on_preempt)

        def stop(self) -> None:
            return None

    orig_backup = BackupStore.backup
    first_ckpt_blocked = False

    def _slow_ckpt_backup(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        nonlocal first_ckpt_blocked
        if not first_ckpt_blocked and kwargs.get("reason", "").startswith("checkpoint:"):
            first_ckpt_blocked = True
            in_blocking_backup.set()
            # Block main thread inside synchronous backup for 0.8s!
            threading.Event().wait(0.8)
            backup_unblock_ts.append(now())
        return orig_backup(self, *args, **kwargs)

    monkeypatch.setattr(BackupStore, "backup", _slow_ckpt_backup)

    def _fire_preempt() -> None:
        assert in_blocking_backup.wait(timeout=5.0)
        assert preempt_cb
        preempt_cb[0]("gcp-metadata-preempted")

    threading.Thread(target=_fire_preempt, daemon=True).start()
    res = run_workspace(
        work,
        backup_root=store.root,
        repo_root=repo,
        preemption_watcher=_ManualWatcher(),
    )
    assert res["status"] == "interrupted"
    assert res["preemption_reason"] == "gcp-metadata-preempted"
    # Child MUST have received SIGTERM BEFORE the blocking backup unblocked!
    term_ts = float((work / "out-a/term_ts").read_text(encoding="utf-8"))
    assert backup_unblock_ts and term_ts < backup_unblock_ts[0]

    # Verify GcsCliTransport caps subprocess timeout to remaining shared shutdown deadline!
    seen_timeouts: list[float] = []
    orig_timeout_for = GcsCliTransport._timeout_for

    def _record_timeout(self: GcsCliTransport, deadline: Any, context: str) -> float:
        t = orig_timeout_for(self, deadline, context)
        seen_timeouts.append(t)
        return t

    class _FakeStatPopen:
        def __init__(self, _argv: list[str], **kwargs: Any) -> None:
            out_sink = kwargs.get("stdout")
            if out_sink is not None:
                out_sink.write(b'{"generation": "1", "size": "5"}')

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
            return 0

    monkeypatch.setattr(GcsCliTransport, "_timeout_for", _record_timeout)
    monkeypatch.setattr(subprocess, "Popen", _FakeStatPopen)
    gcs = GcsCliTransport("gs://bitdraft-checkpoints/run-01", timeout_seconds=300.0)
    gcs.stat("store.json", deadline=now() + 2.5)
    assert seen_timeouts and 0 < seen_timeouts[0] <= 2.5
    with pytest.raises(RemoteSyncTimeoutError):
        gcs.stat("store.json", deadline=now() - 0.1)


def test_w2_c08_required_concurrent_write_and_exit_fnf_never_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, sys, time
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            (out / "checkpoints").mkdir(parents=True, exist_ok=True)
            (out / "metrics.jsonl").write_text('{"step": 1}\\n')
            (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
            time.sleep(0.15)
            (out / "checkpoints/step-0000002.pt").write_bytes(b"ckpt-2")
            exp_bytes = b"GGUF-export"
            (out / "model.gguf").write_bytes(exp_bytes)
            import hashlib
            (out / "result.json").write_text(json.dumps({
                "outcome": "budget-reached",
                "updates": 2,
                "checkpoint": "checkpoints/step-0000002.pt",
                "export": {
                    "path": "model.gguf",
                    "bytes": len(exp_bytes),
                    "sha256": hashlib.sha256(exp_bytes).hexdigest(),
                },
            }))
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "cfg.json", {"budget": {"updates": 2}})
    plan_req = _minimal_plan(
        inputs=[{"name": "cfg", "source": "cfg.json", "dest": "inputs/cfg.json"}],
        steps=[{"id": "fit", "kind": "train", "config": "inputs/cfg.json", "output": "out-a"}],
        backup={
            "artifacts": {
                "include": ["inputs/**", "out-a/**"],
                "required": ["out-a/metrics.jsonl"],
            },
            "keep_generations": 2,
            "on_checkpoint": True,
            "poll_seconds": 0.02,
        },
        policy={"threads": 1},
    )

    # 1) ConcurrentWriteError on a REQUIRED .jsonl MUST fail closed!
    work1 = tmp_path / "work-req"
    stage_workspace(write_json(tmp_path / "plan-req.json", plan_req), work1, repo_root=repo)

    def _raise_req_cw(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        if kwargs.get("reason", "").startswith("checkpoint:"):
            raise ConcurrentWriteError(
                work1 / "out-a/metrics.jsonl", "source file changed during copy"
            )
        raise AssertionError("unexpected call")

    monkeypatch.setattr(BackupStore, "backup", _raise_req_cw)
    with pytest.raises(ConcurrentWriteError):
        run_workspace(work1, backup_root=tmp_path / "store-req", repo_root=repo)

    # 2) Arbitrary FileNotFoundError during child exit MUST NOT be swallowed!
    work2 = tmp_path / "work-fnf"
    stage_workspace(tmp_path / "plan-req.json", work2, repo_root=repo)

    def _raise_fnf_after_exit(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        if kwargs.get("reason", "").startswith("checkpoint:"):
            # Wait briefly so child has exited (proc.poll() is not None) before raising FNF!
            threading.Event().wait(0.3)
            raise FileNotFoundError(work2 / "inputs/cfg.json")
        raise AssertionError("unexpected call")

    monkeypatch.setattr(BackupStore, "backup", _raise_fnf_after_exit)
    with pytest.raises(FileNotFoundError):
        run_workspace(work2, backup_root=tmp_path / "store-fnf", repo_root=repo)


def test_w2_c12_periodic_replay_backup_includes_referenced_payloads_and_rejects_missing(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, os, signal, sys
            from pathlib import Path

            out = Path(sys.argv[-1])
            out.mkdir(parents=True, exist_ok=True)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
            (out / "pid").write_text(str(os.getpid()))
            (out / "specification.json").write_text(json.dumps({"schema": "replay-v1"}))
            (out / "fusion-specification.json").write_text(
                json.dumps({"schema": "fusion-specification-v1"})
            )
            # Uncommitted raw file that must NOT enter periodic backup:
            (out / "raw").mkdir(exist_ok=True)
            (out / "raw/in-flight.f16").write_bytes(b"UNCOMMITTED-RAW")
            records = []
            for idx in range(2):
                cell = out / "attempt-0" / f"rec-{idx}"
                cell.mkdir(parents=True, exist_ok=True)
                fused = cell / "fused.f16"
                fused.write_bytes(f"FUSED-DATA-{idx}".encode())
                soft = cell / "soft.bin"
                soft.write_bytes(f"SOFT-DATA-{idx}".encode())
                meta = cell / "fused-metadata.json"
                meta.write_text(json.dumps({"id": f"rec-{idx}"}))
                def _ref(p: Path) -> dict:
                    b = p.read_bytes()
                    return {
                        "path": p.relative_to(out).as_posix(),
                        "bytes": len(b),
                        "sha256": hashlib.sha256(b).hexdigest(),
                    }
                records.append({
                    "id": f"rec-{idx}",
                    "metadata": _ref(meta),
                    "files": [_ref(fused), _ref(soft)],
                })
                (out / "progress.json").write_text(json.dumps({"records": records}))
                assert signal.sigtimedwait({signal.SIGUSR1}, 10)
            (out / "result.json").write_text(json.dumps({"status": "complete"}))
            """
        ),
        encoding="utf-8",
    )
    plan = _minimal_plan(
        steps=[
            {
                "id": "fuse",
                "kind": "bitdraft",
                "command": "replay-fuse",
                "args": ["{step_out}"],
                "output": "replayed",
                "expected_outputs": ["replayed/result.json", "replayed/progress.json"],
            }
        ],
        backup={
            "artifacts": {
                "include": ["replayed/**"],
                "exclude": ["**/raw/**"],
            },
            "keep_generations": 3,
            "on_shard": True,
            "shard_backup_every": 1,
            "poll_seconds": 0.05,
        },
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    seen: list[int] = []

    def _on_shard(_step: str, count: int) -> None:
        seen.append(count)
        os.kill(int((work / "replayed/pid").read_text()), signal.SIGUSR1)

    res = run_workspace(work, backup_root=store.root, repo_root=repo, _on_shard_hook=_on_shard)
    assert res["status"] == "completed"
    assert seen == [1, 2]

    # Periodic shard backup MUST contain progress.json AND rec-0's fused.f16, soft.bin, metadata!
    prev_gen_id = string(store.inspect()["previous"])
    prev_gen = store.verify(generation=prev_gen_id)
    assert string(prev_gen["reason"]).startswith("shard:fuse:count-")
    prev_files = {string(record(f)["path"]) for f in sequence(prev_gen["files"])}
    assert "replayed/progress.json" in prev_files
    assert "replayed/fusion-specification.json" in prev_files
    assert "replayed/attempt-0/rec-0/fused.f16" in prev_files
    assert "replayed/attempt-0/rec-0/soft.bin" in prev_files
    assert "replayed/attempt-0/rec-0/fused-metadata.json" in prev_files
    assert "replayed/raw/in-flight.f16" not in prev_files

    # Backing up a progress.json whose referenced fused.f16 is excluded/missing MUST fail closed!
    with pytest.raises(ValueError, match="references un-backed-up file"):
        store.backup(
            work,
            selection=ArtifactSelection(include=("replayed/**",), exclude=("**/*.f16",)),
            reason="broken-exclude",
        )


def test_w2_c15_hyperdisk_perf_pricing_and_quota_tightening() -> None:
    base_spec: Record = {
        "schema": GCP_LAUNCH_SCHEMA,
        "name": "bitdraft-pricing",
        "machine_type": "g4-standard-48",
        "zone": "us-central1-b",
        "instance_count": 1,
        "provisioning_model": "SPOT",
        "max_run_duration_seconds": 3600,
        "instance_termination_action": "DELETE",
        "preemption_notice_duration_seconds": 120,
        "disks": [
            {
                "name": "hdb",
                "disk_type": "hyperdisk-balanced",
                "size_gb": 2000,
                "provisioned_iops": 3000,
                "provisioned_throughput_mbps": 140,
                "auto_delete": True,
            }
        ],
        "budget": {"spot_usd_per_hr": 2.0, "max_spend_usd": 10.0},
    }
    low_perf = validate_gcp_launch_spec(base_spec)
    high_perf = validate_gcp_launch_spec(
        base_spec
        | {
            "disks": [
                {
                    "name": "hdb",
                    "disk_type": "hyperdisk-balanced",
                    "size_gb": 2000,
                    "provisioned_iops": 160000,
                    "provisioned_throughput_mbps": 2400,
                    "auto_delete": True,
                }
            ]
        }
    )
    low_usd = float(cast(float, low_perf["conservative_spend_usd"]))
    high_usd = float(cast(float, high_perf["conservative_spend_usd"]))
    assert high_usd > low_usd + 1.0

    # Quota overrides may tighten below approved limits, NEVER exceed them.
    assert (
        validate_gcp_launch_spec(base_spec | {"quotas": {"cpus_all_regions": 48}})["status"]
        == "valid"
    )
    for bad_q in (
        {"cpus_all_regions": 65},
        {"preemptible_rtx_pro_6000_gpus": 2},
        {"hdb_total_gb": 8001},
    ):
        with pytest.raises(ValueError, match="approved live quota"):
            validate_gcp_launch_spec(base_spec | {"quotas": bad_q})


def test_w2_clearance_bundle_config_pin_and_cross_host_rebind(tmp_path: Path) -> None:
    parsed = StepSpec.parse(
        {
            "id": "fit",
            "kind": "train",
            "config": "inputs/train.json",
            "config_pins": {"clearance_bundle": "{input:clearance_bundle}"},
            "output": "fit",
        }
    )
    assert parsed.config_pins == {"clearance_bundle": "{input:clearance_bundle}"}

    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, sys
            from pathlib import Path

            cfg_path, out = Path(sys.argv[-2]), Path(sys.argv[-1])
            cfg = json.loads(cfg_path.read_text())
            cb = cfg["clearance_bundle"]
            assert isinstance(cb, dict) and "sha256" in cb and "path" in cb
            cb_path = (cfg_path.parent / cb["path"]).resolve()
            assert cb_path.is_file()
            (out / "checkpoints").mkdir(parents=True, exist_ok=True)
            (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
            exp_bytes = b"GGUF-export"
            (out / "model.gguf").write_bytes(exp_bytes)
            import hashlib
            (out / "result.json").write_text(json.dumps({
                "outcome": "budget-reached",
                "updates": 1,
                "checkpoint": "checkpoints/step-0000001.pt",
                "export": {
                    "path": "model.gguf",
                    "bytes": len(exp_bytes),
                    "sha256": hashlib.sha256(exp_bytes).hexdigest(),
                },
            }))
            """
        ),
        encoding="utf-8",
    )

    host_a_dir = tmp_path / "host-a"
    host_a_dir.mkdir()
    dummy_model = host_a_dir / "model.gguf"
    dummy_model.write_bytes(b"model")
    dummy_corpus = host_a_dir / "corpus.json"
    dummy_corpus.write_text('{"records": []}\n', encoding="utf-8")
    bundle_a = host_a_dir / "worker-clearance.json"
    bundle_a.write_text('{"schema": "clearance-bundle-v1"}\n', encoding="utf-8")

    train_cfg = write_json(
        tmp_path / "train.json",
        {
            "mode": "fresh",
            "device": "cpu",
            "updates": 1,
            "calibration": {"sequences": 1, "windows": 1, "seed": 1},
            "source": str(dummy_model),
            "baseline": str(dummy_model),
            "vocabulary": str(dummy_model),
            "corpus": str(dummy_corpus),
        },
    )
    plan = _minimal_plan(
        inputs=[
            {"name": "cfg", "source": str(train_cfg), "dest": "inputs/train.json"},
            {"name": "model", "source": str(dummy_model), "dest": "inputs/model.gguf"},
            {"name": "corpus", "source": str(dummy_corpus), "dest": "inputs/corpus.json"},
            {"name": "clearance_bundle", "source": str(bundle_a), "mode": "external"},
        ],
        steps=[
            {
                "id": "fit",
                "kind": "train",
                "config": "inputs/train.json",
                "config_pins": {
                    "source": "{input:model}",
                    "baseline": "{input:model}",
                    "vocabulary": "{input:model}",
                    "corpus": "{input:corpus}",
                    "clearance_bundle": "{input:clearance_bundle}",
                },
                "output": "fit",
            }
        ],
        backup={"artifacts": {"include": ["inputs/**", "fit/**"]}, "keep_generations": 2},
        policy={"threads": 1},
    )
    work_a = tmp_path / "work-a"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work_a, repo_root=repo)
    assert run_workspace(work_a, backup_root=store.root, repo_root=repo)["status"] == "completed"

    # Delete Host A completely and restore onto Host B with relocated clearance_bundle!
    host_b_dir = tmp_path / "host-b"
    host_b_dir.mkdir()
    bundle_b = host_b_dir / "relocated-clearance.json"
    bundle_b.write_bytes(bundle_a.read_bytes())
    shutil.rmtree(work_a)
    shutil.rmtree(host_a_dir)

    work_b = tmp_path / "work-b"
    store.restore(work_b, external_bindings={"clearance_bundle": bundle_b}, repo_root=repo)
    assert run_workspace(work_b, backup_root=store.root, repo_root=repo)["status"] == "completed"

    eff_path = work_b / "ops/steps/fit/effective-config.json"
    loaded_cfg = TrainConfig.from_file(eff_path)
    assert loaded_cfg.clearance_bundle == bundle_b.resolve()
    assert loaded_cfg.clearance_bundle_sha256 == sha256_file(bundle_b)


def test_w3_c04_c15_gcp_launch_spec_enforces_managed_label_for_killswitch() -> None:
    import importlib.util
    import sys

    base_spec: Record = {
        "schema": GCP_LAUNCH_SCHEMA,
        "name": "worker-01",
        "machine_type": "g4-standard-48",
        "zone": "us-central1-b",
        "instance_count": 1,
        "provisioning_model": "SPOT",
        "max_run_duration_seconds": 3600,
        "instance_termination_action": "DELETE",
        "preemption_notice_duration_seconds": 120,
        "disks": [
            {
                "name": "hdb",
                "disk_type": "hyperdisk-balanced",
                "size_gb": 500,
                "provisioned_iops": 3000,
                "provisioned_throughput_mbps": 140,
                "auto_delete": True,
            }
        ],
        "budget": {"spot_usd_per_hr": 2.0, "max_spend_usd": 10.0},
    }
    validated = validate_gcp_launch_spec(base_spec)
    labels = record(validated["labels"])
    assert labels["bitdraft-managed"] == "true"
    assert "--labels=bitdraft-managed=true" in sequence(validated["gcloud_flags"])

    # Custom labels preserved alongside mandatory bitdraft-managed=true.
    with_custom = validate_gcp_launch_spec(base_spec | {"labels": {"team": "ml"}})
    assert record(with_custom["labels"]) == {"bitdraft-managed": "true", "team": "ml"}
    assert "--labels=bitdraft-managed=true,team=ml" in sequence(with_custom["gcloud_flags"])

    # Explicit opt-out bitdraft-managed=false MUST be rejected!
    with pytest.raises(ValueError, match="bitdraft-managed=true"):
        validate_gcp_launch_spec(base_spec | {"labels": {"bitdraft-managed": "false"}})

    # Cross-check with billing_killswitch/main.py: worker-01 with validated labels IS authorized!
    ks_path = Path(__file__).resolve().parents[1] / "cloud" / "billing_killswitch" / "main.py"
    spec = importlib.util.spec_from_file_location("bitdraft_ks_cross_check", ks_path)
    assert spec is not None and spec.loader is not None
    ks_mod: Any = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ks_mod
    spec.loader.exec_module(ks_mod)
    vm = ks_mod.VmInfo(
        name=string(validated["name"]),
        zone=string(validated["zone"]),
        status="RUNNING",
        provisioning_model="SPOT",
        labels={str(k): str(v) for k, v in labels.items()},
    )
    allowed, reason = ks_mod._is_authorized_target_vm(
        vm, ks_mod.KillswitchConfig(project_id="bitdraft", budget_rules=())
    )
    assert allowed is True and reason == "authorized"


def test_w3_c14_divergent_remote_generation_on_stale_skipped_refuses_to_advance(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import os, sys
            from pathlib import Path

            step_out = Path(sys.argv[-1])
            step_out.mkdir(parents=True, exist_ok=True)
            tag = os.environ.get("PRODUCER_TAG", "a")
            (step_out / "out.txt").write_text(f"payload-{tag}\\n")
            """
        ),
        encoding="utf-8",
    )
    plan = _minimal_plan(
        run_id="c14-diverge-01",
        steps=[
            {
                "id": "step1",
                "kind": "bitdraft",
                "command": "shortlist",
                "args": ["{step_out}"],
                "output": "s1",
                "expected_outputs": ["s1/out.txt"],
                "backup_after": True,
            },
            {
                "id": "step2",
                "kind": "bitdraft",
                "command": "shortlist",
                "args": ["{step_out}"],
                "output": "s2",
                "expected_outputs": ["s2/out.txt"],
                "backup_after": True,
            },
        ],
        backup={"artifacts": {"include": ["s1/**", "s2/**"]}, "keep_generations": 2},
        policy={"threads": 1},
    )
    plan_file = write_json(tmp_path / "plan.json", plan)

    # Host A completes step1 + step2 and publishes seq=1 and seq=2 to shared remote transport.
    transport = _FakeInMemoryTransport()
    work_a = tmp_path / "work-a"
    store_a = BackupStore(tmp_path / "store-a")
    stage_workspace(plan_file, work_a, repo_root=repo)
    syncer_a = RemoteSyncer(store_a, transport)
    assert (
        run_workspace(work_a, backup_root=store_a.root, remote_syncer=syncer_a, repo_root=repo)[
            "status"
        ]
        == "completed"
    )

    # Case 1: Host B (same run_id & plan_sha, divergent output) runs against remote already at seq=2!
    # Local step1 produces seq=1 -> sync_generation returns stale_skipped with divergent digests!
    # Runner MUST raise RemoteConflictError and NEVER advance to step2!
    work_b = tmp_path / "work-b"
    store_b = BackupStore(tmp_path / "store-b")
    stage_workspace(plan_file, work_b, repo_root=repo)
    syncer_b = RemoteSyncer(store_b, transport)
    old_tag = os.environ.get("PRODUCER_TAG")
    os.environ["PRODUCER_TAG"] = "divergent-host-b"
    try:
        with pytest.raises(RemoteConflictError, match="divergent"):
            run_workspace(work_b, backup_root=store_b.root, remote_syncer=syncer_b, repo_root=repo)
    finally:
        if old_tag is None:
            os.environ.pop("PRODUCER_TAG", None)
        else:
            os.environ["PRODUCER_TAG"] = old_tag
    assert not (work_b / "s2/out.txt").exists()

    # Case 2: Same seq=1 with divergent output digests raises RemoteConflictError directly!
    transport_same_seq = _FakeInMemoryTransport()
    g1_a = string(store_a.inspect()["previous"])
    assert RemoteSyncer(store_a, transport_same_seq).sync_generation(g1_a)["status"] == "synced"
    with pytest.raises(RemoteConflictError, match="same seq=1"):
        RemoteSyncer(store_b, transport_same_seq).sync_generation()


def test_w3_c02_c09_export_pin_validation_complete_and_signal_stop(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, sys
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            out.mkdir(parents=True, exist_ok=True)
            (out / "checkpoints").mkdir(exist_ok=True)
            mode = (out / "mode").read_text().strip()
            ckpt = out / "checkpoints/step-0000002.pt"
            ckpt.write_bytes(b"GGUF-not-an-export")
            def _pin(path: Path, rel: str) -> dict:
                raw = path.read_bytes()
                return {"path": rel, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            if mode == "export-is-checkpoint":
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000002.pt",
                    "export": _pin(ckpt, "checkpoints/step-0000002.pt"),
                }))
                sys.exit(0)
            if mode == "export-bad-suffix":
                bad = out / "model.bin"
                bad.write_bytes(b"GGUF-wrong-ext")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000002.pt",
                    "export": _pin(bad, "model.bin"),
                }))
                sys.exit(0)
            if mode == "export-bad-magic":
                bad = out / "model.gguf"
                bad.write_bytes(b"NOTG-corrupt")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000002.pt",
                    "export": _pin(bad, "model.gguf"),
                }))
                sys.exit(0)
            if mode == "export-bad-sha":
                good = out / "model.gguf"
                good.write_bytes(b"GGUF-valid")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000002.pt",
                    "export": {"path": "model.gguf", "bytes": 10, "sha256": "0" * 64},
                }))
                sys.exit(0)
            if mode == "signal-stop-with-export":
                good = out / "model.gguf"
                good.write_bytes(b"GGUF-valid")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "signal-stop",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000002.pt",
                    "export": _pin(good, "model.gguf"),
                }))
                sys.exit(75)
            if mode == "valid-complete":
                good = out / "model.gguf"
                good.write_bytes(b"GGUF-valid-export")
                (out / "result.json").write_text(json.dumps({
                    "outcome": "budget-reached",
                    "updates": 2,
                    "checkpoint": "checkpoints/step-0000002.pt",
                    "export": _pin(good, "model.gguf"),
                }))
                sys.exit(0)
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "cfg.json", {"budget": {"updates": 2}})
    plan = _minimal_plan(
        inputs=[{"name": "cfg", "source": "cfg.json", "dest": "inputs/cfg.json"}],
        steps=[{"id": "fit", "kind": "train", "config": "inputs/cfg.json", "output": "out-a"}],
        backup={"artifacts": {"include": ["inputs/**", "out-a/**"]}, "keep_generations": 2},
        policy={"threads": 1},
    )
    plan_file = write_json(tmp_path / "plan.json", plan)

    for mode, expected_err in (
        ("export-is-checkpoint", "distinct from checkpoint"),
        ("export-bad-suffix", r"\.gguf suffix"),
        ("export-bad-magic", "invalid GGUF magic"),
        ("export-bad-sha", "sha256 mismatch"),
        ("signal-stop-with-export", "signal-stop result must not include export"),
    ):
        work = tmp_path / f"work-{mode}"
        stage_workspace(plan_file, work, repo_root=repo)
        (work / "out-a").mkdir(parents=True)
        (work / "out-a/mode").write_text(mode, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_err):
            run_workspace(work, backup_root=tmp_path / f"store-{mode}", repo_root=repo)

    work_ok = tmp_path / "work-valid"
    stage_workspace(plan_file, work_ok, repo_root=repo)
    (work_ok / "out-a").mkdir(parents=True)
    (work_ok / "out-a/mode").write_text("valid-complete", encoding="utf-8")
    assert (
        run_workspace(work_ok, backup_root=tmp_path / "store-valid", repo_root=repo)["status"]
        == "completed"
    )


def test_w3_c06_dynamic_shutdown_deadline_preemption_mid_backup_caps_gcs_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, signal, sys, time
            from pathlib import Path

            config, out = map(Path, sys.argv[-2:])
            (out / "checkpoints").mkdir(parents=True, exist_ok=True)
            stopped = False
            def _on_term(_sig, _frame):
                global stopped
                stopped = True
            signal.signal(signal.SIGTERM, _on_term)
            (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
            end = time.monotonic() + 20.0
            while not stopped and time.monotonic() < end:
                time.sleep(0.02)
            (out / "result.json").write_text(json.dumps({
                "outcome": "signal-stop",
                "updates": 1,
                "checkpoint": "checkpoints/step-0000001.pt",
            }))
            sys.exit(75)
            """
        ),
        encoding="utf-8",
    )
    write_json(tmp_path / "cfg.json", {"budget": {"updates": 10}})
    plan = _minimal_plan(
        inputs=[{"name": "cfg", "source": "cfg.json", "dest": "inputs/cfg.json"}],
        steps=[{"id": "fit", "kind": "train", "config": "inputs/cfg.json", "output": "out-a"}],
        backup={
            "artifacts": {"include": ["inputs/**", "out-a/**"]},
            "keep_generations": 2,
            "on_checkpoint": True,
            "poll_seconds": 0.02,
        },
        policy={"threads": 1, "grace_seconds": 2.0, "shutdown_budget_seconds": 4.0},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    preempt_cb: list[Any] = []
    preempt_fired = False

    class _ManualWatcher:
        def start(self, on_preempt: Any) -> None:
            preempt_cb.append(on_preempt)

        def stop(self) -> None:
            return None

    # Fire preemption MID-backup (inside BackupStore.backup, BEFORE RemoteSyncer launches gcloud)!
    orig_backup = BackupStore.backup

    def _preempt_mid_backup(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        nonlocal preempt_fired
        if not preempt_fired and kwargs.get("reason", "").startswith("checkpoint:"):
            preempt_fired = True
            assert preempt_cb
            preempt_cb[0]("gcp-metadata-preempted")
        return orig_backup(self, *args, **kwargs)

    monkeypatch.setattr(BackupStore, "backup", _preempt_mid_backup)

    # Mock GcsCliTransport subprocess.Popen and verify NO 300s timeout is ever launched!
    seen_timeouts: list[float] = []
    fake_gcs_files: dict[str, tuple[bytes, str]] = {}
    gen_counter = 0
    orig_timeout_for = GcsCliTransport._timeout_for

    def _track_timeout(self: GcsCliTransport, deadline: Any, context: str) -> float:
        t = orig_timeout_for(self, deadline, context)
        seen_timeouts.append(t)
        return t

    class _FakeGcloudPopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            nonlocal gen_counter
            out_sink = kwargs.get("stdout")
            err_sink = kwargs.get("stderr")
            sub = argv[2]
            if sub == "objects":
                uri = argv[4]
                if uri not in fake_gcs_files:
                    self._rc = 1
                    if err_sink is not None:
                        err_sink.write(b"404 Not Found")
                else:
                    data, gen = fake_gcs_files[uri]
                    meta = json.dumps(
                        {
                            "generation": gen,
                            "size": str(len(data)),
                            "custom_metadata": {"sha256": sha256_bytes(data)},
                        }
                    ).encode("utf-8")
                    self._rc = 0
                    if out_sink is not None:
                        out_sink.write(meta)
            elif sub == "cp":
                src_path = Path(argv[-2])
                uri = argv[-1]
                data = src_path.read_bytes()
                gen_counter += 1
                fake_gcs_files[uri] = (data, str(gen_counter))
                self._rc = 0
            elif sub == "cat":
                uri = argv[3]
                if uri not in fake_gcs_files:
                    self._rc = 1
                    if err_sink is not None:
                        err_sink.write(b"404 Not Found")
                else:
                    self._rc = 0
                    if out_sink is not None:
                        out_sink.write(fake_gcs_files[uri][0])
            else:
                self._rc = 0

        def poll(self) -> int:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
            return self._rc

    orig_popen = subprocess.Popen

    def _dispatch_popen(argv: list[str], **kwargs: Any) -> Any:
        if not argv or argv[0] != "gcloud":
            return orig_popen(argv, **kwargs)
        return _FakeGcloudPopen(argv, **kwargs)

    monkeypatch.setattr(GcsCliTransport, "_timeout_for", _track_timeout)
    monkeypatch.setattr(subprocess, "Popen", _dispatch_popen)
    gcs = GcsCliTransport("gs://bitdraft-checkpoints/c06-run", timeout_seconds=300.0)
    syncer = RemoteSyncer(store, gcs)

    res = run_workspace(
        work,
        backup_root=store.root,
        remote_syncer=syncer,
        preemption_watcher=_ManualWatcher(),
        shutdown_budget_seconds=4.0,
        repo_root=repo,
    )
    assert preempt_fired
    assert res["status"] == "interrupted"
    assert seen_timeouts, "expected GcsCliTransport subprocess calls"
    assert all(0.0 < t <= 4.0 for t in seen_timeouts), f"saw uncapped timeouts: {seen_timeouts}"

    # Verify copy_file_durable also respects dynamically tightened ShutdownDeadline!
    dl = ShutdownDeadline(now() - 0.1)
    src = tmp_path / "src.bin"
    src.write_bytes(b"hello")
    with pytest.raises(TimeoutError, match="shutdown deadline exceeded"):
        copy_file_durable(src, tmp_path / "dst.bin", deadline=dl)


def test_w3_c12_concurrent_progress_json_advancement_during_periodic_replay_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, os, signal, sys
            from pathlib import Path

            out = Path(sys.argv[-1])
            out.mkdir(parents=True, exist_ok=True)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
            (out / "pid").write_text(str(os.getpid()))
            (out / "specification.json").write_text(json.dumps({"schema": "replay-v1"}))
            (out / "fusion-specification.json").write_text(
                json.dumps({"schema": "fusion-specification-v1"})
            )

            def _ref(p: Path) -> dict:
                b = p.read_bytes()
                return {
                    "path": p.relative_to(out).as_posix(),
                    "bytes": len(b),
                    "sha256": hashlib.sha256(b).hexdigest(),
                }

            def _write_rec(idx: int) -> dict:
                cell = out / "attempt-0" / f"rec-{idx}"
                cell.mkdir(parents=True, exist_ok=True)
                fused = cell / "fused.f16"
                fused.write_bytes(f"FUSED-{idx}".encode())
                meta = cell / "fused-metadata.json"
                meta.write_text(json.dumps({"id": f"rec-{idx}"}))
                return {"id": f"rec-{idx}", "metadata": _ref(meta), "files": [_ref(fused)]}

            r0 = _write_rec(0)
            (out / "progress.json").write_text(json.dumps({"records": [r0]}))
            assert signal.sigtimedwait({signal.SIGUSR1}, 10)
            # Producer completes cleanly (rec-1 already advanced concurrently during backup!)
            (out / "result.json").write_text(json.dumps({"status": "complete"}))
            """
        ),
        encoding="utf-8",
    )
    plan = _minimal_plan(
        steps=[
            {
                "id": "fuse",
                "kind": "bitdraft",
                "command": "replay-fuse",
                "args": ["{step_out}"],
                "output": "replayed",
                "expected_outputs": ["replayed/result.json", "replayed/progress.json"],
            }
        ],
        backup={
            "artifacts": {"include": ["replayed/**"]},
            "keep_generations": 3,
            "on_shard": True,
            "shard_backup_every": 1,
            "poll_seconds": 0.05,
        },
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    # Simulate healthy producer advancing progress.json to [rec-0, rec-1] RIGHT AFTER
    # _replay_live_selection froze [rec-0] and BEFORE store.backup copies files!
    orig_backup = BackupStore.backup
    advanced_mid_selection = False

    def _advance_progress_after_selection(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        nonlocal advanced_mid_selection
        if not advanced_mid_selection and kwargs.get("reason") == "shard:fuse:count-1":
            advanced_mid_selection = True
            out = work / "replayed"
            cell1 = out / "attempt-0" / "rec-1"
            cell1.mkdir(parents=True, exist_ok=True)
            fused1 = cell1 / "fused.f16"
            fused1.write_bytes(b"FUSED-1")
            meta1 = cell1 / "fused-metadata.json"
            meta1.write_text(json.dumps({"id": "rec-1"}), encoding="utf-8")
            cur = read_json(out / "progress.json")
            rows = list(sequence(cur["records"]))
            rows.append(
                {
                    "id": "rec-1",
                    "metadata": file_ref(meta1, base=out),
                    "files": [file_ref(fused1, base=out)],
                }
            )
            write_json(out / "progress.json", {"records": rows})
        return orig_backup(self, *args, **kwargs)

    monkeypatch.setattr(BackupStore, "backup", _advance_progress_after_selection)

    def _on_shard(_step: str, count: int) -> None:
        if count >= 2:
            os.kill(int((work / "replayed/pid").read_text()), signal.SIGUSR1)

    res = run_workspace(work, backup_root=store.root, repo_root=repo, _on_shard_hook=_on_shard)
    assert advanced_mid_selection
    assert res["status"] == "completed"

    # The count-1 periodic generation MUST hold frozen 1-record progress.json consistent with rec-0!
    gens = [record(g) for g in sequence(store.inspect()["generations"])]
    count1 = next(g for g in gens if g["reason"] == "shard:fuse:count-1")
    gen1_dir = store.generations_dir / string(count1["gen_id"]) / "files"
    gen1_prog = read_json(gen1_dir / "replayed/progress.json")
    assert len(sequence(gen1_prog["records"])) == 1
    assert (gen1_dir / "replayed/attempt-0/rec-0/fused.f16").is_file()
    # Final generation holds both records!
    final_cur = store.verify()
    final_prog = read_json(
        store.generations_dir / string(final_cur["gen_id"]) / "files/replayed/progress.json"
    )
    assert len(sequence(final_prog["records"])) == 2


def test_w3_c12_keep_raw_recursive_fused_source_features_inclusion_and_restore(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, os, signal, sys
            from pathlib import Path

            out = Path(sys.argv[-1])
            out.mkdir(parents=True, exist_ok=True)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
            (out / "pid").write_text(str(os.getpid()))
            (out / "specification.json").write_text(json.dumps({"schema": "replay-v1"}))
            (out / "fusion-specification.json").write_text(
                json.dumps({"schema": "fusion-specification-v1"})
            )

            # Uncommitted raw file that must NOT enter periodic backup:
            (out / "raw").mkdir(exist_ok=True)
            (out / "raw/in-flight.f16").write_bytes(b"UNCOMMITTED")

            def _ref(p: Path, base: Path) -> dict:
                b = p.read_bytes()
                return {
                    "path": os.path.relpath(p, base),
                    "bytes": len(b),
                    "sha256": hashlib.sha256(b).hexdigest(),
                }

            raw_dir = out / "attempt-0/raw/rec-0"
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_l0 = raw_dir / "layer-00.f16"
            raw_l8 = raw_dir / "layer-08.f16"
            raw_cap = raw_dir / "capture.json"
            raw_meta = raw_dir / "metadata.json"
            raw_soft = raw_dir / "soft.bin"
            raw_src = raw_dir / "source.json"
            raw_stream = raw_dir / "token-stream.json"
            raw_l0.write_bytes(b"RAW-LAYER-00")
            raw_l8.write_bytes(b"RAW-LAYER-08")
            raw_cap.write_text(json.dumps({"taps": [0, 8]}))
            raw_meta.write_text(json.dumps({"id": "rec-0", "raw_capture": _ref(raw_cap, raw_dir)}))
            raw_soft.write_bytes(b"RAW-SOFT")
            raw_src.write_text(json.dumps({"origin": "unit"}))
            raw_stream.write_text(json.dumps({"schema": "token-stream-v1"}))

            cell = out / "attempt-0/rec-0"
            cell.mkdir(parents=True, exist_ok=True)
            fused = cell / "fused.f16"
            fused.write_bytes(b"FUSED-DATA")
            soft = cell / "soft.bin"
            soft.write_bytes(b"CELL-SOFT")
            cell_stream = cell / "token-stream.json"
            cell_stream.write_text(json.dumps({"schema": "token-stream-v1"}))
            fused_meta = cell / "fused-metadata.json"
            fused_meta.write_text(json.dumps({
                "id": "rec-0",
                "raw_capture": _ref(raw_cap, cell),
                "fused_source": {
                    "metadata": _ref(raw_meta, cell),
                    "features": [_ref(raw_l0, cell), _ref(raw_l8, cell)],
                    "feature_dtype": "float16",
                    "discarded_raw": False,
                },
            }))
            (cell / "fusion-measurement.json").write_text(json.dumps({"id": "rec-0"}))

            (out / "progress.json").write_text(json.dumps({
                "records": [{
                    "id": "rec-0",
                    "metadata": _ref(fused_meta, out),
                    "files": [_ref(fused, out), _ref(soft, out), _ref(cell_stream, out)],
                }]
            }))
            assert signal.sigtimedwait({signal.SIGUSR1}, 10)
            (out / "result.json").write_text(json.dumps({"status": "complete"}))
            """
        ),
        encoding="utf-8",
    )
    plan = _minimal_plan(
        steps=[
            {
                "id": "fuse",
                "kind": "bitdraft",
                "command": "replay-fuse",
                "args": ["{step_out}"],
                "output": "replayed",
                "expected_outputs": ["replayed/result.json", "replayed/progress.json"],
            }
        ],
        backup={
            "artifacts": {"include": ["replayed/**"], "exclude": ["replayed/raw/**"]},
            "keep_generations": 3,
            "on_shard": True,
            "shard_backup_every": 1,
            "poll_seconds": 0.05,
        },
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    def _on_shard(_step: str, _count: int) -> None:
        os.kill(int((work / "replayed/pid").read_text()), signal.SIGUSR1)

    res = run_workspace(work, backup_root=store.root, repo_root=repo, _on_shard_hook=_on_shard)
    assert res["status"] == "completed"

    # Inspect the periodic shard backup generation!
    gens = [record(g) for g in sequence(store.inspect()["generations"])]
    shard_gen_id = string(
        next(g for g in gens if string(g["reason"]).startswith("shard:fuse:"))["gen_id"]
    )
    shard_ver = store.verify(generation=shard_gen_id)
    backed_paths = {string(record(f)["path"]) for f in sequence(shard_ver["files"])}
    for expected in (
        "replayed/progress.json",
        "replayed/fusion-specification.json",
        "replayed/attempt-0/rec-0/fused.f16",
        "replayed/attempt-0/rec-0/fused-metadata.json",
        "replayed/attempt-0/rec-0/fusion-measurement.json",
        "replayed/attempt-0/raw/rec-0/layer-00.f16",
        "replayed/attempt-0/raw/rec-0/layer-08.f16",
        "replayed/attempt-0/raw/rec-0/capture.json",
        "replayed/attempt-0/raw/rec-0/metadata.json",
        "replayed/attempt-0/raw/rec-0/soft.bin",
        "replayed/attempt-0/raw/rec-0/source.json",
        "replayed/attempt-0/raw/rec-0/token-stream.json",
    ):
        assert expected in backed_paths, f"missing {expected} in {sorted(backed_paths)}"
    assert "replayed/raw/in-flight.f16" not in backed_paths

    # Delete original work root completely, restore periodic generation, and verify EVERY raw ref resolves!
    shutil.rmtree(work)
    restored = tmp_path / "restored"
    store.restore(restored, generation=shard_gen_id, repo_root=repo)
    r_out = restored / "replayed"
    r_prog = read_json(r_out / "progress.json")
    row0 = record(sequence(r_prog["records"])[0])
    from bitdraft.io import resolve_ref

    r_meta_path = resolve_ref(row0["metadata"], r_out, verify=True)
    r_meta = read_json(r_meta_path)
    resolve_ref(r_meta["raw_capture"], r_meta_path.parent, verify=True)
    r_fs = record(r_meta["fused_source"])
    resolve_ref(r_fs["metadata"], r_meta_path.parent, verify=True)
    for feat in sequence(r_fs["features"]):
        resolve_ref(feat, r_meta_path.parent, verify=True)

    # BackupStore.backup MUST fail closed if fused_source.features is excluded while discarded_raw=False!
    with pytest.raises(ValueError, match="references un-backed-up file"):
        store.backup(
            restored,
            selection=ArtifactSelection(include=("replayed/**",), exclude=("**/layer-*.f16",)),
            reason="broken-raw-exclude",
        )


def test_w3_calibration_clearance_bundle_config_pin_and_cross_host_rebind(
    tmp_path: Path,
) -> None:
    parsed = StepSpec.parse(
        {
            "id": "fit",
            "kind": "train",
            "config": "inputs/train.json",
            "config_pins": {
                "clearance_bundle": "{input:clearance_bundle}",
                "calibration_clearance_bundle": "{input:calibration_clearance_bundle}",
                "calibration_corpus": "{input:calibration_corpus}",
            },
            "output": "fit",
        }
    )
    assert parsed.config_pins is not None
    assert (
        parsed.config_pins["calibration_clearance_bundle"] == "{input:calibration_clearance_bundle}"
    )

    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, sys
            from pathlib import Path

            cfg_path, out = Path(sys.argv[-2]), Path(sys.argv[-1])
            cfg = json.loads(cfg_path.read_text())
            for key in ("clearance_bundle", "calibration_clearance_bundle"):
                ref = cfg[key]
                assert isinstance(ref, dict) and "sha256" in ref and "bytes" in ref
                assert (cfg_path.parent / ref["path"]).resolve().is_file()
            (out / "checkpoints").mkdir(parents=True, exist_ok=True)
            (out / "checkpoints/step-0000001.pt").write_bytes(b"ckpt-1")
            exp = b"GGUF-cal-export"
            (out / "model.gguf").write_bytes(exp)
            (out / "result.json").write_text(json.dumps({
                "outcome": "budget-reached",
                "updates": 1,
                "checkpoint": "checkpoints/step-0000001.pt",
                "export": {
                    "path": "model.gguf",
                    "bytes": len(exp),
                    "sha256": hashlib.sha256(exp).hexdigest(),
                },
            }))
            """
        ),
        encoding="utf-8",
    )

    host_a = tmp_path / "host-a"
    host_a.mkdir()
    dummy_model = host_a / "model.gguf"
    dummy_model.write_bytes(b"GGUF-model")
    dummy_corpus = host_a / "corpus.json"
    dummy_corpus.write_text('{"records": []}\n', encoding="utf-8")
    cal_corpus = host_a / "cal-corpus.json"
    cal_corpus.write_text('{"records": []}\n', encoding="utf-8")
    bundle_a = host_a / "clearance.json"
    bundle_a.write_text('{"schema": "clearance-bundle-v1", "role": "train"}\n', encoding="utf-8")
    cal_bundle_a = host_a / "cal-clearance.json"
    cal_bundle_a.write_text('{"schema": "clearance-bundle-v1", "role": "cal"}\n', encoding="utf-8")

    train_cfg = write_json(
        tmp_path / "train.json",
        {
            "mode": "fresh",
            "device": "cpu",
            "updates": 1,
            "calibration": {"sequences": 1, "windows": 1, "seed": 1},
            "source": str(dummy_model),
            "baseline": str(dummy_model),
            "vocabulary": str(dummy_model),
            "corpus": str(dummy_corpus),
        },
    )
    plan = _minimal_plan(
        inputs=[
            {"name": "cfg", "source": str(train_cfg), "dest": "inputs/train.json"},
            {"name": "model", "source": str(dummy_model), "dest": "inputs/model.gguf"},
            {"name": "corpus", "source": str(dummy_corpus), "dest": "inputs/corpus.json"},
            {"name": "cal_corpus", "source": str(cal_corpus), "dest": "inputs/cal-corpus.json"},
            {"name": "clearance_bundle", "source": str(bundle_a), "mode": "external"},
            {
                "name": "calibration_clearance_bundle",
                "source": str(cal_bundle_a),
                "mode": "external",
            },
        ],
        steps=[
            {
                "id": "fit",
                "kind": "train",
                "config": "inputs/train.json",
                "config_pins": {
                    "source": "{input:model}",
                    "baseline": "{input:model}",
                    "vocabulary": "{input:model}",
                    "corpus": "{input:corpus}",
                    "calibration_corpus": "{input:cal_corpus}",
                    "clearance_bundle": "{input:clearance_bundle}",
                    "calibration_clearance_bundle": "{input:calibration_clearance_bundle}",
                },
                "output": "fit",
            }
        ],
        backup={"artifacts": {"include": ["inputs/**", "fit/**"]}, "keep_generations": 2},
        policy={"threads": 1},
    )
    work_a = tmp_path / "work-a"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work_a, repo_root=repo)
    assert run_workspace(work_a, backup_root=store.root, repo_root=repo)["status"] == "completed"

    # Delete Host A completely and restore onto Host B with relocated calibration_clearance_bundle!
    host_b = tmp_path / "host-b"
    host_b.mkdir()
    bundle_b = host_b / "relocated-clearance.json"
    bundle_b.write_bytes(bundle_a.read_bytes())
    cal_bundle_b = host_b / "relocated-cal-clearance.json"
    cal_bundle_b.write_bytes(cal_bundle_a.read_bytes())
    shutil.rmtree(work_a)
    shutil.rmtree(host_a)

    work_b = tmp_path / "work-b"
    store.restore(
        work_b,
        external_bindings={
            "clearance_bundle": bundle_b,
            "calibration_clearance_bundle": cal_bundle_b,
        },
        repo_root=repo,
    )
    assert run_workspace(work_b, backup_root=store.root, repo_root=repo)["status"] == "completed"

    eff_path = work_b / "ops/steps/fit/effective-config.json"
    loaded_cfg = TrainConfig.from_file(eff_path)
    assert loaded_cfg.clearance_bundle == bundle_b.resolve()
    assert loaded_cfg.clearance_bundle_sha256 == sha256_file(bundle_b)
    assert loaded_cfg.calibration_clearance_bundle == cal_bundle_b.resolve()
    assert loaded_cfg.calibration_clearance_bundle_sha256 == sha256_file(cal_bundle_b)


def test_w4_matching_gen_id_divergent_digest_raises_remote_conflict(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "data.txt"
    src.write_text("v1\n", encoding="utf-8")
    plan = _minimal_plan(
        inputs=[{"name": "data", "source": str(src), "dest": "inputs/data.txt"}],
        steps=[
            {
                "id": "s1",
                "kind": "bitdraft",
                "command": "select-retrain",
                "args": ["{step_out}"],
                "output": "out-a",
                "expected_outputs": ["out-a/done.txt"],
            }
        ],
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    (work / "out-a").mkdir(parents=True)
    (work / "out-a/done.txt").write_text("ok\n", encoding="utf-8")
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))
    receipt = store.backup(work, selection=sel, reason="local-gen")
    gen_id = string(receipt["gen_id"])

    transport = _FakeInMemoryTransport()
    syncer = RemoteSyncer(store, transport)
    assert syncer.sync_generation(gen_id)["status"] == "synced"
    assert syncer.remote_lag()["synced"] is True
    assert syncer.require_synced_before_teardown()["status"] == "teardown_safe"

    # Case 1: Remote has SAME gen_id, valid self-consistent manifest/COMMITTED/pointer,
    # but DIFFERENT generation_sha256 (divergent manifest metadata).
    manifest_key = f"generations/{gen_id}/generation.json"
    committed_key = f"generations/{gen_id}/COMMITTED"
    orig_manifest_bytes, _ = transport.read_bytes(manifest_key)
    orig_ptr_bytes, _ = transport.read_bytes(REMOTE_POINTER_KEY)
    divergent_manifest = dict(record(json.loads(orig_manifest_bytes.decode("utf-8"))))
    divergent_manifest["reason"] = "divergent-host-manifest"
    div_manifest_bytes = canonical_json(divergent_manifest)
    div_manifest_sha = sha256_bytes(div_manifest_bytes)
    div_ptr_doc = dict(record(json.loads(orig_ptr_bytes.decode("utf-8"))))
    div_cur = dict(record(div_ptr_doc["current"]))
    div_cur["generation_sha256"] = div_manifest_sha
    div_ptr_doc["current"] = div_cur
    transport.put_bytes(div_manifest_bytes, manifest_key)
    transport.put_bytes((div_manifest_sha + "\n").encode("utf-8"), committed_key)
    transport.put_bytes(canonical_json(div_ptr_doc), REMOTE_POINTER_KEY)

    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.remote_lag()
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote()
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.require_synced_before_teardown()
    loaded_plan = ops_manifest.OpsPlan.from_file(work / "ops/plan.json", require_source=False)
    with pytest.raises(RemoteConflictError, match="divergent"):
        ops_runner._reconcile_remote_backup(syncer, work, loaded_plan, started=now(), step_id="s1")

    # Case 2: Remote also diverges in content_sha256 with matching gen_id.
    payload_key = f"generations/{gen_id}/files/out-a/done.txt"
    alt_payload = b"divergent-payload\n"
    alt_sha = sha256_bytes(alt_payload)
    transport.put_bytes(alt_payload, payload_key)
    div_files = []
    for item in sequence(divergent_manifest["files"]):
        frec = dict(record(item))
        if frec["path"] == "out-a/done.txt":
            frec["sha256"] = alt_sha
            frec["bytes"] = len(alt_payload)
        div_files.append(frec)
    alt_content_sha = sha256_bytes(canonical_json(div_files))
    divergent_manifest["files"] = div_files
    divergent_manifest["content_sha256"] = alt_content_sha
    div_manifest_bytes2 = canonical_json(divergent_manifest)
    div_manifest_sha2 = sha256_bytes(div_manifest_bytes2)
    div_cur["generation_sha256"] = div_manifest_sha2
    div_cur["content_sha256"] = alt_content_sha
    div_ptr_doc["current"] = div_cur
    transport.put_bytes(div_manifest_bytes2, manifest_key)
    transport.put_bytes((div_manifest_sha2 + "\n").encode("utf-8"), committed_key)
    transport.put_bytes(canonical_json(div_ptr_doc), REMOTE_POINTER_KEY)

    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.remote_lag()
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote()
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.require_synced_before_teardown()


def test_w4_backup_store_validates_interrupted_train_receipts(tmp_path: Path) -> None:
    repo = _fake_repo(tmp_path)
    dummy_model = tmp_path / "model.gguf"
    dummy_model.write_bytes(b"GGUF-model")
    dummy_corpus = tmp_path / "corpus.json"
    dummy_corpus.write_text('{"records": []}\n', encoding="utf-8")
    train_cfg = write_json(
        tmp_path / "train.json",
        {
            "mode": "fresh",
            "device": "cpu",
            "updates": 2,
            "source": str(dummy_model),
            "baseline": str(dummy_model),
            "vocabulary": str(dummy_model),
            "corpus": str(dummy_corpus),
        },
    )
    plan = _minimal_plan(
        inputs=[
            {"name": "cfg", "source": str(train_cfg), "dest": "inputs/train.json"},
            {"name": "model", "source": str(dummy_model), "dest": "inputs/model.gguf"},
            {"name": "corpus", "source": str(dummy_corpus), "dest": "inputs/corpus.json"},
        ],
        steps=[
            {
                "id": "fit",
                "kind": "train",
                "config": "inputs/train.json",
                "output": "out-a",
            }
        ],
        backup={"artifacts": {"include": ["inputs/**", "out-a/**"]}, "keep_generations": 2},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    ckpts = work / "out-a/checkpoints"
    ckpts.mkdir(parents=True)
    ckpt1 = ckpts / "step-0000001.pt"
    ckpt1.write_bytes(b"ckpt-1")
    export_gguf = work / "out-a/model.gguf"
    export_gguf.write_bytes(b"GGUF-bogus-export")

    state_path = work / "ops/state.json"
    state = read_json(state_path)
    state["steps"] = {
        "fit": {
            "status": "interrupted",
            "attempts": 1,
            "updates": 1,
            "latest_checkpoint": {
                "path": "out-a/checkpoints/step-0000001.pt",
                "sha256": sha256_file(ckpt1),
                "bytes": ckpt1.stat().st_size,
            },
        }
    }
    write_json(state_path, state)
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))

    # 1) signal-stop receipt with an export field MUST be rejected!
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 1,
            "checkpoint": "checkpoints/step-0000001.pt",
            "export": file_ref(export_gguf, base=work / "out-a"),
        },
    )
    with pytest.raises(ValueError, match="must not include export"):
        store.backup(work, selection=sel, reason="bad-signal-stop-export")

    # 2) event == "interrupted" receipt with an export field MUST also be rejected!
    write_json(
        work / "out-a/result.json",
        {
            "event": "interrupted",
            "updates": 1,
            "checkpoint": "checkpoints/step-0000001.pt",
            "export": file_ref(export_gguf, base=work / "out-a"),
        },
    )
    with pytest.raises(ValueError, match="must not include export"):
        store.backup(work, selection=sel, reason="bad-event-export")

    # 3) Invalid checkpoint filename pattern MUST be rejected!
    (ckpts / "latest.pt").write_bytes(b"bad-name")
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 1,
            "checkpoint": "checkpoints/latest.pt",
        },
    )
    with pytest.raises(ValueError, match="invalid interrupted checkpoint filename"):
        store.backup(work, selection=sel, reason="bad-ckpt-name")
    (ckpts / "latest.pt").unlink()

    # 4) Missing checkpoint MUST be rejected!
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 2,
            "checkpoint": "checkpoints/step-0000002.pt",
        },
    )
    with pytest.raises(ValueError, match="missing or empty interrupted checkpoint"):
        store.backup(work, selection=sel, reason="missing-ckpt")

    # 5) Updates mismatch with checkpoint step MUST be rejected!
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 2,
            "checkpoint": "checkpoints/step-0000001.pt",
        },
    )
    with pytest.raises(ValueError, match="disagrees with checkpoint step"):
        store.backup(work, selection=sel, reason="step-mismatch")

    # 6) Valid signal-stop receipt (no export, consistent checkpoint & updates) succeeds!
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 1,
            "checkpoint": "checkpoints/step-0000001.pt",
        },
    )
    ok = store.backup(work, selection=sel, reason="good-signal-stop")
    assert ok["status"] == "backed_up"


def test_w4_gcs_subprocess_terminated_promptly_on_tightened_shutdown_deadline(
    tmp_path: Path,
) -> None:
    import stat as stat_mod

    pid_file = tmp_path / "gcloud.pid"
    fake_gcloud = tmp_path / "fake-gcloud"
    fake_gcloud.write_text(
        f"#!/usr/bin/env python3\n"
        f"import os, sys, time\n"
        f"from pathlib import Path\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        f"if len(sys.argv) > 2 and sys.argv[2] == 'cat':\n"
        f"    sys.stdout.buffer.write(b'chunk-0')\n"
        f"    sys.stdout.buffer.flush()\n"
        f"time.sleep(300)\n",
        encoding="utf-8",
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat_mod.S_IXUSR)

    gcs = GcsCliTransport(
        "gs://bitdraft-checkpoints/w4-deadline",
        gcloud_bin=str(fake_gcloud),
        timeout_seconds=300.0,
    )

    def _tighten_once_running(dl: ShutdownDeadline) -> threading.Thread:
        def _worker() -> None:
            wait_end = now() + 5.0
            evt = threading.Event()
            while not pid_file.is_file() and now() < wait_end:
                evt.wait(0.01)
            dl.tighten(now() + 0.05)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return t

    # 1) Non-streaming _run_cmd (stat): tightened ShutdownDeadline terminates in-flight subprocess promptly!
    dl_stat = ShutdownDeadline()
    t1 = _tighten_once_running(dl_stat)
    t0 = now()
    with pytest.raises(RemoteSyncTimeoutError):
        gcs.stat("store.json", deadline=dl_stat)
    elapsed_stat = now() - t0
    t1.join(timeout=2.0)
    assert elapsed_stat < 2.0, f"stat hung for {elapsed_stat:.2f}s instead of terminating promptly"
    child_pid_1 = int(pid_file.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid_1, 0)

    # 2) Streaming iter_chunks: tightened ShutdownDeadline terminates in-flight cat stream promptly!
    pid_file.unlink()
    dl_stream = ShutdownDeadline()
    t2 = _tighten_once_running(dl_stream)
    seen_chunks: list[bytes] = []
    t0_stream = now()
    with pytest.raises(RemoteSyncTimeoutError):
        for chunk in gcs.iter_chunks("big.bin", chunk_size=16, deadline=dl_stream):
            seen_chunks.append(chunk)
    elapsed_stream = now() - t0_stream
    t2.join(timeout=2.0)
    assert seen_chunks == [b"chunk-0"]
    assert elapsed_stream < 2.0, f"iter_chunks hung for {elapsed_stream:.2f}s"
    child_pid_2 = int(pid_file.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid_2, 0)


def test_w4_replay_live_selection_restricts_subtree_under_ancestor_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, os, signal, sys
            from pathlib import Path

            out = Path(sys.argv[-1])
            out.mkdir(parents=True, exist_ok=True)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
            (out / "pid").write_text(str(os.getpid()))
            (out / "specification.json").write_text(json.dumps({"schema": "replay-v1"}))
            (out / "fusion-specification.json").write_text(
                json.dumps({"schema": "fusion-specification-v1"})
            )

            # Uncommitted in-flight raw file under active replay output dir!
            (out / "raw").mkdir(exist_ok=True)
            (out / "raw/in-flight.f16").write_bytes(b"UNCOMMITTED-RAW")

            def _ref(p: Path) -> dict:
                b = p.read_bytes()
                return {
                    "path": p.relative_to(out).as_posix(),
                    "bytes": len(b),
                    "sha256": hashlib.sha256(b).hexdigest(),
                }

            cell = out / "attempt-0/rec-0"
            cell.mkdir(parents=True, exist_ok=True)
            fused = cell / "fused.f16"
            fused.write_bytes(b"FUSED-0")
            meta = cell / "fused-metadata.json"
            meta.write_text(json.dumps({"id": "rec-0"}))
            (out / "progress.json").write_text(json.dumps({
                "records": [{"id": "rec-0", "metadata": _ref(meta), "files": [_ref(fused)]}]
            }))
            assert signal.sigtimedwait({signal.SIGUSR1}, 10)
            (out / "result.json").write_text(json.dumps({"status": "complete"}))
            """
        ),
        encoding="utf-8",
    )
    plan = _minimal_plan(
        steps=[
            {
                "id": "fuse",
                "kind": "bitdraft",
                "command": "replay-fuse",
                "args": ["{step_out}"],
                "output": "jobs/replay",
                "expected_outputs": ["jobs/replay/result.json", "jobs/replay/progress.json"],
            }
        ],
        backup={
            # Ancestor glob jobs/** covers BOTH jobs/other AND jobs/replay with NO raw exclude!
            "artifacts": {"include": ["jobs/**"], "exclude": []},
            "keep_generations": 3,
            "on_shard": True,
            "shard_backup_every": 1,
            "poll_seconds": 0.05,
        },
        policy={"threads": 1},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    # Pre-existing sibling step output under jobs/** MUST still be included!
    sibling = work / "jobs/other/result.json"
    sibling.parent.mkdir(parents=True)
    sibling.write_text('{"sibling": true}\n', encoding="utf-8")

    # Also plant a concurrently created raw file AFTER _replay_live_selection returns!
    orig_backup = BackupStore.backup
    planted_concurrent = False

    def _plant_concurrent_raw(self: BackupStore, *args: Any, **kwargs: Any) -> Record:
        nonlocal planted_concurrent
        if not planted_concurrent and string(kwargs.get("reason", "")).startswith("shard:fuse:"):
            planted_concurrent = True
            (work / "jobs/replay/raw/in-flight-concurrent.f16").write_bytes(b"CONCURRENT-RAW")
        return orig_backup(self, *args, **kwargs)

    monkeypatch.setattr(BackupStore, "backup", _plant_concurrent_raw)

    def _on_shard(_step: str, _count: int) -> None:
        os.kill(int((work / "jobs/replay/pid").read_text()), signal.SIGUSR1)

    res = run_workspace(work, backup_root=store.root, repo_root=repo, _on_shard_hook=_on_shard)
    assert planted_concurrent
    assert res["status"] == "completed"

    gens = [record(g) for g in sequence(store.inspect()["generations"])]
    shard_gen_id = string(
        next(g for g in gens if string(g["reason"]).startswith("shard:fuse:"))["gen_id"]
    )
    shard_ver = store.verify(generation=shard_gen_id)
    backed_paths = {string(record(f)["path"]) for f in sequence(shard_ver["files"])}
    assert "jobs/other/result.json" in backed_paths
    assert "jobs/replay/progress.json" in backed_paths
    assert "jobs/replay/fusion-specification.json" in backed_paths
    assert "jobs/replay/attempt-0/rec-0/fused.f16" in backed_paths
    assert "jobs/replay/attempt-0/rec-0/fused-metadata.json" in backed_paths
    assert "jobs/replay/raw/in-flight.f16" not in backed_paths
    assert "jobs/replay/raw/in-flight-concurrent.f16" not in backed_paths


def test_w5_verify_remote_checks_both_local_digests_when_expected_content_matches(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "data.txt"
    src.write_text("v1\n", encoding="utf-8")
    plan = _minimal_plan(
        inputs=[{"name": "data", "source": str(src), "dest": "inputs/data.txt"}],
        steps=[
            {
                "id": "s1",
                "kind": "bitdraft",
                "command": "select-retrain",
                "args": ["{step_out}"],
                "output": "out-a",
                "expected_outputs": ["out-a/done.txt"],
            }
        ],
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    (work / "out-a").mkdir(parents=True)
    (work / "out-a/done.txt").write_text("ok\n", encoding="utf-8")
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))
    receipt = store.backup(work, selection=sel, reason="local-gen")
    gen_id = string(receipt["gen_id"])
    local_cur = store.verify()
    local_content_sha = string(local_cur["content_sha256"])

    transport = _FakeInMemoryTransport()
    syncer = RemoteSyncer(store, transport)
    assert syncer.sync_generation(gen_id)["status"] == "synced"

    # Mutate remote generation.json metadata so gen_id and content_sha256 STILL match local,
    # while generation_sha256 diverges!
    manifest_key = f"generations/{gen_id}/generation.json"
    committed_key = f"generations/{gen_id}/COMMITTED"
    orig_manifest_bytes, _ = transport.read_bytes(manifest_key)
    orig_ptr_bytes, _ = transport.read_bytes(REMOTE_POINTER_KEY)
    div_manifest = dict(record(json.loads(orig_manifest_bytes.decode("utf-8"))))
    div_manifest["reason"] = "divergent-generation-manifest"
    div_manifest_bytes = canonical_json(div_manifest)
    div_manifest_sha = sha256_bytes(div_manifest_bytes)
    div_ptr_doc = dict(record(json.loads(orig_ptr_bytes.decode("utf-8"))))
    div_cur = dict(record(div_ptr_doc["current"]))
    div_cur["generation_sha256"] = div_manifest_sha
    div_ptr_doc["current"] = div_cur
    transport.put_bytes(div_manifest_bytes, manifest_key)
    transport.put_bytes((div_manifest_sha + "\n").encode("utf-8"), committed_key)
    transport.put_bytes(canonical_json(div_ptr_doc), REMOTE_POINTER_KEY)

    # Even when caller passes matching expected_content_sha256 (or remote's generation_sha256),
    # verify_remote MUST unconditionally compare BOTH local digests and raise RemoteConflictError!
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote(expected_content_sha256=local_content_sha)
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote(expected_generation_sha256=div_manifest_sha)

    # Even after local advances to gen-2 while retaining gen-1, verify_remote against divergent
    # remote gen-1 still raises RemoteConflictError!
    (work / "out-a/done.txt").write_text("ok-v2\n", encoding="utf-8")
    store.backup(work, selection=sel, reason="local-gen-2", keep_generations=3)
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote(expected_content_sha256=local_content_sha)


def test_w5_running_state_step2_snapshot_rejects_stale_step1_signal_stop_receipt(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    dummy_model = tmp_path / "model.gguf"
    dummy_model.write_bytes(b"GGUF-model")
    dummy_corpus = tmp_path / "corpus.json"
    dummy_corpus.write_text('{"records": []}\n', encoding="utf-8")
    train_cfg = write_json(
        tmp_path / "train.json",
        {
            "mode": "fresh",
            "device": "cpu",
            "updates": 3,
            "source": str(dummy_model),
            "baseline": str(dummy_model),
            "vocabulary": str(dummy_model),
            "corpus": str(dummy_corpus),
        },
    )
    plan = _minimal_plan(
        inputs=[
            {"name": "cfg", "source": str(train_cfg), "dest": "inputs/train.json"},
            {"name": "model", "source": str(dummy_model), "dest": "inputs/model.gguf"},
            {"name": "corpus", "source": str(dummy_corpus), "dest": "inputs/corpus.json"},
        ],
        steps=[
            {
                "id": "fit",
                "kind": "train",
                "config": "inputs/train.json",
                "output": "out-a",
            }
        ],
        backup={"artifacts": {"include": ["inputs/**", "out-a/**"]}, "keep_generations": 3},
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)

    ckpts = work / "out-a/checkpoints"
    ckpts.mkdir(parents=True)
    ckpt1 = ckpts / "step-0000001.pt"
    ckpt2 = ckpts / "step-0000002.pt"
    ckpt3 = ckpts / "step-0000003.pt"
    ckpt1.write_bytes(b"ckpt-1")
    ckpt2.write_bytes(b"ckpt-2")

    state_path = work / "ops/state.json"
    state = read_json(state_path)
    state["steps"] = {
        "fit": {
            "status": "running",
            "attempts": 2,
            "updates": 2,
            "latest_checkpoint": {
                "path": "out-a/checkpoints/step-0000002.pt",
                "sha256": sha256_file(ckpt2),
                "bytes": ckpt2.stat().st_size,
            },
        }
    }
    write_json(state_path, state)
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))

    # Stale step-1 signal-stop receipt behind recorded step-2 checkpoint MUST be rejected!
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 1,
            "checkpoint": "checkpoints/step-0000001.pt",
        },
    )
    with pytest.raises(ValueError, match="stale interrupted result"):
        store.backup(work, selection=sel, reason="stale-signal-stop")

    # Stale step-1 event=interrupted receipt MUST also be rejected!
    write_json(
        work / "out-a/result.json",
        {
            "event": "interrupted",
            "updates": 1,
            "checkpoint": "checkpoints/step-0000001.pt",
        },
    )
    with pytest.raises(ValueError, match="stale interrupted result"):
        store.backup(work, selection=sel, reason="stale-event-interrupted")

    # Equal step-2 signal-stop receipt is legitimate and accepted!
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 2,
            "checkpoint": "checkpoints/step-0000002.pt",
        },
    )
    ok_equal = store.backup(work, selection=sel, reason="equal-signal-stop")
    assert ok_equal["status"] == "backed_up"

    # Newer step-3 signal-stop receipt while state still shows running@2 is also accepted!
    ckpt3.write_bytes(b"ckpt-3")
    write_json(
        work / "out-a/result.json",
        {
            "outcome": "signal-stop",
            "updates": 3,
            "checkpoint": "checkpoints/step-0000003.pt",
        },
    )
    ok_newer = store.backup(work, selection=sel, reason="newer-signal-stop")
    assert ok_newer["status"] == "backed_up"


def test_w5_preempted_replay_step_restricts_subtree_and_fails_closed_without_progress(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import hashlib, json, os, signal, sys
            from pathlib import Path

            mode, out = sys.argv[-2], Path(sys.argv[-1])
            out.mkdir(parents=True, exist_ok=True)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
            (out / "specification.json").write_text(json.dumps({"schema": "replay-v1"}))
            (out / "fusion-specification.json").write_text(
                json.dumps({"schema": "fusion-specification-v1"})
            )

            # Uncommitted in-flight raw file under active replay output dir!
            (out / "raw").mkdir(exist_ok=True)
            (out / "raw/in-flight.f16").write_bytes(b"UNCOMMITTED-RAW")

            if mode == "committed":
                def _ref(p: Path) -> dict:
                    b = p.read_bytes()
                    return {
                        "path": p.relative_to(out).as_posix(),
                        "bytes": len(b),
                        "sha256": hashlib.sha256(b).hexdigest(),
                    }

                cell = out / "attempt-0/rec-0"
                cell.mkdir(parents=True, exist_ok=True)
                fused = cell / "fused.f16"
                fused.write_bytes(b"FUSED-0")
                meta = cell / "fused-metadata.json"
                meta.write_text(json.dumps({"id": "rec-0"}))
                (out / "progress.json").write_text(json.dumps({
                    "records": [{"id": "rec-0", "metadata": _ref(meta), "files": [_ref(fused)]}]
                }))

            (out / "ready").write_text("ready")
            sig = signal.sigtimedwait({signal.SIGTERM}, 10)
            assert sig is not None
            sys.exit(75)
            """
        ),
        encoding="utf-8",
    )

    def _run_case(
        name: str, mode: str
    ) -> tuple[Path, BackupStore, Record | None, Exception | None]:
        plan = _minimal_plan(
            steps=[
                {
                    "id": "fuse",
                    "kind": "bitdraft",
                    "command": "replay-fuse",
                    "args": [mode, "{step_out}"],
                    "output": "jobs/replay",
                    "expected_outputs": ["jobs/replay/result.json", "jobs/replay/progress.json"],
                }
            ],
            backup={
                "artifacts": {"include": ["jobs/**"], "exclude": []},
                "keep_generations": 3,
                "on_shard": False,
                "poll_seconds": 0.05,
            },
            policy={"threads": 1, "grace_seconds": 5.0},
        )
        work = tmp_path / f"work-{name}"
        store = BackupStore(tmp_path / f"store-{name}")
        stage_workspace(write_json(tmp_path / f"plan-{name}.json", plan), work, repo_root=repo)

        sibling = work / "jobs/other/result.json"
        sibling.parent.mkdir(parents=True)
        sibling.write_text('{"sibling": true}\n', encoding="utf-8")

        preempt_cb: list[Any] = []

        class _ManualWatcher:
            def start(self, on_preempt: Any) -> None:
                preempt_cb.append(on_preempt)

            def stop(self) -> None:
                pass

        def _fire_on_ready() -> None:
            deadline = now() + 10.0
            evt = threading.Event()
            ready_file = work / "jobs/replay/ready"
            while not ready_file.is_file() and now() < deadline:
                evt.wait(0.02)
            assert ready_file.is_file()
            assert preempt_cb
            preempt_cb[0]("gcp-metadata-preempted")

        trigger = threading.Thread(target=_fire_on_ready, daemon=True)
        trigger.start()
        try:
            res = run_workspace(
                work,
                backup_root=store.root,
                repo_root=repo,
                preemption_watcher=_ManualWatcher(),
            )
            return work, store, res, None
        except Exception as exc:
            return work, store, None, exc
        finally:
            trigger.join(timeout=5.0)

    # Case 1: Preemption with committed progress packs committed replay + sibling, NEVER raw/in-flight.f16!
    _work1, store1, res1, err1 = _run_case("committed", "committed")
    assert err1 is None
    assert res1 is not None
    assert res1["status"] == "interrupted"
    assert res1["exit_code"] == 75
    assert res1["preemption_reason"] == "gcp-metadata-preempted"
    gen_id = string(res1["latest_backup"])
    gen_ver = store1.verify(generation=gen_id)
    assert string(gen_ver["reason"]).startswith("interrupted:fuse:")
    backed_paths = {string(record(f)["path"]) for f in sequence(gen_ver["files"])}
    assert "jobs/other/result.json" in backed_paths
    assert "jobs/replay/progress.json" in backed_paths
    assert "jobs/replay/fusion-specification.json" in backed_paths
    assert "jobs/replay/attempt-0/rec-0/fused.f16" in backed_paths
    assert "jobs/replay/attempt-0/rec-0/fused-metadata.json" in backed_paths
    assert "jobs/replay/raw/in-flight.f16" not in backed_paths

    # Case 2: Preemption when committed progress cannot be established MUST FAIL CLOSED and never
    # commit a backup packing jobs/replay/raw/in-flight.f16!
    _work2, store2, res2, err2 = _run_case("no-progress", "no-progress")
    assert res2 is None
    assert isinstance(err2, ValueError)
    assert "committed progress cannot be established" in str(err2)
    assert store2.inspect()["generations"] == []


def test_w6_replay_fuse_snapshots_require_and_include_fusion_specification(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    (repo / "bitdraft" / "__main__.py").write_text(
        textwrap.dedent(
            """
            import json, sys
            from pathlib import Path

            cmd = sys.argv[1]
            out = Path(sys.argv[-1])
            out.mkdir(parents=True, exist_ok=True)
            if cmd == "select-retrain":
                (out / "done.txt").write_text("ok\\n")
                sys.exit(0)
            raise SystemExit(2)
            """
        ),
        encoding="utf-8",
    )

    def _setup_workspace(name: str, *, include_fusion_spec: bool) -> tuple[Path, BackupStore]:
        plan = _minimal_plan(
            steps=[
                {
                    "id": "prep",
                    "kind": "bitdraft",
                    "command": "select-retrain",
                    "args": ["{step_out}"],
                    "output": "jobs/prep",
                    "expected_outputs": ["jobs/prep/done.txt"],
                    "backup_after": False,
                },
                {
                    "id": "fuse",
                    "kind": "bitdraft",
                    "command": "replay-fuse",
                    "args": ["{step_out}"],
                    "output": "jobs/replay",
                    "expected_outputs": ["jobs/replay/result.json", "jobs/replay/progress.json"],
                },
            ],
            backup={
                "artifacts": {"include": ["jobs/**"], "exclude": []},
                "keep_generations": 3,
                "on_shard": True,
                "shard_backup_every": 1,
                "poll_seconds": 0.05,
            },
            policy={"threads": 1, "grace_seconds": 5.0},
        )
        work = tmp_path / f"work-{name}"
        store = BackupStore(tmp_path / f"store-{name}")
        stage_workspace(write_json(tmp_path / f"plan-{name}.json", plan), work, repo_root=repo)

        out = work / "jobs/replay"
        cell = out / "attempt-0/rec-0"
        cell.mkdir(parents=True, exist_ok=True)
        (out / "specification.json").write_text(
            json.dumps({"schema": "replay-v1"}), encoding="utf-8"
        )
        if include_fusion_spec:
            (out / "fusion-specification.json").write_text(
                json.dumps({"schema": "fusion-specification-v1"}), encoding="utf-8"
            )
        (out / "raw").mkdir(exist_ok=True)
        (out / "raw/in-flight.f16").write_bytes(b"UNCOMMITTED-RAW")
        fused = cell / "fused.f16"
        fused.write_bytes(b"FUSED-0")
        meta = cell / "fused-metadata.json"
        meta.write_text(json.dumps({"id": "rec-0"}), encoding="utf-8")
        write_json(
            out / "progress.json",
            {
                "records": [
                    {
                        "id": "rec-0",
                        "metadata": file_ref(meta, base=out),
                        "files": [file_ref(fused, base=out)],
                    }
                ]
            },
        )
        return work, store

    # 1) Direct _replay_live_selection check: present vs missing fusion-specification.json
    work_ok, store_ok = _setup_workspace("ok", include_fusion_spec=True)
    plan_ok = ops_manifest.OpsPlan.from_file(work_ok / "ops/plan.json", require_source=False)
    fuse_step = plan_ok.steps[1]
    live_sel = ops_runner._replay_live_selection(
        work_ok, fuse_step, work_ok / "jobs/replay", plan_ok.backup.artifacts
    )
    assert live_sel is not None
    _sel, backed_count, _frozen, restricted = live_sel
    assert backed_count == 1
    assert "jobs/replay/fusion-specification.json" in restricted["jobs/replay"]
    assert "jobs/replay/raw/in-flight.f16" not in restricted["jobs/replay"]

    # 2) Pre-step interruption BEFORE replay-fuse launches includes fusion-specification.json!
    preempt_cb: list[Any] = []

    class _PreStepWatcher:
        def start(self, on_preempt: Any) -> None:
            preempt_cb.append(on_preempt)

        def stop(self) -> None:
            pass

    def _trigger_after_prep(step_id: str) -> None:
        if step_id == "prep":
            preempt_cb[0]("gcp-pre-step-preempted")

    res_ok = run_workspace(
        work_ok,
        backup_root=store_ok.root,
        repo_root=repo,
        preemption_watcher=_PreStepWatcher(),
        _on_step_complete_hook=_trigger_after_prep,
    )
    assert res_ok["status"] == "interrupted"
    assert res_ok["step"] == "fuse"
    gen_ver = store_ok.verify(generation=string(res_ok["latest_backup"]))
    assert string(gen_ver["reason"]).startswith("interrupted:before-fuse:")
    backed_paths = {string(record(f)["path"]) for f in sequence(gen_ver["files"])}
    assert "jobs/replay/fusion-specification.json" in backed_paths
    assert "jobs/replay/progress.json" in backed_paths
    assert "jobs/replay/attempt-0/rec-0/fused.f16" in backed_paths
    assert "jobs/replay/raw/in-flight.f16" not in backed_paths

    # 3) Missing fusion-specification.json fails closed for BOTH _replay_live_selection AND
    #    pre-step interruption backup AND direct store.backup!
    work_bad, store_bad = _setup_workspace("missing-fspec", include_fusion_spec=False)
    plan_bad = ops_manifest.OpsPlan.from_file(work_bad / "ops/plan.json", require_source=False)
    assert (
        ops_runner._replay_live_selection(
            work_bad, plan_bad.steps[1], work_bad / "jobs/replay", plan_bad.backup.artifacts
        )
        is None
    )
    preempt_cb.clear()
    with pytest.raises(ValueError, match="committed progress cannot be established"):
        run_workspace(
            work_bad,
            backup_root=store_bad.root,
            repo_root=repo,
            preemption_watcher=_PreStepWatcher(),
            _on_step_complete_hook=_trigger_after_prep,
        )
    assert store_bad.inspect()["generations"] == []
    with pytest.raises(ValueError, match="fusion-specification.json"):
        store_bad.backup(
            work_bad,
            selection=ArtifactSelection(include=("jobs/**",)),
            reason="missing-fusion-spec-direct",
        )


@pytest.mark.parametrize("command", ["replay-tokens", "replay-fuse", "capture"])
def test_w6_replay_progress_strict_pinned_refs_and_uncommitted_raw_rejected(
    tmp_path: Path, command: str
) -> None:
    repo = _fake_repo(tmp_path)
    plan = _minimal_plan(
        steps=[
            {
                "id": "step_r",
                "kind": "bitdraft",
                "command": command,
                "args": ["{step_out}"],
                "output": "jobs/out",
                "expected_outputs": ["jobs/out/progress.json"],
            }
        ],
        backup={"artifacts": {"include": ["jobs/**"]}, "keep_generations": 3},
    )
    work = tmp_path / f"work-{command}"
    store = BackupStore(tmp_path / f"store-{command}")
    stage_workspace(write_json(tmp_path / f"plan-{command}.json", plan), work, repo_root=repo)
    loaded_plan = ops_manifest.OpsPlan.from_file(work / "ops/plan.json", require_source=False)
    step = loaded_plan.steps[0]

    out = work / "jobs/out"
    cell = out / "attempt-0/rec-0"
    cell.mkdir(parents=True, exist_ok=True)
    (out / "specification.json").write_text(json.dumps({"schema": "replay-v1"}), encoding="utf-8")
    if command == "replay-fuse":
        (out / "fusion-specification.json").write_text(
            json.dumps({"schema": "fusion-specification-v1"}), encoding="utf-8"
        )
    (out / "raw").mkdir(exist_ok=True)
    inflight = out / "raw/in-flight.f16"
    inflight.write_bytes(b"UNCOMMITTED-RAW")
    payload = cell / "payload.f16"
    payload.write_bytes(b"COMMITTED-PAYLOAD")
    meta = cell / "metadata.json"
    meta.write_text(json.dumps({"id": "rec-0"}), encoding="utf-8")

    meta_pinned = {"path": meta.relative_to(out).as_posix(), "sha256": sha256_file(meta)}
    payload_pinned = {"path": payload.relative_to(out).as_posix(), "sha256": sha256_file(payload)}
    inflight_pinned = {
        "path": inflight.relative_to(out).as_posix(),
        "sha256": sha256_file(inflight),
    }

    bad_rows_cases: list[tuple[str, list[Record]]] = [
        ("id-only", [{"id": "rec-0"}]),
        ("missing-metadata", [{"id": "rec-0", "files": [payload_pinned]}]),
        (
            "bare-string-metadata",
            [
                {
                    "id": "rec-0",
                    "metadata": meta.relative_to(out).as_posix(),
                    "files": [payload_pinned],
                }
            ],
        ),
        (
            "metadata-no-sha256",
            [
                {
                    "id": "rec-0",
                    "metadata": {"path": meta.relative_to(out).as_posix()},
                    "files": [payload_pinned],
                }
            ],
        ),
        ("empty-files", [{"id": "rec-0", "metadata": meta_pinned, "files": []}]),
        (
            "bare-string-inflight-file",
            [{"id": "rec-0", "metadata": meta_pinned, "files": ["raw/in-flight.f16"]}],
        ),
        (
            "pinned-inflight-file",
            [{"id": "rec-0", "metadata": meta_pinned, "files": [inflight_pinned]}],
        ),
        (
            "traversal-inflight-file",
            [
                {
                    "id": "rec-0",
                    "metadata": meta_pinned,
                    "files": [
                        {
                            "path": "attempt-0/../raw/in-flight.f16",
                            "sha256": sha256_file(inflight),
                        }
                    ],
                }
            ],
        ),
    ]

    sel = ArtifactSelection(include=("jobs/**",))
    for case_name, bad_rows in bad_rows_cases:
        write_json(out / "progress.json", {"records": bad_rows})
        with pytest.raises(ValueError):
            collect_replay_local_refs(work, out, bad_rows)
        assert ops_runner._replay_live_selection(work, step, out, sel) is None, case_name
        with pytest.raises(ValueError):
            store.backup(work, selection=sel, reason=f"bad-{case_name}")
    assert store.inspect()["generations"] == []

    # Valid pinned {path, sha256} rows succeed cleanly for all 3 replay commands!
    valid_rows: list[Record] = [{"id": "rec-0", "metadata": meta_pinned, "files": [payload_pinned]}]
    write_json(out / "progress.json", {"records": valid_rows})
    local_refs = collect_replay_local_refs(work, out, valid_rows)
    assert "jobs/out/attempt-0/rec-0/metadata.json" in local_refs
    assert "jobs/out/attempt-0/rec-0/payload.f16" in local_refs
    live = ops_runner._replay_live_selection(work, step, out, sel)
    assert live is not None
    receipt = store.backup(
        work,
        selection=live[0],
        frozen_files=live[2],
        restricted_subtrees=live[3],
        reason=f"valid-{command}",
    )
    assert receipt["status"] == "backed_up"


def test_w6_verify_remote_checks_local_gen_dir_after_rename_before_pointer(
    tmp_path: Path,
) -> None:
    repo = _fake_repo(tmp_path)
    src = tmp_path / "data.txt"
    src.write_text("v1\n", encoding="utf-8")
    plan = _minimal_plan(
        inputs=[{"name": "data", "source": str(src), "dest": "inputs/data.txt"}],
        steps=[
            {
                "id": "s1",
                "kind": "bitdraft",
                "command": "select-retrain",
                "args": ["{step_out}"],
                "output": "out-a",
                "expected_outputs": ["out-a/done.txt"],
            }
        ],
    )
    work = tmp_path / "work"
    store = BackupStore(tmp_path / "store")
    stage_workspace(write_json(tmp_path / "plan.json", plan), work, repo_root=repo)
    (work / "out-a").mkdir(parents=True)
    (work / "out-a/done.txt").write_text("ok\n", encoding="utf-8")
    sel = ArtifactSelection(include=("inputs/**", "out-a/**"))

    # First publication crashes right after rename and BEFORE current.json pointer is written!
    created_dir: list[Path] = []

    def _crash_after_rename(phase: str, path: Path) -> None:
        if phase == "after_rename_before_pointer":
            created_dir.append(path)
            raise RuntimeError("simulated crash after_rename_before_pointer")

    with pytest.raises(RuntimeError, match="after_rename_before_pointer"):
        store.backup(work, selection=sel, reason="first-gen", _fault_hook=_crash_after_rename)

    assert len(created_dir) == 1
    gen_dir = created_dir[0]
    gen_id = gen_dir.name
    assert store.verify_if_committed() is None
    assert not (store.root / "current.json").exists()
    assert not (store.root / "previous.json").exists()
    assert (store.root / "generations" / gen_id / "generation.json").is_file()

    # Seed remote with the exact same generation first -> verify_remote succeeds!
    transport = _FakeInMemoryTransport()
    store_bytes = (store.root / "store.json").read_bytes()
    store_doc = record(json.loads(store_bytes.decode("utf-8")))
    run_id = string(store_doc["run_id"])
    plan_sha = string(store_doc["plan_sha256"])
    manifest_bytes = (gen_dir / "generation.json").read_bytes()
    manifest_doc = record(json.loads(manifest_bytes.decode("utf-8")))
    manifest_sha = sha256_bytes(manifest_bytes)
    content_sha = string(manifest_doc["content_sha256"])

    transport.put_bytes(store_bytes, "store.json")
    for item in sequence(manifest_doc["files"]):
        rel = string(record(item)["path"])
        transport.put_bytes(
            (gen_dir / "files" / rel).read_bytes(), f"generations/{gen_id}/files/{rel}"
        )
    transport.put_bytes(manifest_bytes, f"generations/{gen_id}/generation.json")
    transport.put_bytes((manifest_sha + "\n").encode("utf-8"), f"generations/{gen_id}/COMMITTED")
    base_ptr: Record = {
        "schema": REMOTE_POINTER_SCHEMA,
        "run_id": run_id,
        "plan_sha256": plan_sha,
        "current": {
            "schema": "bitdraft-ops-pointer-v1",
            "gen_id": gen_id,
            "seq": manifest_doc["seq"],
            "run_id": run_id,
            "plan_sha256": plan_sha,
            "progress": manifest_doc["progress"],
            "generation_sha256": manifest_sha,
            "content_sha256": content_sha,
            "created_utc": manifest_doc["created_utc"],
        },
        "previous": None,
        "updated_at": manifest_doc["created_utc"],
    }
    transport.put_bytes(canonical_json(base_ptr), REMOTE_POINTER_KEY)

    syncer = RemoteSyncer(store, transport)
    assert syncer.verify_remote()["gen_id"] == gen_id

    # Case A: Remote diverges in generation_sha256 (content_sha256 still matches!) -> RemoteConflictError!
    div_manifest = dict(manifest_doc)
    div_manifest["reason"] = "divergent-remote-reason"
    div_manifest_bytes = canonical_json(div_manifest)
    div_manifest_sha = sha256_bytes(div_manifest_bytes)
    div_ptr = dict(base_ptr)
    div_cur = dict(record(base_ptr["current"]))
    div_cur["generation_sha256"] = div_manifest_sha
    div_ptr["current"] = div_cur
    transport.put_bytes(div_manifest_bytes, f"generations/{gen_id}/generation.json")
    transport.put_bytes(
        (div_manifest_sha + "\n").encode("utf-8"), f"generations/{gen_id}/COMMITTED"
    )
    transport.put_bytes(canonical_json(div_ptr), REMOTE_POINTER_KEY)

    assert store.verify_if_committed() is None
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote()
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote(expected_content_sha256=content_sha)

    # Case B: Remote diverges in content_sha256 (mutated payload!) -> RemoteConflictError!
    alt_payload = b"remote-divergent-payload\n"
    alt_sha = sha256_bytes(alt_payload)
    transport.put_bytes(alt_payload, f"generations/{gen_id}/files/out-a/done.txt")
    alt_files: list[Record] = []
    for item in sequence(manifest_doc["files"]):
        frec = dict(record(item))
        if frec["path"] == "out-a/done.txt":
            frec["sha256"] = alt_sha
            frec["bytes"] = len(alt_payload)
        alt_files.append(frec)
    alt_content_sha = sha256_bytes(canonical_json(alt_files))
    alt_manifest = dict(manifest_doc)
    alt_manifest["files"] = cast(list[object], alt_files)
    alt_manifest["content_sha256"] = alt_content_sha
    alt_manifest_bytes = canonical_json(alt_manifest)
    alt_manifest_sha = sha256_bytes(alt_manifest_bytes)
    alt_cur = dict(record(base_ptr["current"]))
    alt_cur["generation_sha256"] = alt_manifest_sha
    alt_cur["content_sha256"] = alt_content_sha
    alt_ptr = dict(base_ptr)
    alt_ptr["current"] = alt_cur
    transport.put_bytes(alt_manifest_bytes, f"generations/{gen_id}/generation.json")
    transport.put_bytes(
        (alt_manifest_sha + "\n").encode("utf-8"), f"generations/{gen_id}/COMMITTED"
    )
    transport.put_bytes(canonical_json(alt_ptr), REMOTE_POINTER_KEY)

    assert store.verify_if_committed() is None
    with pytest.raises(RemoteConflictError, match="divergent"):
        syncer.verify_remote()
