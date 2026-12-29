from __future__ import annotations

import json
import os
import shutil
import signal
import textwrap
from pathlib import Path

import pytest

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
    sha256_file,
    string,
    write_json,
)
from bitdraft.ops.backup import BackupStore, select_artifacts
from bitdraft.ops.cli import main as ops_main
from bitdraft.ops.manifest import (
    PLAN_SCHEMA,
    ArtifactSelection,
    code_fingerprint,
    stage_workspace,
    verify_workspace,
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

    # Clean backup succeeds with monotonic seq, keeping gen1 in previous.json.
    r2 = store.backup(work, selection=sel, reason="ckpt-2")
    assert r2["status"] == "backed_up"
    gen2 = string(r2["gen_id"])
    assert integer(r2["seq"]) > integer(r1["seq"])
    info = store.inspect()
    assert info["status"] == "ok"
    assert info["current"] == gen2
    assert info["previous"] == gen1
    assert len(sequence(info["orphaned_staging"])) >= 1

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
    tmp_path: Path, *, interrupt: bool = False, backup_after: bool = True, first: int = 1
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
                assert (config.parent / cfg["parent"]["path"]).read_bytes() == b"update-1"
                (out / "resumed").touch()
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
            (out / "model.gguf").write_bytes(b"export")
            (out / "result.json").write_text(json.dumps({
                "outcome": "budget-reached", "updates": 2,
                "checkpoint": "checkpoints/step-0000002.pt", "export": "model.gguf"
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
        if interrupt and update == 2:
            signal.raise_signal(signal.SIGTERM)
        else:
            os.kill(int((path.parents[1] / "pid").read_text()), signal.SIGUSR1)

    if interrupt:
        with pytest.raises(ValueError, match="without completed receipt"):
            run_workspace(work, backup_root=store.root, repo_root=repo, _on_checkpoint_hook=release)
    else:
        result = run_workspace(
            work, backup_root=store.root, repo_root=repo, _on_checkpoint_hook=release
        )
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
    assert (dest / "out-a/resumed").exists()
    assert store.verify(generation=previous)["progress"] == {
        "completed_steps": 0,
        "train_updates": 1,
    }


@pytest.mark.parametrize("first", [1, 2])
def test_checkpoint_interruption_at_budget_fails_closed(tmp_path: Path, first: int) -> None:
    repo, work, store = _checkpoint_run(tmp_path, interrupt=True, first=first)
    if first == 1:
        assert store.verify()["progress"] == {"completed_steps": 0, "train_updates": 1}
    else:
        assert store.inspect()["status"] == "uninitialized"
    with pytest.raises(ValueError, match="without completed receipt"):
        run_workspace(work, repo_root=repo)
    final = work / "out-a/checkpoints/step-0000002.pt"
    final.write_bytes(b"update-X")
    with pytest.raises(ValueError, match="sha256 mismatch for checkpoint"):
        run_workspace(work, repo_root=repo)
    final.unlink()
    with pytest.raises(ValueError, match="missing recorded checkpoint"):
        run_workspace(work, repo_root=repo)


def test_checkpoint_backup_rechecks_selection_on_live_retry(tmp_path: Path) -> None:
    repo, _, store = _checkpoint_run(tmp_path, backup_after=False)
    assert store.verify()["progress"] == {"completed_steps": 0, "train_updates": 1}
    dest = tmp_path / "retry"
    store.restore(dest, repo_root=repo)
    final = dest / "out-a/checkpoints/step-0000002.pt"

    def publish(phase: str, _staging: Path) -> None:
        if phase == "mid_copy" and not final.exists():
            final.write_bytes(b"update-2")
            raise FileNotFoundError("checkpoint rotated")

    selection = ArtifactSelection(
        include=("inputs/**", "out-a/**"), latest_only={"out-a/checkpoints/*.pt": 1}
    )
    with pytest.raises(ValueError, match="without completed receipt"):
        store.backup(dest, selection=selection, live_retry=1, _fault_hook=publish)
    assert final.exists()
    assert store.verify()["seq"] == 1
    assert store.inspect()["previous"] is None


def test_backup_validates_copied_state_plan_and_completed_pins(tmp_path: Path) -> None:
    repo, work, store = _checkpoint_run(tmp_path, backup_after=False)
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
    assert store.verify()["seq"] == 1
    assert store.inspect()["previous"] is None


def test_backup_rotation_requires_pinned_or_strictly_newer_checkpoint(tmp_path: Path) -> None:
    repo, _, store = _checkpoint_run(tmp_path, backup_after=False)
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
