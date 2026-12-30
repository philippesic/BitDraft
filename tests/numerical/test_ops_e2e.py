from __future__ import annotations

import json
import os
import shutil
import signal
from pathlib import Path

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
from bitdraft.ops.backup import BackupStore
from bitdraft.ops.manifest import PLAN_SCHEMA, ArtifactSelection, stage_workspace
from bitdraft.ops.runner import run_workspace
from tests.numerical.fixtures import TinyInputs, make_tiny_inputs, tiny_geometry


def _make_portable_corpus(corpus_path: Path) -> None:
    raw = read_json(corpus_path)
    base = corpus_path.resolve().parent
    records: list[Record] = []
    for item in sequence(raw["records"]):
        row = dict(record(item))
        meta = Path(string(record(row["metadata"])["path"]))
        row["metadata"] = file_ref(meta, base=base)
        row["files"] = [
            file_ref(Path(string(record(f)["path"])), base=base) for f in sequence(row["files"])
        ]
        records.append(row)
    raw["records"] = records
    corpus_path.write_bytes(canonical_json(raw))


def _write_train_pipeline_plan(
    plan_path: Path,
    *,
    run_id: str,
    inputs: TinyInputs,
    source_path: Path,
    train_cfg_path: Path,
    target_updates: int,
    poll_seconds: float = 0.02,
) -> Path:
    return write_json(
        plan_path,
        {
            "schema": PLAN_SCHEMA,
            "run_id": run_id,
            "description": "Real CPU W1_M train -> eval-dev -> shortlist ops E2E",
            "inputs": [
                {
                    "name": "source",
                    "source": str(source_path),
                    "mode": "external",
                    "sha256": sha256_file(source_path),
                },
                {
                    "name": "baseline",
                    "source": str(inputs.baseline),
                    "mode": "copy",
                    "dest": "inputs/baseline.gguf",
                },
                {
                    "name": "vocabulary",
                    "source": str(inputs.vocabulary),
                    "mode": "copy",
                    "dest": "inputs/vocab.gguf",
                },
                {
                    "name": "corpus",
                    "source": str(inputs.corpus.parent),
                    "mode": "copy",
                    "kind": "tree",
                    "dest": "inputs/corpus",
                },
                {
                    "name": "dev_corpus",
                    "source": str(inputs.dev_corpus.parent),
                    "mode": "copy",
                    "kind": "tree",
                    "dest": "inputs/dev",
                },
                {
                    "name": "train_cfg",
                    "source": str(train_cfg_path),
                    "mode": "copy",
                    "dest": "configs/train.json",
                },
            ],
            "steps": [
                {
                    "id": "train",
                    "kind": "train",
                    "config": "configs/train.json",
                    "config_pins": {
                        "source": "{input:source}",
                        "baseline": "{input:baseline}",
                        "vocabulary": "{input:vocabulary}",
                        "corpus": "{input:corpus}/corpus.json",
                    },
                    "output": "train",
                    "expected_outputs": ["train/result.json", "train/metrics.jsonl"],
                },
                {
                    "id": "eval_dev",
                    "kind": "bitdraft",
                    "command": "eval-dev",
                    "args": [
                        "{work_root}/ops/steps/train/effective-config.json",
                        "{input:dev_corpus}/corpus.json",
                        "--checkpoint",
                        f"{{step:train}}/checkpoints/step-{target_updates:07d}.pt",
                        "--slots",
                        "4",
                    ],
                    "output": "eval",
                    "capture_stdout": "eval/result.json",
                    "expected_outputs": ["eval/result.json"],
                },
                {
                    "id": "shortlist",
                    "kind": "bitdraft",
                    "command": "shortlist",
                    "args": [
                        f"{{step:train}}/exports/step-{target_updates:07d}.gguf",
                        "{input:corpus}/corpus.json",
                        "{step_out}",
                        "--size",
                        "32",
                    ],
                    "output": "shortlist",
                    "capture_stdout": "shortlist/result.json",
                    "expected_outputs": ["shortlist/result.json", "shortlist/shortlist.i32"],
                },
            ],
            "backup": {
                "artifacts": {
                    "include": [
                        "inputs/**",
                        "configs/**",
                        "train/result.json",
                        "train/metrics.jsonl",
                        "train/checkpoints/step-*.pt",
                        "train/exports/*.gguf",
                        "eval/result.json",
                        "shortlist/result.json",
                        "shortlist/shortlist.i32",
                    ],
                    "required": ["ops/stage-manifest.json"],
                    "latest_only": {"train/checkpoints/step-*.pt": 2},
                },
                "keep_generations": 2,
                "on_checkpoint": True,
                "poll_seconds": poll_seconds,
            },
            "policy": {"threads": 1, "grace_seconds": 15.0},
        },
    )


def test_real_w1m_pipeline_preemption_torn_backup_cross_root_resume_bit_identical(
    tmp_path: Path,
) -> None:
    geom = tiny_geometry(layers=2, hidden=256, intermediate=256, heads=4, kv_heads=2, head_dim=64)
    inputs = make_tiny_inputs(tmp_path / "fixtures", geometry=geom, records=2, seed=17)
    _make_portable_corpus(inputs.corpus)
    _make_portable_corpus(inputs.dev_corpus)

    target_updates = 40
    train_cfg = write_json(
        tmp_path / "train-template.json",
        {
            "mode": "fresh",
            "device": "cpu",
            "seed": 8101,
            "updates": target_updates,
            "slots": 4,
            "checkpoint_every": 2,
            "keep_checkpoints": 4,
            "log_every": 10,
            "telemetry": False,
            "grouping": {
                "max_windows": 4,
                "activation_bytes": 512 * 1024 * 1024,
                "device_bytes": 1024 * 1024 * 1024,
            },
            "geometry": geom.to_dict(),
        },
    )

    # 1) Uninterrupted reference pipeline via bitdraft.ops.
    ref_plan = _write_train_pipeline_plan(
        tmp_path / "ref-plan.json",
        run_id="w1m-ref-01",
        inputs=inputs,
        source_path=inputs.source,
        train_cfg_path=train_cfg,
        target_updates=target_updates,
    )
    ref_root = tmp_path / "ref-root"
    ref_backup = tmp_path / "ref-backup"
    stage_workspace(ref_plan, ref_root)
    ref_out = run_workspace(ref_root, backup_root=ref_backup)
    assert ref_out["status"] == "completed"
    ref_train = read_json(ref_root / "train" / "result.json")
    ref_export_sha = sha256_file(ref_root / "train" / "exports" / f"step-{target_updates:07d}.gguf")
    ref_eval = read_json(ref_root / "eval" / "result.json")
    assert record(ref_eval["evaluated_weights"])["kind"] == "checkpoint"
    assert integer(record(ref_eval["evaluated_weights"])["updates"]) == target_updates
    ref_shortlist_sha = sha256_file(ref_root / "shortlist" / "shortlist.i32")

    # 2) Preempted run on Host A (separate external source path!) -> torn backup
    #    -> COMPLETE DELETION of Host A + Host A's external cache
    #    -> restore into Host B (brand-new root + relocated external model)
    #    -> exact resume through train, eval-dev, shortlist -> bit-identical export!
    host_a_cache = tmp_path / "host-a-cache"
    host_a_cache.mkdir()
    host_a_source = host_a_cache / "source-on-a.gguf"
    host_a_source.write_bytes(inputs.source.read_bytes())

    host_b_cache = tmp_path / "host-b-cache"
    host_b_cache.mkdir()
    host_b_source = host_b_cache / "relocated-source-on-b.gguf"
    host_b_source.write_bytes(inputs.source.read_bytes())

    run_plan = _write_train_pipeline_plan(
        tmp_path / "preempt-plan.json",
        run_id="w1m-preempt-01",
        inputs=inputs,
        source_path=host_a_source,
        train_cfg_path=train_cfg,
        target_updates=target_updates,
        poll_seconds=0.02,
    )
    host_a = tmp_path / "host-a" / "ephemeral-colab"
    backup_dir = tmp_path / "durable-storage"
    stage_workspace(run_plan, host_a)

    triggered: list[int] = []

    def _trigger_preemption(step_id: str, ckpt_step: int, _ckpt: Path) -> None:
        if step_id == "train" and ckpt_step >= 2 and not triggered:
            triggered.append(ckpt_step)
            os.kill(os.getpid(), signal.SIGTERM)

    interrupted = run_workspace(
        host_a,
        backup_root=backup_dir,
        _on_checkpoint_hook=_trigger_preemption,
    )
    assert triggered, "expected live checkpoint watcher to fire before completion"
    assert interrupted["status"] == "interrupted"
    assert interrupted["exit_code"] == 75
    assert read_json(host_a / "ops" / "status.json")["state"] == "interrupted"

    store = BackupStore(backup_dir)
    pre_loss_verified = store.verify()
    pre_loss_gen = string(pre_loss_verified["gen_id"])
    pre_loss_updates = integer(record(pre_loss_verified["progress"])["train_updates"])
    assert 2 <= pre_loss_updates < target_updates

    # Simulate a torn backup mid-copy right after preemption: previous verified backup stays intact!
    def _tear(phase: str, _p: Path) -> None:
        if phase == "mid_copy":
            raise RuntimeError("disk disconnect mid-copy")

    try:
        store.backup(
            host_a,
            selection=ArtifactSelection(include=("inputs/**", "configs/**", "train/**")),
            reason="torn-sync",
            _fault_hook=_tear,
        )
    except RuntimeError:
        pass
    assert store.verify()["gen_id"] == pre_loss_gen

    # Destroy Host A completely (both working root AND Host A's external model cache)!
    shutil.rmtree(host_a)
    shutil.rmtree(host_a_cache)

    # Verify corrupted checkpoint on disk fails closed before resume (unconditional on pre_loss_gen).
    host_c = tmp_path / "host-c" / "corrupt-ckpt-check"
    store.restore(host_c, generation=pre_loss_gen, external_bindings={"source": host_b_source})
    ckpts = sorted((host_c / "train" / "checkpoints").glob("step-*.pt"))
    assert ckpts
    orig_ckpt = ckpts[-1].read_bytes()
    bad_ckpt = bytearray(orig_ckpt)
    bad_ckpt[0] ^= 0xFF
    ckpts[-1].write_bytes(bytes(bad_ckpt))
    try:
        run_workspace(host_c)
    except ValueError as exc:
        assert "sha256 mismatch" in str(exc) or "corrupted" in str(exc)
    else:
        raise AssertionError("expected corrupted checkpoint to fail closed")

    # Verify abrupt SIGKILL-style recovery (no train/result.json present, only atomic step-*.pt).
    host_d = tmp_path / "host-d" / "sigkill-no-result-check"
    store.restore(host_d, generation=pre_loss_gen, external_bindings={"source": host_b_source})
    (host_d / "train" / "result.json").unlink(missing_ok=True)
    sigkill_resumed = run_workspace(host_d)
    assert sigkill_resumed["status"] == "completed"
    assert (
        sha256_file(host_d / "train" / "exports" / f"step-{target_updates:07d}.gguf")
        == ref_export_sha
    )

    # Restore into a brand-new working root on Host B with Host B's external model cache.
    host_b = tmp_path / "host-b" / "different-working-root"
    restored = store.restore(host_b, external_bindings={"source": host_b_source})
    assert restored["status"] == "restored"
    assert restored["gen_id"] == pre_loss_gen

    # Resume and complete the full 3-step pipeline on Host B!
    resumed = run_workspace(host_b, backup_root=backup_dir)
    assert resumed["status"] == "completed"
    assert sequence(resumed["completed_steps"]) == ["train", "eval_dev", "shortlist"]

    res_train = read_json(host_b / "train" / "result.json")
    assert res_train["updates"] == ref_train["updates"] == target_updates
    assert res_train["cursor"] == ref_train["cursor"]
    assert res_train["recipe"] == ref_train["recipe"]
    assert res_train["last_loss"] == ref_train["last_loss"]
    assert (
        sha256_file(host_b / "train" / "exports" / f"step-{target_updates:07d}.gguf")
        == ref_export_sha
    )

    def _assert_eval_matches(root_dir: Path, actual: Record) -> None:
        ew = record(actual["evaluated_weights"])
        assert ew["kind"] == "checkpoint"
        assert integer(ew["updates"]) == target_updates
        assert ew["sha256"] == sha256_file(
            root_dir / "train" / "checkpoints" / f"step-{target_updates:07d}.pt"
        )
        assert {k: v for k, v in actual.items() if k != "evaluated_weights"} == {
            k: v for k, v in ref_eval.items() if k != "evaluated_weights"
        }

    _assert_eval_matches(host_b, read_json(host_b / "eval" / "result.json"))
    assert sha256_file(host_b / "shortlist" / "shortlist.i32") == ref_shortlist_sha

    # Repeat on Host B is idempotent: skips all 3 steps without re-executing!
    repeat = run_workspace(host_b, backup_root=backup_dir)
    assert repeat["status"] == "completed"
    events = [
        record(json.loads(line))
        for line in (host_b / "ops" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [e["step"] for e in events if e.get("event") == "step_skipped"][-3:] == [
        "train",
        "eval_dev",
        "shortlist",
    ]
    # Both current and previous known-good generations remain verified in backup store.
    info = store.inspect()
    assert info["current"] is not None and info["previous"] is not None
    assert info["current"] != info["previous"]
    assert store.verify(generation=string(info["previous"]))["gen_id"] == info["previous"]

    # C02 real-W1M finalization recovery: restore completed workspace, simulate interruption
    # after final checkpoint at step_num == target_updates (before export/result.json),
    # and verify exact resume finalization produces the bit-identical GGUF export!
    host_e = tmp_path / "host-e" / "c02-export-interrupted"
    store.restore(host_e, external_bindings={"source": host_b_source})
    (host_e / "train" / "result.json").unlink()
    (host_e / "train" / "exports" / f"step-{target_updates:07d}.gguf").unlink()
    e_state_path = host_e / "ops" / "state.json"
    e_state = read_json(e_state_path)
    e_train = record(record(e_state["steps"])["train"])
    e_train["status"] = "interrupted"
    e_train.pop("outputs", None)
    e_train.pop("export", None)
    record(e_state["steps"]).pop("eval_dev", None)
    record(e_state["steps"]).pop("shortlist", None)
    write_json(e_state_path, e_state)

    finalized = run_workspace(host_e, backup_root=tmp_path / "host-e-backup")
    assert finalized["status"] == "completed"
    assert (
        sha256_file(host_e / "train" / "exports" / f"step-{target_updates:07d}.gguf")
        == ref_export_sha
    )
    _assert_eval_matches(host_e, read_json(host_e / "eval" / "result.json"))
    assert sha256_file(host_e / "shortlist" / "shortlist.i32") == ref_shortlist_sha


def test_t03_host_a_train_complete_interrupted_before_eval_dev_restored_on_host_b(
    tmp_path: Path,
) -> None:
    geom = tiny_geometry(layers=2, hidden=256, intermediate=256, heads=4, kv_heads=2, head_dim=64)
    inputs = make_tiny_inputs(tmp_path / "fixtures", geometry=geom, records=2, seed=29)
    _make_portable_corpus(inputs.corpus)
    _make_portable_corpus(inputs.dev_corpus)

    target_updates = 6
    train_cfg = write_json(
        tmp_path / "train-template.json",
        {
            "mode": "fresh",
            "device": "cpu",
            "seed": 8101,
            "updates": target_updates,
            "slots": 4,
            "checkpoint_every": 3,
            "keep_checkpoints": 2,
            "log_every": 6,
            "telemetry": False,
            "grouping": {
                "max_windows": 4,
                "activation_bytes": 512 * 1024 * 1024,
                "device_bytes": 1024 * 1024 * 1024,
            },
            "geometry": geom.to_dict(),
        },
    )

    # 1) Uninterrupted reference run.
    ref_plan = _write_train_pipeline_plan(
        tmp_path / "ref-plan.json",
        run_id="t03-ref-01",
        inputs=inputs,
        source_path=inputs.source,
        train_cfg_path=train_cfg,
        target_updates=target_updates,
    )
    ref_root = tmp_path / "ref-root"
    stage_workspace(ref_plan, ref_root)
    assert run_workspace(ref_root, backup_root=tmp_path / "ref-backup")["status"] == "completed"
    ref_eval = read_json(ref_root / "eval" / "result.json")
    ref_shortlist_sha = sha256_file(ref_root / "shortlist" / "shortlist.i32")

    # 2) Host A completes training -> interrupted BEFORE eval-dev -> Host A deleted completely!
    host_a_cache = tmp_path / "host-a-cache"
    host_a_cache.mkdir()
    host_a_source = host_a_cache / "source-on-a.gguf"
    host_a_source.write_bytes(inputs.source.read_bytes())

    host_b_cache = tmp_path / "host-b-cache"
    host_b_cache.mkdir()
    host_b_source = host_b_cache / "relocated-source-on-b.gguf"
    host_b_source.write_bytes(inputs.source.read_bytes())

    run_plan = _write_train_pipeline_plan(
        tmp_path / "run-plan.json",
        run_id="t03-post-train-01",
        inputs=inputs,
        source_path=host_a_source,
        train_cfg_path=train_cfg,
        target_updates=target_updates,
    )
    host_a = tmp_path / "host-a" / "workspace"
    backup_dir = tmp_path / "durable-backup"
    stage_workspace(run_plan, host_a)

    def _interrupt_after_train(step_id: str) -> None:
        if step_id == "train":
            os.kill(os.getpid(), signal.SIGTERM)

    interrupted = run_workspace(
        host_a,
        backup_root=backup_dir,
        _on_step_complete_hook=_interrupt_after_train,
    )
    assert interrupted["status"] == "interrupted"
    assert interrupted["step"] == "eval_dev"
    assert sequence(interrupted["completed_steps"]) == ["train"]
    assert not (host_a / "eval" / "result.json").exists()

    # Destroy Host A AND Host A's external source cache completely!
    shutil.rmtree(host_a)
    shutil.rmtree(host_a_cache)

    # Restore on Host B with Host B's relocated source and complete eval-dev + shortlist!
    host_b = tmp_path / "host-b" / "workspace"
    store = BackupStore(backup_dir)
    store.restore(host_b, external_bindings={"source": host_b_source})
    resumed = run_workspace(host_b, backup_root=backup_dir)
    assert resumed["status"] == "completed"
    assert sequence(resumed["completed_steps"]) == ["train", "eval_dev", "shortlist"]

    # Verify effective-config.json was rebuilt with Host B's source path!
    eff_cfg = read_json(host_b / "ops" / "steps" / "train" / "effective-config.json")
    assert Path(string(record(eff_cfg["source"])["path"])) == host_b_source.resolve()

    actual_eval = read_json(host_b / "eval" / "result.json")
    ew = record(actual_eval["evaluated_weights"])
    assert ew["kind"] == "checkpoint"
    assert integer(ew["updates"]) == target_updates
    assert ew["sha256"] == sha256_file(
        host_b / "train" / "checkpoints" / f"step-{target_updates:07d}.pt"
    )
    assert {k: v for k, v in actual_eval.items() if k != "evaluated_weights"} == {
        k: v for k, v in ref_eval.items() if k != "evaluated_weights"
    }
    assert sha256_file(host_b / "shortlist" / "shortlist.i32") == ref_shortlist_sha
