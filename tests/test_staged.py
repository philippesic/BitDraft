import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from benchmarks.native import file_reference
from benchmarks.staged import (
    ATTEMPT_SECONDS,
    files_present,
    run,
    staged_train,
    train_stage,
    training_argv,
    verified_state,
)
from bitdraft.contracts import Record, record, string
from bitdraft.lifecycle import Journal
from bitdraft.processes import ProcessIdentity
from bitdraft.records import canonical


def write_json(path: Path, payload: object) -> Record:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(payload))
    return file_reference(path)


def build_completed_stages(
    root: Path,
    count: int = 2,
    per_stage: int = 5,
    mode: str = "control",
) -> tuple[Path, Path, list[Record]]:
    spec = root / "spec.json"
    out = root / "out"
    definition: Record = {
        "schema": "staged-training-v1",
        "writer": {},
        "replay": {},
        "fuse": {},
        "intent": {"mode": "fresh", "parent": None},
        "first_row": 0,
        "stage_rows": 1,
        "stages": count,
        "updates_per_stage": per_stage,
        "scope": "fixture",
    }
    write_json(spec, definition)
    parent: str | None = None
    receipts: list[Record] = []
    for index in range(count):
        stage = out / f"stage-{index:04}"
        train = stage / "train"
        updates = (index + 1) * per_stage
        done: Record = {"parent": parent, "updates": updates, "stage": index}
        for kind in ("exports", "states"):
            directory = train / kind
            directory.mkdir(parents=True)
            ref = write_json(directory / "raw", kind + str(index))
            done[kind[:-1]] = ref["sha256"]
            if mode == "foreign_state" and index == count - 1 and kind == "states":
                ref = write_json(directory / "raw", "different same-update state")
            binary = directory / (string(ref["sha256"]) + ".bin")
            (directory / "raw").rename(binary)
            if mode == "modified_bytes" and index == count - 1 and kind == "states":
                binary.write_bytes(b"corrupt")
            write_json(
                directory / "latest.json",
                {"updates": updates, "sha256": ref["sha256"], "bytes": ref["bytes"]},
            )
        if mode == "corrupt_earlier" and index == 0:
            state_bin = train / "states" / (string(done["state"]) + ".bin")
            state_bin.write_bytes(b"tampered")
        if mode == "extra_unmanifested" and index == 0:
            foreign = write_json(train / "states" / "foreign.tmp", "unmanifested")
            (train / "states" / "foreign.tmp").rename(
                train / "states" / (string(foreign["sha256"]) + ".bin")
            )
        if mode == "wrong_parent" and index == count - 1:
            done["parent"] = "0" * 64
        if mode == "wrong_stage" and index == count - 1:
            done["stage"] = index + 1
        if mode == "export_mismatch" and index == count - 1:
            done["export"] = "f" * 64
        if mode == "retired_earlier" and index == 0:
            (train / "states" / (string(done["state"]) + ".bin")).unlink()
        aside = stage / "train-unstarted-0" / "states"
        aside.mkdir(parents=True)
        (aside / ("a" * 64 + ".bin")).write_bytes(b"aside")
        if not (mode == "gapped" and index == 1):
            write_json(stage / "complete.json", done)
        receipts.append(done)
        parent = string(done["state"])
    return spec, out, receipts


def test_refused_resume_restarts_the_stage_from_its_original_intent() -> None:
    with tempfile.TemporaryDirectory(prefix="staged-") as directory:
        stage = Path(directory)
        train = stage / "train"
        (train / "states").mkdir(parents=True)
        (train / "states" / "latest.json").write_text("{}")
        log = stage / "stage.log"
        calls: list[list[str]] = []

        def runner(argv: list[str], sink: Path, root: Path) -> None:
            calls.append(argv)
            if len(calls) == 1:
                raise ValueError("cumulative wall budget exhausted")
            train.mkdir()

        train_stage(stage / "intent-resume-4125.json", stage, train, "scope", log, stage, runner)
        assert calls[0][calls[0].index("bitdraft") + 2].endswith("intent-resume-4125.json")
        assert calls[1][calls[1].index("bitdraft") + 2] == str(stage / "intent.json")
        assert (stage / "train-unstarted-0" / "states" / "latest.json").exists()
        assert "restarting the stage" in log.read_text()


def test_a_failed_first_attempt_is_not_retried() -> None:
    with tempfile.TemporaryDirectory(prefix="staged-") as directory:
        stage = Path(directory)
        calls: list[list[str]] = []

        def runner(argv: list[str], sink: Path, root: Path) -> None:
            calls.append(argv)
            raise ValueError("stage step failed")

        with pytest.raises(ValueError):
            train_stage(
                stage / "intent.json", stage, stage / "train", "scope", stage / "log", stage, runner
            )
        assert len(calls) == 1


def test_the_final_state_must_match_its_pointer() -> None:
    with tempfile.TemporaryDirectory(prefix="staged-") as directory:
        train = Path(directory) / "train"
        (train / "states").mkdir(parents=True)
        payload = bytes(range(256)) * 64
        sha = hashlib.sha256(payload).hexdigest()
        state = train / "states" / (sha + ".bin")
        state.write_bytes(payload)
        pointer = {"sha256": sha, "bytes": len(payload), "updates": 8250}
        (train / "states" / "latest.json").write_text(json.dumps(pointer))
        assert verified_state(train, 8250)["sha256"] == sha
        assert verified_state(train, 8250, sha)["sha256"] == sha
        with pytest.raises(ValueError):
            verified_state(train, 8250, "0" * 64)
        with pytest.raises(ValueError):
            verified_state(train, 16500)
        state.write_bytes(payload[:-1] + b"\x00")
        with pytest.raises(ValueError):
            verified_state(train, 8250)


def test_stage_attempts_cap_their_wall_reservation() -> None:
    argv = training_argv(Path("intent.json"), Path("train"), "scope")
    assert argv[argv.index("--attempt-seconds") + 1] == str(ATTEMPT_SECONDS)
    assert 3600 <= ATTEMPT_SECONDS < 24 * 3600


def test_staged_recovery_verifies_exact_chain_and_surviving_states_before_pruning() -> None:
    with tempfile.TemporaryDirectory(prefix="staged-control-") as directory:
        spec, out, receipts = build_completed_stages(Path(directory), count=2, mode="control")
        with patch("benchmarks.staged.wait_for_gpu"):
            result = staged_train(spec, out)
        final_state = record(result["final_state"])
        assert final_state["sha256"] == receipts[1]["state"]
        assert not list((out / "stage-0000" / "train" / "states").glob("*.bin"))
        assert list((out / "stage-0001" / "train" / "states").glob("*.bin"))
        assert not list((out / "stage-0000" / "train-unstarted-0" / "states").glob("*.bin"))

    with tempfile.TemporaryDirectory(prefix="staged-intermediate-") as directory:
        spec, out, receipts = build_completed_stages(Path(directory), count=2, mode="control")
        states_dir = out / "stage-0000" / "train" / "states"
        final_sha = string(receipts[0]["state"])
        final_size = (states_dir / (final_sha + ".bin")).stat().st_size
        write_json(
            states_dir / (final_sha + ".json"),
            {"schema": 1, "sha256": final_sha, "bytes": final_size, "config": "cfg", "updates": 5},
        )
        mid = write_json(states_dir / "mid.tmp", "intermediate")
        mid_sha = string(mid["sha256"])
        (states_dir / "mid.tmp").rename(states_dir / (mid_sha + ".bin"))
        write_json(
            states_dir / (mid_sha + ".json"),
            {
                "schema": 1,
                "sha256": mid_sha,
                "bytes": mid["bytes"],
                "config": "cfg",
                "updates": 3,
            },
        )
        with patch("benchmarks.staged.wait_for_gpu"):
            result = staged_train(spec, out)
        final_state = record(result["final_state"])
        assert final_state["sha256"] == receipts[1]["state"]
        assert not list(states_dir.glob("*.bin"))

    with tempfile.TemporaryDirectory(prefix="staged-retired-") as directory:
        spec, out, receipts = build_completed_stages(
            Path(directory), count=2, mode="retired_earlier"
        )
        with patch("benchmarks.staged.wait_for_gpu"):
            result = staged_train(spec, out)
        final_state = record(result["final_state"])
        assert final_state["sha256"] == receipts[1]["state"]

    for failure_mode, count in (
        ("foreign_state", 2),
        ("modified_bytes", 2),
        ("foreign_state", 3),
        ("modified_bytes", 3),
        ("wrong_parent", 3),
        ("wrong_stage", 3),
        ("export_mismatch", 3),
        ("corrupt_earlier", 2),
        ("extra_unmanifested", 2),
        ("gapped", 3),
    ):
        with tempfile.TemporaryDirectory(prefix="staged-neg-") as directory:
            spec, out, _ = build_completed_stages(Path(directory), count=count, mode=failure_mode)
            before = {
                path.relative_to(out): path.read_bytes() for path in sorted(out.rglob("*.bin"))
            }
            with patch("benchmarks.staged.wait_for_gpu"):
                with pytest.raises(ValueError):
                    staged_train(spec, out)
            after = {
                path.relative_to(out): path.read_bytes() for path in sorted(out.rglob("*.bin"))
            }
            assert after == before, failure_mode

    with tempfile.TemporaryDirectory(prefix="staged-missing-latest-") as directory:
        spec, out, receipts = build_completed_stages(Path(directory), count=2, mode="control")
        (out / "stage-0001" / "complete.json").unlink()
        (out / "stage-0000" / "train" / "states" / (string(receipts[0]["state"]) + ".bin")).unlink()
        with patch("benchmarks.staged.wait_for_gpu"):
            with pytest.raises(ValueError):
                staged_train(spec, out)


def test_ambiguous_resume_errors_and_live_owners_preserve_training_state() -> None:
    for message in (
        "stage step failed; inspect stage.log",
        "the GPU stayed busy; inspect its processes",
        "stage step refused (prior attempt still owns live work); inspect stage.log",
    ):
        with tempfile.TemporaryDirectory(prefix="staged-ambiguous-") as directory:
            stage = Path(directory)
            train = stage / "train"
            (train / "states").mkdir(parents=True)
            (train / "states" / "latest.json").write_text("{}")
            log = stage / "stage.log"
            calls: list[list[str]] = []

            def failing_runner(
                argv: list[str], sink: Path, root: Path, detail: str = message
            ) -> None:
                calls.append(argv)
                raise ValueError(detail)

            with pytest.raises(ValueError):
                train_stage(
                    stage / "intent-resume-4125.json",
                    stage,
                    train,
                    "scope",
                    log,
                    stage,
                    failing_runner,
                )
            assert len(calls) == 1
            assert (train / "states" / "latest.json").exists()
            assert not list(stage.glob("train-unstarted-*"))

    with tempfile.TemporaryDirectory(prefix="staged-live-") as directory:
        stage = Path(directory)
        train = stage / "train"
        (train / "states").mkdir(parents=True)
        (train / "states" / "latest.json").write_text("{}")
        owner = cast(Record, asdict(ProcessIdentity.read(os.getpid())))
        journal = Journal(train)
        journal.append({"kind": "started", "attempt": "live", "controller": owner})
        calls = []

        def wall_runner(argv: list[str], sink: Path, root: Path) -> None:
            calls.append(argv)
            raise ValueError("cumulative wall budget exhausted")

        with pytest.raises(ValueError, match="cumulative wall budget exhausted"):
            train_stage(
                stage / "intent-resume-4125.json",
                stage,
                train,
                "scope",
                stage / "stage.log",
                stage,
                wall_runner,
            )
        assert len(calls) == 1
        assert (train / "states" / "latest.json").exists()
        assert not list(stage.glob("train-unstarted-*"))

        journal.append(
            {"kind": "terminal", "attempt": "live", "outcome": "interrupted", "wall_seconds": 1.0}
        )
        calls.clear()

        def terminal_runner(argv: list[str], sink: Path, root: Path) -> None:
            calls.append(argv)
            if len(calls) == 1:
                raise ValueError("cumulative wall budget exhausted")
            train.mkdir()

        train_stage(
            stage / "intent-resume-4125.json",
            stage,
            train,
            "scope",
            stage / "stage.log",
            stage,
            terminal_runner,
        )
        assert len(calls) == 2
        assert (stage / "train-unstarted-0" / "states" / "latest.json").exists()


def test_run_surfaces_explicit_refusals_only_on_exit_code_two() -> None:
    with tempfile.TemporaryDirectory(prefix="staged-run-") as directory:
        root = Path(directory)
        log = root / "stage.log"
        refusal_record: Record = {
            "outcome": "refused",
            "cause": "ValueError",
            "detail": "cumulative wall budget exhausted, including failed attempts",
        }
        refusal = json.dumps(refusal_record)
        with patch("benchmarks.staged.wait_for_gpu"):
            with pytest.raises(ValueError, match="cumulative wall budget exhausted"):
                run(
                    [sys.executable, "-c", f"import sys; print({refusal!r}); sys.exit(2)"],
                    log,
                    root,
                )
            with pytest.raises(ValueError, match="stage step failed") as failure:
                run(
                    [sys.executable, "-c", f"import sys; print({refusal!r}); sys.exit(1)"],
                    log,
                    root,
                )
            assert "cumulative wall budget exhausted" not in str(failure.value)


def test_files_present_rejects_size_mismatch_instead_of_rebuilding() -> None:
    with tempfile.TemporaryDirectory(prefix="staged-files-") as directory:
        root = Path(directory)
        payload = root / "layer-2.f16"
        payload.write_bytes(b"12345678")
        corpus = root / "corpus.json"
        write_json(corpus, {"records": [{"files": [{"path": str(payload), "bytes": 8}]}]})
        assert files_present(corpus)
        payload.write_bytes(b"1234")
        with pytest.raises(ValueError, match="size differs"):
            files_present(corpus)
        payload.unlink()
        assert not files_present(corpus)


def test_incomplete_stage_with_corrupt_state_is_not_set_aside() -> None:
    with tempfile.TemporaryDirectory(prefix="staged-corrupt-active-") as directory:
        root = Path(directory)
        spec = root / "spec.json"
        out = root / "out"
        stage = out / "stage-0000"
        writer = stage / "writer"
        fused = stage / "fused"
        train = stage / "train"
        writing: Record = {"schema": "bank-writing-v1", "first": 0, "count": 1}
        write_json(writer / "specification.json", writing)
        shard_path = writer / "shards" / "streams-0000.json"
        shard_ref = write_json(
            shard_path,
            {"skipped": [], "code_sha256": "c" * 64, "records": [{"id": "row-0"}]},
        )
        write_json(
            writer / "result.json",
            {
                "schema": "bank-writing-result-v1",
                "status": "complete",
                "row_ids": ["row-0"],
                "rows_sha256": hashlib.sha256(b'["row-0"]').hexdigest(),
                "code_sha256": "c" * 64,
                "shards": [shard_ref],
            },
        )
        fused_payload = fused / "layer-2.f16"
        fused_payload.parent.mkdir(parents=True)
        fused_payload.write_bytes(b"01234567")
        write_json(
            fused / "corpus.json",
            {"records": [{"files": [{"path": str(fused_payload), "bytes": 8}]}]},
        )
        write_json(stage / "intent.json", {"mode": "fresh", "parent": None})
        (train / "states").mkdir(parents=True)
        missing_sha = "b" * 64
        write_json(
            train / "states" / "latest.json",
            {"updates": 2, "sha256": missing_sha, "bytes": 16},
        )
        empty_budget: Record = {}
        stage_intent: Record = {"mode": "fresh", "parent": None, "budget": empty_budget}
        stage_spec: Record = {
            "schema": "staged-training-v1",
            "writer": {},
            "replay": {},
            "fuse": {},
            "intent": stage_intent,
            "first_row": 0,
            "stage_rows": 1,
            "stages": 1,
            "updates_per_stage": 5,
            "scope": "fixture",
        }
        write_json(spec, stage_spec)
        with patch("benchmarks.staged.wait_for_gpu"):
            with pytest.raises(ValueError, match="incomplete stage state"):
                staged_train(spec, out)
        assert (train / "states" / "latest.json").exists()
        assert not list(stage.glob("train-unstarted-*"))
