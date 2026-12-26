import os
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import pytest

from bitdraft.__main__ import human
from bitdraft.clock import Monotonic
from bitdraft.contracts import Record
from bitdraft.identity import freeze_source, source_identity
from bitdraft.lifecycle import Journal, Ownership, control
from bitdraft.processes import ProcessIdentity
from bitdraft.records import canonical, read
from bitdraft.training import Budget, Progress, train


@dataclass
class FakeClock:
    value: float = 0.0

    def now(self) -> float:
        return self.value


@dataclass
class FakeWorker:
    clock: FakeClock
    fail: bool = False

    def step(self, cursor: int) -> float:
        self.clock.value += 2
        if self.fail:
            raise RuntimeError("injected update failure")
        return float(cursor)


def test_cpu_control_budget_and_cooperative_stop() -> None:
    assert Monotonic().now() >= 0
    clock = FakeClock()
    progress = Progress()
    assert (
        train(FakeWorker(clock), clock, Budget(10, 3, 10), progress, lambda: False) == "wall-budget"
    )
    assert (progress.updates, progress.cursor, progress.wall_seconds) == (2, 2, 4)
    assert train(FakeWorker(clock), clock, Budget(10, 9, 10), progress, lambda: True) == "stopped"
    assert progress.updates == 2
    progress.validate()


def test_failed_attempt_cost_and_retry_limit() -> None:
    clock = FakeClock()
    progress = Progress()
    with pytest.raises(RuntimeError, match="failure"):
        train(FakeWorker(clock, fail=True), clock, Budget(10, 9, 1), progress, lambda: False)
    assert (progress.updates, progress.failed, progress.attempts, progress.wall_seconds) == (
        0,
        1,
        1,
        2,
    )
    progress.validate()
    assert (
        train(FakeWorker(clock), clock, Budget(10, 9, 1), progress, lambda: False)
        == "attempt-budget"
    )


def test_journal_integrity_and_truthful_health(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.append({"kind": "started", "attempt": "one"})
    journal.append({"kind": "terminal", "attempt": "one", "outcome": "failed", "wall_seconds": 3.0})
    report = Journal(tmp_path).report()
    assert report["operational"] == "terminal"
    assert report["cumulative_attempt_seconds"] == 3
    assert str(report["scientific"]).startswith("unknown")
    assert str(report["objective"]).startswith("unknown")
    rendered = human(report)
    assert "controller outcome failed" in rendered
    assert "worker stop unknown" in rendered
    assert "no completed worker evidence" in rendered
    path = tmp_path / "events.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"wall_seconds":3.0', b'"wall_seconds":0.0'))
    with pytest.raises(ValueError, match="chain"):
        Journal(tmp_path).events()
    path.write_bytes(original + b'{"partial":')
    with pytest.raises(ValueError, match="partial"):
        Journal(tmp_path).events()
    Journal(tmp_path).recover_tail()
    recovered = Journal(tmp_path).events()
    assert recovered[:2] == Journal.decode(original)[0]
    assert recovered[-1]["kind"] == "tail-recovered"
    receipt = read(next((tmp_path / "incidents").glob("*.json")))
    assert bytes.fromhex(str(receipt["tail_hex"])) == b'{"partial":'
    missing = tmp_path / "missing"
    assert Journal(missing).report()["operational"] == "incomplete"
    assert not missing.exists()


def test_streamed_report_verifies_skipped_records_and_preserves_full_replay(tmp_path: Path) -> None:
    writer = Journal(tmp_path)
    writer.append({"kind": "started", "attempt": "one"})
    writer.append({"kind": "terminal", "attempt": "one", "outcome": "failed", "wall_seconds": 2})
    for kind in ("started", "admission", "worker", "failure", "development-diagnostic"):
        writer.append({"kind": kind, "attempt": "two"})
    writer.append({"kind": "exposure", "attempt": "two", "anchors": [345]})
    reader = Journal(tmp_path)
    assert reader.report(cache_events=False) == writer.report()
    assert reader.cache == []
    assert reader.events() == writer.events()
    writer.append({"kind": "terminal", "attempt": "two", "outcome": "complete", "wall_seconds": 3})
    assert reader.report(cache_events=False) == writer.report()
    assert reader.events() == writer.events()
    raw = writer.path.read_bytes()
    for damaged, error in (
        (raw.replace(b"[345]", b"[346]"), "chain"),
        (raw.replace(b"[345]", b"[NaN]"), "nonfinite"),
        (raw.replace(b"[345]", b'[],"anchors":[345]'), "duplicate"),
        (raw.replace(b"[345]", b"[345]\r"), "partial"),
        (raw[:-1], "partial"),
    ):
        writer.path.write_bytes(damaged)
        with pytest.raises(ValueError, match=error):
            Journal(tmp_path).report(cache_events=False)


def test_exact_process_control_and_busy_refusal(tmp_path: Path) -> None:
    owner = ProcessIdentity.read(os.getpid())
    assert owner.alive()
    assert not ProcessIdentity(owner.pid, owner.boot, owner.birth + "0").alive()
    message: Record = {
        "schema": 1,
        "attempt": "one",
        "owner": cast(Record, asdict(owner)),
        "sequence": 1,
        "action": "stop",
    }
    path = tmp_path / "control.json"
    path.write_bytes(canonical(message))
    with pytest.raises(ValueError, match="foreign"):
        control(tmp_path, "two", owner, 1)
    assert control(tmp_path, "one", owner, 1)
    with pytest.raises(ValueError, match="replayed"):
        control(tmp_path, "one", owner, 1)
    ownership = Ownership(tmp_path)
    try:
        with pytest.raises(BlockingIOError):
            Ownership(tmp_path)
    finally:
        ownership.close()


def test_records_reject_duplicate_keys_and_optimized_guards(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"schema":1,"schema":2}')
    with pytest.raises(ValueError, match="duplicate"):
        read(path)
    path.write_text('{"value":NaN}')
    with pytest.raises(ValueError, match="nonfinite"):
        read(path)
    result = subprocess.run(
        [
            sys.executable,
            "-O",
            "-B",
            "-c",
            "from bitdraft.training import Budget; Budget(True, 1, 1)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0 and "positive update budget" in result.stderr


def test_independent_wall_timer_and_invalid_clock() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "bitdraft.bootstrap",
            "0.001",
            "--preflight",
            "/missing-disposable-fixture",
        ],
        capture_output=True,
        check=False,
        timeout=5,
    )
    assert result.returncode == -signal.SIGALRM
    clock = FakeClock(float("nan"))
    progress = Progress()
    with pytest.raises(ValueError, match="before update"):
        train(FakeWorker(clock), clock, Budget(1, 1, 1), progress, lambda: False)
    assert progress.attempts == progress.updates == 0


def test_runtime_snapshot_survives_checkout_changes(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    (checkout / "bitdraft").mkdir(parents=True)
    (checkout / "policy").mkdir()
    for name, data in {
        "bitdraft/__init__.py": b"",
        "bitdraft/value.py": b"VALUE = 17\n",
        "uv.lock": b"lock",
        "pyproject.toml": b"project",
        "policy/numerical.toml": b"schema = 1",
    }.items():
        (checkout / name).write_bytes(data)
    expected = source_identity(checkout)
    frozen = freeze_source(checkout, tmp_path / "sources", expected, 0)
    (checkout / "bitdraft/value.py").write_text("VALUE = 99\n")
    assert source_identity(frozen) == expected != source_identity(checkout)
    result = subprocess.run(
        [sys.executable, "-B", "-c", "from bitdraft.value import VALUE; print(VALUE)"],
        cwd=frozen,
        env={**os.environ, "PYTHONPATH": str(frozen), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "17"
    with pytest.raises(ValueError, match="changed before"):
        freeze_source(checkout, tmp_path / "sources", expected, 0)
    (frozen / "bitdraft/value.py").chmod(0o644)
    (frozen / "bitdraft/value.py").write_text("VALUE = 0\n")
    (checkout / "bitdraft/value.py").write_text("VALUE = 17\n")
    with pytest.raises(ValueError, match="snapshot differs"):
        freeze_source(checkout, tmp_path / "sources", expected, 0)


def test_report_refuses_ambiguous_or_negative_attempt_cost(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.append({"kind": "started", "attempt": "one"})
    journal.append(
        {"kind": "terminal", "attempt": "one", "outcome": "complete", "wall_seconds": -1}
    )
    with pytest.raises(ValueError, match="terminal outcome or cost"):
        journal.report()
    other = Journal(tmp_path / "duplicate")
    other.append({"kind": "started", "attempt": "one"})
    for _ in range(2):
        other.append(
            {"kind": "terminal", "attempt": "one", "outcome": "complete", "wall_seconds": 1}
        )
    with pytest.raises(ValueError, match="ambiguous"):
        other.report()


def test_report_json_flag_positions_and_failure_exit(tmp_path: Path) -> None:
    journal = Journal(tmp_path)
    journal.append({"kind": "started", "attempt": "fixture"})
    journal.append(
        {"kind": "terminal", "attempt": "fixture", "outcome": "failed", "wall_seconds": 6.25}
    )
    outputs = []
    for arguments in (["--json", "report", str(tmp_path)], ["report", str(tmp_path), "--json"]):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "bitdraft", *arguments],
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 1
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
    assert '"cumulative_attempt_seconds": 6.25' in outputs[0]


def test_task_sampling_balances_tasks_and_retains_locality() -> None:
    from bitdraft.sampling import TaskSampler

    sampler = TaskSampler(
        (1, 100000, 2, 40),
        ("first", "first", "second", "third"),
        {"first": 1, "second": 3, "third": 1e-9},
        8101,
        8,
        (5, 6, 5, 3),
    )
    groups = [sampler.locate(cursor) for cursor in range(2000)]
    first = [row for row, _ in groups if row in (0, 1)]
    assert 0.17 < len(first) / len(groups) < 0.33
    assert 0.4 < first.count(0) / len(first) < 0.6
    for row, positions in groups:
        assert len(positions) == min(8, (5, 6, 5, 3)[row], (1, 100000, 2, 40)[row])
        assert list(positions) == sorted(set(positions))
        assert all(0 <= position < (1, 100000, 2, 40)[row] for position in positions)
    assert all(sampler.locate(cursor) == groups[cursor] for cursor in range(0, 2000, 97))
    assert TaskSampler((1, 100000), ("a", "a"), {"a": 1}, 1, 64).locate(5)[1] != ()
    with pytest.raises(ValueError, match="dimensions"):
        TaskSampler((1, 2), ("a", "a"), {"a": 1}, 1, 8, (1, 0))


def test_group_size_follows_context_memory_rule() -> None:
    from bitdraft.training import Grouping

    @dataclass(frozen=True)
    class Shape:
        hidden: int = 2560
        intermediate: int = 9216
        heads: int = 32
        layers: int = 6
        slots: int = 16
        taps: int = 8

    rule = Grouping()
    sizes = [rule.windows(Shape(), context) for context in (0, 1000, 4000, 13471, 10**7)]
    assert sizes[0] == rule.max_windows
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[-1] == 1
    assert Grouping(4, rule.activation_bytes).windows(Shape(), 0) == 4
    assert Grouping(32, 1).windows(Shape(), 0) == 1
    for invalid in ((0, 1, 1), (65, 1, 1), (8, 0, 1), (8, 2, 1)):
        with pytest.raises(ValueError):
            Grouping(*invalid)
    assert rule.windows(Shape(), 0, 16) == rule.max_windows
    assert rule.windows(Shape(), 0, 4) == 4 * rule.max_windows
    for context in (4000, 13471):
        assert rule.windows(Shape(), context, 4) // 4 == rule.windows(Shape(), context) > 1
    for slots in (0, 17):
        with pytest.raises(ValueError, match="block size"):
            rule.windows(Shape(), 0, slots)


def test_block_sizes_and_reach_weights() -> None:
    import random

    from bitdraft.training import Blocks, reach_weights

    assert (Blocks().fixed, Blocks({4: 1.0}).fixed, Blocks({3: 1.0, 9: 1.0}).fixed) == (16, 4, None)
    weighted = Blocks({3: 9.0, 16: 1.0})
    draws = [weighted.draw(random.Random(seed)) for seed in range(400)]
    assert draws == [weighted.draw(random.Random(seed)) for seed in range(400)]
    assert 300 < draws.count(3) < 400 and set(draws) == {3, 16}
    assert weighted.encode() == {"slots": {"3": 9.0, "16": 1.0}, "position_weights": "decay"}
    for slots in ({1: 1.0}, {17: 1.0}, {4: 0.0}, {}):
        with pytest.raises(ValueError):
            Blocks(slots)
    with pytest.raises(ValueError):
        Blocks({4: 1.0}, cast(Literal["decay", "reach"], "flat"))
    reach = reach_weights([120] * 14 + [0], [118, 60] + [0] * 13)
    assert reach[:4] == (1.0, 119 / 122, 61 / 122, 1 / 122) and reach[-1] == 1 / 122
    for windows, survivors in (([120] * 14, [0] * 14), ([1] * 15, [2] * 15)):
        with pytest.raises(ValueError):
            reach_weights(windows, survivors)


def test_streamed_assets_and_retention_preserve_recoverable_states(tmp_path: Path) -> None:
    from typing import BinaryIO

    from bitdraft.checkpoints.store import Store

    store = Store(tmp_path)

    def interrupted(output: BinaryIO) -> None:
        output.write(b"partial")
        raise ValueError("interrupted asset")

    with pytest.raises(ValueError, match="interrupted"):
        store.stream("layer.f16", interrupted, 32)
    assert not (tmp_path / "layer.f16").exists()
    assert list(tmp_path.glob(".pending-*")) == []
    states = [store.commit(bytes([index]), "recipe", index) for index in range(4)]
    retired = store.prune(2, (states[0].artifact.sha256,))
    assert set(retired) == {states[1].artifact.sha256, states[2].artifact.sha256}
    assert states[0].artifact.path.exists()
    assert store.latest("recipe") == states[3]
