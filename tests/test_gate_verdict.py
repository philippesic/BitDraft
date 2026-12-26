import hashlib
import json
import random
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from benchmarks import gate_roster, runner
from benchmarks.comparison import Arm, Comparison
from benchmarks.gate_verdict import RULES, gate_verdict, judge
from benchmarks.measurement_evidence import cell_name, launch, measurement, verify_panel
from benchmarks.metrics import native_counts, server_seconds
from benchmarks.native import file_reference
from benchmarks.runtime_policy import payload
from benchmarks.serving import server_arguments
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, record, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import identity, read, reference

GUARDRAILS = ["thinking-on", "sampled", "long-input", "agentic-replay", "tool-calls"]
REPORTED = ["held-out-convention"]


def rows(
    scenario: str,
    speeds: dict[str, float],
    tasks: int = 40,
    seeds: tuple[int, ...] = (8101,),
    prefix: str = "",
) -> list[Record]:
    generator = random.Random(scenario + prefix)
    result: list[Record] = []
    for index in range(tasks):
        base = generator.uniform(0.5, 2.0)
        for seed in seeds:
            for arm, speed in speeds.items():
                noise = generator.uniform(0.995, 1.005)
                result.append(
                    {
                        "arm": arm,
                        "scenario": scenario,
                        "task": f"{prefix}{scenario}-{index}",
                        "group": f"{prefix}{scenario}-{index}",
                        "category": "c" + str(index % 2),
                        "rep": 0,
                        "order_group": 0,
                        "seed": seed,
                        "tokens": 200,
                        "wall_seconds": base / (speed * noise),
                        "correct": True,
                        "native": {"accepted": 60, "proposed": 100},
                    }
                )
    return result


def failures(verdict: Record) -> list[str]:
    return [string(value) for value in sequence(verdict["failures"])]


def gate(speeds: dict[str, dict[str, float]]) -> list[Record]:
    result = rows("general", speeds["general"], prefix="a-") + rows(
        "general", speeds["general"], prefix="b-"
    )
    for name in [*GUARDRAILS, *REPORTED]:
        seeds = (9201, 9202, 9203) if name == "sampled" else (8101,)
        result += rows(name, speeds.get(name, speeds["general"]), seeds=seeds)
    return result


def test_clear_win_passes_against_stock_and_control() -> None:
    data = gate({"general": {"candidate": 1.05, "baseline": 1.0, "control": 1.0}})
    stock = judge(data, "candidate", "baseline", RULES["stock"], GUARDRAILS, REPORTED)
    control = judge(data, "candidate", "control", RULES["control"], GUARDRAILS, REPORTED)
    assert stock["passed"] is True and control["passed"] is True
    assert stock["reported_only"] == REPORTED
    general = record(record(stock["scenarios"])["general"])
    assert general["groups"] == 80


def test_reported_convention_cannot_fail_the_gate() -> None:
    data = gate(
        {
            "general": {"candidate": 1.05, "baseline": 1.0},
            "held-out-convention": {"candidate": 0.7, "baseline": 1.0},
        }
    )
    assert judge(data, "candidate", "baseline", RULES["stock"], GUARDRAILS, REPORTED)["passed"]


def test_tie_fails_the_strict_primary_but_passes_the_control_margin() -> None:
    data = gate({"general": {"candidate": 0.99, "baseline": 1.0}})
    stock = judge(data, "candidate", "baseline", RULES["stock"], GUARDRAILS, REPORTED)
    control = judge(data, "candidate", "baseline", RULES["control"], GUARDRAILS, REPORTED)
    assert stock["passed"] is False
    assert any("primary" in failure for failure in failures(stock))
    assert control["passed"] is True


def test_guardrail_floor_and_parity_count() -> None:
    low = {"candidate": 0.9, "baseline": 1.0}
    data = gate({"general": {"candidate": 1.05, "baseline": 1.0}, "long-input": low})
    verdict = judge(data, "candidate", "baseline", RULES["stock"], GUARDRAILS, REPORTED)
    assert any("long-input" in failure for failure in failures(verdict))
    slight = {"candidate": 0.985, "baseline": 1.0}
    data = gate(
        {
            "general": {"candidate": 1.05, "baseline": 1.0},
            "thinking-on": slight,
            "sampled": slight,
            "long-input": slight,
        }
    )
    verdict = judge(data, "candidate", "baseline", RULES["stock"], GUARDRAILS, REPORTED)
    assert any("below parity" in failure for failure in failures(verdict))


def test_missing_scenario_and_invalid_output_fail() -> None:
    data = [
        row
        for row in gate({"general": {"candidate": 1.05, "baseline": 1.0}})
        if row["scenario"] != "agentic-replay"
    ]
    verdict = judge(data, "candidate", "baseline", RULES["stock"], GUARDRAILS, REPORTED)
    assert "missing scenario agentic-replay" in failures(verdict)
    data = gate({"general": {"candidate": 1.05, "baseline": 1.0}})
    data[0]["correct"] = False
    verdict = judge(data, "candidate", "baseline", RULES["stock"], GUARDRAILS, REPORTED)
    assert verdict["passed"] is False


DEFINITION = Path(__file__).resolve().parents[1] / "benchmarks/definitions/release-gate-v1.json"


def write(path: Path, value: object) -> dict[str, object]:
    path.write_text(json.dumps(value))
    return dict(file_reference(path))


def panel(speed: float = 1.05) -> list[Record]:
    return [
        row
        for row in gate({"general": {"candidate": speed, "baseline": 1.0, "control": 1.0}})
        if int(string(row["task"]).split("-")[-1]) < 6
    ]


def split(row: Record) -> str:
    name = string(row["scenario"])
    return string(row["task"])[:2] + name if name == "general" else name


def workload_tasks(data: list[Record]) -> dict[str, dict[str, Record]]:
    tasks: dict[str, dict[str, Record]] = {}
    for row in data:
        tasks.setdefault(split(row), {})[string(row["task"])] = {
            "id": row["task"],
            "scenario": row["scenario"],
            "group": row["group"],
            "category": row["category"],
            "role": "confirmation",
            "output_cap": 256,
            "messages": [{"role": "user", "content": "question"}],
        }
    return tasks


def tiny_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    hashes: dict[str, str] = {}
    for name, items in workload_tasks(panel()).items():
        workload: Record = {"schema": 1, "tasks": list(items.values())}
        hashes[name] = hashlib.sha256(json.dumps(workload).encode()).hexdigest()
    monkeypatch.setattr(gate_roster, "WORKLOADS", hashes)
    monkeypatch.setattr(gate_roster, "STOCK", hashlib.sha256(b'"baseline"').hexdigest())


def fixture_verdict(specification: Path, output: Path) -> Record:
    with pytest.MonkeyPatch.context() as monkeypatch:
        tiny_gate(monkeypatch)
        return gate_verdict(specification, output)


def measured(folder: Path, spec: Comparison, values: list[Record]) -> Record:
    shutil.copyfile(spec.workload.path, folder / "workload.json")
    rows: list[Record] = []
    launches: list[Record] = []
    sampling = spec.sampling
    for seed in sampling.seeds:
        for arm in spec.arms:
            cell = folder / cell_name(spec, 0, 0, seed, arm)
            cell.mkdir(exist_ok=True)
            write(
                cell / "command.json",
                {
                    "argv": server_arguments(spec, arm, 9000),
                    "target": reference(spec.target),
                    "binary": reference(spec.binary),
                    "drafter": reference(arm.drafter) if arm.drafter else None,
                    "decode_consistent": "32",
                },
            )
            position = len(launches)
            launches.append(launch(spec, arm, cell, 9000))
            start = len(rows)
            for index, task in enumerate(spec.tasks, spec.warmups):
                row = next(
                    (
                        v
                        for v in values
                        if v["seed"] == seed and v["task"] == task["id"] and v["arm"] == arm.name
                    ),
                    None,
                )
                if row is None:
                    continue
                query = payload(
                    [index],
                    integer(task["output_cap"]),
                    sampling.temperature,
                    sampling.top_p,
                    sampling.top_k,
                    sampling.min_p,
                    seed,
                )
                response: Record = {
                    "tokens": [1] * 200,
                    "content": "text",
                    "stop_type": "eos",
                    "truncated": False,
                    "stopping_word": "",
                    "tokens_predicted": 200,
                    "tokens_evaluated": 1,
                    "timings": {
                        "predicted_n": 200,
                        "prompt_ms": 5,
                        "predicted_ms": 10,
                        **({"draft_n": 100, "draft_n_accepted": 60} if arm.drafter else {}),
                    },
                    "generation_settings": {
                        **query,
                        "ignore_eos": False,
                        "grammar": "",
                        "repeat_penalty": 1,
                        "frequency_penalty": 0,
                        "presence_penalty": 0,
                        "dynatemp_range": 0,
                        "speculative.types": "draft-dflash" if arm.drafter else "none",
                    },
                }
                write(cell / f"{index}-request.json", query)
                write(cell / f"{index}-response.json", response)
                rows.append(
                    {
                        **row,
                        **measurement(position, index, query, response),
                        "input_tokens": 1,
                        "length_band": 0,
                        "stop_type": "eos",
                        "cap_hit": False,
                        "native": native_counts(response, bool(arm.drafter)),
                        **server_seconds([response]),
                    }
                )
            write(cell / "measurements.json", {"rows_sha256": identity(rows[start:])})
    return {
        "rows": rows,
        "launches": launches,
        "workload_sha256": spec.workload.sha256,
        "gpu_sha256": file_reference(folder / "gpu.txt")["sha256"],
        "specification_sha256": file_reference(folder / "specification.json")["sha256"],
    }


def inputs(
    tmp: Path,
    data: list[Record],
    drift: list[Record] | None,
    roster: list[Record] | None = None,
    reverse: bool = True,
) -> Record:
    tasks = workload_tasks(roster if roster is not None else data)
    workloads = {
        name: write(tmp / f"workload-{name}.json", {"schema": 1, "tasks": list(items.values())})
        for name, items in tasks.items()
    }
    manifest = write(
        tmp / "manifest.json",
        {
            "schema": "release-gate-prepared-v2",
            "definition": file_reference(DEFINITION),
            "workloads": workloads,
        },
    )
    binary = write(tmp / "llama-server", "server")
    lib = write(tmp / "lib.so", "library")
    source = write(tmp / "build.json", {"artifacts": [binary, lib]})
    target = write(tmp / "target", "target")
    qualification = write(
        tmp / "qualification.json",
        {
            "status": "passed",
            "eos_stopped": True,
            "target_sha256": target["sha256"],
            "runtime_source_sha256": source["sha256"],
            "functions_tested": ["sample-and-match", "rejection"],
        },
    )

    def run(name: str, values: list[Record], is_drift: bool = False) -> Record:
        folder = tmp / (("drift-" if is_drift else "") + name)
        folder.mkdir(exist_ok=True)
        (folder / "gpu.txt").write_text("gpu")
        names = ["baseline", "baseline-again"] if is_drift else ARMS
        arms: list[Record] = [{"name": "target", "drafter": None}]
        for arm in reversed(names) if name == "b-general" and (is_drift or reverse) else names:
            arms.append({"name": arm, "drafter": write(tmp / arm, arm.removesuffix("-again"))})
        spec: Record = {
            "schema": "native-comparison-v1",
            "binary": binary,
            "source": source,
            "libraries": [lib],
            "target": target,
            "arms": arms,
            "workload": workloads[name],
            "context": 32768,
            "repeats": 1,
            "warmups": 1,
            "depth": 3,
            "role": "confirmation",
            "tier": "gate",
        }
        if name == "sampled":
            spec["sampling"] = {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 0,
                "min_p": 0.0,
                "seeds": [9201, 9202, 9203],
                "qualification": qualification,
            }
        path = folder / "specification.json"
        comparison = write(path, spec)
        selected = [row for row in values if split(row) == name]
        targets = [
            {**row, "arm": "target", "native": {"accepted": 0, "proposed": 0}}
            for row in selected
            if row["arm"] == "baseline"
        ]
        result = write(
            folder / "result.json",
            {
                **Comparison.load(path).result_metadata(),
                "status": "complete",
                "code_sha256": "f" * 64,
                "historical_references": {},
                **measured(folder, Comparison.load(path), targets + selected),
            },
        )
        return {"comparison": comparison, "result": result}

    return {
        "schema": "gate-verdict-v4",
        "definition": file_reference(DEFINITION),
        "manifest": manifest,
        "results": [run(name, data) for name in sorted({split(row) for row in data})],
        "candidate": "candidate",
        "comparators": BOTH,
        "drift": None
        if drift is None
        else {
            "results": [run(name, drift, True) for name in ("a-general", "b-general")],
            "first": "baseline",
            "second": "baseline-again",
        },
    }


def verdict(
    tmp: Path,
    data: list[Record],
    comparators: dict[str, str],
    drift: list[Record] | None,
    roster: list[Record] | None = None,
) -> Record:
    spec = inputs(tmp, data, drift, roster) | {"comparators": comparators}
    (tmp / "spec.json").write_text(json.dumps(spec))
    return fixture_verdict(tmp / "spec.json", tmp / "out")


def drift_rows(ratio: float) -> list[Record]:
    return rows("general", {"baseline": ratio, "baseline-again": 1.0}, tasks=6, prefix="a-") + rows(
        "general", {"baseline": 1.0, "baseline-again": ratio}, tasks=6, prefix="b-"
    )


ARMS = ["candidate", "baseline", "control"]
BOTH = {"stock": "baseline", "control": "control"}


def test_complete_evidence_with_both_comparators_and_drift_passes(tmp_path: Path) -> None:
    data = panel()
    result = verdict(tmp_path, data, BOTH, drift_rows(1.0))
    assert result["passed"] is True, result["missing_for_release"]
    assert record(result["transfer_evidence"])["complete"] is True


def test_a_missing_comparator_or_drift_run_blocks_the_release(tmp_path: Path) -> None:
    data = panel()
    stock_only = verdict(tmp_path, data, {"stock": "baseline"}, drift_rows(1.0))
    assert stock_only["passed"] is False
    assert "control comparator" in sequence(stock_only["missing_for_release"])
    no_drift = verdict(tmp_path, data, BOTH, None)
    assert no_drift["passed"] is False
    assert "reversed-order drift run" in sequence(no_drift["missing_for_release"])


def test_an_omitted_general_file_or_task_fails_the_verdict(tmp_path: Path) -> None:
    data = panel()
    partial = [row for row in data if not string(row["task"]).startswith("b-general")]
    with pytest.raises(ValueError, match="both arm orders"):
        verdict(tmp_path, partial, BOTH, drift_rows(1.0), roster=data)
    one = [row for row in data if not (row["arm"] == "control" and row["task"] == "tool-calls-3")]
    with pytest.raises(ValueError, match="incomplete gate execution"):
        verdict(tmp_path, one, BOTH, drift_rows(1.0), roster=data)


def test_sampled_rows_need_all_three_frozen_seeds(tmp_path: Path) -> None:
    data = panel()
    two = [row for row in data if row["seed"] != 9203]
    with pytest.raises(ValueError, match="incomplete gate execution"):
        verdict(tmp_path, two, BOTH, drift_rows(1.0), roster=data)


def test_drift_is_two_sided(tmp_path: Path) -> None:
    data = panel(1.012)
    result = verdict(tmp_path, data, BOTH, drift_rows(1.03))
    stock = record(record(result["verdicts"])["stock"])
    assert stock["claimable_lead"] is False
    assert result["passed"] is False
    assert "a general lead above the measured session drift" in sequence(
        result["missing_for_release"]
    )


def test_incomplete_transfer_evidence_is_reported_not_failed(tmp_path: Path) -> None:
    data = panel()
    held = [row for row in data if row["scenario"] != "held-out-convention"]
    result = verdict(tmp_path, held, BOTH, drift_rows(1.0), roster=data)
    assert result["passed"] is True
    assert record(result["transfer_evidence"])["complete"] is False


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("legacy", "gate-verdict-v4"),
        ("stock-as-control", "distinct speculative"),
        ("candidate-as-control", "distinct speculative"),
        ("same-drift", "distinct speculative"),
        ("invalid-drift", "invalid gate output"),
        ("wrong-protocol", "comparison protocol"),
        ("fallback", "fallback-only"),
        ("incorrect-target", "invalid gate output"),
        ("no-target", "incomplete gate execution"),
        ("matched-repeat", "incomplete gate execution"),
        ("same-model", "distinct drafter files"),
        ("wrong-model", "input identity"),
        ("unqualified", "artifact"),
        ("same-order", "input identity"),
        ("wrong-hash", "artifact"),
    ],
)
def test_invalid_release_receipts(tmp_path: Path, fault: str, message: str) -> None:
    spec = inputs(tmp_path, panel(), drift_rows(1.0))
    drift = record(spec["drift"])
    source = drift if fault in {"invalid-drift", "same-order"} else spec
    pair = record(sequence(source["results"])[1 if fault == "same-order" else 0])
    result = Path(string(record(pair["result"])["path"]))
    data = read(result)
    values = [record(row) for row in sequence(data["rows"])]
    if fault == "legacy":
        spec["schema"] = "gate-verdict-v3"
    elif fault.endswith("-as-control"):
        spec["comparators"] = BOTH | {
            "control": "candidate" if fault.startswith("candidate") else "baseline"
        }
    elif fault == "same-drift":
        drift["second"] = drift["first"]
    elif fault == "invalid-drift":
        next(row for row in values if row["arm"] == "baseline")["correct"] = False
    elif fault == "wrong-protocol":
        data.update(status="failed", role="dev", tier="pilot", diagnostic=True, protocol={})
    elif fault == "fallback":
        for row in values:
            if row["arm"] == "candidate":
                row["native"] = {"proposed": 0, "accepted": 0}
    elif fault == "incorrect-target":
        values[0]["correct"] = False
    elif fault == "no-target":
        data["rows"] = [row for row in values if row["arm"] != "target"]
    elif fault == "matched-repeat":
        data["rows"] = values + [
            {**row, "rep": 1} for row in values if row["task"] == values[0]["task"]
        ]
    elif fault in {"same-model", "wrong-model", "same-order"}:
        path = result.with_name("specification.json")
        comparison = read(path)
        arms = [record(arm) for arm in sequence(comparison["arms"])]
        if fault == "same-order":
            comparison["arms"] = [arms[0], arms[2], arms[1]]
        elif fault == "same-model":
            arms[1]["drafter"] = arms[2]["drafter"]
        else:
            arms[1]["drafter"] = write(tmp_path / "other", "different")
        pair["comparison"] = write(path, comparison)
    elif fault == "unqualified":
        write(tmp_path / "qualification.json", {"status": "failed"})
    pair["result"] = write(result, data)
    if fault == "wrong-hash":
        result.write_text("{}")
    path = tmp_path / "spec.json"
    write(path, spec)
    with pytest.raises(ValueError, match=message):
        fixture_verdict(path, tmp_path / "out")


def test_swapping_every_drafter_specification_cannot_relabel_results(tmp_path: Path) -> None:
    spec = inputs(tmp_path, panel(), drift_rows(1.0))
    for value in sequence(spec["results"]):
        pair = record(value)
        path = Path(string(record(pair["comparison"])["path"]))
        comparison = read(path)
        arms = {string(record(a)["name"]): record(a) for a in sequence(comparison["arms"])}
        candidate, control = arms["candidate"], arms["control"]
        candidate["drafter"], control["drafter"] = control["drafter"], candidate["drafter"]
        pair["comparison"] = write(path, comparison)
    write(tmp_path / "spec.json", spec)
    with pytest.raises(ValueError, match="input identity"):
        fixture_verdict(tmp_path / "spec.json", tmp_path / "out")


def test_shortened_matching_workload_and_results_cannot_pass(tmp_path: Path) -> None:
    shortened = [r for r in panel() if r["task"] != "tool-calls-0"]
    with pytest.raises(ValueError, match="frozen balanced gate roster"):
        verdict(tmp_path, shortened, BOTH, drift_rows(1.0))


def test_primary_must_reverse_even_with_valid_drift(tmp_path: Path) -> None:
    spec = inputs(tmp_path, panel(), drift_rows(1.0), reverse=False)
    write(tmp_path / "spec.json", spec)
    with pytest.raises(ValueError, match="both arm orders"):
        fixture_verdict(tmp_path / "spec.json", tmp_path / "out")


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("command", "native launch"),
        ("order", "gate measurement differs"),
        ("timing", "saved session measurements"),
        ("response", "invalid native gate response"),
        ("mismatch", "greedy output differs"),
        ("request", "gate request differs"),
        ("server-time", "gate measurement differs"),
        ("hash", "gate measurement differs"),
    ],
)
def test_measurements_resolve_to_raw_evidence(tmp_path: Path, fault: str, reason: str) -> None:
    spec = inputs(tmp_path, panel(), drift_rows(1.0))
    pair = record(sequence(spec["results"])[0])
    path = Path(string(record(pair["result"])["path"]))
    data = read(path)
    rows = sequence(data["rows"])
    cell = path.parent / "0-0-candidate"
    response = cell / "1-response.json"
    if fault == "command":
        write(cell / "command.json", read(cell / "command.json") | {"drafter": None})
    elif fault == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "timing":
        record(rows[0])["wall_seconds"] = 0.2
    elif fault == "response":
        write(response, read(response) | {"stop_type": "limit"})
    elif fault == "mismatch":
        write(response, read(response) | {"content": "wrong output"})
    elif fault == "request":
        query = cell / "1-request.json"
        write(query, read(query) | {"seed": 99})
    elif fault == "server-time":
        record(rows[0])["server_prediction_seconds"] = 42.0
    else:
        record(rows[0])["response_sha256"] = "a" * 64
    pair["result"] = write(path, data)
    write(tmp_path / "spec.json", spec)
    with pytest.raises(ValueError, match=reason):
        fixture_verdict(tmp_path / "spec.json", tmp_path / "out")


def test_position_drift_does_not_cancel_when_names_reverse(tmp_path: Path) -> None:
    drift = drift_rows(1.0)
    for row in drift:
        early = (split(row) == "a-general") == (row["arm"] == "baseline")
        row["wall_seconds"] = 1.0 if early else 1.025
    result = verdict(tmp_path, panel(1.015), BOTH, drift)
    assert result["passed"] is False
    assert record(result["drift"])["speed_ratio"] == pytest.approx(1.025)
    assert record(result["drift"])["margin"] == pytest.approx(0.025)


def test_runner_produces_verifiable_ordered_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = inputs(tmp_path, panel(), None)
    pair = record(sequence(fixture["results"])[0])
    path = Path(string(record(pair["comparison"])["path"]))
    raw = read(path)
    write(path, raw | {"paired_control": "missing"})
    with pytest.raises(ValueError, match="paired_control"):
        Comparison.load(path)
    write(path, raw | {"paired_control": "control"})
    spec = Comparison.load(path)
    calls: list[str] = []

    @contextmanager
    def simulated_session(
        comparison: Comparison, arm: Arm, cell: Store, managed: bool
    ) -> Iterator[int]:
        assert not managed
        calls.append(arm.name)
        shutil.copyfile(path.parent / cell.root.name / "command.json", cell.root / "command.json")
        (cell.root / "resident-memory.txt").write_text("100")
        (cell.root / "server.log").write_text(
            "".join(
                f"#calls(b,g,a) = {i} 0 0, #gen drafts = 1, #acc drafts = 1, #gen tokens = {100 * i}, #acc tokens = {60 * i}\n"
                for i in range(1, 1 + comparison.warmups + len(comparison.tasks))
            )
        )
        yield 9000

    def reply(port: int, route: str, query: Record) -> Record:
        assert route == "completion"
        index = integer(sequence(query["prompt"])[0])
        return read(path.parent / f"0-0-{calls[-1]}" / f"{index}-response.json")

    def tokens(port: int, task: Record, cap: int, context: int) -> list[object]:
        return [spec.tasks.index(task) + 1]

    monkeypatch.setattr(runner, "session", simulated_session)
    monkeypatch.setattr(runner, "request", reply)
    monkeypatch.setattr(runner, "prompt_tokens", tokens)
    monkeypatch.setattr(runner, "cuda_identity", lambda: "simulated")

    def simulated_identity(root: Path) -> str:
        return "f" * 64

    def simulated_snapshot(root: Path, destination: Path, expected: str, reserve: int) -> Path:
        return destination

    monkeypatch.setattr(runner, "source_identity", simulated_identity)
    monkeypatch.setattr(runner, "freeze_source", simulated_snapshot)
    output = tmp_path / "run"
    data = runner.compare_leased(path, output, spec)
    assert calls == ["target", "candidate", "baseline", "control"]
    assert set(record(data["paired_against_baseline"])) == {"baseline", "candidate"}
    assert data["paired_control"] == "control"
    measured_rows = [record(row) for row in sequence(data["rows"])]
    verify_panel(spec, output, Artifact.capture(path), read(output / "result.json"), measured_rows)


def test_balanced_general_keeps_each_prompt_once_and_splits_each_category_evenly() -> None:
    tasks: list[Record] = [
        {"category": category, "id": 80 * category + index}
        for category in range(11)
        for index in range(80)
    ]
    ordered = gate_roster.balanced_general(tasks)
    assert ordered[:440] == tasks[::2]
    assert ordered[440:] == tasks[1::2]
    for split_tasks in (ordered[:440], ordered[440:]):
        assert all(
            sum(task["category"] == category for task in split_tasks) == 40
            for category in range(11)
        )
