import json
import random
from pathlib import Path

import pytest

from benchmarks.comparison import Comparison
from benchmarks.gate_verdict import RULES, gate_verdict, judge
from benchmarks.native import file_reference
from bitdraft.contracts import Record, record, sequence, string
from bitdraft.records import read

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
    return gate({"general": {"candidate": speed, "baseline": 1.0, "control": 1.0}})


def split(row: Record) -> str:
    name = string(row["scenario"])
    return string(row["task"])[:2] + name if name == "general" else name


def inputs(
    tmp: Path, data: list[Record], drift: list[Record] | None, roster: list[Record] | None = None
) -> Record:
    tasks: dict[str, dict[str, Record]] = {}
    for row in roster if roster is not None else data:
        tasks.setdefault(split(row), {})[string(row["task"])] = {
            "id": row["task"],
            "scenario": row["scenario"],
            "group": row["group"],
            "category": row["category"],
            "role": "confirmation",
            "output_cap": 256,
            "messages": [{"role": "user", "content": "question"}],
        }
    workloads = {
        name: write(tmp / f"workload-{name}.json", {"schema": 1, "tasks": list(items.values())})
        for name, items in tasks.items()
    }
    manifest = write(
        tmp / "manifest.json", {"definition": file_reference(DEFINITION), "workloads": workloads}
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
        for arm in reversed(names) if name == "b-general" else names:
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
                "rows": targets + selected,
            },
        )
        return {"comparison": comparison, "result": result}

    return {
        "schema": "gate-verdict-v3",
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
    return gate_verdict(tmp / "spec.json", tmp / "out")


def drift_rows(ratio: float) -> list[Record]:
    return rows("general", {"baseline": ratio, "baseline-again": 1.0}, prefix="a-") + rows(
        "general", {"baseline": ratio, "baseline-again": 1.0}, prefix="b-"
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
    result = verdict(tmp_path, partial, BOTH, drift_rows(1.0), roster=data)
    stock = record(record(result["verdicts"])["stock"])
    assert result["passed"] is False
    assert any("incomplete general" in failure for failure in failures(stock))
    one = [row for row in data if not (row["arm"] == "control" and row["task"] == "tool-calls-3")]
    result = verdict(tmp_path, one, BOTH, drift_rows(1.0), roster=data)
    control = record(record(result["verdicts"])["control"])
    assert control["passed"] is False
    assert any("incomplete tool-calls" in failure for failure in failures(control))


def test_sampled_rows_need_all_three_frozen_seeds(tmp_path: Path) -> None:
    data = panel()
    two = [row for row in data if row["seed"] != 9203]
    result = verdict(tmp_path, two, BOTH, drift_rows(1.0), roster=data)
    assert result["passed"] is False
    stock = record(record(result["verdicts"])["stock"])
    assert any("wrong seeds" in failure for failure in failures(stock))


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
    held = [row for row in data if row["task"] != "held-out-convention-0"]
    result = verdict(tmp_path, held, BOTH, drift_rows(1.0), roster=data)
    assert result["passed"] is True
    assert record(result["transfer_evidence"])["complete"] is False


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("legacy", "gate-verdict-v3"),
        ("stock-as-control", "distinct speculative"),
        ("candidate-as-control", "distinct speculative"),
        ("same-drift", "distinct speculative"),
        ("invalid-drift", "invalid gate output"),
        ("wrong-protocol", "comparison protocol"),
        ("fallback", "fallback-only"),
        ("incorrect-target", "invalid gate output"),
        ("no-target", "incomplete general"),
        ("matched-repeat", "wrong seeds or repetitions"),
        ("same-model", "distinct drafter files"),
        ("wrong-model", "serving policy"),
        ("unqualified", "artifact"),
        ("same-order", "both arm orders"),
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
        spec["schema"] = "gate-verdict-v2"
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
    if fault in {"no-target", "matched-repeat"}:
        response = gate_verdict(path, tmp_path / "out")
        assert not response["passed"]
        assert any(
            message in error for error in failures(record(record(response["verdicts"])["stock"]))
        )
    else:
        with pytest.raises(ValueError, match=message):
            gate_verdict(path, tmp_path / "out")
