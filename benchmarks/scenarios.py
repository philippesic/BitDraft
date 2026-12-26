from benchmarks.comparison import Comparison, task_scenario
from benchmarks.metrics import relative_speed, totals
from benchmarks.statistics import paired
from bitdraft.contracts import Record, number, record, string

PRIMARY = (
    "agentic-coding",
    "coding-requests",
    "chat-writing",
    "reasoning",
    "long-documents",
    "thinking-on",
    "sampled",
)


def scenario_report(
    rows: list[Record],
    spec: Comparison,
    cached: dict[str, Record],
    resident_gpu_mib: Record | None = None,
) -> Record:
    tasks = {string(task["id"]): task for task in spec.tasks}
    names = sorted({string(row["arm"]) for row in rows})
    normalized = [
        {
            **row,
            "scenario": task_scenario(tasks[string(row["task"])], spec.sampling.temperature > 0),
        }
        for row in rows
    ]
    sizes = {arm.name: arm.drafter.size if arm.drafter else 0 for arm in spec.arms}
    for name, value in cached.items():
        sizes[name] = int(number(record(value["drafter"])["bytes"])) if value["drafter"] else 0
    output: Record = {}
    for scenario in sorted({string(row["scenario"]) for row in normalized}):
        selected = [row for row in normalized if row["scenario"] == scenario]
        assigned = scenario == "agentic-coding" and all("completed" in row for row in selected)
        comparisons: Record = {}
        for name in names:
            for control in ("target", "baseline", "prior-leader"):
                if name == control or control not in names:
                    continue
                comparison = paired(
                    [{**row, "tokens": 1} for row in selected] if assigned else selected,
                    name,
                    control,
                )
                if name in cached or control in cached:
                    comparison = {
                        key: value for key, value in comparison.items() if "speed" not in key
                    } | {
                        "historical_speed_ratio": comparison["speed_ratio"],
                        "timing_scope": "separate executions; no paired timing interval",
                    }
                comparisons[name + "/" + control] = comparison
        output[scenario] = {
            "summary": relative_speed(
                {
                    name: {
                        **unit_totals([row for row in selected if row["arm"] == name]),
                        "drafter_bytes": sizes[name],
                        "resident_gpu_mib": (resident_gpu_mib or {}).get(name),
                        **(
                            {
                                "completed_tasks": sum(
                                    row["completed"] is True
                                    for row in selected
                                    if row["arm"] == name
                                )
                            }
                            if all("completed" in row for row in selected)
                            else {}
                        ),
                        "execution": "historical" if name in cached else "measured",
                    }
                    for name in names
                },
                "assigned_tasks_per_second" if assigned else "tokens_per_second",
            ),
            "comparisons": comparisons,
            "speed_measure": "assigned tasks per second, including failed tasks and tools"
            if assigned
            else "emitted tokens per second",
            "by_outcome": {
                outcome: {
                    name: unit_totals(members)
                    for name in names
                    if (
                        members := [
                            row
                            for row in selected
                            if row["arm"] == name and row.get("completed") is completed
                        ]
                    )
                }
                for outcome, completed in (("completed", True), ("failed", False))
            }
            if any("completed" in row for row in selected)
            else {},
            "timing_scope": "sampled throughput: same requests and seeds, potentially unequal token paths; not a quality or latency equivalence claim"
            if spec.sampling.temperature
            else "matched greedy output paths",
        }
    return output


def unit_totals(rows: list[Record]) -> Record:
    summary = totals(rows)
    if all("completed" in row for row in rows):
        summary["tasks"] = summary.pop("requests")
        summary["assigned_tasks_per_second"] = len(rows) / number(summary["wall_seconds"])
        summary["seconds_per_assigned_task"] = number(summary["wall_seconds"]) / len(rows)
        summary["raw_wall_seconds"] = sum(
            number(row.get("raw_wall_seconds", row["wall_seconds"])) for row in rows
        )
        for field in (
            "derived_rounds",
            "accepted_per_round",
            "emitted_per_round",
            "proposed_per_round",
            "cap_hits",
            "eos_stops",
        ):
            summary.pop(field)
    return summary


def faster_verdict(scenarios: Record, candidate: str, confirmed: bool = False) -> Record:
    decisions: Record = {}
    for scenario in PRIMARY:
        if scenario not in scenarios:
            decisions[scenario] = "missing"
            continue
        values = record(scenarios[scenario])
        comparisons = record(values["comparisons"])
        summaries = record(values["summary"])
        passed = True
        available = True
        for control in ("target", "baseline"):
            passed &= record(summaries.get(control, {})).get("correct") is True
            comparison = record(comparisons.get(candidate + "/" + control, {}))
            bounds = record(comparison.get("speed_ratio_95_interval", {}))
            if "lower" not in bounds:
                available = False
                continue
            lower = number(bounds["lower"])
            passed &= lower > 1 if control == "target" else lower >= 1
        summary = record(summaries.get(candidate, {}))
        passed &= summary.get("correct") is True
        if scenario == "agentic-coding":
            baseline_summary = record(summaries.get("baseline", {}))
            if "completed_tasks" not in summary or "completed_tasks" not in baseline_summary:
                available = False
            else:
                passed &= number(summary["completed_tasks"]) >= number(
                    baseline_summary["completed_tasks"]
                )
        decisions[scenario] = "insufficient" if not available else "pass" if passed else "fail"
    eligible = all(value == "pass" for value in decisions.values())
    return {
        "verdict": "faster"
        if eligible and confirmed
        else "confirmation-required"
        if eligible
        else "not-established",
        "scenarios": decisions,
        "deciding_scenario": "agentic-coding",
        "confirmation": "passed" if confirmed else "fresh protected data not yet evaluated",
    }


def speed_direction(comparison: Record) -> bool | None:
    ratio = comparison.get("speed_ratio", comparison.get("historical_speed_ratio"))
    return number(ratio) < 1 if ratio is not None else None


def level2_decision(slices: Record, main_panel: Record, candidate: str) -> Record:
    reasons: list[str] = [
        name + ": missing Level 2 scenario" for name in PRIMARY if name not in slices
    ]
    controls = ["baseline"]
    prior = candidate + "/prior-leader"
    if prior in main_panel or any(
        prior in record(record(value)["comparisons"]) for value in slices.values()
    ):
        controls.append("prior-leader")
    directions = {
        control: speed_direction(record(main_panel.get(candidate + "/" + control, {})))
        for control in controls
    }
    for control, direction in directions.items():
        if direction is None:
            reasons.append("missing broader-request comparison against " + control)
    timing_unresolved: list[str] = []
    for scenario, value in slices.items():
        summaries = record(record(value).get("summary", {}))
        if record(summaries.get("target", {})).get("correct") is not True:
            reasons.append(scenario + ": invalid or unavailable target output")
        candidate_summary = record(summaries.get(candidate, {}))
        if candidate_summary.get("correct") is not True:
            reasons.append(scenario + ": invalid or unavailable candidate output")
        comparisons = record(record(value)["comparisons"])
        for control in controls:
            other = record(summaries.get(control, {}))
            if other.get("correct") is not True:
                reasons.append(scenario + ": invalid or unavailable output for " + control)
            if scenario == "agentic-coding":
                if "completed_tasks" not in candidate_summary or "completed_tasks" not in other:
                    reasons.append(
                        scenario + ": completion comparison unavailable against " + control
                    )
                elif number(candidate_summary["completed_tasks"]) < number(
                    other["completed_tasks"]
                ):
                    reasons.append(scenario + ": fewer completed tasks than " + control)
            key = candidate + "/" + control
            comparison = record(comparisons.get(key, {}))
            bounds = record(comparison.get("speed_ratio_95_interval", {}))
            acceptance = record(comparison.get("acceptance_difference_95_interval", {}))
            if "upper" not in bounds and "upper" in acceptance and number(acceptance["upper"]) < 0:
                reasons.append(
                    scenario + ": acceptance below saved " + control + " beyond interval"
                )
            if "upper" in bounds and number(bounds["upper"]) < 1:
                reasons.append(scenario + ": slower than " + control + " beyond interval")
            direction = speed_direction(comparison)
            if comparison and "upper" not in bounds:
                timing_unresolved.append(
                    scenario + ": no paired timing interval against " + control
                )
            if direction is None:
                reasons.append(scenario + ": missing comparison against " + control)
            elif directions[control] is not None and direction != directions[control]:
                reasons.append(
                    scenario + ": direction disagrees with main panel against " + control
                )
    return {
        "level3_required": bool(reasons),
        "reasons": reasons,
        "timing_unresolved": timing_unresolved,
        "scope": "absence of an escalation trigger is not a speed qualification",
    }
