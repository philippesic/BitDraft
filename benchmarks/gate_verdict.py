from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks import gate_roster
from benchmarks.comparison import Comparison, task_scenario
from benchmarks.measurement_evidence import verify_panel
from benchmarks.statistics import paired
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, number, record, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import artifact, canonical, read, reference

PRIMARY = "general"
FIELDS = {"schema", "definition", "manifest", "results", "candidate", "comparators", "drift"}
SEEDS = {"sampled": frozenset({9201, 9202, 9203})}
GREEDY = frozenset({8101})


@dataclass(frozen=True)
class Rule:
    primary_floor: float
    primary_strict: bool
    guardrail_floor: float
    below_parity_limit: int | None


RULES = {
    "stock": Rule(1.00, True, 0.97, 2),
    "control": Rule(0.97, False, 0.95, None),
}


def scenarios(definition: Record) -> tuple[list[str], list[str]]:
    guardrails: list[str] = []
    reported: list[str] = []
    for value in sequence(definition["scenarios"]):
        scenario = record(value)
        name, role = string(scenario["name"]), string(scenario["role"])
        if name == PRIMARY:
            if role != "primary":
                raise ValueError("the general scenario must be the primary outcome")
        elif role == "guardrail":
            guardrails.append(name)
        else:
            reported.append(name)
    return guardrails, reported


def roster(manifest: Record, definition: Record, root: Path) -> dict[str, frozenset[str]]:
    gate_roster.require_roster(manifest, definition)
    if string(record(manifest["definition"])["sha256"]) != string(definition["sha256"]):
        raise ValueError("the workload manifest belongs to a different gate definition")
    expected: dict[str, set[str]] = {}
    for value in record(manifest["workloads"]).values():
        ref = artifact(value, root)
        ref.verify()
        for task in sequence(read(ref.path, 1024 * 1024 * 1024)["tasks"]):
            item = record(task)
            ids = expected.setdefault(string(item["scenario"]), set())
            task_id = string(item["id"])
            if task_id in ids:
                raise ValueError("duplicate gate task in manifest")
            ids.add(task_id)
    return {name: frozenset(ids) for name, ids in expected.items()}


def coverage(
    rows: list[Record], arms: list[str], expected: dict[str, frozenset[str]]
) -> dict[str, list[str]]:
    seen: dict[tuple[str, str], dict[str, Counter[tuple[int, int]]]] = {}
    for row in rows:
        key = (string(row["scenario"]), string(row["arm"]))
        counts = seen.setdefault(key, {}).setdefault(string(row["task"]), Counter())
        counts[integer(row["seed"]), integer(row["rep"])] += 1
    problems: dict[str, list[str]] = {}
    for scenario, ids in expected.items():
        seeds = Counter((seed, 0) for seed in SEEDS.get(scenario, GREEDY))
        for arm in arms:
            found = seen.get((scenario, arm), {})
            missing = len(ids - set(found))
            extra = len(set(found) - ids)
            wrong = sum(1 for task in ids & set(found) if found[task] != seeds)
            if missing or extra or wrong:
                problems.setdefault(scenario, []).append(
                    f"{arm}: {missing} missing, {extra} unexpected, {wrong} with wrong seeds or repetitions"
                )
    return problems


def drift_margin(summary: Record) -> float | None:
    if summary.get("interval_available") is not True:
        return None
    bounds = record(summary["speed_ratio_95_interval"])
    return max(abs(1 - number(bounds["lower"])), abs(number(bounds["upper"]) - 1))


def lower_bound(summary: Record) -> float | None:
    if summary.get("interval_available") is not True:
        return None
    return number(record(summary["speed_ratio_95_interval"])["lower"])


def judge(
    rows: list[Record],
    candidate: str,
    comparator: str,
    rule: Rule,
    guardrails: list[str],
    reported: list[str],
) -> Record:
    by_scenario: dict[str, list[Record]] = {}
    for row in rows:
        if string(row["arm"]) in {candidate, comparator}:
            by_scenario.setdefault(string(row["scenario"]), []).append(row)
    failures: list[str] = []
    invalid = sum(
        1 for values in by_scenario.values() for row in values if row["correct"] is not True
    )
    if invalid:
        failures.append(f"{invalid} outputs are not exact or valid")
    outcomes: dict[str, Record] = {}
    for name in [PRIMARY, *guardrails, *reported]:
        if name not in by_scenario:
            if name in reported:
                continue
            failures.append("missing scenario " + name)
            continue
        try:
            summary = paired(by_scenario[name], candidate, comparator)
        except ValueError as error:
            if name not in reported:
                failures.append(f"{name}: {error}")
            continue
        outcomes[name] = summary
        if name in reported:
            continue
        bound = lower_bound(summary)
        if bound is None:
            failures.append("no interval for " + name)
            continue
        if name == PRIMARY:
            passed = (
                bound > rule.primary_floor if rule.primary_strict else bound >= rule.primary_floor
            )
            if not passed:
                failures.append(f"primary lower bound {bound:.4f} misses {rule.primary_floor}")
        elif bound < rule.guardrail_floor:
            failures.append(
                f"guardrail {name} lower bound {bound:.4f} below {rule.guardrail_floor}"
            )
    if rule.below_parity_limit is not None:
        below = [
            name
            for name in guardrails
            if name in outcomes and (lower_bound(outcomes[name]) or 0.0) < 1.0
        ]
        if len(below) > rule.below_parity_limit:
            failures.append(f"{len(below)} guardrails below parity: " + ", ".join(below))
    return {
        "comparator": comparator,
        "passed": not failures,
        "failures": failures,
        "scenarios": outcomes,
        "reported_only": [name for name in reported if name in outcomes],
    }


def checked(value: object, root: Path) -> Artifact:
    ref = artifact(value, root)
    ref.verify()
    return ref


def validate_rows(spec: Comparison, rows: list[Record]) -> None:
    tasks = {string(task["id"]): task for task in spec.tasks}
    arms = {arm.name for arm in spec.arms}
    proposals: Counter[tuple[str, int]] = Counter()
    for row in rows:
        task = tasks.get(string(row["task"]))
        arm, seed = string(row["arm"]), integer(row["seed"])
        scenario = string(row["scenario"])
        if (
            task is None
            or arm not in arms
            or seed not in spec.sampling.seeds
            or integer(row["order_group"]) != 0
            or any(row[key] != task[key] for key in ("scenario", "group", "category"))
            or scenario != task_scenario(task, sampled=spec.sampling.temperature > 0)
            or set(spec.sampling.seeds) != SEEDS.get(scenario, GREEDY)
            or row["correct"] is not True
            or not 0 < integer(row["tokens"]) <= integer(task["output_cap"])
            or number(row["wall_seconds"]) <= 0
        ):
            raise ValueError("invalid gate output or request outside the comparison protocol")
        native = record(row["native"])
        proposed, accepted = integer(native["proposed"]), integer(native["accepted"])
        if not 0 <= accepted <= proposed or (arm == "target" and proposed):
            raise ValueError("invalid gate draft counters")
        if arm != "target":
            proposals[arm, seed] += proposed
    if any(count == 0 for count in proposals.values()):
        raise ValueError("fallback-only gate session")


@dataclass
class Evidence:
    root: Path
    workloads: set[str]
    runs: set[tuple[str, ...]] = field(default_factory=set)
    arms: dict[str, tuple[str, int, str, str | None]] = field(default_factory=dict)

    def load(
        self, values: object, names: list[str], drift: bool = False
    ) -> tuple[list[Record], list[Record]]:
        if "target" in names or len(set(names)) != len(names):
            raise ValueError("gate roles require distinct speculative arm names")
        rows: list[Record] = []
        sources: list[Record] = []
        orders: set[tuple[str, ...]] = set()
        seen: set[str] = set()
        for value in sequence(values):
            pair = record(value)
            if set(pair) != {"comparison", "result"}:
                raise ValueError("each gate result needs its comparison specification")
            comparison = checked(pair["comparison"], self.root)
            result = checked(pair["result"], self.root)
            spec = Comparison.load(comparison.path)
            if (
                spec.tier != "gate"
                or spec.diagnostic
                or spec.repeats != 1
                or spec.context != 32768
                or spec.workload.sha256 not in self.workloads
                or spec.workload.sha256 in seen
                or (drift and any(task["scenario"] != PRIMARY for task in spec.tasks))
                or Artifact.capture(result.path.with_name("specification.json")).sha256
                != comparison.sha256
            ):
                raise ValueError("expected fresh, unique gate comparisons on the frozen workloads")
            spec.verify()
            seen.add(spec.workload.sha256)
            data = read(result.path, 1024 * 1024 * 1024)
            required = spec.result_metadata() | {"status": "complete", "historical_references": {}}
            if canonical({k: data.get(k) for k in required}) != canonical(required):
                raise ValueError("gate result does not match its completed comparison protocol")
            gpu = Artifact.capture(result.path.with_name("gpu.txt"))
            self.runs.add(
                (
                    *spec.runtime_identity(),
                    str(spec.warmups),
                    string(data["code_sha256"]),
                    gpu.sha256,
                )
            )
            if len(self.runs) != 1 or not gpu.size:
                raise ValueError("gate runs must match target, runtime, warmups, code and GPU")
            order = tuple(arm.name for arm in spec.arms if arm.name in names)
            if len(order) != len(names):
                raise ValueError("gate role missing from the measured arms")
            if all(task["scenario"] == PRIMARY for task in spec.tasks):
                if drift and len(spec.arms) != 3:
                    raise ValueError("drift requires exactly two speculative arms")
                orders.add(tuple(arm.name for arm in spec.arms[1:]))
            for arm in spec.arms:
                if arm.drafter is None:
                    continue
                shortlist = spec.shortlist_of(arm.name)
                policy = (
                    arm.drafter.sha256,
                    spec.depth_of(arm.name),
                    spec.speculation_of(arm.name),
                    shortlist.sha256 if shortlist else None,
                )
                if self.arms.setdefault(arm.name, policy) != policy:
                    raise ValueError("gate drafter or serving policy changed between comparisons")
            if not drift and len({self.arms[name][0] for name in names}) != len(names):
                raise ValueError("gate roles require distinct drafter files")
            panel = [record(row) for row in sequence(data["rows"])]
            validate_rows(spec, panel)
            verify_panel(spec, result.path.parent, comparison, data, panel)
            rows.extend(panel)
            sources.append(
                {
                    "comparison": reference(comparison),
                    "result": reference(result),
                    "gpu": reference(gpu),
                }
            )
        if not sources:
            raise ValueError("gate comparisons required")
        if len(orders) != 2 or any(tuple(reversed(order)) not in orders for order in orders):
            raise ValueError("both arm orders required across the general splits")
        return rows, sources


def gate_verdict(specification: Path, output: Path) -> Record:
    raw = read(specification)
    if set(raw) != FIELDS or raw["schema"] != "gate-verdict-v4":
        raise ValueError(
            "gate-verdict-v4 requires authenticated comparison/result pairs for each workload and drift split"
        )
    root = specification.resolve().parent
    definition_ref = checked(raw["definition"], root)
    definition = reference(definition_ref)
    guardrails, reported = scenarios(read(definition_ref.path))
    manifest_ref = checked(raw["manifest"], root)
    manifest = read(manifest_ref.path)
    expected = roster(manifest, definition, root)
    if set(expected) != {PRIMARY, *guardrails, *reported}:
        raise ValueError("the workload manifest's scenarios differ from the gate definition")
    evidence = Evidence(
        root, {string(record(ref)["sha256"]) for ref in record(manifest["workloads"]).values()}
    )
    candidate = string(raw["candidate"])
    comparators = record(raw["comparators"])
    if not set(comparators) <= set(RULES) or not comparators:
        raise ValueError("comparators are stock and/or control")
    arms = [candidate, *(string(name) for name in comparators.values())]
    rows, sources = evidence.load(raw["results"], arms)
    if (
        "stock" in comparators
        and evidence.arms[string(comparators["stock"])][0] != gate_roster.STOCK
    ):
        raise ValueError("stock comparator differs from frozen Baseline")
    gaps = coverage(rows, ["target", *arms], expected)
    verdicts = {
        kind: judge(rows, candidate, string(name), RULES[kind], guardrails, reported)
        for kind, name in comparators.items()
    }
    for verdict in verdicts.values():
        for scenario in [PRIMARY, *guardrails]:
            for problem in gaps.get(scenario, []):
                verdict["failures"] = [
                    *sequence(verdict["failures"]),
                    f"incomplete {scenario}: {problem}",
                ]
                verdict["passed"] = False
    transfer = {name: gaps.get(name, []) for name in reported}
    drift: Record | None = None
    if raw["drift"] is not None:
        drift_raw = record(raw["drift"])
        if set(drift_raw) != {"first", "second", "results"}:
            raise ValueError("drift requires first, second and authenticated results per split")
        pair = [string(drift_raw["first"]), string(drift_raw["second"])]
        drift_rows, drift_sources = evidence.load(drift_raw["results"], pair, drift=True)
        stock_name = string(comparators.get("stock", pair[0]))
        if any(evidence.arms[name] != evidence.arms[stock_name] for name in pair):
            raise ValueError("drift arms must repeat the stock model and serving policy")
        drift_gaps = coverage(drift_rows, ["target", *pair], {PRIMARY: expected[PRIMARY]})
        positions = [
            {**row, "arm": "earlier" if integer(row["launch"]) == 1 else "later"}
            for row in drift_rows
            if row["arm"] != "target"
        ]
        drift = ({} if drift_gaps else paired(positions, "earlier", "later")) | {
            "ratio": "earlier/later",
            "results": drift_sources,
            "first": pair[0],
            "second": pair[1],
            "complete": not drift_gaps,
            "gaps": drift_gaps.get(PRIMARY, []),
            "margin": None,
        }
        margin = drift_margin(drift) if not drift_gaps else None
        drift["margin"] = margin
        stock = verdicts.get("stock")
        if stock is not None and PRIMARY in record(stock["scenarios"]):
            lead = number(record(record(stock["scenarios"])[PRIMARY])["speed_ratio"]) - 1
            stock["claimable_lead"] = margin is not None and lead > margin
    missing = [f"{kind} comparator" for kind in RULES if kind not in verdicts]
    if drift is None:
        missing.append("reversed-order drift run")
    elif record(verdicts.get("stock", {})).get("claimable_lead") is not True:
        missing.append("a general lead above the measured session drift")
    result: Record = {
        "schema": "gate-verdict-result-v4",
        "definition": definition,
        "manifest": reference(manifest_ref),
        "results": sources,
        "candidate": candidate,
        "verdicts": verdicts,
        "drafter_sha256": {name: policy[0] for name, policy in evidence.arms.items()},
        "drift": drift,
        "transfer_evidence": {
            "complete": not any(transfer.values()),
            "gaps": transfer,
            "role": "reported only; not a pass condition",
        },
        "missing_for_release": missing,
        "passed": not missing and all(verdict["passed"] is True for verdict in verdicts.values()),
    }
    Store(output).atomic(output / "verdict.json", canonical(result))
    return result
