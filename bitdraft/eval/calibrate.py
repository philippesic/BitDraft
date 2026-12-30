import math
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from itertools import zip_longest
from pathlib import Path

from bitdraft.clock import now
from bitdraft.eval.compare import (
    Arm,
    Comparison,
    FilePin,
    arm_session,
    code_digest,
    prompt_tokens,
)
from bitdraft.eval.metrics import (
    compact_json,
    draft_statistics,
    json_sha256,
    reconcile,
    signature,
    verify_completion,
)
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    integer,
    number,
    read_json,
    record,
    sequence,
    string,
)
from bitdraft.runtime.server import completion_payload, cuda_identity, request, server_argv

WARMUP_TOKENS = 16
NEAR_BEST = 0.02
CALIBRATION_FIELDS = frozenset(
    {
        "schema",
        "comparison",
        "drafter",
        "tasks",
        "cost_tasks",
        "survival_cap",
        "cost_cap",
        "max_depth",
        "exact",
    }
)
Serve = Callable[[Comparison, Arm, Path, int], AbstractContextManager[int]]


def _input_tokens(task: Record) -> int:
    return integer(record(task.get("ancestry", {})).get("input_tokens", 0))


def _by_category(task: Record) -> tuple[str, int, str]:
    return string(task["category"]), _input_tokens(task), string(task["id"])


def _by_length(task: Record) -> tuple[int, str]:
    return _input_tokens(task), string(task["id"])


def _spread(items: Sequence[Record], count: int) -> tuple[Record, ...]:
    return tuple(items[(2 * index + 1) * len(items) // (2 * count)] for index in range(count))


@dataclass(frozen=True)
class Calibration:
    comparison: FilePin
    spec: Comparison
    drafter: FilePin
    tasks: tuple[Record, ...]
    cost_tasks: tuple[Record, ...]
    survival_cap: int
    cost_cap: int
    max_depth: int
    exact: bool

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        raw = read_json(path)
        if set(raw) != CALIBRATION_FIELDS or raw["schema"] != "depth-calibration-v1":
            raise ValueError("unsupported depth calibration specification")
        root = path.resolve().parent
        source = FilePin.parse(raw["comparison"], root)
        source.verify()
        spec = Comparison.load(source.path)
        if spec.role != "dev" or spec.diagnostic or spec.sampling.temperature:
            raise ValueError("depth calibration requires a clean greedy DEV comparison")
        count, cost_count = integer(raw["tasks"]), integer(raw["cost_tasks"])
        survival_cap, cost_cap = integer(raw["survival_cap"]), integer(raw["cost_cap"])
        depth = integer(raw["max_depth"])
        if type(raw["exact"]) is not bool:
            raise ValueError("exact must be an explicit boolean")
        if not raw["exact"] and spec.uses_exact_b1_greedy():
            raise ValueError("b1-greedy-q8-rs-cg0 requires exact depth calibration")
        if (
            not 1 <= cost_count <= count <= len(spec.tasks)
            or not 2 <= depth <= 15
            or not WARMUP_TOKENS <= survival_cap <= 4096
            or not 8 * (depth + 1) <= cost_cap <= 4096
        ):
            raise ValueError("depth calibration bounds invalid")
        tasks = _spread(sorted(spec.tasks, key=_by_category), count)
        return cls(
            source,
            spec,
            FilePin.parse(raw["drafter"], root),
            tasks,
            _spread(sorted(tasks, key=_by_length), cost_count),
            survival_cap,
            cost_cap,
            depth,
            raw["exact"],
        )


def calibration_arm(spec: Comparison, drafter: FilePin) -> Arm:
    matches = [
        arm.name
        for arm in spec.arms
        if arm.drafter is not None and arm.drafter.sha256 == drafter.sha256
    ]
    if len(matches) > 1 or (not matches and (spec.shortlists or spec.speculation)):
        raise ValueError("depth calibration requires an unambiguous drafter arm and serving policy")
    return Arm(matches[0] if matches else "drafter", drafter)


def _measure(
    spec: Comparison,
    exact: bool,
    arm: Arm,
    depth: int,
    tasks: tuple[Record, ...],
    cap: int,
    cell_dir: Path,
    serve: Serve = arm_session,
) -> Record:
    began = now()
    spec = replace(spec, depth=max(depth, 1), depths=())
    speculative = arm.drafter is not None
    responses: list[Record] = []
    rows: list[Record] = []
    consistent = 32 if exact else 0
    with serve(spec, arm, cell_dir, consistent) as port:
        for index, task in enumerate((tasks[0], *tasks)):
            limit = WARMUP_TOKENS if index == 0 else min(cap, integer(task["output_cap"]))
            identifiers = prompt_tokens(port, task, limit, spec.context)
            query = completion_payload(identifiers, limit, 8101)
            started = now()
            response = request(port, "completion", query, timeout=900.0)
            elapsed = now() - started
            counts = verify_completion(response, query, speculative, spec.speculation_of(arm.name))
            responses.append(response)
            if index:
                timings = record(response["timings"])
                rows.append(
                    {
                        "task": task["id"],
                        "category": task["category"],
                        "input_tokens": len(identifiers),
                        "prompt_sha256": json_sha256(identifiers),
                        "output_cap": limit,
                        "tokens": len(sequence(response["tokens"])),
                        "stop_type": response["stop_type"],
                        "wall_seconds": elapsed,
                        "prompt_ms": number(timings["prompt_ms"]),
                        "predicted_ms": number(timings["predicted_ms"]),
                        "proposed": counts["proposed"],
                        "accepted": counts["accepted"],
                        "output_sha256": json_sha256(signature(response)),
                    }
                )
    if speculative:
        log = (cell_dir / "server.log").read_text(encoding="utf-8", errors="replace")
        reconcile(log, responses, 1)
        statistics = draft_statistics(log)
        for row, before, after in zip(rows, statistics[:-1], statistics[1:], strict=True):
            row["draft_rounds"] = integer(after["rounds"]) - integer(before["rounds"])
            row["draft_ms"] = (
                number(after["draft_ms"]) - number(before["draft_ms"])
                if after["draft_ms"] is not None and before["draft_ms"] is not None
                else None
            )
            row["reached"] = [
                integer(late) - integer(early)
                for early, late in zip_longest(
                    sequence(before["reached"]), sequence(after["reached"]), fillvalue=0
                )
            ]
    atomic_write_bytes(cell_dir / "rows.json", compact_json({"rows": rows}))
    return {"depth": depth, "rows": rows, "seconds": now() - began}


def _rounds(rows: Sequence[Record]) -> int:
    return sum(integer(row["tokens"]) - integer(row["accepted"]) - 1 for row in rows)


def _survival(rows: Sequence[Record], depth: int) -> tuple[int, list[float]]:
    drafted = sum(integer(row["draft_rounds"]) for row in rows)
    reached = [0] * depth
    for row in rows:
        for position, value in enumerate(sequence(row["reached"])[:depth]):
            reached[position] += integer(value)
    return drafted, [value / drafted if drafted else 0.0 for value in reached]


def tokens_per_round(shares: Sequence[float], depth: int) -> float:
    reach = [1.0, *shares, 0.0]
    exact = [reach[index] - reach[index + 1] for index in range(len(shares) + 1)]
    pieces = sum(share * math.ceil((index + 1) / (depth + 1)) for index, share in enumerate(exact))
    return (1.0 + sum(shares)) / pieces


def round_cost(session_record: Record) -> Record:
    rows = [record(row) for row in sequence(session_record["rows"])]
    count = _rounds(rows)
    if count <= 0:
        raise ValueError("cost session produced no decoding rounds")
    predicted = sum(number(row["predicted_ms"]) for row in rows)
    drafted = [row["draft_ms"] for row in rows if "draft_ms" in row]
    if any(value is None for value in drafted):
        raise ValueError("drafter timing counters unavailable")
    drafter = sum(number(value) for value in drafted) / count if drafted else 0.0
    return {
        "depth": session_record["depth"],
        "requests": len(rows),
        "rounds": count,
        "ms_per_round": predicted / count,
        "drafter_ms_per_round": drafter,
        "target_ms_per_round": predicted / count - drafter,
        "accepted_per_round": sum(integer(row["accepted"]) for row in rows) / count,
        "overhead_seconds_per_request": sum(
            number(row["wall_seconds"]) - number(row["predicted_ms"]) / 1000 for row in rows
        )
        / len(rows),
        "seconds": session_record["seconds"],
    }


def _best(values: dict[int, float]) -> Record:
    choice = max(sorted(values), key=values.__getitem__)
    return {
        "depth": choice,
        "near_best": [
            depth for depth in sorted(values) if values[depth] >= (1 - NEAR_BEST) * values[choice]
        ],
    }


def predict(survival_rows: Sequence[Record], costs: Sequence[Record], depth: int) -> Record:
    drafted, shares = _survival(survival_rows, depth)
    if not drafted:
        raise ValueError("survival run produced no drafted rounds")
    requests = len(survival_rows)
    tokens = sum(integer(row["tokens"]) for row in survival_rows)
    overhead = sum(
        number(row["wall_seconds"]) - number(row["predicted_ms"]) / 1000 for row in survival_rows
    )
    cost = {integer(row["depth"]): record(row) for row in costs}
    drafting = [cost[value] for value in cost if value]
    target_overhead = number(cost[0]["overhead_seconds_per_request"]) / (
        sum(number(row["overhead_seconds_per_request"]) for row in drafting) / len(drafting)
    )
    rows: list[Record] = []
    complete: dict[int, float] = {}
    for value in sorted(cost):
        emitted = tokens_per_round(shares, value)
        milliseconds = number(cost[value]["ms_per_round"])
        seconds = (overhead * (target_overhead if value == 0 else 1.0)) + (
            tokens - requests
        ) / emitted * milliseconds / 1000
        complete[value] = tokens / seconds
        rows.append(
            {
                "depth": value,
                "tokens_per_round": emitted,
                "ms_per_round": milliseconds,
                "decode_tokens_per_second": 1000 * emitted / milliseconds,
                "complete_tokens_per_second": complete[value],
            }
        )
    choice = _best({key: speed for key, speed in complete.items() if key})
    top = complete[integer(choice["depth"])]
    categories: Record = {}
    for category in sorted({string(row["category"]) for row in survival_rows}):
        selected = [row for row in survival_rows if row["category"] == category]
        count, reached = _survival(selected, depth)
        decode = {
            value: 1000 * tokens_per_round(reached, value) / number(cost[value]["ms_per_round"])
            for value in cost
            if value
        }
        categories[category] = {
            "requests": len(selected),
            "drafted_rounds": count,
            "survival": reached,
            "decode_tokens_per_second": [decode[value] for value in sorted(decode)],
            **_best(decode),
        }
    return {
        "survival": {
            "requests": requests,
            "tokens": tokens,
            "drafted_rounds": drafted,
            "share_reaching_position": shares,
            "ms_per_round": sum(number(row["predicted_ms"]) for row in survival_rows)
            / _rounds(survival_rows),
            "accepted_per_round": sum(integer(row["accepted"]) for row in survival_rows)
            / _rounds(survival_rows),
            "overhead_seconds": overhead,
        },
        "target_only_overhead_ratio": target_overhead,
        "predictions": [
            {**row, "relative_to_best": complete[integer(row["depth"])] / top} for row in rows
        ],
        "recommendation": {**choice, "speculation_gain": top / complete[0]},
        "by_category": categories,
    }


def _check_references(
    plan: Calibration, output_dir: Path, deep: Record, sessions: list[Record]
) -> None:
    prompts: dict[str, str] = {}
    outputs: dict[tuple[str, int], str] = {}

    def add_target(session: Record) -> None:
        for row in map(record, sequence(session["rows"])):
            task = string(row["task"])
            prompt = string(row["prompt_sha256"])
            if prompts.setdefault(task, prompt) != prompt:
                raise ValueError("calibration target prompt changed across caps")
            outputs[task, integer(row["output_cap"])] = string(row["output_sha256"])

    add_target(sessions[0])
    missing = tuple(
        task
        for task in plan.tasks
        if (string(task["id"]), min(plan.survival_cap, integer(task["output_cap"]))) not in outputs
    )
    if plan.exact and missing:
        add_target(
            _measure(
                plan.spec,
                True,
                Arm("target", None),
                0,
                missing,
                plan.survival_cap,
                output_dir / "survival-target",
            )
        )
    for session in [deep, *sessions[1:]]:
        for row in map(record, sequence(session["rows"])):
            task = string(row["task"])
            key = task, integer(row["output_cap"])
            if (task in prompts and prompts[task] != row["prompt_sha256"]) or (
                plan.exact and outputs.get(key) != row["output_sha256"]
            ):
                raise ValueError("calibration prompt or exact greedy output differs from target")


def calibrate_depth(spec_path: Path, output_dir: Path) -> Record:
    original = FilePin.capture(spec_path)
    plan = Calibration.load(spec_path)
    plan.spec.verify()
    plan.drafter.verify()
    drafter = calibration_arm(plan.spec, plan.drafter)
    if plan.drafter.sha256 == plan.spec.target.sha256:
        raise ValueError("target and calibration drafter must be distinct")
    shortlist = plan.spec.shortlist_of(drafter.name)
    if output_dir.exists():
        raise ValueError("calibration output must be new; preserve prior attempts")
    began = now()
    output_dir.mkdir(parents=True, exist_ok=False)
    gpu = cuda_identity()
    atomic_write_bytes(output_dir / "gpu.txt", gpu.encode("utf-8"))
    atomic_write_bytes(output_dir / "specification.json", spec_path.read_bytes())
    code = code_digest()
    try:
        deep = _measure(
            plan.spec,
            plan.exact,
            drafter,
            plan.max_depth,
            plan.tasks,
            plan.survival_cap,
            output_dir / f"survival-d{plan.max_depth}",
        )
        sessions = [
            _measure(
                plan.spec,
                plan.exact,
                drafter if depth else Arm("target", None),
                depth,
                plan.cost_tasks,
                plan.cost_cap,
                output_dir / f"cost-d{depth}",
            )
            for depth in range(plan.max_depth + 1)
        ]
        _check_references(plan, output_dir, deep, sessions)
        costs = [round_cost(value) for value in sessions]
        survival_rows = [record(row) for row in sequence(deep["rows"])]
        model = predict(survival_rows, costs, plan.max_depth)
        original.verify()
        plan.comparison.verify()
        plan.spec.verify()
        plan.drafter.verify()
        if code_digest() != code:
            raise ValueError("calibration source changed during execution")
    except BaseException as error:
        atomic_write_bytes(
            output_dir / "failure.json",
            compact_json({"status": "failed", "error": str(error)}),
        )
        raise
    result: Record = {
        "schema": "depth-calibration-result-v1",
        "status": "complete",
        "specification": original.to_record(),
        "target_profile": plan.spec.target_profile,
        "comparison": plan.comparison.to_record(),
        "identities": {
            "runtime_build": plan.spec.source.to_record(),
            "server": plan.spec.binary.to_record(),
            "libraries": [value.to_record() for value in plan.spec.libraries],
            "target": plan.spec.target.to_record(),
            "drafter": plan.drafter.to_record(),
            "shortlist": shortlist.to_record() if shortlist is not None else None,
            "workload": plan.spec.workload.to_record(),
        },
        "gpu": gpu,
        "code_sha256": code,
        "settings": {
            "arm": drafter.name,
            "context": plan.spec.context,
            "decode_consistent": "32" if plan.exact else "0",
            "max_depth": plan.max_depth,
            "survival_cap": plan.survival_cap,
            "cost_cap": plan.cost_cap,
            "warmup_tokens": WARMUP_TOKENS,
            "tasks": [task["id"] for task in plan.tasks],
            "cost_tasks": [task["id"] for task in plan.cost_tasks],
            "server_arguments": server_argv(
                Path("server"),
                Path("target"),
                0,
                plan.spec.context,
                Path("drafter"),
                plan.max_depth,
                speculation=plan.spec.speculation_of(drafter.name),
                shortlist=Path("shortlist") if shortlist is not None else None,
            ),
        },
        "costs": costs,
        **model,
        "survival_seconds": deep["seconds"],
        "elapsed_seconds": now() - began,
        "scope": "round model from one deep survival run and short per-depth cost sessions; a recommendation for this target, drafter, runtime, GPU and DEV workload only",
    }
    path = output_dir / "calibration.json"
    atomic_write_bytes(path, compact_json(result))
    return {
        "record": FilePin.capture(path).to_record(),
        "recommendation": result["recommendation"],
        "predictions": result["predictions"],
        "elapsed_seconds": result["elapsed_seconds"],
    }
