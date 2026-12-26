from dataclasses import replace
from pathlib import Path

from benchmarks.comparison import Comparison
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, number, record, string
from bitdraft.data import Artifact
from bitdraft.identity import source_identity
from bitdraft.intent import Intent
from bitdraft.lifecycle import Journal
from bitdraft.records import artifact, read


def prepare(specification: Path) -> tuple[Record, Intent, Comparison]:
    raw = read(specification)
    if (
        set(raw) - {"pilot", "maximum_pause_seconds", "initial_reference"}
        != {
            "schema",
            "intent",
            "comparison",
            "initial_drafter",
            "optimizer_seconds_per_evaluation",
            "evaluation_failure",
        }
        or raw["schema"] != "training-campaign-v2"
    ):
        raise ValueError("unsupported training campaign")
    if raw["evaluation_failure"] not in {"stop", "continue"}:
        raise ValueError("explicit evaluation failure policy required")
    pilot = raw.get("pilot", False)
    if type(pilot) is not bool:
        raise ValueError("pilot must be explicit boolean")
    cadence = number(raw["optimizer_seconds_per_evaluation"])
    if cadence <= 0:
        raise ValueError("positive optimizer-time evaluation cadence required")
    root = specification.resolve().parent
    intent_ref, comparison_ref = artifact(raw["intent"], root), artifact(raw["comparison"], root)
    initial_drafter = artifact(raw["initial_drafter"], root)
    for ref in (intent_ref, comparison_ref, initial_drafter):
        ref.verify()
    template = Intent.load(intent_ref.path)
    comparison = Comparison.load(comparison_ref.path)
    comparison.verify()
    if (
        comparison.tier != "screen"
        or comparison.role != "dev"
        or comparison.target.sha256 != template.raw.get("target_sha256")
    ):
        raise ValueError("campaign requires target-bound 60-request DEV screen")
    if (
        set(dict(comparison.references)) != {"target", "baseline"}
        or len(comparison.arms) != 1
        or comparison.arms[0].name != "candidate"
        or comparison.repeats != 1
        or comparison.diagnostic
        or not 0 < number(raw.get("maximum_pause_seconds")) <= 120
        or not pilot
        and not 1800 <= cadence <= 3600
    ):
        raise ValueError(
            "candidate-only campaign requires saved controls, <=120s pause and 30–60min cadence"
        )
    if template.parent is None:
        raise ValueError("campaign requires an initial durable state and matching native export")
    retention = record(template.raw.get("retention", {}))
    if (
        template.raw["device"] != "cuda"
        or integer(retention.get("states", 0)) < 4
        or integer(retention.get("exports", 0)) < 3
    ):
        raise ValueError(
            "resident campaigns require CUDA and retention of at least 4 states/3 exports"
        )
    initial_arm = comparison.arms[0].drafter
    if initial_arm is None or initial_arm.sha256 != initial_drafter.sha256:
        raise ValueError("initial candidate and campaign drafter disagree")
    verify_initial_export(template.parent, initial_drafter)
    initial_reference(raw, comparison, root)
    code = source_identity(Path(__file__).resolve().parents[1])
    if template.raw["code_sha256"] != code:
        raise ValueError("campaign intent must bind the executing source")
    return raw, template, comparison


def initial_reference(raw: Record, comparison: Comparison, root: Path) -> Record | None:
    if "initial_reference" not in raw:
        return None
    ref = artifact(raw["initial_reference"], root)
    cached = replace(comparison, references=(*comparison.references, ("initial", ref))).cached()[
        "initial"
    ]
    if artifact(cached["drafter"], root).sha256 != artifact(raw["initial_drafter"], root).sha256:
        raise ValueError("initial reference belongs to a different drafter")
    return cached


def verify_initial_export(parent: Artifact, drafter: Artifact) -> None:
    state = Store(parent.path.parent).describe(parent)
    exported = Store(drafter.path.parent).describe(drafter)
    producer = drafter.path.parent.parent
    journal = Journal(producer)
    report = journal.report()
    if report.get("operational") == "terminal" and any(
        row.get("kind") == "boundary-publication"
        and artifact(row["state"], producer).sha256 == parent.sha256
        and artifact(row["drafter"], producer).sha256 == drafter.sha256
        and row["updates"] == state.updates
        and exported.updates == state.updates
        and exported.config == state.config
        for row in journal.events()
    ):
        return
    worker = record(report["worker"]) if report.get("worker") is not None else {}
    if (
        report.get("operational") != "terminal"
        or not worker
        or worker.get("export") != drafter.sha256
        or worker.get("updates") != state.updates
        or exported.updates != state.updates
    ):
        raise ValueError("initial export lacks a complete matching producer/state binding")
    if worker["state"] != parent.sha256:
        attempt = worker["attempt"]
        start = next(
            row
            for row in journal.events()
            if row.get("kind") == "started" and row["attempt"] == attempt
        )
        recipe = Intent.load_sealed(Path(string(start["intent_receipt"])))
        if (
            recipe.parent is None
            or recipe.parent.sha256 != parent.sha256
            or any(
                row.get("kind") == "update-attempt" and row["attempt"] == attempt
                for row in journal.events()
            )
        ):
            raise ValueError(
                "initial export is neither the parent nor its verified zero-update export"
            )


def preflight(specification: Path) -> Record:
    raw, _, comparison = prepare(specification)
    from bitdraft.numerical.entry import preflight as training_preflight

    return {
        "training": training_preflight(artifact(raw["intent"], specification.parent).path),
        "candidate_requests": len(comparison.tasks),
        "references": [name for name, _ in comparison.references],
        "selection": "acceptance",
        "maximum_pause_seconds": raw.get("maximum_pause_seconds"),
        "scope": "CPU admission; runtime budget requires measured pause/export/eval/resume",
    }


def select(
    result: Record, leader: object, state: object, drafter: object, evidence: Record
) -> object:
    if (
        result.get("status") != "complete"
        or result.get("diagnostic", False) is True
        or result.get("sampled", False) is True
    ):
        raise ValueError("partial evaluations cannot select a checkpoint")
    summaries = record(result["summary"])
    if any(record(value)["correct"] is not True for value in summaries.values()):
        raise ValueError("invalid evaluation cannot select a checkpoint")
    candidate = record(summaries["candidate"])
    if not result.get("historical_references"):
        raise ValueError("campaign selection requires authenticated saved controls")
    score = number(candidate["acceptance"])
    if not 0 <= score <= 1:
        raise ValueError("invalid acceptance rate")
    selected: Record = {
        "state": state,
        "drafter": drafter,
        "score": score,
        "metric": "acceptance",
        "evidence": evidence,
        "status": "provisional DEV leader; acceptance is a progress diagnostic, not deployment qualification",
    }
    if leader is None:
        return selected
    if score <= number(record(summaries["prior-leader"])["acceptance"]):
        return leader
    resolution = leader_resolution(result)
    if resolution is None:
        return leader
    selected["resolution"] = resolution
    return selected


def leader_resolution(result: Record) -> Record | None:
    comparisons = record(result.get("historical_comparisons", {}))
    if "candidate/prior-leader" not in comparisons:
        return None
    statistics = record(comparisons["candidate/prior-leader"])
    if statistics.get("interval_available") is not True:
        return None
    bounds = record(statistics["acceptance_difference_95_interval"])
    if bounds.get("available") is False or number(bounds["lower"]) <= 0:
        return None
    return {
        "against": "prior-leader",
        "acceptance_difference": statistics["acceptance_difference"],
        "interval_95": {"lower": bounds["lower"], "upper": bounds["upper"]},
        "groups": statistics["groups"],
    }


def retain(root: Path, status: Record) -> None:
    recovery = artifact(status["latest_state"], root)
    protected = {recovery.path, artifact(status["latest_drafter"], root).path}
    for key in ("provisional_fast_leader", "full_dev_incumbent"):
        if status.get(key) is not None:
            selected = record(status[key])
            protected.update(artifact(selected[name], root).path for name in ("state", "drafter"))
    current = integer(status["segment"])
    for path in sorted(root.glob("[0-9][0-9][0-9][0-9]-training")):
        if int(path.name[:4]) >= current - 1:
            continue
        if Journal(path).report().get("operational") != "terminal":
            raise ValueError("campaign retention refuses active segment")
        for name in ("states", "exports"):
            Store(path / name).retire_closed(frozenset(protected), recovery)
