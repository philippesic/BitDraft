import random
from collections import Counter, defaultdict
from collections.abc import Callable

from bitdraft.io import Record, integer, number, record, string

MERGED = "merged-sparse-strata"
Measures = tuple[float, float | None]


def validate_measurement(row: Record) -> None:
    native = record(row["native"])
    if (
        number(row["wall_seconds"]) <= 0
        or integer(row["tokens"]) < (0 if "completed" in row else 1)
        or not 0 <= integer(native["accepted"]) <= integer(native["proposed"])
        or (row.get("arm") == "target" and native["proposed"] != 0)
    ):
        raise ValueError("invalid request time, token count or draft counters")


def _sampler(groups: dict[str, list[Record]]) -> Callable[[list[str]], Measures]:
    tokens = {name: sum(integer(row["tokens"]) for row in rows) for name, rows in groups.items()}
    times = {name: [number(row["wall_seconds"]) for row in rows] for name, rows in groups.items()}
    proposed = {
        name: sum(integer(record(row["native"])["proposed"]) for row in rows)
        for name, rows in groups.items()
    }
    accepted = {
        name: sum(integer(record(row["native"])["accepted"]) for row in rows)
        for name, rows in groups.items()
    }

    def measures(names: list[str]) -> Measures:
        seconds = sum(elapsed for name in names for elapsed in times[name])
        if seconds <= 0:
            raise ValueError("positive request time required")
        speed = sum(tokens[name] for name in names) / seconds
        count = sum(proposed[name] for name in names)
        return speed, sum(accepted[name] for name in names) / count if count else None

    return measures


def _compare(left: Measures, right: Measures) -> Measures:
    a, aa = left
    b, ba = right
    return a / b, aa - ba if aa is not None and ba is not None else None


def interval(values: list[float], alpha: float = 0.05) -> Record:
    if not 0 < alpha < 1:
        raise ValueError("interval alpha must be between zero and one")
    if not values:
        return {"available": False}
    ordered = sorted(values)
    return {
        "lower": ordered[int((len(ordered) - 1) * alpha / 2)],
        "upper": ordered[int((len(ordered) - 1) * (1 - alpha / 2))],
    }


def against_baseline(rows: list[Record], control: str | None = None) -> Record:
    names = {string(row["arm"]) for row in rows}
    if control is not None and (control not in names or control == "target"):
        raise ValueError("paired control must name a measured drafter")
    baseline = control or ("baseline" if "baseline" in names else "stock")
    if baseline not in names:
        return {}
    candidates = sorted(names - {"target", baseline})
    return {name: paired(rows, name, baseline, family=len(candidates)) for name in candidates}


def paired(
    rows: list[Record],
    candidate: str,
    baseline: str,
    draws: int = 2000,
    family: int = 1,
    merge_sparse: bool = False,
) -> Record:
    if candidate == baseline:
        raise ValueError("paired comparison requires distinct arms")
    if draws < 100 or type(family) is not int or family < 1:
        raise ValueError("at least 100 bootstrap draws required")
    grouped: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    tasks: dict[str, tuple[str, object, object]] = {}
    requests: dict[tuple[str, int, int], dict[str, object]] = {}
    for row in rows:
        arm = string(row["arm"])
        if arm not in {candidate, baseline}:
            continue
        validate_measurement(row)
        task, group = string(row["task"]), string(row["group"])
        identity = group, row.get("category"), row.get("scenario")
        if tasks.setdefault(task, identity) != identity:
            raise ValueError("task changed source group, category or scenario")
        key = task, integer(row["rep"]), integer(row.get("seed", 8101))
        match = requests.setdefault(key, {})
        if arm in match:
            raise ValueError("duplicate request in paired comparison")
        match[arm] = row.get("request_sha256")
        grouped[group][arm].append(row)
    names = sorted(grouped)
    if not names or any(
        len(match) != 2 or match[candidate] != match[baseline] for match in requests.values()
    ):
        raise ValueError("unmatched requests or repeats in comparison")

    sample_candidate = _sampler({name: grouped[name][candidate] for name in names})
    candidate_estimate = sample_candidate(names)
    sample_baseline = _sampler({name: grouped[name][baseline] for name in names})
    estimate, acceptance = _compare(candidate_estimate, sample_baseline(names))
    strata: dict[str, list[str]] = defaultdict(list)
    for name in names:
        composition = Counter(
            string(row.get("category", "unclassified")) for row in grouped[name][baseline]
        )
        strata[str(sorted(composition.items()))].append(name)
    merged: Record = {}
    if merge_sparse:
        sparse = sorted(key for key, members in strata.items() if len(members) < 2)
        if sparse:
            strata[MERGED] = [name for key in sparse for name in strata.pop(key)]
        merged = {"merged_strata": sparse}
    if any(len(members) < 2 for members in strata.values()):
        return {
            "groups": len(names),
            "speed_ratio": estimate,
            "acceptance_difference": acceptance,
            "interval_available": False,
            "reason": "insufficient independent groups within a category-composition stratum",
            "strata": {key: len(value) for key, value in strata.items()},
            **merged,
        }
    generator = random.Random(8101)
    ratios: list[float] = []
    differences: list[float] = []
    for _ in range(draws):
        indices = [
            name
            for members in strata.values()
            for name in generator.choices(members, k=len(members))
        ]
        ratio, difference = _compare(sample_candidate(indices), sample_baseline(indices))
        ratios.append(ratio)
        if difference is not None:
            differences.append(difference)

    def acceptance_interval(alpha: float) -> Record:
        if acceptance is not None and len(differences) != draws:
            return {"available": False, "valid_draws": len(differences)}
        return interval(differences, alpha)

    return {
        "groups": len(names),
        "speed_ratio": estimate,
        "acceptance_difference": acceptance,
        "speed_ratio_95_interval": interval(ratios),
        "acceptance_difference_95_interval": acceptance_interval(0.05),
        "simultaneous_speed_ratio_interval": interval(ratios, 0.05 / family),
        "simultaneous_acceptance_difference_interval": acceptance_interval(0.05 / family),
        "comparison_family": family,
        "strata": {key: len(value) for key, value in strata.items()},
        "bootstrap_draws": draws,
        "interval_available": True,
        "scope": "paired source-group bootstrap within fixed category-composition strata; repeats/variants stay together; small cohorts do not establish deployment transfer",
        **merged,
    }


def partitions(
    rows: list[Record], field: str, summarize: Callable[[list[Record]], Record]
) -> Record:
    groups: dict[str, list[Record]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {name: summarize(values) for name, values in sorted(groups.items())}
