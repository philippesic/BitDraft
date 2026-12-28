from collections import Counter
from pathlib import Path

from bitdraft.eval.suite13 import SEED, Row, require
from bitdraft.eval.suite13_data import DEV_CAPS, verify_review
from bitdraft.eval.suite13_run import ROSTER_HASH, STAGES, models_for, stage_rows
from bitdraft.eval.suite13_stats import (
    DRAWS,
    Sample,
    cap_summary,
    concurrent,
    coverage,
    precision,
    subset,
    totals,
)
from bitdraft.io import read_json, sha256_file, write_json


def repeatability(primary: list[Row], second: list[Row], arms: list[str], scenario: str) -> Row:
    results = {}
    for arm in arms:
        repeats = subset(second, arm=arm)
        earlier = {r["id"]: r for r in subset(primary, arm=arm)}
        for r in repeats:
            prev = earlier[r["id"]]
            if scenario != "sampled":
                require(
                    all(prev[k] == r[k] for k in ("signature", "accepted", "proposed")),
                    "repeat changed",
                )
        first = totals([earlier[r["id"]] for r in repeats])
        again = totals(repeats)
        results[arm] = dict(
            first=first, second=again, drift_pct=100 * (again["tps"] / first["tps"] - 1)
        )
    return results


def describe(rows: list[Row], arms: list[str]) -> Row:
    data = Sample(rows, arms)
    return dict(
        arms={arm: totals(subset(rows, arm=arm)) for arm in arms},
        shares={arm: coverage(subset(rows, arm=arm)) for arm in arms},
        sensitivity=data.sensitivity(),
        paired=data.intervals(),
    )


def extended(primary: list[Row], reference: list[Row], n: int) -> list[Row]:
    base = subset(primary, arm="target")
    factor = n // len(base)
    require(factor > 1 and n == len(base) * factor, "invalid expansion size")
    needs = Counter((r["category"], r["seed"]) for r in base)
    ids = set()
    for row in subset(reference, arm="target"):
        key = row["category"], row["seed"]
        if needs[key] > 0:
            ids.add(row["id"])
            needs[key] -= 1
    require(not any(needs.values()), "missing expansion strata")
    if factor == 3:
        require(len(subset(reference, arm="target")) == 2 * len(base), "insufficient expansion")
        return primary + reference
    return primary + [r for r in reference if r["id"] in ids]


def report(root: Path, out: Path, run: Path, spec: Path | None) -> Row:
    stages = STAGES if not spec else ("public", "batch")
    arms = list(models_for(root, spec)[0])
    receipts: Row = {}
    rows = {}
    for stage in stages:
        rows[stage] = stage_rows(root, out, run, stage, spec, False)
        receipts[stage] = read_json(run / stage / "complete.json")
    require(
        all(
            len({str(r[k]) for r in receipts.values()}) == 1
            for k in ("gpu", "models", "sampler", "roster", "inputs")
        ),
        "cross-stage drift",
    )
    data: Row = dict(
        schema="bitdraft-1.3-nvfp4-report-v1",
        roster=ROSTER_HASH,
        receipts=receipts,
        draws=DRAWS,
        seed=SEED,
        workloads={},
        concurrency=concurrent(rows["batch"], arms),
        review=verify_review(root, out),
    )
    if not spec:
        data["caps"] = cap_summary(rows["dev"], run, arms)
    for scenario in DEV_CAPS:
        public = subset(rows["public"], scenario=scenario)
        details = describe(public, arms)
        if not spec:
            details["repeat"] = repeatability(
                public, subset(rows["repeat"], scenario=scenario), arms, scenario
            )
            reference = subset(rows["reference"], scenario=scenario)
            details["reference"] = describe(reference, arms)
            size = precision(Sample(reference, arms), Sample(public, arms), scenario)
            details["validation"] = size
            if len(size["trials"]) > 1:
                larger = extended(public, reference, size["trials"][-1]["n"])
                details["extension"] = dict(
                    ids=[r["id"] for r in subset(larger, arm="target")],
                    measurements=describe(larger, arms),
                )
        data["workloads"][scenario] = details
    path = write_json(run / "report.json", data, indent=None)
    return dict(report=str(path), sha256=sha256_file(path), roster=ROSTER_HASH, stages=list(stages))
