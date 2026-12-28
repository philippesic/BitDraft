import re
from collections import Counter
from pathlib import Path

from bitdraft.eval.suite13 import SEED, Row, require, verify_files
from bitdraft.eval.suite13_data import DEV_CAPS, KINDS, raw_tools, verify_review
from bitdraft.eval.suite13_run import STAGES, models_for, stage_rows
from bitdraft.eval.suite13_stats import (
    DRAWS,
    Sample,
    candidate_comparison,
    cap_summary,
    concurrent,
    coverage,
    precision,
    subset,
    totals,
)
from bitdraft.io import read_json, record, sequence, sha256_file, string, write_json


def call_shape(text: str, offered: dict[str, set[str]]) -> str:
    blocks = re.findall(
        r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", text, re.S
    )
    if not blocks and "<tool_call>" not in text:
        return "no_call"
    if len(blocks) != text.count("<tool_call>") or len(blocks) != text.count("</tool_call>"):
        return "incomplete"
    for name, body in blocks:
        if name not in offered:
            return "unknown_function"
        args = re.findall(r"<parameter=([^>]+)>.*?</parameter>", body, re.S)
        if len(args) != body.count("<parameter=") or len(args) != body.count("</parameter>"):
            return "incomplete"
        if not offered[name] <= set(args):
            return "missing_required"
    return "complete_named_call"


def tool_audit(root: Path, run: Path, stage: str, rows: list[Row]) -> Row:
    verify_files(root, [f"update-gate/inputs/BFCL_v3_{kind}.json" for kind in KINDS])
    schemas = {
        r["id"]: {
            f["function"]["name"]: set(f["function"]["parameters"].get("required", []))
            for f in r["tools"]
        }
        for kind in KINDS
        for r in raw_tools(root, kind)
    }
    counts: Counter[str] = Counter()
    for i, r in enumerate(subset(rows, arm="target"), 1):
        if r["scenario"] != "tools":
            continue
        row = record(sequence(read_json(run / stage / "b1-target" / f"{i}.json")["rows"])[0])
        require(row["id"] == r["id"], "BFCL receipt mismatch")
        counts[call_shape(string(record(row["response"])["content"]), schemas[r["id"]])] += 1
    return dict(counts)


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


def evidence_scope(receipts: Row, release: bool) -> str:
    inventory = {r.get("isolation") for r in receipts.values()}
    require(len(inventory) == 1, "inconsistent isolation receipts")
    if inventory == {None}:
        require(not release, "release needs isolation receipts")
        return "historical diagnostic only, no selection or release use"
    require(
        bool(re.fullmatch("[a-f0-9]{64}", string(inventory.pop()))), "invalid isolation receipt"
    )
    return "release comparison" if release else "reference validation"


def report(root: Path, out: Path, run: Path, spec: Path | None, *, v2: bool = False) -> Row:
    stages: tuple[str, ...] = STAGES if not spec else ("public", "batch")
    if v2:
        stages = tuple(stage for stage in stages if stage != "dev")
    arms = list(models_for(root, spec)[0])
    receipts: Row = {}
    rows = {}
    for stage in stages:
        rows[stage] = stage_rows(root, out, run, stage, spec, False, v2=v2)
        receipts[stage] = read_json(run / stage / "complete.json")
    require(
        all(
            len({str(r[k]) for r in receipts.values()}) == 1
            for k in ("gpu", "models", "sampler", "roster", "inputs")
        ),
        "cross-stage drift",
    )
    data: Row = dict(
        schema="bitdraft-1.3-nvfp4-report-v2" if v2 else "bitdraft-1.3-nvfp4-report-v1",
        scope=evidence_scope(receipts, spec is not None),
        roster=receipts["public"]["roster"],
        receipts=receipts,
        draws=DRAWS,
        seed=SEED,
        workloads={},
        concurrency=concurrent(rows["batch"], arms),
        review=verify_review(root, out / "assembled" if v2 else out),
    )
    if v2:
        data["scope"] = "candidate v2 diagnostic only, independent validation pending"
        data["candidate"] = receipts["public"]["candidate"]
    data["bfcl_shape"] = {
        stage: tool_audit(root, run, stage, rows[stage])
        for stage in ("public", "reference")
        if stage in stages
    }
    if not spec and not v2:
        data["caps"] = cap_summary(rows["dev"], run, arms)
    for scenario in DEV_CAPS:
        public = subset(rows["public"], scenario=scenario)
        details = describe(public, arms)
        if v2 and scenario == "multi":
            details["sources"] = {
                name: describe(subset(public, family=name), arms) for name in ("speed", "wildchat")
            }
        if not spec:
            details["repeat"] = repeatability(
                public, subset(rows["repeat"], scenario=scenario), arms, scenario
            )
            reference = subset(rows["reference"], scenario=scenario)
            details["reference"] = describe(reference, arms)
            if v2:
                details["comparison"] = candidate_comparison(
                    Sample(reference, arms), Sample(public, arms)
                )
            else:
                size = precision(Sample(reference, arms), Sample(public, arms), scenario)
                details["validation"] = size
                if len(size["trials"]) > 1:
                    larger = extended(public, reference, size["trials"][-1]["n"])
                    details["extension"] = dict(
                        ids=[r["id"] for r in subset(larger, arm="target")],
                        measurements=describe(larger, arms),
                    )
        data["workloads"][scenario] = details
    path = write_json(run / ("report-v2.json" if v2 else "report.json"), data, indent=None)
    return dict(
        report=str(path),
        sha256=sha256_file(path),
        roster=receipts["public"]["roster"],
        stages=list(stages),
        scope=data["scope"],
    )
