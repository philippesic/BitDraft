import re
from collections import Counter
from pathlib import Path

from bitdraft.eval.suite13 import SEED, Row, require, verify_files
from bitdraft.eval.suite13_data import DEV_CAPS, KINDS, raw_tools, verify_review
from bitdraft.eval.suite13_run import (
    STAGES,
    panel,
    release_plan,
    schedule_blocks,
    stage_rows,
)
from bitdraft.eval.suite13_stats import (
    DRAWS,
    Sample,
    candidate_comparison,
    cap_summary,
    concurrent,
    concurrent_paired,
    coverage,
    precision,
    subset,
    totals,
)
from bitdraft.eval.suite13_v2 import expanded_roster
from bitdraft.io import (
    canonical_json,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)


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


def tool_audit(
    root: Path,
    run: Path,
    stage: str,
    rows: list[Row],
    *,
    target_sessions: dict[str, tuple[str, int]] | None = None,
) -> Row:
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
        if target_sessions is not None:
            folder_name, wave_index = target_sessions[r["id"]]
            receipt_path = run / stage / folder_name / f"{wave_index}.json"
        else:
            receipt_path = run / stage / "b1-target" / f"{i}.json"
        row = record(sequence(read_json(receipt_path)["rows"])[0])
        require(row["id"] == r["id"], "BFCL receipt mismatch")
        raw_content = record(row["response"]).get("content")
        if not isinstance(raw_content, str):
            raise ValueError("BFCL response content must be a string")
        counts[call_shape(raw_content, schemas[r["id"]])] += 1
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


def report(
    root: Path,
    out: Path,
    run: Path,
    spec: Path | None,
    *,
    v2: bool = False,
    runtime: Path | None = None,
) -> Row:
    stages: tuple[str, ...] = STAGES if not spec else ("public", "batch")
    if v2:
        stages = tuple(stage for stage in stages if stage != "dev")
    plan = release_plan(root, spec, v2=v2, runtime=runtime)
    arms = list(plan.models)
    receipts: Row = {}
    rows = {}
    for stage in stages:
        rows[stage] = stage_rows(root, out, run, stage, spec, False, v2=v2, runtime=runtime)
        receipts[stage] = read_json(run / stage / "complete.json")
    shared_keys: list[str] = ["gpu", "models", "sampler", "roster", "inputs"]
    if plan.five_way:
        shared_keys.extend(
            [
                "release_schema",
                "release_manifest",
                "shortlists",
                "witnesses",
                "candidate",
                "histories",
                "pending",
                "workloads",
            ]
        )
    if plan.runtime is not None or any("runtime" in r for r in receipts.values()):
        require(all("runtime" in r for r in receipts.values()), "cross-stage drift")
        shared_keys.append("runtime")
    if plan.runtime is not None or any("code_sha256" in r for r in receipts.values()):
        require(all("code_sha256" in r for r in receipts.values()), "cross-stage drift")
        shared_keys.append("code_sha256")
    require(
        all(len({canonical_json(r[k]) for r in receipts.values()}) == 1 for k in shared_keys),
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
        data["scope"] = (
            "five-model candidate v2 release comparison, no release verdict"
            if plan.five_way
            else "candidate v2 diagnostic only, independent validation pending"
        )
        data["candidate"] = receipts["public"]["candidate"]
    if plan.five_way:
        data["release"] = record(plan.manifest) | dict(
            schedules={stage: receipts[stage]["schedule"] for stage in stages}
        )
        data["concurrency_paired"] = concurrent_paired(rows["batch"], arms)
    target_sessions: dict[str, dict[str, tuple[str, int]]] = {}
    if plan.five_way:
        public_tasks = panel(expanded_roster(root, out, "public")[0], "public")
        target_sessions["public"] = {
            task["id"]: (f"b{width}-g{group}-target", wave_index)
            for width, group, block_tasks, _ in schedule_blocks(
                public_tasks, arms, "public", five_way=True
            )
            for wave_index, task in enumerate(block_tasks, 1)
        }
    data["bfcl_shape"] = {
        stage: tool_audit(root, run, stage, rows[stage], target_sessions=target_sessions.get(stage))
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
    summary: Row = dict(
        report=str(path),
        sha256=sha256_file(path),
        roster=receipts["public"]["roster"],
        stages=list(stages),
        scope=data["scope"],
    )
    if plan.five_way:
        summary.update(arms=arms, manifest=plan.manifest_sha256)
    return summary
