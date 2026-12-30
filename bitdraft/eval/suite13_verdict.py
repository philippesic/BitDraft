from pathlib import Path
from typing import Any

import bitdraft.data.isolation as isolation
from bitdraft.eval.compare import code_digest
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import (
    HEX64,
    Row,
    qualification,
    require,
    verify_runtime_files,
    waves,
)
from bitdraft.eval.suite13_data import DEV_CAPS
from bitdraft.eval.suite13_run import (
    WSP_EXPORT_SCHEMA,
    WSP_VERIFY_SCHEMA,
    ReleasePlan,
    panel,
    release_plan,
    schedule_blocks,
    stage_rows,
)
from bitdraft.eval.suite13_stats import Sample, concurrent_paired, subset
from bitdraft.eval.suite13_v2 import expanded_roster
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    integer,
    number,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)

VERDICT_V2_SCHEMA = "bitdraft-1.3-nvfp4-verdict-v2"
POLICY_V2_SCHEMA = "bitdraft-1.3-nvfp4-policy-v2"
POLICY_KEYS = frozenset(
    {
        "schema",
        "approved",
        "approved_by",
        "approved_at",
        "candidate_arm",
        "workloads",
        "concurrency",
        "notes",
    }
)
RULE_KEYS = frozenset({"metric", "bound", "min", "max"})
BOUND_TYPES = frozenset(
    {"estimate", "ci95_lower", "ci95_upper", "simultaneous95_lower", "simultaneous95_upper"}
)
TRAINED_ARMS = ("higher_precision", "one_bit_competitor", "bitdraft")
PUBLIC_SCENARIOS = tuple(DEV_CAPS)
GATED_WIDTHS = frozenset({"1", "2", "4"})
SHARED_STAGE_KEYS = (
    "gpu",
    "models",
    "sampler",
    "roster",
    "inputs",
    "release_schema",
    "release_manifest",
    "shortlists",
    "witnesses",
    "candidate",
    "histories",
    "pending",
    "workloads",
    "isolation",
    "runtime",
    "code_sha256",
)


def _verify_isolation_receipt(
    root: Path, iso_rel: str, iso_sha: str, clearance: isolation.Clearance
) -> None:
    iso_path = (root / iso_rel).resolve()
    require(iso_path.is_relative_to(root), "isolation_receipt escapes artifact root")
    require(sha256_file(iso_path) == iso_sha, "isolation_receipt sha256 mismatch")
    if iso_sha == clearance.digest:
        return
    raw_receipt = read_json(iso_path)
    spec_path = isolation.pinned(raw_receipt["spec"], iso_path.parent)
    raw_spec = read_json(spec_path)
    current_like: Record = {
        "receipt": file_ref(iso_path, isolation.CURRENT.parent),
        "inventory": isolation.inventory_hashes(raw_spec),
    }
    if raw_spec.get("schema") == isolation.POLICY_V2 and "gate_links_digests" in raw_receipt:
        current_like["gate_links"] = raw_receipt["gate_links_digests"]
    reviewed = isolation.ReviewReceipt(current_like)
    reviewed.suite("public")
    reviewed.suite("batch")
    for group in isolation.GROUPS:
        require(
            set(reviewed.inventory[group]) <= set(clearance.inventory[group]),
            f"trained arm isolation_receipt not covered by active clearance: {group}",
        )


def _verify_verdict_provenance(
    root: Path, plan: ReleasePlan, clearance: isolation.Clearance
) -> Record:
    require(plan.manifest is not None, "missing release manifest metadata")
    assert plan.manifest is not None
    arms_meta = record(plan.manifest["arms"])
    verified: Record = {}
    for arm in TRAINED_ARMS:
        arm_meta = record(arms_meta[arm])
        training = record(arm_meta["training"])
        require(
            "provenance" in training and training["provenance"] is not None,
            f"verdict requires pinned provenance receipts for {arm}",
        )
        prov = record(training["provenance"])
        require("train_result" in prov, f"verdict requires pinned train_result for {arm}")
        require(
            "isolation_receipt" in prov,
            f"verdict requires pinned isolation_receipt for {arm}",
        )
        if plan.witnesses[arm] == "wsp":
            require(
                "wsp_export" in prov and "wsp_verify" in prov,
                f"verdict requires wsp_export and wsp_verify for {arm}",
            )
            we_rec = record(prov["wsp_export"])
            wv_rec = record(prov["wsp_verify"])
            require(
                we_rec.get("schema") == WSP_EXPORT_SCHEMA
                and wv_rec.get("schema") == WSP_VERIFY_SCHEMA
                and we_rec.get("sha256") != wv_rec.get("sha256"),
                f"verdict requires distinct typed wsp_export and wsp_verify receipts for {arm}",
            )
            gguf_rec = record(arm_meta["gguf"])
            bc = integer(gguf_rec["block_count"])
            expected_packed = 1 + 4 * bc
            require(
                bc > 0
                and integer(we_rec["packed_matrices"]) == expected_packed
                and integer(wv_rec["packed_matrices"]) == expected_packed,
                f"verdict requires WSP packed_matrices == {expected_packed} for {arm}",
            )
        else:
            require(
                "wsp_export" not in prov and "wsp_verify" not in prov,
                f"non-WSP arm {arm} cannot carry WSP provenance receipts",
            )
        iso_rec = record(prov["isolation_receipt"])
        tr_rec = record(prov["train_result"])
        iso_sha = string(iso_rec["sha256"])
        tr_iso = tr_rec.get("isolation_receipt_sha256")
        require(
            isinstance(tr_iso, str) and bool(HEX64.fullmatch(tr_iso)),
            f"verdict requires non-null 64-hex train_result isolation_receipt_sha256 for {arm}",
        )
        require(
            tr_iso == iso_sha,
            f"train_result isolation_receipt_sha256 disagrees with isolation_receipt for {arm}",
        )
        _verify_isolation_receipt(
            root, string(iso_rec["path"]), string(iso_rec["sha256"]), clearance
        )
        verified[arm] = prov
    return verified


def _verify_stage_chronology(
    root: Path,
    out: Path,
    run: Path,
    stage: str,
    arms: list[str],
    complete: Record,
) -> list[Record]:
    tasks = panel(expanded_roster(root, out, stage)[0], stage)
    blocks = schedule_blocks(tasks, arms, stage, five_way=True)
    expected_schedule = [
        dict(
            width=width,
            group=group,
            arms=arm_order,
            count=len(block_tasks),
            plan=json_sha256(block_tasks),
        )
        for width, group, block_tasks, arm_order in blocks
    ]
    require(
        canonical_json(complete.get("schedule")) == canonical_json(expected_schedule),
        f"{stage} schedule differs from canonical balanced plan",
    )
    stage_dir = run / stage
    timeline: list[Record] = []
    prev_boot: str | None = None
    prev_birth: int | None = None
    prev_end: float | None = None
    for width, group, block_tasks, arm_order in blocks:
        wave_count = len(waves(block_tasks, width))
        for arm in arm_order:
            folder_name = f"b{width}-g{group}-{arm}"
            folder = stage_dir / folder_name
            owner_path = folder / "server-owner.json"
            require(owner_path.is_file(), f"missing server-owner.json in {stage}/{folder_name}")
            owner = read_json(owner_path)
            boot = string(owner["boot"])
            birth_raw = string(owner["birth"])
            require(birth_raw.isdigit(), f"invalid server process birth in {stage}/{folder_name}")
            birth = int(birth_raw)
            starts: list[float] = []
            ends: list[float] = []
            for wave_idx in range(wave_count):
                wave_rows = [
                    record(item)
                    for item in sequence(read_json(folder / f"{wave_idx}.json")["rows"])
                ]
                for item in wave_rows:
                    starts.append(number(item["start"]))
                    ends.append(number(item["end"]))
            require(bool(starts) and bool(ends), f"missing timestamps in {stage}/{folder_name}")
            min_start = min(starts)
            max_end = max(ends)
            require(min_start < max_end, f"non-positive span in {stage}/{folder_name}")
            if prev_boot is not None:
                require(boot == prev_boot, f"{stage} sessions spanned multiple host boots")
                assert prev_birth is not None and prev_end is not None
                require(
                    prev_birth <= birth,
                    f"{stage} session {folder_name} launched out of chronological order",
                )
                require(
                    prev_end <= min_start,
                    f"{stage} session {folder_name} overlapped or ran out of schedule order",
                )
            prev_boot = boot
            prev_birth = birth
            prev_end = max_end
            timeline.append(
                {
                    "session": folder_name,
                    "width": width,
                    "group": group,
                    "arm": arm,
                    "start": min_start,
                    "end": max_end,
                    "birth": birth,
                }
            )
    return timeline


def _extract_bound(interval_entry: Record, bound: str) -> float:
    if bound == "estimate":
        return number(interval_entry["estimate"])
    if bound == "ci95_lower":
        return number(sequence(interval_entry["ci95"])[0])
    if bound == "ci95_upper":
        return number(sequence(interval_entry["ci95"])[1])
    if bound == "simultaneous95_lower":
        return number(sequence(interval_entry["simultaneous95"])[0])
    if bound == "simultaneous95_upper":
        return number(sequence(interval_entry["simultaneous95"])[1])
    raise ValueError(f"unsupported bound: {bound}")


def _parse_rules(
    raw_rules: list[object], scope: str, available_metrics: set[str]
) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for item in raw_rules:
        rule = record(item)
        require(set(rule) <= RULE_KEYS, f"unexpected rule keys in {scope}")
        metric = string(rule["metric"])
        require(metric in available_metrics, f"unknown metric {metric} in {scope}")
        bound = string(rule["bound"])
        require(bound in BOUND_TYPES, f"unsupported bound {bound} in {scope}")
        min_val = number(rule["min"]) if rule.get("min") is not None else None
        max_val = number(rule["max"]) if rule.get("max") is not None else None
        require(
            min_val is not None or max_val is not None,
            f"rule for {metric} in {scope} requires min or max threshold",
        )
        if min_val is not None and max_val is not None:
            require(min_val <= max_val, f"invalid min > max for {metric} in {scope}")
        parsed.append({"metric": metric, "bound": bound, "min": min_val, "max": max_val})
    return parsed


def verdict_v2(
    artifacts: Path,
    prepared: Path,
    run_dir: Path,
    release_manifest: Path,
    policy_path: Path,
    output: Path,
    *,
    runtime: Path | None = None,
) -> Record:
    root = artifacts.resolve()
    out = prepared.resolve()
    run = run_dir.resolve()
    spec = release_manifest.resolve()
    policy_file = policy_path.resolve()
    dest = output.resolve()
    require(not dest.exists(), "verdict output must be new; preserve prior attempts")

    plan = release_plan(root, spec, v2=True, runtime=runtime)
    require(plan.five_way, "verdict requires a five-model release-v2 manifest")
    require(plan.runtime is not None, "verdict requires a qualified manifest-backed runtime")
    assert plan.runtime is not None and plan.manifest_sha256 is not None
    rt = plan.runtime
    verify_runtime_files(rt)
    sampler_sha = qualification(root, rt.sampler_dir, runtime=rt)

    clearance = isolation.Clearance()
    public_iso = clearance.suite("public")
    batch_iso = clearance.suite("batch")
    require(public_iso == batch_iso == clearance.digest, "inconsistent isolation clearance")

    provenance = _verify_verdict_provenance(root, plan, clearance)

    public_rows = stage_rows(root, out, run, "public", spec, False, v2=True, runtime=runtime)
    batch_rows = stage_rows(root, out, run, "batch", spec, False, v2=True, runtime=runtime)
    require(len(public_rows) == 428 * 5, "incomplete public evidence")
    require(len(batch_rows) == 32 * 4 * 5, "incomplete batch evidence")

    public_complete = read_json(run / "public/complete.json")
    batch_complete = read_json(run / "batch/complete.json")
    current_code = code_digest()
    for key in SHARED_STAGE_KEYS:
        require(key in public_complete and key in batch_complete, f"missing receipt key: {key}")
        require(
            canonical_json(public_complete[key]) == canonical_json(batch_complete[key]),
            f"cross-stage drift: {key}",
        )
    require(public_complete["sampler"] == sampler_sha, "sampler receipt mismatch")
    require(public_complete["isolation"] == clearance.digest, "isolation receipt mismatch")
    require(public_complete["code_sha256"] == current_code, "code_sha256 mismatch")

    arms = list(plan.models)
    chronology: dict[str, list[Record]] = {
        "public": _verify_stage_chronology(root, out, run, "public", arms, public_complete),
        "batch": _verify_stage_chronology(root, out, run, "batch", arms, batch_complete),
    }

    workload_paired: dict[str, Row] = {
        scenario: Sample(subset(public_rows, scenario=scenario), arms).intervals()
        for scenario in PUBLIC_SCENARIOS
    }
    concurrency_all: Row = concurrent_paired(batch_rows, arms)
    sample_metrics = set(workload_paired[PUBLIC_SCENARIOS[0]])
    conc_metrics = set(concurrency_all["1"])

    require(policy_file.is_file(), f"missing release policy: {policy_path}")
    policy_sha = sha256_file(policy_file)
    policy = read_json(policy_file)
    require(policy.get("schema") == POLICY_V2_SCHEMA, "unsupported release policy schema")
    require(set(policy) <= POLICY_KEYS, "unexpected keys in release policy")
    require(type(policy.get("approved")) is bool, "policy approved must be an explicit boolean")
    if "candidate_arm" in policy and policy["candidate_arm"] is not None:
        require(
            string(policy["candidate_arm"]) == "bitdraft",
            "policy candidate_arm must be bitdraft",
        )

    raw_workloads = (
        record(policy.get("workloads", {})) if policy.get("workloads") is not None else {}
    )
    require(
        set(raw_workloads) <= set(PUBLIC_SCENARIOS),
        "unsupported workload scenario in release policy",
    )
    raw_conc = (
        record(policy.get("concurrency", {})) if policy.get("concurrency") is not None else {}
    )
    require(
        "8" not in raw_conc,
        "B8 concurrency is exploratory and cannot carry a release threshold",
    )
    require(
        set(raw_conc) <= GATED_WIDTHS,
        "unsupported concurrency width in release policy",
    )

    workload_rules = {
        scenario: _parse_rules(sequence(rules), f"workload:{scenario}", sample_metrics)
        for scenario, rules in sorted(raw_workloads.items())
    }
    conc_rules = {
        width: _parse_rules(sequence(rules), f"concurrency:{width}", conc_metrics)
        for width, rules in sorted(raw_conc.items())
    }
    total_rules = sum(len(v) for v in workload_rules.values()) + sum(
        len(v) for v in conc_rules.values()
    )

    approved = policy["approved"] is True
    approved_by = policy.get("approved_by")
    has_approver = isinstance(approved_by, str) and bool(approved_by.strip())

    checks: list[Record] = []
    reasons: list[str] = []
    if not approved or not has_approver or total_rules == 0:
        passed = False
        reasons.append("unapproved release criteria")
    else:
        for scenario, rules in workload_rules.items():
            for rule in rules:
                metric = string(rule["metric"])
                bound = string(rule["bound"])
                observed = _extract_bound(record(workload_paired[scenario][metric]), bound)
                min_v = rule["min"]
                max_v = rule["max"]
                ok = (min_v is None or observed >= min_v) and (max_v is None or observed <= max_v)
                reason = (
                    None
                    if ok
                    else f"workload {scenario} {metric} ({bound}={observed:.6f}) failed threshold"
                )
                checks.append(
                    {
                        "scope": "workload",
                        "scenario": scenario,
                        "metric": metric,
                        "bound": bound,
                        "observed": observed,
                        "min": min_v,
                        "max": max_v,
                        "passed": ok,
                    }
                )
                if reason is not None:
                    reasons.append(reason)
        for width, rules in conc_rules.items():
            for rule in rules:
                metric = string(rule["metric"])
                bound = string(rule["bound"])
                observed = _extract_bound(record(concurrency_all[width][metric]), bound)
                min_v = rule["min"]
                max_v = rule["max"]
                ok = (min_v is None or observed >= min_v) and (max_v is None or observed <= max_v)
                reason = (
                    None
                    if ok
                    else f"concurrency B{width} {metric} ({bound}={observed:.6f}) failed threshold"
                )
                checks.append(
                    {
                        "scope": "concurrency",
                        "width": integer(int(width)),
                        "metric": metric,
                        "bound": bound,
                        "observed": observed,
                        "min": min_v,
                        "max": max_v,
                        "passed": ok,
                    }
                )
                if reason is not None:
                    reasons.append(reason)
        passed = all(c["passed"] is True for c in checks)

    result: Record = {
        "schema": VERDICT_V2_SCHEMA,
        "passed": passed,
        "reasons": reasons,
        "policy": {
            "path": str(policy_file),
            "sha256": policy_sha,
            "schema": POLICY_V2_SCHEMA,
            "approved": approved,
            "approved_by": approved_by if has_approver else None,
            "approved_at": policy.get("approved_at"),
            "rules_count": total_rules,
        },
        "release_manifest_sha256": plan.manifest_sha256,
        "arms": arms,
        "runtime": public_complete["runtime"],
        "sampler_sha256": sampler_sha,
        "isolation_sha256": clearance.digest,
        "code_sha256": current_code,
        "provenance": provenance,
        "chronology": {
            stage: {
                "sessions": len(entries),
                "order": [e["session"] for e in entries],
            }
            for stage, entries in chronology.items()
        },
        "checks": checks,
        "exploratory": {
            "b8_note": "B8 has 4 waves and is exploratory only; parity is hard-gated in stage_rows",
            "b8": concurrency_all["8"],
        },
        "receipts": {
            "public": public_complete,
            "batch": batch_complete,
        },
    }
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "verdict-v2.json", result)
    return result
