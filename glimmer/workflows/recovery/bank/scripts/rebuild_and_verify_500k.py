import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bitdraft.data.bank import select_production_bank
from bitdraft.io import file_ref, read_json, write_json

ROOT = Path("/home/philip/BitDraft")
SPEC = ROOT / "artifacts/bank-13-500k-spec.json"
TMP_OUT = ROOT / "artifacts/bank-13-500k-clean"
FINAL_OUT = ROOT / "artifacts/bank-13-500k"
OLD_OUT = ROOT / "artifacts/bank-13-500k-prev"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    if TMP_OUT.exists():
        shutil.rmtree(TMP_OUT)
    log("Step 1/4: Building clean 500K master prompt bank with full DEV+snapshot exclusions...")
    t0 = time.monotonic()
    res = select_production_bank(SPEC, TMP_OUT)
    log(f"Step 1/4 done in {(time.monotonic()-t0)/60:.1f}m: train={res.get('train_rows')} cal={res.get('calibration_rows')}")

    log("Step 2/4: Extracting 100K prefix and auditing...")
    train_100k = TMP_OUT / "train-100k.jsonl"
    with (TMP_OUT / "train.jsonl").open("r", encoding="utf-8") as src, train_100k.open("w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if i >= 100_000:
                break
            dst.write(line)
    audit_path = TMP_OUT / "audit-100k.json"
    subprocess.run(
        [sys.executable, "-m", "bitdraft", "bank-audit", str(train_100k), str(audit_path)],
        check=True,
    )
    audit = read_json(audit_path)
    assert audit["sensitive_rows"] == 0, f"sensitive_rows={audit['sensitive_rows']}"
    assert audit["heldout_rows"] == 0, f"heldout_rows={audit['heldout_rows']}"
    assert audit["control_tokens"] == 0, f"control_tokens={audit['control_tokens']}"
    assert audit["unique_ids"] == 100_000, f"unique_ids={audit['unique_ids']}"
    srcs = audit["sources"]
    assert srcs.get("open-swe-traces", 0) >= 2000, f"open-swe-traces too low: {srcs.get('open-swe-traces')}"
    assert srcs.get("nemotron-terminal", 0) >= 4000, f"nemotron-terminal too low: {srcs.get('nemotron-terminal')}"
    log(
        f"Step 2/4 PASS: 100,000 unique rows, 0 sensitive, 0 heldout, 0 control tokens; "
        f"agentic mix: open-swe-traces={srcs.get('open-swe-traces', 0)}, "
        f"swe-hero={srcs.get('swe-hero', 0)}, nemotron-terminal={srcs.get('nemotron-terminal', 0)}."
    )

    log("Step 3/4: Swapping clean bank into artifacts/bank-13-500k...")
    if OLD_OUT.exists():
        shutil.rmtree(OLD_OUT)
    if FINAL_OUT.exists():
        FINAL_OUT.rename(OLD_OUT)
    TMP_OUT.rename(FINAL_OUT)
    if OLD_OUT.exists():
        shutil.rmtree(OLD_OUT)

    log("Step 4/4: Running CPU isolation-1.3-v2 scan on clean 100K prefix + calibration...")
    old_spec_path = ROOT / "artifacts/suite13-428-v2-iso-final/spec-v2.json"
    old_spec = read_json(old_spec_path)
    old_dir = old_spec_path.parent
    iso_dir = ROOT / "artifacts/isolation13/bank-100k-audit"
    iso_dir.mkdir(parents=True, exist_ok=True)

    def rebind(ref: dict) -> dict:
        p = (old_dir / ref["path"]).resolve()
        return {"path": os.path.relpath(p, iso_dir), "sha256": ref["sha256"], "bytes": ref["bytes"]}

    new_spec = {
        "schema": old_spec["schema"],
        "snapshot": rebind(old_spec["snapshot"]),
        "gate_links": rebind(old_spec["gate_links"]),
        "banks": [rebind(x) for x in old_spec["banks"]],
        "dev": [rebind(x) for x in old_spec["dev"]],
        "streams": [rebind(x) for x in old_spec["streams"]],
        "workloads": [rebind(x) for x in old_spec["workloads"]],
    }
    for extra in (FINAL_OUT / "train-100k.jsonl", FINAL_OUT / "calibration.jsonl"):
        new_spec["banks"].append(file_ref(extra.resolve(), iso_dir))
    spec_out = write_json(iso_dir / "spec-v2.json", new_spec)

    scan_dir = iso_dir / "scan"
    if scan_dir.exists():
        shutil.rmtree(scan_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "bitdraft", "audit-isolation", str(spec_out), str(scan_dir)],
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 2):
        print(proc.stdout, proc.stderr, file=sys.stderr)
        raise SystemExit(proc.returncode)
    rep = read_json(scan_dir / "report.json")
    hard = rep["hard_groups"]
    findings = rep["findings"]
    new_hard = [
        (i, findings[i - 1]["train"], findings[i - 1]["benchmark"])
        for i in hard
        if not findings[i - 1]["train"].startswith("prior-")
    ]
    log(f"Step 4/4 DONE: groups={len(findings)} hard_total={len(hard)} new_hard={len(new_hard)}")
    if new_hard:
        log(f"FAIL: unexpected new hard collisions: {new_hard[:10]}")
        raise SystemExit(1)
    log("ALL CLEAN: 0 NEW HARD COLLISIONS")


if __name__ == "__main__":
    main()
