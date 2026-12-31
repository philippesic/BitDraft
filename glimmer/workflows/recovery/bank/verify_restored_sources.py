from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import islice
from pathlib import Path

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

from bitdraft.data import sources
from bitdraft.data.bank import AMBIGUOUS_LICENSES
from bitdraft.data.protection import has_heldout_identity, has_heldout_record_identity, source_names
from bitdraft.io import sha256_file, write_json

SOURCES_DIR = ROOT / "artifacts/sources"
MANIFEST_PATH = SOURCES_DIR / "manifest-v1.json"
OUT_REPORT = ROOT / "artifacts/recovery/bank/source_verification_report.json"


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"missing manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest["files"]

    t0 = time.monotonic()
    verified_files = 0
    verified_companions = 0
    shard_checks: list[dict[str, object]] = []
    categories: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    issues: list[str] = []

    checked_comp: set[tuple[str, Path]] = set()
    for entry in files:
        kind = entry["kind"]
        role = entry["role"]
        rel = entry["local_rel"]
        path = SOURCES_DIR / rel
        if not path.is_file():
            issues.append(f"missing file: {rel}")
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            issues.append(f"sha256 mismatch on disk for {rel}: {actual} != {entry['sha256']}")
            continue

        if role == "companion":
            comp_name, comp_sha = sources.COMPANIONS[kind]
            if path.name != comp_name or actual != comp_sha:
                issues.append(f"companion mismatch for {kind}: {rel}")
            else:
                verified_companions += 1
            continue

        # Verify against bitdraft.data.sources.TRAINING_FILES & ADAPTERS
        sources.approved_file(kind, actual)
        if sources.is_excluded_13_train_source(kind, entry["repository"]):
            issues.append(f"excluded 1.3 source present: {kind}")
            continue
        adapter = sources.validate_source(
            {
                "kind": kind,
                "repository": entry["repository"],
                "revision": entry["revision"],
                "license": entry["license"],
            }
        )
        if kind in sources.COMPANIONS:
            ck = (kind, path.parent)
            if ck not in checked_comp:
                sources.verify_companion(kind, path.parent)
                checked_comp.add(ck)

        # Smoke-parse first 25 candidates from every single shard
        sample_count = 0
        heldout_hits = 0
        ctrl_hits = 0
        ambig_lic = 0
        for row in islice(adapter(path), 25):
            sample_count += 1
            categories[str(row["category"])] += 1
            lic = row.get("source_license") or entry["license"]
            if not isinstance(lic, str) or not lic.strip() or lic.strip() in AMBIGUOUS_LICENSES:
                ambig_lic += 1
            else:
                licenses[lic.strip()] += 1
            if has_heldout_record_identity(row) or has_heldout_identity(source_names(row)):
                heldout_hits += 1
            if sources.has_control_tokens(row["messages"], row.get("tools")):
                ctrl_hits += 1

        if sample_count == 0:
            issues.append(f"adapter yielded 0 rows for {rel}")
        if heldout_hits > 0:
            issues.append(f"heldout identity in smoke sample of {rel}: {heldout_hits}")
        if ambig_lic > 0:
            issues.append(f"ambiguous/missing license in smoke sample of {rel}: {ambig_lic}")

        verified_files += 1
        shard_checks.append(
            {
                "kind": kind,
                "local_rel": rel,
                "sha256": actual,
                "bytes": path.stat().st_size,
                "smoke_rows": sample_count,
                "control_token_rows": ctrl_hits,
            }
        )

    report = {
        "schema": "bitdraft-source-verification-v1",
        "status": "passed" if not issues and verified_files == 115 and verified_companions == 3 else "failed",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "verified_shards": verified_files,
        "verified_companions": verified_companions,
        "total_bytes": sum(int(s["bytes"]) for s in shard_checks),
        "smoke_categories": dict(sorted(categories.items())),
        "smoke_licenses": dict(sorted(licenses.items())),
        "issues": issues,
        "shards": shard_checks,
    }
    write_json(OUT_REPORT, report)
    print(
        f"SOURCE_VERIFY status={report['status']} shards={verified_files}/115 "
        f"companions={verified_companions}/3 issues={len(issues)} elapsed_s={report['elapsed_s']}",
        flush=True,
    )
    if issues:
        for msg in issues[:20]:
            print("ISSUE:", msg, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
