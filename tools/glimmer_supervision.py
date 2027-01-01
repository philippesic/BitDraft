from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from bitdraft.io import sha256_file

from .glimmer_answers import SCHEMA, groups
from .glimmer_bank import LEDGER, MANIFEST, QUALIFIED, TRAIN_PIN, train_lines
from .glimmer_probe_data import admitted
from .glimmer_refill import SIZE, cell, save
from .glimmer_review import ROOT, SPEC, Row, check_pin, require
from .glimmer_tokens import BANK, TRAIN
from .glimmer_verify import distribution, qualify, verify_files

REPORT_PIN = "2f65ab382f74ad83fcb2a7f335ef0d2cb24067c66e487af52ff1349fb2834a78"
CODES = {
    "X": "excluded_by_prompt_review",
    "U": "unselected_after_prompt_review",
    "C": "calibration_reserved",
    "P": "train_pending_capture",
    "Q": "train_quarantined",
    "D": "train_draft_only",
    "E": "train_passed_automatic_checks",
}


def states(audit: Row) -> dict[int, str]:
    quarantine = set(audit["quarantine"])
    draft_only = set(audit["draft_only"])
    return {
        index: "Q" if j in quarantine else "D" if j in draft_only else "E"
        for j, index in enumerate(audit["train_indices"])
    }


def window_mix(caps: Counter[str], usable: Row) -> Row:
    total = usable["all"]["d3_windows"]
    mix: Row = {}
    for key, budget in sorted(caps.items()):
        windows = usable.get(key, {}).get("d3_windows", 0)
        require(windows > 0, f"missing supervision for {key}")
        planned = budget / caps.total()
        realized = windows / total
        mix[key] = dict(
            train_cap_share=planned,
            dev_window_share=realized,
            multiplier_for_uniform_windows=planned / realized,
        )
    require(sum(usable[key]["d3_windows"] for key in caps) == total, "unmatched supervision")
    return mix


def inventory(
    raw: Iterable[bytes], ledger: Iterable[bytes], selected: dict[int, tuple[str, str]]
) -> str:
    digest = hashlib.sha256()
    result = []
    for ordinal, (line, decision) in enumerate(zip(raw, ledger, strict=True), 1):
        digest.update(line)
        key, state = json.loads(decision)
        require(key == json.loads(line)["id"], "ledger ID drift")
        eligible = state in {"original", "document", "terminal", "tool"}
        if ordinal in selected:
            expected, code = selected.pop(ordinal)
            require(eligible and expected == key, "selected excluded or mismatched prompt")
        else:
            code = "U" if eligible else "X"
        result.append(code)
    require(not selected and len(result) == 500000 and digest.hexdigest() == TRAIN, "pool drift")
    return "".join(result)


def verify(root: Path, attempts: Path, screen: Path, output: Path) -> None:
    verify_files(QUALIFIED, MANIFEST)
    ledger = ROOT / "review2/decisions.jsonl"
    report = ROOT / "qualified-report.json"
    check_pin(ledger, LEDGER)
    check_pin(report, REPORT_PIN)
    full, dev = [json.loads(p.read_bytes()) for p in (attempts, screen)]
    require(full["schema"] == dev["schema"] == SCHEMA, "wrong audit version")
    accepted = admitted(root, full["expected"], full)
    active = admitted(root, SIZE, dev)
    status = states(full)
    require(
        len(active) == SIZE
        and active.items() <= accepted.items()
        and full["runtime_digest"] == dev["runtime_digest"]
        and states(dev) == {i: status[i] for i in active}
        and {p.name for p in root.iterdir() if p.name.isdigit()} == {f"{i:06d}" for i in status},
        "capture coverage or eligibility drift",
    )
    selected: dict[int, tuple[str, str]] = {}
    caps: Counter[str] = Counter()
    lines = train_lines(True)
    for index, line in enumerate(lines):
        row = json.loads(line)
        require(
            row["role"] == "train" and row["stage"] * 1000 + row["order"] == index, "TRAIN order"
        )
        selected[row["bank_ordinal"]] = row["id"], status.get(index, "P")
        caps[groups(row)[-1]] += row["output_cap"]
    for line in (QUALIFIED / "calibration.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        require(row["role"] == "train", "calibration role")
        selected[row["bank_ordinal"]] = row["id"], "C"
    require(len(selected) == 100064, "duplicate or missing ordinals")
    rows = [json.loads(lines[i]) for i in active]
    for slot, (index, row) in enumerate(zip(active, rows, strict=True)):
        require(
            (index == slot or (index >= SIZE and status.get(slot) == "Q"))
            and cell(row) == cell(json.loads(lines[slot])),
            "changed slot or quota",
        )
    spec = json.loads(SPEC.read_bytes())
    stats = {int(k): v for k, v in json.loads(report.read_bytes())["stats"].items()}
    for n in (1000, SIZE):
        stats[n] = distribution(rows[:n], spec)
        stats[n]["length_bins"] = {str(k): v for k, v in stats[n]["length_bins"].items()}
    qualify(stats)
    with (BANK / "train.jsonl").open("rb") as raw, ledger.open("rb") as decisions:
        codes = inventory(raw, decisions, selected)
    totals = Counter(codes)
    counts = {name: totals[code] for code, name in CODES.items()}
    save(
        output,
        dict(
            schema="glimmer-supervision-inventory-v1",
            policy=SCHEMA,
            manifest=MANIFEST,
            pool_sha256=TRAIN,
            train_sha256=TRAIN_PIN,
            ledger_sha256=LEDGER,
            attempts_sha256=sha256_file(attempts),
            screen_sha256=sha256_file(screen),
            codes=CODES,
            status_in_pool_order=codes,
            counts=counts,
            d3_mix=window_mix(caps, dev["usable"]),
            screen_distribution={str(n): stats[n] for n in (1000, SIZE)},
            semantic_quality_verified=False,
            historical_isolation=False,
        ),
    )
    print("INVENTORY_OK", counts, sha256_file(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bind checked Glimmer supervision to the 500K pool"
    )
    for key in ("root", "attempts", "screen", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.root, args.attempts, args.screen, args.output)
