from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from bitdraft.data import sources
from bitdraft.data.audit import audit_bank
from bitdraft.data.writer import load_bank
from bitdraft.io import canonical_json, file_ref, sha256_bytes, sha256_file

from .glimmer_bank import (
    LEDGER,
    PROTECTION,
    SOURCES,
    TOKEN_ROWS,
    annotate,
    identity_set,
    quotas,
    source_inputs,
    validate_settings,
)
from .glimmer_parity import BINARY, TARGET_PIN
from .glimmer_review import REPORT, ROOT, SPEC, Row, check_pin, require
from .glimmer_tokens import BANK, TRAIN

SIZES = (1000, 3000, 10000, 100000)
FILES = {
    "train.jsonl",
    "calibration.jsonl",
    "train-protection.json",
    "calibration-protection.json",
    *(f"screen-{n}.jsonl" for n in SIZES[:-1]),
}


def verify_files(folder: Path, pin: str) -> None:
    check_pin(folder / "manifest.json", pin)
    data = json.loads((folder / "manifest.json").read_bytes())
    require(
        set(data["files"]) == FILES
        and data["schema"] == "glimmer-candidates-v2"
        and data["prior"] == REPORT
        and data["sources"] == SOURCES
        and data["decisions"] == LEDGER
        and data["protection"] == PROTECTION
        and data["train_input"] == TRAIN
        and data["token_rows"] == TOKEN_ROWS
        and data["historical_isolation"] is False
        and data["generated_answers"] is False,
        "unexpected manifest",
    )
    for name, digest in data["files"].items():
        check_pin(folder / name, digest)
    with (folder / "train.jsonl").open("rb") as train:
        prefix = hashlib.sha256()
        i = 0
        for i, line in enumerate(train, 1):
            prefix.update(line)
            if i in SIZES[:-1]:
                require(
                    data["files"][f"screen-{i}.jsonl"] == prefix.hexdigest(), "screen prefix drift"
                )
        require(i == 100000, "train size")


def distribution(rows: list[Row], spec: Row) -> Row:
    n = len(rows)
    require(
        Counter((r["category"], r["thinking"], "sampling" in r) for r in rows) == quotas(spec, n),
        "quota drift",
    )
    lengths = sorted(r["input_tokens"] for r in rows)
    input_weights: Counter[str] = Counter()
    cap_weights: Counter[str] = Counter()
    buckets: Counter[int] = Counter()
    modes: Counter[str] = Counter()
    for r in rows:
        input_weights[r["category"]] += r["input_tokens"]
        cap_weights[r["category"]] += r["output_cap"]
        buckets[sum(r["input_tokens"] >= v for v in (256, 512, 1024, 2048, 4096, 8192))] += 1
        modes["multi"] += any(m["role"] == "assistant" for m in r["messages"])
        modes["tool_result"] += any(m["role"] == "tool" for m in r["messages"])
        modes["sampled"] += "sampling" in r
        modes["thinking"] += r["thinking"]
    return dict(
        rows=n,
        inputs=sum(lengths),
        caps=cap_weights.total(),
        median=lengths[n // 2],
        p95=lengths[n * 95 // 100],
        maximum=max(lengths),
        length_bins=dict(buckets),
        modes=dict(modes),
        input_by_category=dict(input_weights),
        cap_by_category=dict(cap_weights),
        sources=dict(Counter(r["source"] for r in rows)),
        categories=dict(Counter(r["category"] for r in rows)),
    )


def gap(a: Row, b: Row, field: str, base: str = "rows") -> float:
    return max(
        float(abs(a[field].get(k, 0) / a[base] - b[field].get(k, 0) / b[base]))
        for k in set(a[field]) | set(b[field])
    )


def qualify(stats: dict[int, Row]) -> None:
    full = stats[100000]
    for n in SIZES[:-1]:
        sub = stats[n]
        require(
            gap(sub, full, "categories") == 0 and gap(sub, full, "cap_by_category", "caps") < 1e-10,
            "domain or cap mix",
        )
        for field in ("modes", "length_bins", "sources", "input_by_category"):
            delta = gap(sub, full, field, "inputs" if field == "input_by_category" else "rows")
            require(delta <= 0.02, f"{n} {field} differs by {delta}")
        require(abs(sub["inputs"] * 100000 / (n * full["inputs"]) - 1) <= 0.03, "mean length drift")


def bind(
    rows: list[Row], role: str, folder: Path, lookup: dict[int, tuple[str, int, str]], spec: Row
) -> set[str]:
    identities = set()
    pin = file_ref(folder / f"{role}-protection.json", folder)
    for i, r in enumerate(rows):
        sources.validate_source(r)
        validate_settings(r, spec)
        ordinal = r["bank_ordinal"]
        require(
            ordinal not in lookup and 1 <= ordinal <= 500000 and r["protection"] == pin,
            "ordinal or protection",
        )
        lookup[ordinal] = (role, i, sha256_bytes(canonical_json(r)))
        identities.update(identity_set(r))
    return identities


def replay(folder: Path, lookup: dict[int, tuple[str, int, str]]) -> None:
    pins = {k: file_ref(folder / f"{k}-protection.json", folder) for k in ("train", "calibration")}
    with (
        (BANK / "train.jsonl").open("rb") as src,
        (ROOT / "review2/decisions.jsonl").open() as ledger,
        (ROOT / "tokenized/tokens.jsonl").open() as tok,
    ):
        for ordinal, (line, v, t) in enumerate(zip(src, ledger, tok, strict=True), 1):
            if ordinal not in lookup:
                continue
            role, i, digest = lookup.pop(ordinal)
            name, n, rh, th = json.loads(t)
            key, state = json.loads(v)
            raw = json.loads(line)
            require(
                name == key == raw["id"]
                and state in {"original", "document", "terminal", "tool"}
                and 0 < n <= 16384
                and n + raw["output_cap"] <= 18432,
                "ineligible source",
            )
            rebuilt = annotate(raw, n, rh, th) | dict(
                protection=pins[role],
                audit_path=state,
                bank_ordinal=ordinal,
                bank_stage=raw["stage"],
                bank_order=raw["order"],
                stage=i // 1000,
                order=i % 1000,
            )
            require(
                sha256_bytes(canonical_json(rebuilt)) == digest,
                "selected row differs from audited source",
            )
    require(not lookup, "unbound source records")


def verify(folder: Path, pin: str, parity: Path, out: Path) -> None:
    verify_files(folder, pin)
    blocked = source_inputs()
    spec = json.loads(SPEC.read_bytes())
    stats = {}
    lookup: dict[int, tuple[str, int, str]] = {}
    names = {}
    excludes = {}
    for role, count in [("calibration", 64), ("train", 100000)]:
        path = folder / f"{role}.jsonl"
        quality = audit_bank(path)
        require(
            quality["status"] == "passed"
            and all(
                quality[k] == count
                for k in (
                    "records",
                    "unique_ids",
                    "unique_groups",
                    "unique_prompts",
                    "unique_texts",
                )
            ),
            f"{role} audit rejected",
        )
        print("strict audit passed", role, count, flush=True)
        rows, excludes[role] = load_bank(path, "train", 0, order="bank")
        require(len(rows) == count, "writer row count")
        names[role] = bind(rows, role, folder, lookup, spec)
        if role == "train":
            for n in SIZES:
                stats[n] = distribution(rows[:n], spec)
            qualify(stats)
        else:
            require(
                Counter(r["category"] for r in rows)
                == {
                    k.split("/")[0]: v for k, v in spec["production"]["calibration_quotas"].items()
                },
                "reserve quotas",
            )
        del rows
    for k, other in [("train", "calibration"), ("calibration", "train")]:
        require(
            excludes[k] == blocked | names[other] and names[k].isdisjoint(excludes[k]),
            "split overlap",
        )
    replay(folder, lookup)
    print("replayed 100064 rows", flush=True)
    print("distribution", json.dumps(stats), flush=True)
    receipt = json.loads((parity / "receipt.json").read_bytes())
    require(
        receipt
        == dict(
            bank=pin,
            rows=100064,
            reserve_scan=True,
            target=TARGET_PIN,
            native=sha256_file(BINARY),
            issues=0,
        )
        and (parity / "issues.jsonl").read_bytes() == b"",
        "missing parity evidence",
    )
    verify_files(folder, pin)
    report = canonical_json(
        dict(
            manifest=pin,
            stats=stats,
            parity=receipt,
            scope="recovered-prompt-checks",
            historical_isolation=False,
            answer_audit=False,
            training_ready=False,
        )
    )
    with out.open("xb") as f:
        f.write(report)
    print("PROMPT_CHECKS_PASSED", sha256_bytes(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    parser.add_argument("parity", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.folder, args.digest, args.parity, args.out)
