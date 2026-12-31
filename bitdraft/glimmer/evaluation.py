from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from bitdraft.glimmer.workspace import CATALOG
from bitdraft.io import (
    Record,
    integer,
    number,
    read_json,
    record,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
)

CONTROL = "1180a9b937bfc23db3ccc2bfbaf7a8a9758724ff3e83ed3c88dc66b0ec5dd59b"
INDEX = "8ede5ed3199d05e0a41631651610bc54d78b8732f4b3ebf4d4000302b72fa516"


def _tokens(value: object, n: int) -> list[int]:
    ids = [integer(x) for x in sequence(value)]
    if len(ids) != n or any(x < 0 or x >= 202048 for x in ids):
        raise ValueError("invalid Glimmer token IDs or length")
    return ids


def prefix_metrics(row: Record, labels: list[int]) -> dict[str, int]:
    n = len(labels)
    if n not in (3, 5) or n + 1 != integer(row["width"]):
        raise ValueError("expected actual width 4 or 6")
    selected = _tokens(row["selector"], n)
    unary = _tokens(row["unary"], n)
    candidates = sequence(row["candidates"])
    decisions = sequence(row["decisions"])
    first = plain = best = n
    for i, (ids, values, label) in enumerate(zip(candidates, decisions, labels, strict=True)):
        options = _tokens(ids, 16)
        scores = [number(x) for x in sequence(values)]
        if len(set(options)) != 16 or len(scores) != 16:
            raise ValueError("malformed top-16 selector row")
        if options[scores.index(max(scores))] != selected[i]:
            raise ValueError("selector walk changed")
        if unary[i] != label:
            plain = min(plain, i)
        if selected[i] != label:
            first = min(first, i)
        if label not in options:
            best = min(best, i)
    if plain > best:
        raise ValueError("unary match missing from candidates")
    return dict(
        starts=1,
        unary=plain,
        selected=first,
        ceiling=best,
        full=int(first == n),
        covered_miss=int(first < best),
        absent_miss=int(first == best < n),
    )


def _score(
    path: Path, entries: dict[str, Record], control: bool
) -> dict[str, dict[str, dict[str, int]]]:
    rows = [record(json.loads(line)) for line in path.read_text().splitlines()]
    expected = [(k, w) for k in reversed(entries) for w in (4, 6)]
    if [(r["key"], r["width"]) for r in rows] != expected:
        raise ValueError("incomplete or reordered replay grid")
    summary: dict[str, dict[str, Counter[str]]] = {"d3": {}, "d5": {}}
    fingerprint = []
    for (key, width), row in zip(expected, rows, strict=True):
        entry = entries[key]
        if row["fixture"] != record(entry["hashes"])[str(width)]:
            raise ValueError("capture mismatch")
        labels = _tokens(sequence(entry["labels"])[: width - 1], width - 1)
        values = prefix_metrics(row, labels)
        group = summary[f"d{width - 1}"]
        for scope in ("all", key.split("-")[0]):
            group.setdefault(scope, Counter()).update(values)
        fingerprint.append(
            [
                key,
                width,
                *[
                    row[field]
                    for field in ("hidden", "anchor", "logits", "lattice", "selector", "unary")
                ],
            ]
        )
    digest = sha256_bytes(json.dumps(fingerprint, separators=(",", ":")).encode())
    if control and digest != CONTROL:
        raise ValueError("raw replay fingerprint changed")
    return {
        depth: {name: dict(totals) for name, totals in streams.items()}
        for depth, streams in summary.items()
    }


def evaluate(directory: Path) -> Record:
    index = CATALOG / "workflows/recovery/selector-cuda/index.json"
    if sha256_file(index) != INDEX:
        raise ValueError("unexpected replay grid")
    grid = record(read_json(index))
    entries = {
        k: record(v)
        for name in ("leaves", "padded", "long")
        for k, v in record(record(grid[name])["entries"]).items()
    }
    receipt = record(read_json(directory / "receipt.json"))
    pin = (directory / "pin").read_text().strip()
    if string(receipt["candidate"]) != pin or receipt["index"] != INDEX:
        raise ValueError("replay receipt mismatch")
    hashes = {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in (directory / "evidence.sha256").read_text().splitlines()
        )
    }
    for name in ("receipt.json", "pin", "candidate.jsonl", "raw.jsonl"):
        if sha256_file(directory / name) != hashes.get(name):
            raise ValueError(f"replay evidence changed: {name}")
    return {
        "candidate_sha256": pin,
        **{
            arm: _score(directory / f"{arm}.jsonl", entries, arm == "raw")
            for arm in ("raw", "candidate")
        },
    }
