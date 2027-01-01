from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from bitdraft.io import canonical_json, sha256_bytes, sha256_file

from .glimmer_answers import SCHEMA, Exclusions, audit, protected_texts, qualified
from .glimmer_bank import MANIFEST, TRAIN_PIN, train_lines
from .glimmer_review import Row, require
from .glimmer_tokens import backend

SIZE = 3000
LIMIT = 220
Cell = tuple[str, bool, bool, int]


def cell(row: Row) -> Cell:
    return row["category"], row["thinking"], "sampling" in row, row["output_cap"]


def checkable(row: Row) -> bool:
    if row["category"] == "tools":
        return bool(row["tools"])
    if row["category"] == "structured" and row["subtype"] == "structured_output":
        text = row["messages"][-1]["content"]
        return bool(re.search(r"\bjson\b", text, re.I)) and not re.search(
            r"\b(xml|yaml)\b", text, re.I
        )
    return True


def rank(row: Row) -> tuple[str, str, str, bool, int, int]:
    return (
        row["source"],
        row["subtype"],
        row["convention"],
        any(m["role"] == "tool" for m in row["messages"]),
        sum(m["role"] == "assistant" for m in row["messages"]),
        row["input_tokens"],
    )


def choose(
    source: Row, candidates: dict[int, tuple[str, str, str, bool, int, int]], retries: int = 0
) -> int:
    target = rank(source)
    require(bool(candidates), "exhausted qualified TRAIN cell")
    return min(
        candidates,
        key=lambda i: (
            retries >= 5
            and source["category"] == "structured"
            and candidates[i][1] == "extraction",
            retries < 2 and candidates[i][0] != target[0],
            retries < 2 and candidates[i][1] != target[1],
            candidates[i][2] != target[2],
            candidates[i][3] != target[3],
            abs(candidates[i][4] - target[4]),
            abs(candidates[i][5] - target[5]),
            i,
        ),
    )


def save(path: Path, value: object) -> None:
    with path.open("xb") as out:
        out.write(canonical_json(value))


def fill(root: Path, binary: Path, base: Path, out: Path, pilot: bool) -> None:
    from .glimmer_capture import generate_indices

    original = json.loads(base.read_bytes())
    indices = list(range(SIZE))
    require(
        original["schema"] == SCHEMA
        and original["manifest"] == MANIFEST
        and original["train_sha256"] == TRAIN_PIN
        and original["train_indices"] == indices
        and original["feature_checks"]
        and original["complete"]
        and not original["invalid"],
        "expected a complete verified 3K prefix",
    )
    rows, files = qualified(indices)
    seals = {f"{i:06d}": (root / f"{i:06d}/row.sha256").read_text().strip() for i in indices}
    require(
        original["sealed_rows_sha256"] == sha256_bytes(canonical_json(seals)),
        "original inventory drift",
    )
    sample = json.loads((root / "000000/row.json").read_bytes())
    require(sha256_file(binary) == sample["provenance"]["helper"], "different teacher binary")
    pending = set(original["quarantine"])
    require(pending.issubset(indices), "bad rejected slots")
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "indices.json").exists(), "already filled")
    pool: dict[Cell, dict[int, tuple[str, str, str, bool, int, int]]] = defaultdict(dict)
    wanted = {cell(rows[i]) for i in pending}
    for i, line in enumerate(train_lines(True)):
        if i >= SIZE:
            item = json.loads(line)
            if cell(item) in wanted and checkable(item):
                pool[cell(item)][i] = rank(item)
    _, tok = backend()
    exclude = Exclusions(protected_texts(files))
    used: list[int] = []
    retries: Counter[int] = Counter()
    round_id = 0
    while pending:
        plan = out / f"plan-{round_id:02d}.json"
        replay = plan.exists()
        if replay:
            batch = json.loads(plan.read_bytes())
            require(batch["parent"] == sha256_file(base), "different parent audit")
            pairs = batch["pairs"]
        else:
            slots = sorted(pending)
            if pilot:
                slots = sorted(slots, key=lambda i: (retries[i], rows[i]["thinking"], i))[:5]
            pairs = []
            for slot in slots:
                options = pool[cell(rows[slot])]
                index = choose(rows[slot], options, retries[slot])
                del options[index]
                pairs.append([slot, index])
            require(len(used) + len(pairs) <= LIMIT, "refill attempt limit")
            save(plan, dict(parent=sha256_file(base), pairs=pairs))
        require(pairs and len(used) + len(pairs) <= LIMIT, "refill attempt limit")
        batch_indices = [index for _, index in pairs]
        batch_rows, _ = qualified(batch_indices)
        require(len({slot for slot, _ in pairs}) == len(pairs), "duplicate refill slot")
        for (slot, index), item in zip(pairs, batch_rows, strict=True):
            require(
                slot in pending
                and index >= SIZE
                and index not in used
                and cell(rows[slot]) == cell(item),
                "invalid replacement",
            )
            pool[cell(item)].pop(index, None)
            used.append(index)
        todo = [i for i in batch_indices if not (root / f"{i:06d}").exists()]
        print("round", round_id, "pending", len(pending), "new", len(todo), flush=True)
        if todo:
            generate_indices(root, binary, todo)
        verified = audit(
            root,
            batch_rows,
            lambda ids: tok.decode(ids, skip_special_tokens=False),
            exclude,
            verify_features=True,
            indices=batch_indices,
        )
        require(
            verified["complete"]
            and not verified["invalid"]
            and verified["runtime_digest"] == original["runtime_digest"],
            "refill capture integrity",
        )
        all_indices = list(range(SIZE)) + used
        all_rows, _ = qualified(all_indices)
        checks = audit(
            root,
            all_rows,
            lambda ids: tok.decode(ids, skip_special_tokens=False),
            exclude,
            indices=all_indices,
        )
        require(
            checks["complete"]
            and not checks["invalid"]
            and [i for i in checks["quarantine"] if i < SIZE] == original["quarantine"],
            "source audit drift",
        )
        for pos, (slot, index) in enumerate(pairs, SIZE + len(used) - len(pairs)):
            if pos not in checks["quarantine"]:
                pending.remove(slot)
                indices[slot] = index
            else:
                retries[slot] += 1
        print(
            "checked",
            len(used),
            "remaining",
            len(pending),
            "max_error",
            verified["max_tap_error"],
            flush=True,
        )
        if pilot and (not replay or todo):
            require(any(indices[slot] == i for slot, i in pairs), "no pilot successes")
            print("REFILL_PILOT_OK")
            return
        round_id += 1
    save(out / "all-indices.json", list(range(SIZE)) + used)
    save(out / "indices.json", indices)
    print("REFILL_READY", len(used), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replace excluded 3K slots from matching qualified TRAIN cells"
    )
    for key in ("root", "binary", "base", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    fill(args.root, args.binary, args.base, args.out, args.pilot)
