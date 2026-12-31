import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from bitdraft.data import bank
from bitdraft.io import sha256_file

root = Path(__file__).resolve().parents[1]
audit = root / "screen-audit/provisional-v1"
review = root / "screen-tokenize/review-v1"
spec = root / "bank/reconstructed-500k-spec-no-gsm8k-template.json"


def read(path, pin):
    assert sha256_file(path) == pin
    return json.loads(path.read_bytes())


def rows(path, pin):
    assert sha256_file(path) == pin
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def inspect():
    assert __debug__
    a = read(
        audit / "report.json", "b20ee79ed3456279131a08b93c3ae3fb8676859ac4e2cee1ba8e57f67bebc24e"
    )
    r = read(
        review / "review.json", "79e1eb418e796929aeadf25709725ac899dbc81b831f4ceff50cff26cb48dd48"
    )
    s = read(spec, "1ef24822e7e55e5783579ce98122ab1d7393a1e362e074c326f6d4c7e88b6821")
    assert r["audit_sha256"] == sha256_file(audit / "report.json")
    assert sha256_file(audit.parent / "audit.py") == a["code"]
    assert a["quota_shortfalls"] == {"('agentic', False)": 960, "('agentic', True)": 240}
    assert not r["generation_approved"] and not r["isolation_certified"]
    changes = {x["slot"]: (x["removed"], x["added"]) for x in r["changes"]}
    assert len(changes) == 468
    before = rows(audit / "screen.jsonl", a["outputs"]["screen"]["sha256"])
    after = rows(
        review / "screen.jsonl", "12c011998155ef46342e513359b9d1aab8aa68c3dab58def5e3db99b13a9e214"
    )
    q = {}
    for cell, n in s["quotas"].items():
        cat = cell.split("/")[0]
        think = bank._apportion_thinking(
            s["quotas"], s["thinking"], s["production"]["thinking_per_stage"], s["seed"]
        )[cell]
        q[cat, True] = think
        q[cat, False] = n - think
    assert sorted(q)[:2] == [("agentic", False), ("agentic", True)]
    blocks = defaultdict(list)
    seen = set()
    for slot, (x, y) in enumerate(zip(before, after, strict=True), 1):
        assert (x["category"], x["thinking"], x["output_cap"], "sampling" in x) == (
            y["category"],
            y["thinking"],
            y["output_cap"],
            "sampling" in y,
        )
        assert (x["id"], y["id"]) == changes.get(slot, (x["id"], x["id"]))
        rank = hashlib.sha256((a["seed"] + "|" + x["id"]).encode()).hexdigest()
        assert rank not in seen
        seen.add(rank)
        blocks[(slot - 1) // 1000].append((rank, slot, y))
    assert len(seen) == 10000 and len(blocks) == 10
    result = []
    last = {}
    for records in blocks.values():
        assert records == sorted(records)
        cells = defaultdict(list)
        for rank, slot, y in records:
            key = y["category"], y["thinking"]
            assert key in q and key[0] != "agentic" and last.get(key, "") < rank
            last[key] = rank
            cells[key].append((slot, y))
        counts = Counter()
        for key, need in sorted(q.items())[2:]:
            group = cells[key]
            assert len(group) >= need
            for slot, y in group[:-need]:
                counts[key[1]] += 1
                result.append(
                    dict(
                        slot=slot,
                        category=key[0],
                        thinking=key[1],
                        replaced=slot in changes,
                        sampled="sampling" in y,
                        inputs=y["input_tokens"],
                        cap=y["output_cap"],
                    )
                )
        assert counts == {False: 96, True: 24}
    return sorted(result, key=lambda x: x["slot"])


if __name__ == "__main__":
    found = inspect()
    print(json.dumps(found, sort_keys=True, separators=(",", ":")))
