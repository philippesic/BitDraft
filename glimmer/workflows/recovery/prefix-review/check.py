import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "context-parity"
first = {"leaves": 147, "long": 2048, "padded": 2049}
rows = defaultdict(list)
for path in sorted((root / "raw").glob("*.json")):
    tag = path.stem.split("-")[0]
    if tag not in first:
        continue
    pair = [json.loads((root / model / path.name).read_bytes()) for model in ("raw", "step2")]
    a, b = [r["info"] for r in pair]
    assert (
        a["context"] == b["context"]
        and a["labels"] == b["labels"]
        and a["overlap"] == b["overlap"] == 0
    )
    gold = a["labels"][:5]
    assert len(gold) == 5

    def matched(row, engine, gold=gold):
        preds = row[engine]["selector"]
        assert len(preds) == 15
        return next((i for i, y in enumerate(gold) if preds[i] != y), 5)

    for engine in ["python", "native"]:
        x, y = [matched(r, engine) for r in pair]
        rows[tag].append((a["anchor"], engine, x, y))
for s, items in rows.items():
    assert first[s] == min(t[0] for t in items)
out = {}
for engine in ("python", "native"):

    def counts(names, skip=False, engine=engine):
        selected = [
            (x, y)
            for s in names
            for anchor, e, x, y in rows[s]
            if e == engine and (not skip or anchor != first[s])
        ]
        return [len(selected), sum(x for x, y in selected), sum(y for x, y in selected)]

    out[engine] = [counts(rows), counts(rows, True), counts(["leaves", "long"]), counts(["padded"])]
assert out == {
    "python": [[59, 143, 149], [56, 141, 146], [36, 83, 89], [23, 60, 60]],
    "native": [[59, 149, 150], [56, 146, 146], [36, 89, 88], [23, 60, 62]],
}, out
print(json.dumps(out))
