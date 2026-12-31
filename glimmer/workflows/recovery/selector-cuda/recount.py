import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
folder = root / sys.argv[1]
s = root.parent / "short-parity"
summary = json.load(open(sys.argv[2]))
keys = (
    [f"leaves-{i}" for i in range(147, 151)]
    + [f"padded-{i}" for i in range(2049, 2072)]
    + [f"long-{i}" for i in range(2048, 4096, 64)]
)
assert __debug__ and len(set(keys)) == 59


def load(p):
    return json.loads(p.read_bytes())


def walk(r):
    return [
        ids[max(range(16), key=scores.__getitem__)]
        for ids, scores in zip(r["candidates"], r["decisions"], strict=True)
    ]


def score(a, b, d):
    return sum(a[:i] == b[:i] for i in range(1, d + 1))


def count(m, k, w, e, d):
    control = load(s / "control" / m / (k + ".json"))
    y = control["info"]["labels"]
    if e in ("python", "native"):
        if w == 16:
            pred = control[e]["selector"]
        else:
            rec = load(s / "original" / m / f"{k}-{w}-{e}.json")
            pred = walk(rec)
            assert pred == rec["selector"]
    else:
        rec = load(folder / f"{m}-{k}-{int(e == 'cuda')}-{w}.json")
        assert rec["model"] == control["info"]["model"]
        runs = rec["records"]
        plain = next((r for r in runs if not r["mode"]), runs[0])
        pred = walk(plain)
        for r in runs:
            assert walk(r) == r["selector"] == pred
            for field in ("hidden", "logits", "lattice", "ce", "covered", "unary", "tie16"):
                assert r[field] == plain[field], (m, k, w, e, field)
        if m == "raw" and k in ("leaves-147", "long-2560", "long-4032"):
            other = load(root / "selector-cuda01" / f"{m}-{k}-{int(e == 'cuda')}-{w}.json")[
                "records"
            ][1]
            for field in (
                "hidden",
                "logits",
                "lattice",
                "selector",
                "ce",
                "covered",
                "unary",
                "tie16",
            ):
                assert plain[field] == other[field]
    return score(pred, y, d)


for width, depth in ((4, 3), (6, 3), (6, 5), (16, 3), (16, 5)):
    for engine in ("python", "native", "cuda", "plain"):
        if width == 16 and engine == "plain":
            continue
        values = {
            key: [count(m, key, width, engine, depth) for m in ("raw", "step2")] for key in keys
        }
        total = list(map(sum, zip(*values.values(), strict=True)))
        diffs = [sum(y - x for k, (x, y) in values.items() if k != omit) for omit in keys]
        row = summary["scores"][f"w{width}d{depth}"][engine]
        assert total == [row[m]["prefix"] for m in ("raw", "step2")]
        assert row["gain"] == total[1] - total[0]
        assert row["changes"] == {k: v for k, v in values.items() if v[0] != v[1]}
        assert [min(diffs), max(diffs)] == row["leave_one_range"]
        print(
            f"w{width:2} d{depth} {engine:6} {total[0]} -> {total[1]} ({row['gain']:+d}) omit one [{min(diffs):+d}, {max(diffs):+d}]"
        )
assert summary["dispatch"]["calls"] == 690
print("RECOUNT_OK")
