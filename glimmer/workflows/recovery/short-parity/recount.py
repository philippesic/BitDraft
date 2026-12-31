import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
mode = sys.argv[1]
summary = json.loads((root / f"{mode}.json").read_text())
streams = [("leaves", 147, 151, 1), ("padded", 2049, 2072, 1), ("long", 2048, 4096, 64)]
quick = [147, 148, 149, 150, 2049, 2056, 2064, 2071, 2048, 2688, 3392, 4032]
keys = [
    f"{name}-{i}"
    for name, a, b, s in streams
    for i in range(a, b, s)
    if mode == "full" or i in quick
]
assert len(keys) == summary["windows"] == (59 if mode == "full" else 12)
print(mode, len(keys))


def count(seq, truth, depth):
    for i in range(depth):
        if seq[i] != truth[i]:
            return i
    return depth


for depth in (3, 5):
    r = summary["results"][str(depth)]
    for engine in ("python", "native"):
        for width in ((16, 6, 4) if depth == 3 else (16, 6)):
            totals = []
            for model in ("raw", "step2"):
                prefix, hits, hist, correct = 0, 0, [0] * (depth + 1), 0
                for key in keys:
                    if width == 16:
                        path = root / "control" / model / f"{key}.json"
                        record = json.loads(path.read_text())
                        pred = record[engine]
                    else:
                        path = root / "original" / model / f"{key}-{width}-{engine}.json"
                        record = pred = json.loads(path.read_text())
                    y = record["info"]["labels"]
                    z = count(pred["selector"], y, depth)
                    prefix += z
                    hits += z > 0
                    hist[z] += 1
                    correct += count(pred["unary"], y, depth)
                a = r[str(width)]["all"][engine][model]
                assert (prefix, hits, hist, correct) == (
                    a["prefix"],
                    a["first"],
                    a["hist"],
                    a["unary"],
                )
                totals.append(prefix)
            assert totals[1] - totals[0] == r[str(width)]["all"][engine]["gain"]
            print("depth", depth, "slots", width, engine, *totals)
            if mode == "full" and width == 16:
                assert (
                    totals
                    == {
                        ("python", 3): [110, 114],
                        ("python", 5): [143, 149],
                        ("native", 3): [114, 115],
                        ("native", 5): [149, 150],
                    }[engine, depth]
                )
print("verified")
