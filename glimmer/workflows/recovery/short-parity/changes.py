import json
import sys

from grid import ENGINES, HERE, MODELS, location

tag, mode = sys.argv[1:]
data = json.loads((HERE / f"{mode}.json").read_text())
out = {}
for w in (4, 6):
    result = data["results"][str(w - 1)]
    changes = set().union(
        *(result[str(width)]["all"][e]["changes"] for width in (w, 16) for e in ENGINES)
    )
    out[w] = {}
    for key in sorted(changes):
        detail = {}
        for engine in ENGINES:
            models = []
            for m in MODELS:
                r = json.loads(location(HERE / tag, m, engine, key, w).read_text())
                y = r["info"]["labels"][: w - 1]
                models.append(r)
            depths = [
                next((i for i, t in enumerate(y) if r["selector"][i] != t), len(y)) for r in models
            ]
            assert result[str(w)]["all"][engine]["changes"].get(key) == (
                depths if depths[0] != depths[1] else None
            )
            pos = min(depths)
            row = dict(prefix=depths, selector=[r["selector"] for r in models])
            if pos < len(y):
                row.update(slot=pos + 1, target=y[pos], choices=[])
                for r in models:
                    cand = r["candidates"][pos]
                    values = r["decisions"][pos]
                    choice = r["selector"][pos]
                    margin = None
                    if y[pos] in cand:
                        index = cand.index(y[pos])
                        margin = values[index] - max(v for j, v in enumerate(values) if j != index)
                        assert (choice == y[pos] and margin >= 0) or (
                            choice != y[pos] and margin <= 0
                        )
                    row["choices"].append(
                        dict(unary=r["unary"][pos], choice=choice, target_margin=margin)
                    )
            detail[engine] = row
        out[w][key] = detail
print(json.dumps(out, indent=2, allow_nan=False))
