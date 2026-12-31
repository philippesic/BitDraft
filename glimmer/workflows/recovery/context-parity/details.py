import json
from pathlib import Path
from statistics import mean

import analyze as a

base = Path(__file__).resolve().parent
s, t = [a.read(k) for k in a.models]
summary = json.loads((base / "summary.json").read_text())
trained = {
    a.a(r) + j: v for r in s if a.cohort("seen", r) for j, v in enumerate(r["info"]["labels"], 1)
}
assert set(trained) == set(range(149, 165)) and len(set(trained.values())) == 14
result = {}
for d in (3, 5, 15):
    records = [
        (r, u)
        for r, u in zip(s, t, strict=True)
        if a.cohort("new", r) and len(r["info"]["labels"]) >= d
    ]
    grams = {tuple(trained[i + j] for j in range(d)) for i in range(149, 166 - d)}
    labels = [
        (a.stream(r), a.a(r) + j, v)
        for r, _ in records
        for j, v in enumerate(r["info"]["labels"][:d], 1)
    ]
    info = dict(
        windows=len(records),
        unique_positions=len(set(labels)),
        total=len(labels),
        trained_vocabulary=sum(v in trained.values() for _, _, v in labels),
        trained_ngram=sum(tuple(r["info"]["labels"][:d]) in grams for r, _ in records),
    )
    changes = {}
    for r, u in records:
        key = r["info"]["key"]
        y = r["info"]["labels"][:d]
        lengths = {
            e: [sum(x[e]["selector"][:k] == y[:k] for k in range(1, d + 1)) for x in (r, u)]
            for e in a.engines
        }
        if any(i != j for i, j in lengths.values()):
            changes[key] = lengths
    info["changes"] = changes
    for e in a.engines:

        def delta(x, e=e, d=d):
            y = x[0]["info"]["labels"][:d]
            old, new = [sum(r[e]["selector"][:k] == y[:k] for k in range(1, d + 1)) for r in x]
            return new - old

        gains = list(map(delta, records))
        assert sum(gains) == summary[f"new-{d}"]["ranking"]["selector"][e + "_gain"]
        by_stream = {
            name: [delta(x) for x in records if a.stream(x[0]) == name]
            for name in sorted({a.stream(x[0]) for x in records})
        }
        info[e] = dict(
            gain=sum(gains),
            without_first_anchors=sum(sum(v[1:]) for v in by_stream.values()),
            equal_stream_mean_delta=mean(map(mean, by_stream.values())),
            leave_out_stream={k: sum(gains) - sum(v) for k, v in by_stream.items()},
        )
    result[d] = info
print(json.dumps(result, indent=2))
