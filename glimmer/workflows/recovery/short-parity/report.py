import hashlib
import json
import math
import re
import sys
from statistics import mean

from grid import ALL, ENGINES, FIRSTS, HERE, MODELS, QUICK, ROWS, grid, location

assert __debug__
tag, mode = sys.argv[1:]
assert re.fullmatch(r"original|repeat[0-9]+", tag)
folder = HERE / tag
keys = {"quick": QUICK, "full": ALL}[mode]
control = HERE / "control"
manifest = (control / "manifest").read_bytes()
assert (
    hashlib.sha256(manifest).hexdigest()
    == "9159b2bc67aeac7a4ba24c21a804a0e29da92c9f29dc1cbdf6c65440714fc28e"
)
pins = {p: h for h, p in (l.split() for l in manifest.decode().splitlines())}
info = {}
observations = {}
runners = set()
fixtures = {}
models = {}
tables = []
controls = {}
for m in MODELS:
    for e in ENGINES:
        done = json.loads((folder / f"{mode}-{m}-{e}.done").read_text())
        assert done["completed"] == len(list(grid(keys))) and done["phase"] == f"{m}-{e}"
        assert models.setdefault(m, done["model"]) == done["model"]
        tables.append(done["tables"])
    for k in keys:
        file = f"{m}/{k}.json"
        b = (control / file).read_bytes()
        assert hashlib.sha256(b).hexdigest() == pins[file]
        old = json.loads(b)
        controls[m, k] = old
        meta = old["info"]
        assert meta["key"] == k and meta["model"] == models[m]
        assert meta["overlap"] == 0 and len(meta["labels"]) >= 5
        assert meta["anchor"] == int(k.split("-")[1])
        assert old["head_match"] and old["runner"] == pins["test3"]
        assert info.setdefault(k, meta) | {"model": None} == meta | {"model": None}
        for e in ENGINES:
            observations[16, m, e, k] = old[e]
    for k, w in grid(keys):
        old = controls[m, k]
        for e in ENGINES:
            r = json.loads(location(folder, m, e, k, w).read_text())
            assert r["width"] == w and r["engine"] == e and r["info"] == old["info"]
            assert r["control"] == pins[f"{m}/{k}.json"]
            assert fixtures.setdefault((k, w), r["fixture"]) == r["fixture"]
            assert (r["fixture"] == info[k]["context"]) == (w == 16)
            d = r["dispatch"]
            if e == "native":
                runners.add(d["runner"])
                a = info[k]["anchor"]
                assert (
                    d["marker"]
                    == f"PARITY_RUN_OK n_tokens={w} n_embd=6656 n_vocab=202048 has_nextn=1 ngl=0 fa=0 ctx={a} threads=3 batch=3"
                )
                if w == 16:
                    assert d["output"] == old["output"]
            else:
                assert d["hidden"] == [1, w, 6656] and d["logits"] == [1, w, 202048]
                assert d["lattice"] == [1, w, 16, 16] and d["projections"] == 15
                assert d["calls"][0] > 0 and d["calls"][1] == 0
                assert (
                    d["baseline"]
                    == "a73ae39fa0a596f49e9ca33246f7ed9fdd8f69a62181021a14236780479f4772"
                )
            assert all(
                len(r[t]) == w - 1
                for t in ("selector", "unary", "decisions", "candidates", "tie16")
            )
            y = info[k]["labels"][: w - 1]
            assert len(r["ce"]) == len(y) and all(math.isfinite(x) and x >= 0 for x in r["ce"])
            assert r["covered"] == [v in r["candidates"][i] for i, v in enumerate(y)]
            for candidates, scores, selected in zip(
                r["candidates"], r["decisions"], r["selector"], strict=True
            ):
                assert len(candidates) == len(set(candidates)) == len(scores) == 16
                assert all(0 <= t < 202048 for t in candidates) and all(map(math.isfinite, scores))
                assert candidates[scores.index(max(scores))] == selected
            if w == 16:
                assert all(
                    r[t] == old[e][t] for t in ("selector", "unary", "covered", "ce", "tie16")
                )
            else:
                observations[w, m, e, k] = r

assert len(set(fixtures.values())) == len(fixtures)
assert len(runners) == 1 and len(set(models.values())) == 2
assert all(pair == tables[0] for pair in tables)
assert tables[0] == {
    "model.language_model.embed_tokens": "ae60ce82061b2564a2d5d86a59d632f923611f5e23f902687a679530888dcf13",
    "lm_head": "a27ee7b42185f1a66a759765ae1b0ac56465c31cd5562d76394132d4f4a0a608",
}
streams = {name: [k for k in keys if k.startswith(name + "-")] for name in ROWS}
groups = dict(
    all=keys,
    **streams,
    thinking=streams["leaves"] + streams["long"],
    first=[k for k in keys if k in FIRSTS],
    interior=[k for k in keys if k not in FIRSTS],
    full15=[k for k in keys if len(info[k]["labels"]) == 15],
    disjoint5=[
        k
        for k in keys
        if k.startswith("long")
        or k in FIRSTS
        or (k.startswith("padded") and (info[k]["anchor"] - 2049) % 5 == 0)
    ],
)


def length(seq, y):
    return sum(seq[:i] == y[:i] for i in range(1, len(y) + 1))


def distances(w, m, e, k, d):
    r = observations[w, m, e, k]
    y = info[k]["labels"][:d]
    return [length(r[t], y) for t in ("selector", "unary")] + [length(r["covered"], [True] * d)]


def scores(w, d, group, e):
    out = {}
    for m in MODELS:
        rows = [observations[w, m, e, k] for k in group]
        p, u, c = zip(*(distances(w, m, e, k, d) for k in group), strict=True)
        assert all(x <= z for x, z in zip(p, c, strict=True))
        out[m] = dict(
            prefix=sum(p),
            unary=sum(u),
            ceiling=sum(c),
            first=sum(x > 0 for x in p),
            hist=[p.count(i) for i in range(d + 1)],
            missing=sum(x == z < d for x, z in zip(p, c, strict=True)),
            recovered=sum(x > y for x, y in zip(p, u, strict=True)),
            harmed=sum(x < y for x, y in zip(p, u, strict=True)),
            covered=sum(sum(r["covered"][:d]) for r in rows),
            tie16=sum(sum(r["tie16"][:d]) for r in rows),
            ce=mean(v for r in rows for v in r["ce"][:d]),
        )
    changes = {k: [distances(w, m, e, k, d)[0] for m in MODELS] for k in group}
    out["changes"] = {k: v for k, v in changes.items() if v[0] != v[1]}
    out["gain"] = sum(b - a for a, b in changes.values())
    out["wtl"] = [
        sum(a < b for a, b in changes.values()),
        len(group) - len(out["changes"]),
        sum(a > b for a, b in changes.values()),
    ]
    assert out["gain"] == out["step2"]["prefix"] - out["raw"]["prefix"]
    return out


def compare(d, group, left, right):
    a = [observations[*left, k]["selector"][:d] for k in group]
    b = [observations[*right, k]["selector"][:d] for k in group]
    diff = {}
    for k, r, s in zip(group, a, b, strict=True):
        y = info[k]["labels"][:d]
        pair = [length(t, y) for t in (r, s)]
        if pair[0] != pair[1]:
            diff[k] = pair
    return dict(
        equal_depth=len(group) - len(diff),
        depths_changed=diff,
        equal_walk=sum(x == y for x, y in zip(a, b, strict=True)),
        equal_tokens=sum(
            x == y for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True)
        ),
    )


result = dict(
    mode=mode,
    windows=len(keys),
    fresh_by_width={w: sum(z == w for _, z in grid(keys)) * 4 for w in (4, 6, 16)},
    streams=streams,
    models=models,
    tables=tables[0],
    runner=next(iter(runners)),
    results={},
)
for d in (3, 5):
    distinct = {(k.split("-")[0], info[k]["anchor"] + i) for k in keys for i in range(1, d + 1)}
    data = dict(distinct_labels=len(distinct))
    for w in ((16, 6, 4) if d == 3 else (16, 6)):
        rows = {
            n: dict(windows=len(g), **{e: scores(w, d, g, e) for e in ENGINES})
            for n, g in groups.items()
        }
        for e in ENGINES:
            rows["all"][e]["equal_stream_gain"] = mean(
                rows[n][e]["gain"] / len(g) for n, g in streams.items()
            )
        rows["agreement"] = {
            m: compare(d, keys, (w, m, "python"), (w, m, "native")) for m in MODELS
        }
        data[w] = rows
    data["width"] = {
        e: {m: compare(d, keys, (16, m, e), (d + 1, m, e)) for m in MODELS} for e in ENGINES
    }
    if d == 3:
        data["four_to_six"] = {
            e: {m: compare(d, keys, (4, m, e), (6, m, e)) for m in MODELS} for e in ENGINES
        }
    result["results"][d] = data
print(json.dumps(result, indent=2, allow_nan=False))
