import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
models = ["raw", "step2"]
engines = ["python", "native"]


def stream(r):
    return r["info"]["key"].split("-")[0]


def a(r):
    return r["info"]["anchor"]


def prefix(seq, y):
    return next((i for i, (p, t) in enumerate(zip(seq, y, strict=True)) if p != t), len(y))


def paired(s, t):
    return [
        sum(x < y for x, y in zip(s, t, strict=True)),
        sum(x == y for x, y in zip(s, t, strict=True)),
        sum(x > y for x, y in zip(s, t, strict=True)),
    ]


def scope(rows, d):
    total = len(rows)
    assert total and all(len(r["info"]["labels"]) >= d for r in rows)
    y = [r["info"]["labels"][:d] for r in rows]

    def counts(items):
        return [items.count(i) for i in range(d + 1)]

    def flatten(key):
        return [v for r in rows for v in r[key][:d]]

    def series(e, key):
        return [r[e][key][:d] for r in rows]

    def exact(x, z):
        return [
            p == t for seq, lab in zip(x, z, strict=True) for p, t in zip(seq, lab, strict=True)
        ]

    def prefixes(x, z):
        return [prefix(s, t) for s, t in zip(x, z, strict=True)]

    def agreement(key):
        return sum(exact(series("python", key), series("native", key)))

    def mean_z(key):
        return statistics.mean(flatten(key))

    p, n = (series(e, "selector") for e in engines)
    actual = prefixes(p, y), prefixes(n, y)
    pair = prefixes(p, n)
    out = dict(
        windows=total,
        slots=d * total,
        covered_training_labels=sum(min(r["info"]["overlap"], d) for r in rows),
        common=sum(flatten("shared")),
        unary_match=agreement("unary"),
        selector_match=agreement("selector"),
        draft_agree_hist=counts(pair),
        hidden=mean_z("hidden_cos"),
        logits=mean_z("logit_cos"),
        native_prefix_vs_python=paired(*actual),
        first_agree=total - pair.count(0),
        coverage_match=agreement("covered"),
        first_miss_keys=[r["info"]["key"] for r, x, z in zip(rows, *actual, strict=True) if x != z],
        first_pick_correct=[
            sum(row[0] == target[0] for row, target in zip(seq, y, strict=True)) for seq in (p, n)
        ],
        first_miss_disagree=sum(x != z for x, z in zip(*actual, strict=True)),
        different_wrong=sum(
            v < min(d, x + 1) and x == z for v, x, z in zip(pair, *actual, strict=True)
        ),
    )
    for e in engines:
        sel = series(e, "selector")
        unary = series(e, "unary")
        covered = series(e, "covered")
        lengths = prefixes(sel, y)
        raw = prefixes(unary, y)
        miss = [
            (cov[k], u[k] == t[k])
            for k, cov, u, t in zip(lengths, covered, unary, y, strict=True)
            if k < d
        ]
        absent = sum(not c for c, _ in miss)
        harmed = sum(ok for _, ok in miss)
        uncorr = len(miss) - absent - harmed
        saved = sum(q > k for q, k in zip(lengths, raw, strict=True))
        losses = sum(q < k for q, k in zip(lengths, raw, strict=True))
        assert uncorr >= 0 and harmed >= losses
        out[e] = dict(
            selector=sum(exact(sel, y)),
            unary=sum(exact(unary, y)),
            covered=sum(map(sum, covered)),
            tie1=sum(map(sum, series(e, "tie1"))),
            tie16=sum(map(sum, series(e, "tie16"))),
            prefix=sum(lengths),
            unary_prefix=sum(raw),
            hist=counts(lengths),
            unary_hist=counts(raw),
            miss_out=absent,
            miss_in=uncorr,
            miss_harm=harmed,
            selector_saves=saved,
            selector_losses=losses,
            covered_prefix=sum(prefix(c, [True] * d) for c in covered),
            mean_ce=statistics.mean(v for row in series(e, "ce") for v in row),
            weighted_full_ce=statistics.mean(r[e]["loss"] for r in rows) if d == 15 else None,
        )
    return out


def read(m):
    rows = [json.loads(p.read_text()) for p in (root / m).glob("*.json")]
    return sorted(rows, key=lambda r: (stream(r), a(r)))


def cohort(name, r):
    short = stream(r) == "short"
    if name == "seen":
        return short and a(r) < 150
    if name == "overlap":
        return short and 150 <= a(r) < 164
    if name == "fresh_tail":
        return short and a(r) >= 164
    if name == "new":
        return not short
    if name == "new_full":
        return not short and len(r["info"]["labels"]) == 15
    if name == "thinking":
        return stream(r) in ("long", "leaves")
    if name == "disjoint5":
        return (
            stream(r) == "long"
            or stream(r) == "leaves"
            and a(r) == 147
            or stream(r) == "padded"
            and (a(r) - 2049) % 5 == 0
        )
    if name == "all":
        return True
    return stream(r) == name


def rank(rows, d):
    out = {}

    def compare(values, lower=False):
        x, y = values
        diff = [(v - u) * (-1 if lower else 1) for u, v in zip(x, y, strict=True)]
        return diff

    for key in ["selector", "unary", "covered", "ce"] + (["loss"] if d == 15 else []):

        def data(r, e, key=key):
            y = r["info"]["labels"][:d]
            if key == "ce":
                return statistics.mean(r[e]["ce"][:d])
            if key == "loss":
                return r[e]["loss"]
            if key == "covered":
                return sum(r[e][key][:d])
            return prefix(r[e][key][:d], y)

        x, z = [
            compare([[data(r, e) for r in group] for group in rows], key in ("ce", "loss"))
            for e in engines
        ]
        out[key] = dict(
            python_gain=sum(x),
            native_gain=sum(z),
            python_wtl=paired([0] * len(x), x),
            native_wtl=paired([0] * len(z), z),
            strict_flip=sum(i * j < 0 for i, j in zip(x, z, strict=True)),
            one_tied=sum((i == 0) != (j == 0) for i, j in zip(x, z, strict=True)),
            paired_flip=[
                r["info"]["key"] for r, i, j in zip(rows[0], x, z, strict=True) if i * j < 0
            ],
        )
    return out


def main():
    runs = [read(m) for m in models]
    assert all(len(r) == 78 for r in runs)
    assert all(r["head_match"] for rows in runs for r in rows)
    for t, u in zip(*runs, strict=True):
        assert t["info"] | {"model": None} == u["info"] | {"model": None}
        assert t["runner"] == u["runner"]
    results = {}
    for name in (
        "seen",
        "overlap",
        "fresh_tail",
        "leaves",
        "padded",
        "long",
        "thinking",
        "new",
        "new_full",
        "disjoint5",
        "all",
    ):
        for d in (3, 5, 15):
            if name == "disjoint5" and d == 15:
                continue
            rows = [
                [r for r in run if cohort(name, r) and len(r["info"]["labels"]) >= d]
                for run in runs
            ]
            if not rows[0]:
                continue
            summary = {m: scope(s, d) for m, s in zip(models, rows, strict=True)}
            summary["ranking"] = rank(rows, d)
            results[f"{name}-{d}"] = summary
    (root / "summary.json").write_text(
        json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n"
    )
    for k, g in results.items():
        print(
            k,
            *[
                (
                    s["windows"],
                    s["selector_match"],
                    s["python"]["prefix"],
                    s["native"]["prefix"],
                    s["python"]["covered"],
                    s["native"]["covered"],
                )
                for s in [g[m] for m in models]
            ],
        )


if __name__ == "__main__":
    main()
