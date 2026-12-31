import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "first-miss"
sys.path.insert(0, str(BASE))
from split import KEYS, collect


def interval(target, raw, total):
    if target not in raw:
        return None
    lo, hi = Fraction(0), None
    for k in raw.keys() - {target}:
        margin = Fraction(raw[target]) - Fraction(raw[k])
        slope = Fraction(total[target]) - Fraction(total[k]) - margin
        if slope > 0:
            lo = max(lo, -margin / slope)
        elif slope < 0:
            x = -margin / slope
            hi = x if hi is None else min(hi, x)
        elif margin < 0:
            return None
    return (lo, hi) if hi is None or lo <= hi else None


def sweep(rows):
    events = defaultdict(Counter)
    for lo, hi in rows:
        events[lo]["start"] += 1
        if hi is not None:
            events[hi]["end"] += 1
    active = peak = 0
    for x, change in sorted(events.items()):
        active += change["start"]
        if active > peak:
            peak = active
            witness = x
        active -= change["end"]
    return peak, witness if peak else None


def best(rows):
    return sweep(rows)[0]


def contains(bounds, factor):
    return bool(bounds and bounds[0] <= factor and (bounds[1] is None or bounds[1] >= factor))


def summarize(data, model):
    rows = []
    total = Counter()
    decisions = []
    separate = 0
    for key in KEYS:
        group = []
        counts = Counter()
        for i in range(157):
            gold, draft, s, u, unary, _, _ = data[model, key, i]
            t = gold[0]
            assert s[0].keys() == u[0].keys() and len(s[0]) == 16
            for score in (s[0], u[0]):
                assert list(score.values()).count(max(score.values())) == 1
            decisions.append((t, u[0], s[0]))
            bounds = interval(t, u[0], s[0])
            assert contains(bounds, 1) == (draft[0] == t)
            assert contains(bounds, 0) == (unary[0] == t)
            counts.update(n=1, present=t in s[0], raw=unary[0] == t, native=draft[0] == t)
            if bounds:
                group.append(bounds)
        rows.extend(group)
        total.update(counts)
        separate += best(group)
        print(model, key, dict(counts), "upper", best(group), "per_anchor", len(group))
    print(
        model,
        "overall",
        dict(total),
        "upper",
        best(rows),
        "per_prompt",
        separate,
        "per_anchor",
        len(rows),
    )
    peak, x = sweep(rows)
    checked = 0
    for t, raw, final in decisions:
        scaled = {k: (1 - x) * Fraction(raw[k]) + x * Fraction(final[k]) for k in raw}
        checked += t in scaled and scaled[t] == max(scaled.values())
    assert checked == peak
    print("exclude each prompt")
    for omitted in KEYS:
        subset = [data[model, k, i] for k in KEYS if k != omitted for i in range(157)]
        tests = [interval(g[0], u[0], s[0]) for g, _, s, u, *_ in subset]
        base = sum(contains(v, 1) for v in tests)
        print(omitted, base, best([v for v in tests if v]))
    return total, best(rows)


def test():
    example = [(0, 1), (1, 2), (2, None), (1, 1)]
    assert best(example) == 3
    assert interval(0, {0: 1, 1: 2}, {0: 1, 1: 2}) is None
    assert interval(3, {0: 1, 1: 2}, {0: 1, 1: 2}) is None
    assert interval(0, {0: 0, 1: 1, 2: -1}, {0: 0, 1: -1, 2: 0}) == (Fraction(1, 2), 1)
    for i in range(1, 5):
        for subset in combinations(example, i):
            assert best(subset) == max(sum(contains(v, x) for v in subset) for x in range(4))


if __name__ == "__main__":
    test()
    data = collect(BASE / "unary01")
    q, _ = summarize(data, "q")
    w, upper = summarize(data, "w")
    assert (q["native"], w["native"], w["raw"]) == (641, 515, 481)
    print("gap", q["native"] - w["native"], "optimistic_gain", upper - w["native"])
