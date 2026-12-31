import struct, statistics, math, sys
from collections import Counter
from metrics import prefix, run, KEYS, table
from scores import load


def collect(folder):
    records = {}
    for name in ["q", "w"]:
        rows = load(folder, name)
        base = load(run.D / "miss02", name)
        raw = struct.iter_unpack("<48f", (folder / name / "unary.bin").read_bytes())
        for key in run.b.KEYS:
            for i, row in rows[key].items():
                assert row[:4] == base[key][i][:4]
                values = next(raw)
                assert all(map(math.isfinite, values))
                g, d, s, _, _, c = row
                u = [
                    dict(zip(ids, values[t * 16 : t * 16 + 16], strict=True))
                    for t, ids in enumerate(c)
                ]
                assert all(max(z.values()) > min(z.values()) for z in u)
                unary = [max(z, key=z.get) for z in u]
                length = lambda pred: prefix(
                    [a == b for a, b in zip(g, pred[: len(g)], strict=True)]
                )
                records[name, key, i] = (g, d, s, u, unary, length(d), length(unary))
        assert next(raw, None) is None
    return records


def analyze(folder):
    data = collect(folder)
    for name in ("q", "w"):
        summary = {}
        for k in KEYS:
            m = summary[k] = Counter()
            for i in range(157):
                g, d, s, u, unary, p, q = data[name, k, i]
                m.update(
                    dict(
                        full=p,
                        unary=q,
                        better=p > q,
                        worse=p < q,
                        net=p - q,
                        unaryAt1=g[0] == unary[0],
                        fullAt1=g[0] == d[0],
                        ties=sum(list(z.values()).count(max(z.values())) > 1 for z in u),
                    )
                )
        print(name, "vs unary")
        table(summary, "full unary better worse net unaryAt1 fullAt1 ties")
    for winner, loser in [("q", "w"), ("w", "q")]:
        summary = {}
        examples = []
        for k in KEYS:
            c = summary[k] = Counter()
            for i in range(157):
                g, a, s, u, au, p, _ = data[winner, k, i]
                _, b, t, v, bu, q, _ = data[loser, k, i]
                if p <= q:
                    continue
                z = g[q]
                if z not in t[q]:
                    continue
                c["n"] += 1
                c["loserUnaryCorrect"] += bu[q] == z
                c["winnerUnaryCorrect"] += au[q] == z
                c["bothUnaryWrong"] += au[q] != z and bu[q] != z
                c["bothUnaryRight"] += au[q] == z and bu[q] == z
                common = set(s[q]) & set(t[q])
                if max(t[q][x] for x in common) <= t[q][z]:
                    continue
                c["sharedLoss"] += 1

                def exchange(orig, unary, other):
                    new = {x: orig[q][x] - unary[q][x] + other[q][x] for x in common}
                    return new[z] > max(score for x, score in new.items() if x != z)

                A = exchange(t, v, u)
                B = exchange(s, u, v)
                c["replaceUnary"] += A
                c["replaceCorrection"] += B
                c["either"] += A and B
                c["neither"] += not A and not B
                h = max(common, key=t[q].get)
                diff = lambda r: r[q][z] - r[q][h]
                gap = diff(s) - diff(t)
                unary_gap = diff(u) - diff(v)
                examples.append((gap, unary_gap, gap - unary_gap))
                c["largerUnaryShift"] += unary_gap > gap - unary_gap
        print(winner, "beats", loser)
        table(
            summary,
            "n winnerUnaryCorrect loserUnaryCorrect bothUnaryRight bothUnaryWrong sharedLoss replaceUnary replaceCorrection either neither largerUnaryShift",
        )
        print("mean margins total/unary/correction", *(statistics.mean(x) for x in zip(*examples)))


if __name__ == "__main__":
    analyze(run.D / sys.argv[1])
