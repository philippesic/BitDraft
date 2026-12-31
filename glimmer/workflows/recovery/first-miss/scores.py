import math, statistics as st, struct, sys
from collections import Counter
from metrics import KEYS, prefix, run, sumrow, table


def load(out, name):
    folder = out / name
    data = run.audit(folder)
    reader = struct.iter_unpack("<48f", (folder / "scores.bin").read_bytes())
    result = {}
    for key, rows in data.items():
        result[key] = {}
        for i, (gold, candidates, walk, draft, h) in rows.items():
            raw = next(reader)
            assert all(map(math.isfinite, raw))
            scores = [
                dict(zip(candidates[t], raw[16 * t : 16 * t + 16], strict=True)) for t in range(3)
            ]
            assert all(max(s, key=s.get) == d for s, d in zip(scores, draft, strict=True))
            result[key][i] = (gold, draft, scores, h, walk, candidates)
    assert next(reader, None) is None
    return result


def compare(out):
    native = {}
    for name in ["q", "w"]:
        dense = native[name] = load(out, name)
        live = load(out, "live" + name)
        a = Counter()
        for k in KEYS:
            for i, r in live[k].items():
                other = dense[k][i]
                a.update(
                    dict(
                        n=1,
                        sameIDs=r[1] == other[1],
                        sameScores=r[2] == other[2],
                        sameHash=r[3] == other[3],
                    )
                )
        print("live vs dense", name, dict(a))
        if (out.parent / "miss01" / name / "stream.bin").exists():
            for arm in (name, "live" + name):

                def records(d):
                    return [r[:-1] for r in run.canonical((d / arm / "stream.bin").read_bytes())]

                old = records(out.parent / "miss01")
                new = records(out)
                print(
                    "replicate decisions",
                    arm,
                    len(new),
                    sum(x == y for x, y in zip(old, new, strict=True)),
                )
    summary = {}
    lost = []
    won = []
    positions = [Counter() for _ in range(3)]
    for k in KEYS:
        c = summary[k] = Counter()
        for i in range(157):
            x, y = (native[n][k][i] for n in ("q", "w"))
            assert x[0] == y[0]
            gold = x[0]
            p, q = (prefix([g == d for g, d in zip(gold, z[1])]) for z in (x, y))
            c["commonRisk"] += min(3, min(p, q) + 1)
            for j in range(min(3, min(p, q) + 1)):
                a, b = x[2][j], y[2][j]
                g = gold[j]
                m = positions[j]
                m["risk"] += 1
                m["qAbsent"] += g not in a
                m["wAbsent"] += g not in b
                m["qHit"] += j < p
                m["wHit"] += j < q
                if g in a and g in b:
                    m["bothPresent"] += 1
                    m["qHitBoth"] += j < p
                    m["wHitBoth"] += j < q
                    c["bothPresent"] += 1
                    c["qHitBoth"] += j < p
                    c["wHitBoth"] += j < q
            if p == q:
                continue
            j = min(p, q)
            g = gold[j]
            winner, loser, bucket, sign = (x, y, lost, 1) if p > q else (y, x, won, -1)
            a, b = winner[2][j], loser[2][j]
            if g not in b:
                continue
            winner_id = loser[1][j]
            shared = [v for token, v in b.items() if token in a]
            shared_beats = max(shared) > b[g]
            rank = 1 + sum(v > b[g] for v in b.values())
            margin = max(b.values()) - b[g]
            bucket.append((rank, margin, winner_id in a, shared_beats, len(shared), abs(p - q)))
            if sign == 1:
                c["loss"] += 1
                c["second"] += rank == 2
                c["top4"] += rank <= 4
                c["commonWinner"] += winner_id in a
                c["sharedBeats"] += shared_beats
                c["ties"] += margin == 0
            c["netShared" if shared_beats else "netOther"] += p - q
    table(
        summary,
        "commonRisk bothPresent qHitBoth wHitBoth loss second top4 commonWinner sharedBeats ties netShared netOther",
    )
    for j, r in enumerate(positions, 1):
        print("position", j, dict(r))
    for label, bucket in [("w loses", lost), ("q loses", won)]:
        r, m, c, s, o, d = zip(*bucket)
        print(
            label,
            len(r),
            Counter(r),
            "median",
            st.median(m),
            "quartiles",
            st.quantiles(m, n=4),
            "margin <=0.5",
            sum(x <= 0.5 for x in m),
            "winner shared",
            sum(c),
            "shared beats",
            sum(s),
            "median overlap",
            st.median(o),
            "shared tokens",
            sum(a * b for a, b in zip(s, d)),
        )
    for arm in ("codes", "float", "clip"):
        if (out / arm / "release.json").exists() and run.b.read(out / arm / "release.json")[
            "returncode"
        ] == 0:
            d = load(out, arm)
            a = Counter()
            for k in run.b.KEYS:
                for i, r in d[k].items():
                    other = native["w"][k][i]
                    a.update(
                        dict(
                            n=1,
                            sameIDs=r[1] == other[1],
                            sameScores=r[2] == other[2],
                            sameHash=r[3] == other[3],
                        )
                    )
            print("w vs", arm, dict(a))


if __name__ == "__main__":
    compare(run.D / sys.argv[1])
