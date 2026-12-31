from collections import Counter
from itertools import product
import run, sys
from run import b

KEYS = b.KEYS[1:]


def prefix(v):
    return next((i for i, hit in enumerate(v) if not hit), len(v))


def classify(row):
    gold, ids, walk, draft, h = row
    present = [g in s for g, s in zip(gold, ids)]
    hits = [g == d for g, d in zip(gold, draft)]
    p = prefix(hits)
    m = Counter(anchors=1, prefix=p, cover=sum(present), hit=sum(hits), oracle=prefix(present))
    m[f"len{p}"] = 1
    for i, (g, c, t) in enumerate(zip(gold, present, hits)):
        j = i + 1
        m[f"cov{j}"] += c
        m[f"hit{j}"] += t
        if i <= p:
            m[f"risk{j}"] += 1
            if i == p:
                code = "s" if c else "m"
                m[code] += 1
                m[f"{code}{j}"] += 1
            if i > 0:
                assert gold[i - 1] in ids[i - 1]
                assert ids[i][walk[i][ids[i - 1].index(gold[i - 1])]] == draft[i]
            continue
        m["after"] += 1
        if t:
            m["recover"] += 1
        elif not c:
            m["laterMissing"] += 1
        elif not present[i - 1]:
            m["noPred"] += 1
        elif ids[i][walk[i][ids[i - 1].index(gold[i - 1])]] == g:
            m["rescue"] += 1
        elif hits[i - 1]:
            m["rightPred"] += 1
        else:
            m["failedRescue"] += 1
        if (
            t
            and present[i - 1]
            and not hits[i - 1]
            and ids[i][walk[i][ids[i - 1].index(gold[i - 1])]] != g
        ):
            m["hurt"] += 1
    assert m["after"] == sum(
        m[k] for k in ("recover", "laterMissing", "noPred", "rescue", "rightPred", "failedRescue")
    )
    return m


def paired(x, y):
    assert x[0] == y[0]
    a, b = map(classify, [x, y])
    p, q = a["prefix"], b["prefix"]
    m = Counter(
        delta=p - q,
        deltaCover=a["cover"] - b["cover"],
        commonCov=sum(g in s and g in t for g, s, t in zip(x[0], x[1], y[1])),
        idsChanged=sum(i != j for i, j in zip(x[3], y[3])),
    )
    if p == q:
        m["tie"] = 1
    else:
        r, w, sign = (b, "plus", 1) if p > q else (a, "minus", -1)
        k = "m" if r["m"] else "s"
        m[w] = 1
        m[w + k] = 1
        m[w + k + "tokens"] = abs(p - q)
        m["net" + k] = p - q
        m[k + str(min(p, q) + 1)] = sign
        m["netCount" + k] = sign
    for i in range(3):
        m["surv" + str(i + 1)] = int(p > i) - int(q > i)
    return m


def sumrow(items):
    out = Counter()
    for it in items:
        out.update(it)
    return out


def table(rows, fields):
    names = fields.split()
    print("prompt", *names)
    for key, c in list(rows.items()) + [("total", sumrow(rows.values()))]:
        print(key, *(c[k] for k in names))


def stats(rows, k):
    vals = [r[k] for r in rows.values()]
    n = len(vals)
    jack = [sum(vals) - v for v in vals]
    boots = sorted(sum(r) for r in product(vals, repeat=n))
    return (min(jack), max(jack)), (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))])


def report(out, arms):
    data = {name: run.audit(out / name) for name in arms}
    for tag in ("q", "w"):
        if tag not in data or "live" + tag not in data:
            continue
        cmp = Counter()
        for key in KEYS:
            for i, x in data["live" + tag][key].items():
                y = data[tag][key][i]
                cmp.update(
                    dict(
                        overlap=1,
                        fullHash=x[-1] == y[-1],
                        sameDraft=x[3] == y[3],
                        samePrefix=classify(x)["prefix"] == classify(y)["prefix"],
                        sameSets=all(set(a) == set(b) for a, b in zip(x[1], y[1])),
                    )
                )
        print("schedule", tag, dict(cmp))
    for name, bykey in data.items():
        if name.startswith("live") or name == "codes":
            continue
        rows = {k: sumrow(classify(r) for i, r in bykey[k].items() if i < 157) for k in KEYS}
        print("arm", name)
        table(
            rows,
            "anchors cover hit prefix oracle len0 len1 len2 len3 m s cov1 cov2 cov3 risk1 m1 s1 risk2 m2 s2 risk3 m3 s3",
        )
        table(rows, "after recover laterMissing noPred rescue failedRescue rightPred hurt")
    for a, b1 in [("q", "w"), ("float", "w"), ("clip", "w"), ("float", "clip"), ("liveq", "livew")]:
        if not {a, b1} <= data.keys():
            continue
        allpairs = {
            k: {
                i: paired(x, data[b1][k][i])
                for i, x in data[a][k].items()
                if i in data[b1][k] and i < 157
            }
            for k in KEYS
        }
        rows = {k: sumrow(d.values()) for k, d in allpairs.items()}
        print("pair", a, b1, "n", sum(map(len, allpairs.values())))
        table(
            rows,
            "delta deltaCover plus tie minus plusm pluss minusm minuss plusmtokens plusstokens minusmtokens minusstokens netm nets surv1 surv2 surv3 idsChanged",
        )
        for field in ["delta", "netm", "nets", "deltaCover"]:
            print("leave one out then bootstrap", field, *stats(rows, field))
        for n in range(3):
            c = sumrow(p for d in allpairs.values() for i, p in d.items() if i % 3 == n)
            print("phase", n, c["delta"], c["netm"], c["nets"])
        for n in [156, 157]:
            c = sumrow(p for d in allpairs.values() for i, p in d.items() if i < n)
            print("cutoff", n, c["delta"], c["netm"], c["nets"])


if __name__ == "__main__":
    report(run.D / sys.argv[1], sys.argv[2:] or run.STEPS)
