from metrics import *


def main(out):
    d = {name: run.audit(out / name) for name in ("q", "w")}
    clusters = []
    for k in KEYS:
        row = Counter()
        for i in range(157):
            a, b = [d[z][k][i] for z in ["q", "w"]]
            c = paired(a, b)
            row.update(c)
            p, q = classify(a)["prefix"], classify(b)["prefix"]
            if p != q:
                s = str(min(p, q) + 1)
                row["signed" + s + ("m" if c["netm"] else "s")] += p - q
        clusters.append(row)
    allrows = sumrow(clusters)
    print(allrows)
    for i in range(5):
        y = sumrow(clusters[:i] + clusters[i + 1 :])
        print("drop", KEYS[i], y["nets"] / y["delta"], y["delta"] / 628)
    for name in ("q", "w"):
        live = run.audit(out / ("live" + name))
        for k in KEYS:
            print("shared natural", name, k, len(live[k]), sum(i < 157 for i in live[k]))
        joint = []
        other = run.audit(out / ("live" + ("w" if name == "q" else "q")))
        for k in KEYS:
            joint.extend(classify(r) for i, r in live[k].items() if i < 157 and i in other[k])
        print("joint", name, sumrow(joint))


if __name__ == "__main__":
    main(run.D / sys.argv[1])
