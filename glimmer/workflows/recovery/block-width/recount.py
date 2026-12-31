import json
import statistics
import sys
from collections import Counter
from itertools import takewhile
from math import isfinite

from fixtures_width import PIN, PLAN, D, rows
from scoring import ARMS
from sealed_input import require

from assets import digest


def validate(data):
    ref, fixtures = rows()
    require(
        data["ref"] == PIN
        and data["plan"] == PLAN
        and data["synthetic"] is True
        and ref["packages"] == data["packages"]
        and ref["bf16_operands"] == data["fc"],
        "root",
    )
    require(all(digest(D / k) == v for k, v in data["source"].items()), "code")
    require(set(data["rows"]) == {key for key, _, _ in fixtures}, "schedule")
    require(data["rows"]["short02.0"] == data["rows"]["mixed01.4"], "repeat")
    counts = {}
    flat = []
    for key, ex, prior in fixtures:
        row = data["rows"][key]
        require(
            row["inputs"] == {k: v["input_sha256"] for k, v in prior["drift"].items()}, "inputs"
        )
        n = 5 * len(ex.anchors)
        expected = {}
        for w, k in [(16, 16), (16, 4), (16, 6), (4, 4), (6, 6)]:
            expected[f"{w}/{k}"] = dict(
                forward=n,
                override=n * int(w != k),
                query_slots=w * n,
                key_slots=5 * sum(ex.anchors) + w * n,
                conv=n * 10,
                rope=n * 5,
                sdpa=n * 5,
                norm=n,
                fc_bypass=n,
            )
        for label in ["full", "slice4", "slice6", "blocked4", "blocked6", "actual4", "actual6"]:
            expected[label] = dict(head=n, selector=n)
        require(expected == row["counts"], "counters")
        for k, v in expected.items():
            counts.setdefault(k, Counter()).update(v)
        for j, (a, t) in enumerate(zip(ex.anchors, row["traces"], strict=True)):
            require(
                t["anchor"] == a
                and t["gold"] == ex.tokens[a + 1 : a + 16].tolist()
                and set(t["arms"]) == set(ARMS),
                "anchor",
            )
            if key != "mixed01.4":
                flat.append((key, t))
            for i, arm in enumerate(ARMS):
                z = t["arms"][arm]
                reviewed = prior["traces"][arm][j]
                require(
                    z["full_hash"] == prior["witness"]["hidden"][2 + 5 * j + i]
                    and reviewed["anchor"] == a
                    and reviewed["gold"] == t["gold"]
                    and all(
                        reviewed[k] == z["full"][k] for k in ["proposals", "unary", "candidates"]
                    ),
                    "reference",
                )
                for label in (
                    "full",
                    "actual4",
                    "actual6",
                    "slice4",
                    "slice6",
                    "blocked4",
                    "blocked6",
                ):
                    p = z[label]
                    depth = 15 if label == "full" else int(label[-1]) - 1
                    length = min(depth, len(t["gold"]))
                    require(
                        len(p["proposals"]) == len(p["unary"]) == len(p["candidates"]) == length,
                        "length",
                    )
                    for pred, top in zip(p["proposals"], p["candidates"], strict=True):
                        require(
                            len(set(top)) == len(top) == 16
                            and pred in top
                            and all(0 <= i < 202048 for i in top),
                            "candidates",
                        )
                    if "rel_l2" in p:
                        require(isfinite(p["rel_l2"]) and p["rel_l2"] >= 0, "l2")
    print("witness", json.dumps(counts, sort_keys=True))
    print(
        "wall, allocated, reserved, RSS",
        *[data[k] for k in ("seconds", "peak_cuda_mib", "peak_reserved_mib", "peak_rss_mib")],
    )
    require(len(flat) == 90, "unique anchors")
    return flat


def prefix(p, y):
    return len(
        list(takewhile(bool, [i == j for i, j in zip(p["proposals"][: len(y)], y, strict=True)]))
    )


def compare(records, d, x, y, detail=False):
    c = Counter()
    positions = set()
    for key, t in records:
        u, v = [t["arms"][arm][label] for arm, label in (x, y)]
        gold = t["gold"][:d]
        n = len(gold)
        l, r = prefix(u, gold), prefix(v, gold)
        c.update(
            n=1,
            slots=n,
            base=l,
            test=r,
            up=int(r > l),
            down=int(r < l),
            abs=abs(r - l),
            first=int(u["proposals"][0] != v["proposals"][0]),
            first_correct_change=int((l > 0) != (r > 0)),
            fullbase=int(l == d),
            fulltest=int(r == d),
            complete=int(n == d),
        )
        for i, g in enumerate(gold):
            a, b = u["proposals"][i], v["proposals"][i]
            A, B = u["candidates"][i], v["candidates"][i]
            c.update(
                ids=int(a != b),
                sets=int(set(A) != set(B)),
                ordered=int(A != B),
                unary=int(u["unary"][i] != v["unary"][i]),
                base_hits=int(a == g),
                test_hits=int(b == g),
                in_base=int(g in A),
                in_test=int(g in B),
            )
        if l != r:
            j = min(l, r)
            miss = u if l < r else v
            pos = t["anchor"] + 1 + j
            positions.add((key, pos))
            c["miss_in16"] += int(gold[j] in miss["candidates"][j])
            if detail:
                print(
                    "change",
                    key,
                    t["anchor"],
                    l,
                    r,
                    "at",
                    pos,
                    "in16",
                    gold[j] in miss["candidates"][j],
                )
    c["positions"] = len(positions)
    return dict(c)


def report(flat):
    for w in (4, 6):
        d = w - 1
        actual = f"actual{w}"
        blocked = f"blocked{w}"
        sliced = f"slice{w}"
        print("DEPTH", d)
        for key in dict.fromkeys(key for key, _ in flat):
            sub = [r for r in flat if r[0] == key]
            print("row", key, compare(sub, d, ("bf16", "full"), ("bf16", actual)))
        for arm in ARMS:
            print("geometry", arm, compare(flat, d, (arm, "full"), (arm, actual), arm == "bf16"))
            print(
                "complete",
                arm,
                compare(
                    [r for r in flat if len(r[1]["gold"]) >= d], d, (arm, "full"), (arm, actual)
                ),
            )
            print("rescored", arm, compare(flat, d, (arm, "full"), (arm, sliced)))
            print("blocked vs actual", arm, compare(flat, d, (arm, blocked), (arm, actual)))
            z = [t["arms"][arm] for _, t in flat]
            print(
                "hidden",
                arm,
                "median_rel_l2",
                statistics.median(p[actual]["rel_l2"] for p in z),
                "actual_vs_full",
                sum(p[actual]["hidden"] != p[sliced]["hidden"] for p in z),
                "actual_vs_blocked",
                sum(p[actual]["hidden"] != p[blocked]["hidden"] for p in z),
                "blocked_logit_diff",
                sum(p[actual]["logits"] != p[blocked]["logits"] for p in z),
                "slice_logit_diff",
                sum(p["full"]["sliced_logits"][str(w)] != p[sliced]["logits"] for p in z),
            )
        for base, target in [
            ("bf16", "int8"),
            ("bf16", "raw_int8"),
            ("bf16", "original"),
            ("bf16", "q4_k"),
            ("original", "q4_k"),
        ]:
            for label in ("full", actual):
                print("arm", base, target, label, compare(flat, d, (base, label), (target, label)))
        if w == 4:
            print(
                "same d3 width 4 to 6", compare(flat, 3, ("bf16", "actual4"), ("bf16", "actual6"))
            )
        for label in ("full", actual):
            print(
                "common anchors",
                label,
                compare(
                    [r for r in flat if len(r[1]["gold"]) >= 5],
                    d,
                    ("bf16", "full"),
                    ("bf16", label),
                ),
            )


def exceptions(flat):
    for w in (4, 6):
        for key, t in flat:
            g = t["gold"][: w - 1]
            for label in ("full", f"actual{w}"):
                for target in ("int8", "raw_int8"):
                    a, b = [prefix(t["arms"][arm][label], g) for arm in ("bf16", target)]
                    if a != b:
                        print(
                            "storage change",
                            w,
                            key,
                            t["anchor"],
                            label,
                            target,
                            a,
                            b,
                            "at",
                            t["anchor"] + min(a, b) + 1,
                        )
            for arm, z in t["arms"].items():
                x, y = z[f"actual{w}"], z[f"blocked{w}"]
                if x["proposals"] != y["proposals"]:
                    print(
                        "blocked proposal change",
                        w,
                        key,
                        t["anchor"],
                        arm,
                        prefix(x, g),
                        prefix(y, g),
                    )
        for arm in ARMS:
            metrics = compare(flat, w - 1, (arm, f"actual{w}"), (arm, f"blocked{w}"))
            require(metrics["up"] == metrics["down"] == 0, "control prefix mismatch")
            metrics = compare(flat, w - 1, (arm, "full"), (arm, f"slice{w}"))
            require(
                metrics["ids"] == metrics["ordered"] == metrics["unary"] == 0, "rescore mismatch"
            )
            require(
                all(
                    t["arms"][arm]["full"]["sliced_logits"][str(w)]
                    == t["arms"][arm][f"slice{w}"]["logits"]
                    for _, t in flat
                ),
                "rescore logits",
            )
    print("control checks passed")


if __name__ == "__main__":
    flat = validate(json.loads((D / (sys.argv[1] + ".json")).read_text()))
    report(flat)
    exceptions(flat)
