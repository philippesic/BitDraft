import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent
saved = root.parent / "selector-cuda"
index = json.loads((saved / "index.json").read_bytes())
keys = (
    [f"leaves-{i}" for i in range(147, 151)]
    + [f"padded-{i}" for i in range(2049, 2072)]
    + [f"long-{i}" for i in range(2048, 4033, 64)]
)
assert __debug__ and len(set(keys)) == 59


def walk(rec):
    return [
        ids[row.index(max(row))]
        for ids, row in zip(rec["candidates"], rec["decisions"], strict=True)
    ]


def recount(job):
    folder = root / job
    log = (root / (job + ".log")).read_text()
    assert "FAST_OK " in log
    rows = {}
    baseline = []
    wall = Counter()
    changes = {}
    for phase in ("raw", "step2"):
        records = [json.loads(x) for x in (folder / f"{phase}.jsonl").read_text().splitlines()]
        native = (folder / f"{phase}.log").read_text()
        traces = [line for line in native.splitlines() if line.startswith("trace ")]
        assert len(traces) == len(records) and f"fattn_split={len(records) * 5}(" in native
        assert len(re.findall(r"w1ax.bits u32 += 8\n", native)) == 15
        by_run = {}
        for rec, line in zip(records, traces, strict=True):
            run = rec["run"]
            key = rec["key"]
            name, a = key.split("-")
            w = rec["width"]
            entry = index[name]["entries"][key]
            expected = json.loads(
                (saved / "selector-cuda03" / f"{phase}-{key}-1-{w}.json").read_bytes()
            )
            assert expected["fixture"] == entry["hashes"][str(w)]
            ref = next(x for x in expected["records"] if x["mode"] == 1)
            if run == 0:
                baseline.append(ref["seconds"])
            assert not rec["diff"]
            for field in ["hidden", "logits", "output", "lattice", "selector", "unary"]:
                assert rec[field] == ref[field], (key, w, field)
            assert walk(rec) == walk(ref) == rec["selector"]
            assert len(walk(rec)) == w - 1
            for item in [rec, ref]:
                assert all(len(set(c)) == 16 for c in item["candidates"])
            assert rec["reordered"] == (rec["candidates"] != ref["candidates"])
            for i in range(w - 1):

                def scores(item, i=i):
                    return dict(zip(item["candidates"][i], item["decisions"][i], strict=True))

                assert scores(rec) == scores(ref)
            post = key in ("leaves-147", "padded-2066", "long-4032")
            add = int(a) if w == 4 else 0
            count = (27 + int(w == 4)) * post
            assert rec["added"] == add and rec["verified"] == count
            assert (
                line
                == f"trace a={a} w={w} fa=1 mode={1 + post} fc={add} w1=15 flash=5 softmax=0 head=1 gate=1 top=1 score=2 lattice=1 emb=1 verified={count}"
            )
            by_run.setdefault(run, []).append(rec)
            score = sum(walk(rec)[:i] == entry["labels"][:i] for i in range(1, w))
            changes.setdefault((run, w, key), []).append(score)
        for run, group in by_run.items():
            policy = group[0]["policy"]
            order = keys[::-1] if policy == "descending" else keys
            assert [(r["key"], r["width"]) for r in group] == [
                (k, w) for k in order for w in (4, 6)
            ]
            assert sum(r["init"] for r in group) == 1
            assert sum(r["sent"] for r in group) == 6253
            assert sum(r["added"] for r in group) == 145254
            assert sum(r["verified"] for r in group) == 165
            rows.setdefault(run, []).extend(group)
            wall[run] += float(
                re.search(
                    f"pass {phase} {run} {policy} calls 118 wall ([0-9.]+) mismatch {{}}", log
                )[1]
            )
    print(job, "historical mode 1", len(baseline), round(sum(baseline), 4), "s")
    for run, group in rows.items():
        assert len(group) == 236
        print(
            group[0]["policy"],
            "matches",
            len(group),
            "reordered",
            sum(r["reordered"] for r in group),
            "pass seconds",
            round(wall[run], 4),
            "per model-start ms",
            round(wall[run] * 1000 / 118, 2),
        )
        print(
            "means in ms / model-start",
            {k: round(sum(r["ms"][k] for r in group) / 118, 3) for k in group[0]["ms"]},
        )
        print(
            "host check ms",
            round(2 * mean(r["host"] for r in group), 3),
            "in-loop median ms",
            round(
                median(
                    sum(r["roundtrip"] + r["host"] for r in group[i : i + 2])
                    for i in range(0, 236, 2)
                ),
                3,
            ),
        )
        for w in (4, 6):
            panel = {k: changes[run, w, k] for k in keys}
            totals = list(map(sum, zip(*panel.values(), strict=True)))
            delta = {k: v for k, v in panel.items() if v[0] != v[1]}
            assert totals == ([110, 110] if w == 4 else [152, 153])
            assert delta == ({} if w == 4 else {"padded-2066": [3, 1], "long-4032": [0, 3]})
            print("d", w - 1, totals, delta)
    return {(i // 118, r["key"], r["width"]): r["anchor"] for i, r in enumerate(rows[0])}


if len(sys.argv) > 1:
    recount(sys.argv[1])
else:
    for job in ("selector-fast01", "selector-fast02"):
        records = [json.loads(x) for x in (root / job / "raw.jsonl").read_text().splitlines()]
        for run in sorted({r["run"] for r in records}):
            group = [r for r in records if r["run"] == run]
            assert len(group) == 20
            assert all(walk(r) == r["selector"] for r in group)
            diffs = Counter(f for r in group for f in r["diff"])
            policy = group[0]["policy"]
            assert (diffs["hidden"], diffs["selector"]) == {"delta": (14, 4), "tail": (12, 3)}.get(
                policy, (0, 0)
            )
            print(
                job,
                run,
                policy,
                dict(diffs),
                {k: round(sum(r["ms"][k] for r in group) / 10, 2) for k in group[0]["ms"]},
            )
    assert recount("selector-fast03") == recount("selector-fast04")
print("AUDIT_OK")
