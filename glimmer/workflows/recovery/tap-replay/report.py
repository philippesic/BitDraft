import json
import sys
from collections import Counter
from pathlib import Path

from score import INDEX, KEYS, decision, fingerprint, read_arm, summary

folder = Path(sys.argv[1])
index = json.loads(INDEX.read_bytes())
arms = ["raw", "zero2", "zero14", "zero26", "zero38", "zero50", "repeat26"]
rows = {}
scores = {}
prints = {}
assert __debug__
for arm in arms:
    log = (folder / f"{arm}.log").read_text()
    assert log.count("DFlash extract_layers = [2, 14, 26, 38, 50]") == 1
    data = rows[arm] = read_arm(folder, arm)
    prints[arm] = fingerprint(data)
    if arm == "raw":
        assert prints[arm] == "1180a9b937bfc23db3ccc2bfbaf7a8a9758724ff3e83ed3c88dc66b0ec5dd59b"
    else:
        assert all(r["hidden"] != rows["raw"][key]["hidden"] for key, r in data.items())
    if arm == "repeat26":
        assert prints[arm] == prints["zero26"]
    scores[arm] = {}
    for w in (4, 6):
        start = {}
        for k in KEYS:
            entry = index[k.split("-")[0]]["entries"][k]
            raw = decision(rows["raw"][k, w], entry)
            candidate = decision(data[k, w], entry)
            start[k] = dict(raw=raw, candidate=candidate, delta=candidate["prefix"] - raw["prefix"])
        totals = {}
        for stream in ["all", "leaves", "padded", "long"]:
            subset = {
                k: v for k, v in start.items() if stream == "all" or k.startswith(stream + "-")
            }
            values = totals[stream] = summary(subset)
            movement = Counter()
            for row in subset.values():
                a, b = [row[x]["first_miss"] for x in ("raw", "candidate")]
                movement[f"{a['slot'] if a else 'full'}->{b['slot'] if b else 'full'}"] += 1
            misses = [row["candidate"]["first_miss"] for row in subset.values()]
            values.update(
                movement=movement,
                slot1=sum(bool(m and m["slot"] == 1) for m in misses),
                uncovered=sum(bool(m and not m["covered"]) for m in misses),
                full=misses.count(None),
            )
            print(
                f"{arm:8} d{w - 1} {stream:6} {values['candidate']:3} {values['delta']:+4} "
                f"later/earlier/same {values['wins']}/{values['losses']}/{values['ties']} "
                f"slot1 {values['slot1']} full {values['full']} uncovered {values['uncovered']}"
            )
        assert totals["all"]["raw"] == {4: 110, 6: 152}[w]
        scores[arm][str(w)] = dict(totals=totals, starts=start)
assert len(set(prints.values())) == 6 and scores["zero26"] == scores["repeat26"]
for name, doc in [("scores", scores), ("fingerprints", prints)]:
    with (folder / f"{name}.json").open("x") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
