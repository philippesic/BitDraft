import math
import re
import sys
from live import ARMS, D, b

def pair(row):
    return f'{row["accepted"]}/{row["proposed"]}'

def rate(row):
    return row["accepted"] / row["proposed"] if row["proposed"] else 0

def avg(arm):
    return combined[arm]["output"]/combined[arm]["wall"]

def tps(arm):
    return [x["total"]["output"]/x["total"]["wall"] for x in passes[arm]]

out = D / sys.argv[1]
records = b.read(out / "results.json")
passes = {arm: [r for r in records.values() if r["arm"]==arm] for arm in ARMS}
combined = {}
print("arm  total-wall-s  prefill-s  decode-s  HTTP-t/s  prefill-t/s  decode-t/s  vs-target  forward/reverse  per-pass  %  warm/last-MiB")
for arm, logs in passes.items():
    assert len(logs) == 2
    for name, rec in records.items():
        if rec["arm"] != arm:
            continue
        folder = out / name
        log = (folder / "server.log").read_text()
        assert "n_slots = 1, n_ctx_slot = 4096" in log
        for key in b.KEYS:
            row = b.read(folder / f"{key}.json")
            t = row["response"]["timings"]
            assert math.isclose(t["prompt_per_second"], t["prompt_n"]*1000/t["prompt_ms"])
            assert math.isclose(t["predicted_per_second"], (t["predicted_n"]-1)*1000/t["predicted_ms"])
            assert row["wall"]*1000 >= t["prompt_ms"]+t["predicted_ms"]
    for k in b.KEYS:
        assert pair(logs[0]["rows"][k])==pair(logs[1]["rows"][k])
    z = combined[arm] = {k:sum(x["total"][k] for x in logs) for k in logs[0]["total"]}
    assert z["output"] == 1600 and z["prompt"] == 5144
    print(arm,*(f'{z[k]:.6f}' for k in ("wall","prefill","decode")),
          *(f"{x:.3f}" for x in (avg(arm),5144/z["prefill"],1590/z["decode"], avg(arm)/avg("target"), *tps(arm))),
          pair(logs[0]["total"]), f"{rate(z):.3%}", [x["memory_mib"] for x in logs])
print("Prompt counts, accepted/proposed",*ARMS)
for k in b.KEYS:
    print(k,*(pair(logs[0]["rows"][k]) for logs in passes.values()))
for metric in ("wall","decode","prefill"):
    print("Summed seconds",metric,*ARMS)
    for k in b.KEYS[1:]:
        print(k,*(f'{sum(x["rows"][k][metric] for x in logs):.6f}' for logs in passes.values()))
for a,c in [("matched","pilot"),("raw4","scaled"),("raw4","matched"),("raw6","raw4"),("raw6","matched"),("raw4","target"),("raw6","target")]:
    print(a, "vs", c, "HTTP pooled/forward/reverse", f"{avg(a)/avg(c)-1:+.3%}",*(f"{x/y-1:+.3%}" for x,y in zip(tps(a),tps(c),strict=True)),
          f'acc pp {100*(rate(combined[a])-rate(combined[c])):+.3f}')
for metric,fn in [("HTTP",avg),("wall",lambda a:combined[a]["wall"]),("acceptance",lambda a:rate(combined[a]))]:
    print("fraction of gap recovered", metric, (fn("raw4")-fn("scaled"))/(fn("matched")-fn("scaled")))
for name, x in records.items():
    print(name, x["dc"], x["w1"])
print("SUMMARY_PASS")
