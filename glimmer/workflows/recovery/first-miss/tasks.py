import json, subprocess, datetime as dt
from pathlib import Path

data = json.loads(subprocess.check_output(["pueue", "status", "--json"]))["tasks"]
selected = []
total = 0
matches = [
    r
    for r in data.values()
    if r.get("label", "") in [f"jw:bitdraft:firstmiss0{j}" for j in range(1, 5)]
]
for r in sorted(matches, key=lambda x: x["id"]):
    status = r["status"]["Done"]
    sec = (
        dt.datetime.fromisoformat(status["end"]) - dt.datetime.fromisoformat(status["start"])
    ).total_seconds()
    total += sec
    selected.append({k: r[k] for k in ("id", "label", "group", "status")})
    print(r["id"], r["label"], status["result"], round(sec, 3))
assert len(selected) == 4 and total < 600
print("total", round(total, 3))
Path("tasks.json").write_text(json.dumps(selected, indent=2) + "\n")
