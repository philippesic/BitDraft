import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

path = Path(__file__).with_name("timing.json")
records = json.loads(path.read_text()) if path.exists() else {}
status = json.loads(subprocess.check_output(["pueue", "status", "--json"]))
for task_id, task in status["tasks"].items():
    label = task.get("label") or ""
    if not label.startswith("jw:bitdraft:fw-"):
        continue
    done = task["status"].get("Done")
    if not done:
        raise SystemExit(f"waiting for {label}")
    dt = datetime.fromisoformat(done["end"]) - datetime.fromisoformat(done["start"])
    records[task_id] = dict(name=label, seconds=dt.total_seconds(), **done)
path.write_text(json.dumps(records, indent=2) + "\n")
spent = sum(x["seconds"] for x in records.values())
print(
    f"{len(records)} GPU tasks including failures, {spent:.3f} seconds, {720 - spent:.3f} seconds remaining"
)
if len(sys.argv) > 1 and spent + int(sys.argv[1]) + 10 > 720:
    raise SystemExit("insufficient budget with kill grace")
