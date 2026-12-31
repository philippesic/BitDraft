import json
import subprocess
from datetime import datetime
from pathlib import Path

status = json.loads(subprocess.check_output(["pueue", "status", "--json"]))
jobs = {}
for task_id, task in status["tasks"].items():
    name = task.get("label") or ""
    if not name.startswith("jw:bitdraft:speednv"):
        continue
    done = task["status"].get("Done")
    if done is None:
        raise SystemExit(f"{name} still active")
    runtime = datetime.fromisoformat(done["end"]) - datetime.fromisoformat(done["start"])
    jobs[name] = dict(task=task_id, runtime=runtime.total_seconds(), **done)
path = Path(__file__).with_name("timing.json")
if path.exists():
    jobs = {**json.loads(path.read_text()), **jobs}
path.write_text(json.dumps(jobs, indent=2) + "\n")
elapsed = sum(record["runtime"] for record in jobs.values())
print(len(jobs), "jobs", round(elapsed, 2), "seconds billed including failures")
if elapsed + 280 > 1200:
    raise SystemExit("Insufficient remaining GPU time for a full pilot")
