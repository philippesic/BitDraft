import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "screen-audit/provisional-v1"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


r = json.loads((p / "report.json").read_bytes())
assert sha(p / "report.json") == "b20ee79ed3456279131a08b93c3ae3fb8676859ac4e2cee1ba8e57f67bebc24e"
assert (
    sha(p.parent / "audit.py") == r["code"]
    and sha(p / "quarantine.jsonl") == r["quarantine_sha256"]
)
assert r["status"] == "provisional_review_only" and not r["isolation_certified"]
q = defaultdict(set)
for line in (p / "quarantine.jsonl").open():
    row = json.loads(line)
    role = row["role"]
    q[role].add(row["offset" if role == "draw" else "ordinal"])
assert {k: len(v) for k, v in q.items()} == dict(cal=20, train=143003, draw=1544)
b = (p / "screen.jsonl").read_bytes().splitlines(keepends=True)
for name, sl in dict(draw_a=b[:1000], draw_b=b[1000:2000], subset_c=b[:3000], screen=b).items():
    f = p / (name + ".jsonl")
    assert f.read_bytes() == b"".join(sl) and sha(f) == r["outputs"][name]["sha256"]
rows = list(map(json.loads, b))
assert len({a["id"] for a in rows}) == len({a["prompt_sha256"] for a in rows}) == 10000
assert Counter(a["category"] for a in rows) == r["outputs"]["screen"]["categories"]
assert not any(1000 * a["stage"] + a["order"] + 1 in q["train"] for a in rows)
print(Counter(a["license"] for a in rows))
print(
    "first two",
    [(a["source"], a["role"], a["category"], a["license"], a["output_cap"]) for a in rows[:2]],
)
