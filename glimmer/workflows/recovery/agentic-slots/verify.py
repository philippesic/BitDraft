import json
import runpy
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
items = json.loads((here / "slots.json").read_bytes())
assert len(items) == 1200
slots = {r["slot"]: r for r in items}
assert len(slots) == 1200 and 1 in slots and 2 not in slots
assert Counter(r["category"] for r in items) == {"conversation": 524, "code": 436, "reasoning": 240}
expected = {
    "code": (150, 50),
    "conversation": (135, 15),
    "documents": (90, 10),
    "multilingual": (72, 8),
    "reasoning": (75, 75),
    "structured": (38, 2),
    "tools": (72, 8),
    "writing": (72, 8),
}
positions = 0
with (here.parent / "screen-tokenize/review-v1/screen.jsonl").open("rb") as f:
    for block in range(10):
        kept = Counter()
        spare = Counter()
        ordinary = set()
        for slot in range(block * 1000 + 1, block * 1000 + 1001):
            r = json.loads(next(f))
            cell = r["category"], r["thinking"]
            if slot in slots:
                i = slots[slot]
                assert (i["category"], i["thinking"]) == cell and cell not in ordinary
                assert i["inputs"] == r["input_tokens"] and i["cap"] == r["output_cap"]
                spare[r["thinking"]] += 1
            else:
                ordinary.add(cell)
                kept[cell] += 1
                positions += r["input_tokens"] + r["output_cap"]
        assert spare == {False: 96, True: 24}
        assert kept == {
            (cat, bool(i)): n for cat, pair in expected.items() for i, n in enumerate(pair)
        }
    assert f.read() == b""
assert positions + sum(i["inputs"] + i["cap"] for i in items) == 15_121_094
capacity = runpy.run_path(str(here.parent / "packed-writer/audit.py"))["capacity"]
for name, n in [("current", 15121094), ("conditional", positions + 4096 * len(slots))]:
    budget = capacity(n)
    assert budget["taps"] == 33800 * n + 133152 * 10000
    print(
        name,
        n,
        "positions",
        budget["taps"] / 2**30,
        "GiB features",
        sum(budget.values()) / 2**30,
        "GiB including overhead",
    )
print("checked all ten blocks")
