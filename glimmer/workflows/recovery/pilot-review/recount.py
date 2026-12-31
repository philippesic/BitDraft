import json
import sys
from hashlib import sha256
from pathlib import Path

here = Path(__file__).resolve().parent
buf = (here / "diagnostic.json").read_bytes()
assert sha256(buf).hexdigest() == sys.argv[1]
result = json.loads(buf)
assert result["synthetic"] is result["training_approved"] is result["isolation_certified"] is False
arms = ["bf16", "int8", "raw_int8", "original", "q4_k"]


def prefix(ids, gold):
    return next((i for i, (x, y) in enumerate(zip(ids, gold, strict=True)) if x != y), len(ids))


def delta(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


def flat(x):
    return [k for row in x for k in row]


print(
    "section mode depth arm prefix_sum diff_prefix_vs_bf16 changed_proposals_vs_bf16 changed_sets_vs_bf16 diff_prefix_vs_slice diff_prefix_vs_blocked"
)
for section, keys in [("reports", "widths"), ("body", "body_widths")]:
    for mode, data in result[keys].items():
        reference = result[section][mode][0]
        traces = data["traces"]
        start = reference["alignment"]["first"]
        assert [t["anchor"] for t in traces] == list(range(start, start + 32))
        assert all(len(t["gold"]) == 15 for t in traces)
        for depth in (3, 5, 15):
            width = depth + 1
            key = f"actual{width}" if depth != 15 else "full"
            for arm in arms:
                ids = []
                counts = []
                candidates = []
                sliced = []
                blocked = []
                for t in traces:
                    gold = t["gold"][:depth]
                    row = t["arms"][arm]
                    v = row[key]
                    ids.append(v["proposals"])
                    counts.append(prefix(v["proposals"], gold))
                    candidates.append([set(c) for c in v["candidates"]])
                    if depth != 15:
                        assert row[f"slice{width}"]["proposals"] == row["full"]["proposals"][:depth]
                        sliced.append(prefix(row[f"slice{width}"]["proposals"], gold))
                        blocked.append(prefix(row[f"blocked{width}"]["proposals"], gold))
                if arm == "bf16":
                    base = counts, flat(ids), flat(candidates)
                if depth == 15:
                    assert counts == reference["scores"][arm]["by_anchor"]
                print(
                    section,
                    mode,
                    depth,
                    arm,
                    sum(counts),
                    delta(counts, base[0]),
                    delta(flat(ids), base[1]),
                    delta(flat(candidates), base[2]),
                    delta(counts, sliced) if sliced else "-",
                    delta(counts, blocked) if blocked else "-",
                )
print("peak_allocated_mib", result["peak_both_mib"])
