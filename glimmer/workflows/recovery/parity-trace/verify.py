import json
from pathlib import Path


def read(mode):
    return json.loads(Path(mode + ".json").read_text())


control = read("python")
local = read("local")
cpu = read("cpu")
rounded = read("rounded")
codes = read("codes")
fusion = read("cpu_fc")
accumulation = read("cpu_sum")

assert control["native.drafts"]["neq"] == 15
assert control["fusion"]["rel"] > 1e-3
assert local["fusion"]["rel"] < 1e-6
checks = {key: row for key, row in local.items() if not key.endswith((".unrounded", ".half"))}
assert max(row["rel"] for row in checks.values()) < 1e-6
assert all(
    row["neq"] == 0
    for key, row in cpu.items()
    if not key.startswith("python.") and key not in ("native.ids", "native.lattice")
)
assert control["0.gate_codes"]["neq"] > rounded["0.gate_codes"]["neq"] > 0
assert codes["hidden"]["rel"] < 0.01
assert codes["native.drafts"]["neq"] == 1
assert fusion["fusion"] == control["fusion"]
assert accumulation["fusion"] == rounded["fusion"]
assert fusion["native.drafts"]["neq"] == 15
assert accumulation["native.drafts"]["neq"] == 14
assert cpu["native.aligned"]["neq"] == 0
for i in range(5):
    for side in ("gate", "down"):
        key = f"{i}.{side}_codes"
        assert local[key]["neq"] == local[key + ".direct"]["neq"] == 0
        assert local[key + ".step"]["neq"] == 0
    print(
        i,
        control[f"{i}.gate_codes"]["neq"],
        control[f"{i}.down_codes"]["neq"],
        control[f"{i}.out"]["rel"],
    )
print("A4 trace verified")
