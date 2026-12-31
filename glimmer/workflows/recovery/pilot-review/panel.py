import json
import sys
from hashlib import sha256
from pathlib import Path

here = Path(__file__).resolve().parent
raw = (here / "diagnostic.json").read_bytes()
assert sha256(raw).hexdigest() == sys.argv[1]
d = json.loads(raw)
out = here.parents[1] / "whiteboard/glimmer-research/real-pilot.html"
data = {}
for phase, key in [("Opening", "widths"), ("Reply", "body_widths")]:
    data[phase] = {}
    for mode, row in d[key].items():
        bucket = data[phase][mode] = {}
        for n in [3, 5, 15]:
            sub = bucket[n] = {}
            for arm in ["bf16", "raw_int8", "int8", "original", "q4_k"]:
                path = "full" if n == 15 else f"actual{n + 1}"
                lengths = []
                for t in row["traces"]:
                    ids = t["arms"][arm][path]["proposals"]
                    lengths.append(next((i for i in range(n) if ids[i] != t["gold"][i]), n))
                assert len(lengths) == 32
                sub[arm] = lengths
out.write_text(
    (here / "panel.template")
    .read_text()
    .replace("DATA_HERE", json.dumps(data, separators=(",", ":")))
)
