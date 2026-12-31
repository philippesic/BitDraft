import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
scores = json.loads((root / "scores.json").read_bytes())
masks = json.loads((root / "receipt.json").read_bytes())["masks"]
single = json.loads(Path("../tap-replay/tap-01/scores.json").read_bytes())
output = {}
for arm, taps in masks.items():
    if not taps or arm.startswith("repeat"):
        continue
    table = output[arm] = {}
    for w, panel in scores[arm].items():
        rows = {}
        for k, row in panel["starts"].items():
            singles = {str(i): single[f"zero{i}"][w]["starts"][k] for i in taps}
            assert all(x["raw"] == row["raw"] for x in singles.values())
            effects = {i: x["delta"] for i, x in singles.items()}
            rows[k] = dict(
                single_deltas=effects,
                joint=row["delta"],
                residual=row["delta"] - sum(effects.values()),
                new_loss=row["delta"] < 0 and min(effects.values()) >= 0,
            )
        groups = {}
        for s, total in panel["totals"].items():
            part = {k: x for k, x in rows.items() if s == "all" or k.startswith(s + "-")}
            assert total["residual"] == sum(x["residual"] for x in part.values())
            novel = {k: x["joint"] for k, x in part.items() if x["new_loss"]}
            groups[s] = dict(
                new_losses=novel,
                tokens_lost=-sum(novel.values()),
                negative=sum(x["residual"] < 0 for x in part.values()),
                positive=sum(x["residual"] > 0 for x in part.values()),
            )
        table[w] = dict(starts=rows, groups=groups)
        print(arm, w, groups["all"])
with (root / "interactions.json").open("x") as f:
    json.dump(output, f, separators=(",", ":"))
