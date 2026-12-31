import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
sets = []
for tag in ("selector-cuda01", "selector-cuda02"):
    folder = root / tag
    data = {f.name: json.loads(f.read_text())["records"] for f in folder.glob("*.json")}
    assert len(data) == 15 and sum(map(len, data.values())) == 45
    sets.append(data)
    print(
        tag,
        {
            a: round(mean(r["seconds"] for name, rs in data.items() if a in name for r in rs), 4)
            for a in ("147", "2560", "4032")
        },
    )
assert sets[0].keys() == sets[1].keys()
for field in (
    "hidden",
    "logits",
    "lattice",
    "selector",
    "unary",
    "covered",
    "tie16",
    "ce",
    "output",
):
    diffs = [
        name
        for name in sets[0]
        if any(r[field] != sets[0][name][0][field] for s in sets for r in s[name])
    ]
    print(field, len(diffs))
    if field != "output":
        assert not diffs, diffs
