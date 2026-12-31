import json

import audit as a
from test_audit import row

guard, meta = a.load()
cases = {}
for i, alias in enumerate(
    meta["coverage"]["removed_dev"]
    + [
        "tree:f4ebbdc2-4ac4-45d8-986a-7a74afe97ca0",
        "nemotron-chat:a4d5dd29-f16d-4505-aa15-7ea116494c22",
    ]
):
    flags, _ = guard.check(row(i, aliases=[alias]))
    if "protected_identity" not in flags:
        raise ValueError(alias)
cases["historical_alias_rejections"] = i + 1
for name in meta["pins"]:
    if name.endswith("texts.jsonl"):
        with (a.ART / name).open() as f:
            text = json.loads(next(f))["text"]
        flags, _ = guard.check(row(name, text))
        if "exact" not in flags:
            raise ValueError(name)
        cases[name] = flags
    if name.endswith("_splits.json"):
        alias = json.loads((a.ART / name).read_bytes())["probe"][0]["id"]
        flags, _ = guard.check(row(name, aliases=[alias]))
        if "protected_identity" not in flags:
            raise ValueError(name)
        cases[name] = flags
flags, _ = guard.check(row("positive-control", "Consider xzqube and jqzeta together."))
if flags:
    raise ValueError(flags)
cases["clean_control_admitted"] = True
meta.update(
    tests=cases, code=a.sha256_file(a.HERE / "audit.py"), isolation_certified=False, gaps=a.GAPS
)
(a.HERE / "input-check.json").write_bytes(a.canonical_json(meta))
print(meta["coverage"], cases)
