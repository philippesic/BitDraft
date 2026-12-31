import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def rows(name):
    return [
        json.loads(s[8:]) for s in Path(name).read_text().splitlines() if s.startswith("measure ")
    ]


source = rows("speednv03.log")
repeats = rows("speednv04.log")
controls = {r["prompt"]: r for r in source if r["name"] == "cpu" and r["n"] > 3}
assert set(controls) == {148, 154, 2048, 3072, 4096} and len(repeats) == 9
for n, ref in sorted(controls.items()):
    fast = next(
        r
        for r in source
        if r["prompt"] == n and r["n"] == ref["n"] and r["name"] in ("tile", "defer")
    )
    assert ref["device"] == "cpu" and not any(
        ref[k] for k in ("fast_pack", "tiled", "deferred", "restored")
    )
    for row in [fast] + [r for r in repeats if r["prompt"] == n]:
        assert all(row[k] == ref[k] for k in ("tokens", "n", "raw", "logits", "eos"))
        assert row["device"] == "cuda:0" and row["graphs"] == 0
        assert row["tiled"] == row["n"] == len(row["tokens"])
        assert row["fast_pack"] == 156 * (row["n"] + int(not row["eos"]))
        assert row["deferred"] == row["restored"] == int(n > 2048)
        assert row["raw"][0] == 33280 * (n + row["n"] - int(row["eos"]))
        assert row["logits"][0] == row["n"] * 202048
    print(
        n, ref["n"], ref["sec"], fast["sec"], round(ref["sec"] / fast["sec"], 3), fast["decode_ms"]
    )
fixture = Path("../official-writer/synth1/raw/rows/00000")
raw = load_file(fixture / "capture.safetensors")["raw"]
record = json.loads((fixture / "record.json").read_bytes())
assert record["logits_sha256"] == controls[148]["logits"][1]
assert record["generated"] == controls[148]["tokens"]
tap_major = raw.view(-1, 5, 6656).transpose(0, 1).contiguous().view(torch.uint8)
assert hashlib.sha256(tap_major.numpy()).hexdigest() == controls[148]["raw"][1]
print("writer matched, minimum free MiB", min(r["free"] for r in repeats))
print(
    "decisions / logits / taps",
    sum(r["n"] for r in controls.values()),
    *(sum(r[k][0] for r in controls.values()) for k in ("logits", "raw")),
)
