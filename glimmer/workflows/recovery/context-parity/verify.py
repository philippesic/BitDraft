import hashlib
import json
import math
from pathlib import Path

base = Path(__file__).resolve().parent
summary = json.loads((base / "summary.json").read_text())
expected = {
    "short": list(range(148, 167)),
    "leaves": list(range(147, 151)),
    "padded": list(range(2049, 2072)),
    "long": list(range(2048, 4081, 64)),
}
keys = [f"{name}-{pos}" for name, anchors in expected.items() for pos in anchors]
assert len(keys) == len(set(keys)) == 78
out = {}
for model in ("raw", "step2"):
    folder = base / model
    assert not list(folder.glob("*.bin"))
    assert len(list(folder.glob("*.json"))) == 78
    rows = {}
    for key in keys:
        t = json.loads((folder / (key + ".json")).read_text())
        meta = json.loads((folder / (key + ".native")).read_text())
        assert all(t[k] == v for k, v in meta.items())
        assert t["runner"] == hashlib.sha256((base / "test3").read_bytes()).hexdigest()
        assert t["head_match"]
        assert t["info"]["key"] == key
        assert len(t["shared"]) == 15 and all(0 <= v <= 16 for v in t["shared"])
        assert all(
            -1.00001 < v < 1.00001 for field in ("hidden_cos", "logit_cos") for v in t[field]
        )
        for engine in ("python", "native"):
            part = t[engine]
            y = t["info"]["labels"]
            assert len(part["ce"]) == len(y) == len(part["covered"])
            w = [math.exp(-j / 7) for j in range(len(y))]
            ce = sum(u * v for u, v in zip(w, part["ce"], strict=True)) / sum(w)
            assert math.isclose(ce, part["loss"], abs_tol=1e-5)
            assert len(part["selector"]) == len(part["unary"]) == 15
        rows[key] = t
    out[model] = {}
    for d in (3, 5, 15):
        selected = [
            v
            for k, v in rows.items()
            if not k.startswith("short-") and len(v["info"]["labels"]) >= d
        ]
        result = summary[f"new-{d}"][model]
        assert len(selected) == result["windows"] == (45 if d == 15 else 59)
        assert all(r["info"]["overlap"] == 0 for r in selected)

        def reaches(seq, t, d=d):
            return sum(seq[:i] == t[:i] for i in range(1, d + 1))

        for e in ("python", "native"):
            g = result[e]
            lens = [reaches(r[e]["selector"], r["info"]["labels"]) for r in selected]
            assert sum(lens) == g["prefix"] and g["hist"] == [lens.count(i) for i in range(d + 1)]
            assert (
                sum(reaches(r[e]["unary"], r["info"]["labels"]) for r in selected)
                == g["unary_prefix"]
            )
            assert (
                sum(reaches(r[e]["covered"], [True] * d) for r in selected) == g["covered_prefix"]
            )
            assert g["miss_out"] + g["miss_in"] + g["miss_harm"] + g["hist"][-1] == len(selected)
            assert g["prefix"] <= g["covered_prefix"] <= g["covered"]
        assert result["first_miss_disagree"] == sum(
            reaches(r["python"]["selector"], r["info"]["labels"])
            != reaches(r["native"]["selector"], r["info"]["labels"])
            for r in selected
        )
        out[model][d] = [
            result["windows"],
            result["selector_match"],
            result["first_miss_disagree"],
            result["python"]["prefix"],
            result["native"]["prefix"],
        ]
    if model == "raw":
        baseline = rows
    else:
        assert all(rows[k]["info"]["context"] == baseline[k]["info"]["context"] for k in keys)
        assert all(rows[k]["output"] != baseline[k]["output"] for k in keys)
        print(
            "training-anchor initial weighted CE, three threads",
            baseline["short-148"]["python"]["loss"],
        )
print("PASS", out)
