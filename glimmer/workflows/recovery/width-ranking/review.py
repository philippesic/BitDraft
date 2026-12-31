import json
from pathlib import Path

here = Path(__file__).resolve().parent
source = here.parent / "short-parity"
summary = json.loads((source / "full.json").read_text())
control = sorted((source / "control/raw").glob("*.json"))
assert len(control) == 59
data = []
for depth, width in [(3, 16), (3, 4), (3, 6), (5, 16), (5, 6)]:
    out = {}
    for engine in ["python", "native"]:
        pairs = {}
        for base in control:
            key = base.stem
            scores = []
            for model in ["raw", "step2"]:
                ref = json.loads((source / "control" / model / base.name).read_bytes())
                if width == 16:
                    record = ref[engine]
                else:
                    file = source / "original" / model / f"{key}-{width}-{engine}.json"
                    record = json.loads(file.read_bytes())
                    assert record["info"] == ref["info"] and record["width"] == width
                    assert record["engine"] == engine
                    if engine == "native":
                        assert f"n_tokens={width} " in record["dispatch"]["marker"]
                    else:
                        assert record["dispatch"]["hidden"] == [1, width, 6656]
                labels = ref["info"]["labels"]
                assert len(labels) >= depth and ref["info"]["overlap"] == 0
                seq = record["selector"]
                assert len(seq) == width - 1
                scores.append(next((i for i in range(depth) if labels[i] != seq[i]), depth))
            pairs[key] = scores
        raw = sum(x for x, y in pairs.values())
        step = sum(y for x, y in pairs.values())
        diff = step - raw
        reported = summary["results"][str(depth)][str(width)]["all"][engine]
        assert [raw, step, diff] == [
            reported["raw"]["prefix"],
            reported["step2"]["prefix"],
            reported["gain"],
        ]
        changes = {k: y - x for k, (x, y) in pairs.items() if x != y}
        flipped = [k for k, v in changes.items() if diff * (diff - v) < 0]
        print(depth, width, engine, raw, step, changes, "sign flip on omission", flipped)
        out[engine] = [raw, step, *pairs["long-2560"]]
    data.append([depth, width, out["python"], out["native"]])
assert data[1][-1] == [110, 111, 0, 3] and data[-1][-1] == [153, 149, 5, 0]
print(json.dumps(data))
