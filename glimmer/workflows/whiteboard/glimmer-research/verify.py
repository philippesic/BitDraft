import json
import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
pilot = here.parents[1] / "glimmer-pilot"
official = here.parents[1] / "glimmer-production"
for link in re.findall(r'\]\(([^)]+)\)', (here / "research.md").read_text()):
    if not link.startswith("https:"):
        assert (here / link).exists(), link

matches = 0
for panel, expected in {
    "dc_upstream_b1": {0: 67.16, 7: 112.70, 15: 116.79},
    "dc_b1_sk8": {0: 64.19, 3: 51.16, 7: 36.75, 15: 23.21},
    "dc_b1_sk1": {0: 63.65, 7: 37.05, 15: 22.69},
    "dc_16k_sk8": {0: 21.25, 7: 17.32, 15: 13.79},
}.items():
    folder = pilot / panel
    summary = json.loads((folder / "summary.json").read_text())
    target = {}
    for depth, rate in expected.items():
        record = summary[str(depth)]
        tokens = same = 0
        seconds = 0.0
        for case in record["cases"]:
            row = json.loads((folder / str(depth) / f"{case}.json").read_text())
            response = row["response"]
            ids = response["tokens"]
            assert ids and len(ids) == response["tokens_predicted"]
            if case != "warm":
                tokens += len(ids)
                seconds += row["wall"]
            if not depth:
                target[case] = ids
            same += ids == target[case]
        assert round(tokens / seconds, 2) == rate
        if depth:
            if panel == "dc_upstream_b1":
                assert same == {7: 2, 15: 1}[depth]
            else:
                assert same == len(target)
                matches += same
        print(panel, depth, rate, same, len(target), record["mem_mib"] - summary["0"]["mem_mib"])
assert matches == 34
profile = subprocess.check_output([sys.executable, "-B", "prof/report.py", "0", "7", "15"], cwd=pilot, text=True)
for actual, saved in zip(profile.split(), (pilot / "prof/phases-rec.txt").read_text().split(), strict=True):
    if actual != saved:
        assert abs(float(actual) - float(saved)) < 1e-10
print(profile)
weights = next(official.glob("*NVFP4-assistant/model.safetensors"))
assert weights.stat().st_size == 1870223840
with weights.open("rb") as stream:
    header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
for group, expected_bytes in [("mlp.", 1121402940), ("selector", 210305024)]:
    total = sum(t["data_offsets"][1] - t["data_offsets"][0] for name, t in header.items() if group in name)
    assert total == expected_bytes
    print(group, total)
