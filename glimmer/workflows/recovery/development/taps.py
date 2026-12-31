from pathlib import Path
import json
import subprocess

here = Path(__file__).resolve().parent
root = here.parent / "tap-replay"
subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS", "offline.sha256"], check=True, cwd=root)
subprocess.run(["sha256sum", "--quiet", "-c", "evidence.sha256"], check=True, cwd=root / "tap-01")
scores = json.loads((root / "tap-01/scores.json").read_bytes())
sets = {"All five": scores["raw"]}
for tap in [2, 14, 26, 38, 50]:
    sets[f"Without {tap}"] = scores[f"zero{tap}"]
joint = here.parent / "tap-joint"
subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS", "offline.sha256"], check=True, cwd=joint)
subprocess.run(["sha256sum", "--quiet", "-c", "evidence.sha256"], check=True, cwd=joint / "joint-01")
pairs = json.loads((joint / "joint-01/scores.json").read_bytes())
for width in ("4", "6"):
    assert pairs["raw"][width]["starts"] == scores["raw"][width]["starts"]
for mask in ("2_14", "2_26", "14_26", "2_14_26"):
    sets["Without " + mask.replace("_", ", ")] = pairs["zero" + mask]
data = {}
for w in ("4", "6"):
    data[w] = {}
    for group in ("all", "leaves", "padded", "long"):
        series = {}
        for name, values in sets.items():
            v = values[w]
            cohort = [x for key, x in v["starts"].items() if group == "all" or key.startswith(group + "-")]
            out = [len(cohort), sum(row["candidate"]["prefix"] for row in cohort), sum(row["candidate"]["prefix"] == 0 for row in cohort), sum(row["candidate"]["prefix"] == int(w) - 1 for row in cohort)]
            assert out == [v["totals"][group][key] for key in ("n", "candidate", "slot1", "full")]
            series[name] = out
        data[w][group] = series
print((here / "taps.template").read_text().replace("DATA_HERE",json.dumps(data, separators=(",",":"))),end="")
