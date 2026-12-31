import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent / "candidate-replay"
sys.path.insert(0, str(root))
import score

if not __debug__:
    raise RuntimeError("verification requires assertions")


def panel(job, arm):
    assert re.fullmatch("replay-[0-9]+", job)
    folder = root / job
    subprocess.run(["sha256sum", "--quiet", "-c", "evidence.sha256"], check=True, cwd=folder)
    assert hashlib.sha256(score.INDEX.read_bytes()).hexdigest() == "8ede5ed3199d05e0a41631651610bc54d78b8732f4b3ebf4d4000302b72fa516"
    idx = json.loads(score.INDEX.read_bytes())
    expected = json.loads((folder / "scores.json").read_bytes())
    assert score.fingerprint(score.read_arm(folder, "raw")) == "1180a9b937bfc23db3ccc2bfbaf7a8a9758724ff3e83ed3c88dc66b0ec5dd59b"
    rows = score.read_arm(folder, arm)
    results = {}
    for d in (3, 5):
        values = []
        for k in score.KEYS:
            name = k.split("-")[0]
            row = rows[k, d + 1]
            entry = idx[name]["entries"][k]
            labels = entry["labels"][:d]
            candidates = row["candidates"]
            assert len(candidates) == d and all(len(set(ids)) == len(ids) == 16 for ids in candidates)
            def prefix(pred):
                return next((i for i in range(d) if labels[i] not in pred[i]), d)
            unary, selected = [prefix([[v] for v in row[m]]) for m in ("unary", "selector")]
            best = prefix(candidates)
            assert max(unary, selected) <= best
            ref = expected[f"d{d}"]["starts"][k][arm]
            assert ref == score.decision(row, entry) and selected == ref["prefix"]
            if selected < d:
                assert ref["first_miss"]["covered"] == (selected < best)
            values.append((name, unary, selected, best))
        results[d] = {}
        for group in ("all", "leaves", "padded", "long"):
            part = [(u, s, b) for name, u, s, b in values if group in ("all", name)]
            totals = list(map(sum, zip(*part, strict=True)))
            hits = sum(s == d for _, s, _ in part)
            inside = sum(s < b for _, s, b in part)
            outside = sum(s == b < d for _, s, b in part)
            assert inside + outside + hits == len(part)
            results[d][group] = [len(part), *totals, hits, inside, outside]
    return results


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps({k: panel(sys.argv[1], k) for k in ("raw", "candidate")}, indent=2))
    else:
        assert len(sys.argv) == 1
        data = {"Raw": panel("replay-02", "raw"), "Step 1": panel("replay-02", "candidate"), "Step 2": panel("replay-01", "candidate")}
        assert data["Step 1"] == panel("replay-03", "candidate")
        template = (here / "selector.template").read_text()
        print(template.replace("DATA_HERE", json.dumps(data, separators=(",", ":"))), end="")
