import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

import numpy as np
from score import INDEX, ORDER, ROOT, fingerprint, read_arm, score

R = ROOT.parent
proof = ROOT / "replay-01"
H, V = 6656, 202048


def check_opens():
    log = (proof / "opens.log").read_text()
    assert "unfinished" not in log and "resumed>" not in log
    paths = [Path(p) for p in re.findall(r"= \d+<(.+?)>$", log, re.M)]
    archives = {
        R / x for x in ("selector-cuda", "selector-fast", "short-parity", "frozen-roundtrip")
    }
    seen = {p for p in paths if archives.intersection(p.parents)}
    assert seen == {
        INDEX,
        R / "selector-fast/fast",
        R / "short-parity/grid.py",
        R / "frozen-roundtrip/v1/synthetic-step2.gguf",
    }, seen
    for line in log.splitlines():
        if str(proof) + "/" in line and re.search(r"\.(bin|json|jsonl|log)>$", line):
            assert "O_WRONLY|O_CREAT|O_EXCL" in line, line
    assert R / "raw-head/v1/w1a8-Q4_K.gguf" in paths
    assert len({p for p in paths if p.name == "capture.safetensors"}) == 3
    print(
        "Measurement opens",
        len(paths),
        "successful across driver and children, archive files",
        sorted(str(p.relative_to(R)) for p in seen),
    )


def compare(r, ref):
    for field in ("hidden", "logits", "lattice", "selector", "unary"):
        assert r[field] == ref[field], (r["key"], r["width"], field)
    if "anchor" in ref:
        assert r["anchor"] == ref["anchor"]

    def scores(x):
        return [
            dict(zip(ids, row, strict=True))
            for ids, row in zip(x["candidates"], x["decisions"], strict=True)
        ]

    assert scores(r) == scores(ref)


def aligned(y, w, ref):
    p = y[-w * H :].reshape(w, H)
    result = p.copy()
    previous = np.arange(16)
    for i, ids in enumerate(ref["candidates"], 1):
        current = [p[i, :16].tolist().index(token) for token in ids]
        result[i, :16] = p[i, current]
        result[i, 16:272] = p[i, 16:272].reshape(16, 16)[previous][:, current].ravel()
        previous = current
    digest = hashlib.sha256(struct.pack("<Iiiii", 0x4F324644, w, H, V, 1))
    digest.update(y[: -w * H])
    digest.update(result)
    return digest.hexdigest()


def check_archives(arm, phase):
    rows = read_arm(proof, arm)
    receipt = json.loads((proof / "receipt.json").read_bytes())
    counts = Counter()
    hashes = {}
    with (proof / f"{arm}.bin").open("rb") as f:
        for key, w in ORDER:
            r = rows[key, w]
            y = np.fromfile(f, "<f4", w * (V + 2 * H))
            assert hashlib.sha256(y[: w * H]).hexdigest() == r["hidden"]
            assert hashlib.sha256(y[w * H : w * H + V]).hexdigest() == r["anchor"]
            assert hashlib.sha256(y[w * H + V : -w * H]).hexdigest() == r["logits"]
            for p in sorted(
                (R / "selector-cuda").glob(f"selector-cuda0?/{phase}-{key}-1-{w}.json")
            ):
                record = json.loads(p.read_bytes())
                assert (
                    record["key"],
                    record["width"],
                    record["fa"],
                    record["model"],
                    record["fixture"],
                ) == (key, w, 1, receipt[arm], r["fixture"])
                for ref in record["records"]:
                    compare(r, ref)
                    assert aligned(y, w, ref) == ref["output"], (p, ref["mode"])
                    counts["native"] += 1
                    counts["permuted"] += int(r["candidates"] != ref["candidates"])
                    if p.parent.name == "selector-cuda03" and ref["mode"] == 1:
                        hashes[key, w] = ref["output"]
        assert not f.read(1) and len(hashes) == 118
    for p in sorted((R / "selector-fast").glob(f"selector-fast0?/{phase}.jsonl")):
        for line in p.read_text().splitlines():
            ref = json.loads(line)
            k = ref["key"], ref["width"]
            r = rows[k]
            if ref["policy"] in ("delta", "tail"):
                diff = [
                    field
                    for field in ("hidden", "logits", "lattice", "selector", "unary", "anchor")
                    if r[field] != ref[field]
                ]
                assert diff == ref["diff"]
                counts["negative"] += 1
                counts["expected_drift"] += bool(diff)
                continue
            compare(r, ref)
            if ref.get("output") is not None:
                assert ref["output"] == hashes[k]
            counts["fast"] += 1
    print(phase, dict(counts))
    assert counts["native"] == (174 if phase == "raw" else 138)
    assert counts["fast"] == (494 if phase == "raw" else 354)
    assert counts["expected_drift"] == (26 if phase == "raw" else 0)


def recount(folder):
    saved = json.loads((folder / "scores.json").read_bytes())
    assert json.loads(json.dumps(score(folder))) == saved
    index = json.loads(INDEX.read_bytes())
    for arm in ("raw", "candidate"):
        for (k, w), r in read_arm(folder, arm).items():
            labels = index[k.split("-")[0]]["entries"][k]["labels"]
            length = sum(r["selector"][:i] == labels[:i] for i in range(1, w))
            assert length == saved[f"d{w - 1}"]["starts"][k][arm]["prefix"]
    print(folder.name, "recount passed")


assert __debug__
check_opens()
control = (R / "selector-fast/selector-fast04/raw.jsonl").read_text().splitlines()
assert fingerprint({(x["key"], x["width"]): x for x in map(json.loads, control)}) == fingerprint(
    read_arm(proof, "raw")
)
check_archives("raw", "raw")
check_archives("candidate", "step2")
for folder in (proof, ROOT / "replay-02", ROOT / "replay-03"):
    recount(folder)
for arm in ("raw", "candidate"):
    a, b = [read_arm(ROOT / job, arm) for job in ("replay-02", "replay-03")]
    for key in ORDER:
        compare(a[key], b[key])
    print("step1 repeat", arm, len(a), "matches")
print("OFFLINE_OK")
