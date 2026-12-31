from pathlib import Path
import dataclasses
import json
import subprocess
import tempfile
import numpy as np
from artifacts.recovery.trainer import smoke_verify as smoke

t = Path(__file__).resolve().parent
for device in ["cpu", "cuda"]:
    d = json.load(open(t / f"verify_{device}.json"))
    assert [v["status"] for v in d["suites"].values()] == ["pass"] * 5 + [
        "pass" if device == "cuda" else "cpu_skipped_cuda_only"
    ]
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    x = np.random.default_rng(42).standard_normal((8, 6656), dtype=np.float32)
    x.tofile(p / "x")
    for q in ["Q4_K", "Q6_K"]:
        for a, b, i, o in [("F32", q, "x", "y"), (q, "F32", "y", "z")]:
            subprocess.run([t / "quantize-table", a, b, "8", "6656", p / i, p / o], check=True)
        err = np.linalg.norm(x.ravel() - np.fromfile(p / "z", dtype=np.float32)) / np.linalg.norm(x)
        print(q, err)
        assert err < 0.16

original = smoke.make_tiny_dflash2_inputs


def native_inputs(*args, **kwargs):
    return dataclasses.replace(original(*args, **kwargs), quantizer=t / "quantize-table")


smoke.make_tiny_dflash2_inputs = native_inputs
smoke.main()
