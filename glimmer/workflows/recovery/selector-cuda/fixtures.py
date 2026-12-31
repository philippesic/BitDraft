import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from common import CGROUP, SOURCE_SHA, R, check, read
from grid import ENGINES, MODELS, ROWS, location
from grid import HERE as S
from sealed_input import PINS, SYNTH1, SealedRun

D = Path(__file__).resolve().parent
W, V = 6656, 202048
MODELPINS = {
    "raw": SOURCE_SHA,
    "step2": "5f2539b0aa4809485895f557ff11789a72c8c793ac1e663006ab608a57543453",
}
assert __debug__ and int((CGROUP / "memory.max").read_text()) <= 14 << 30
assert read("reference")["seal"] == PINS["raw"]


def sources():
    synth = SealedRun.open(SYNTH1 / "raw", PINS["raw"])
    mixed = SealedRun.open(
        R / "fast-writer/synthetic/mixed01",
        "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e",
    )
    assert synth.kind == mixed.kind == "raw"
    return {"leaves": (synth, 3), "padded": (mixed, 0), "long": (mixed, 3)}


def expanded(t):
    return t["raw"].float().contiguous().numpy()


def fixture(x, a, token, w):
    h = hashlib.sha256(struct.pack("<Iiiii", 0x49324644, a, W * 5, 1, w))
    h.update(x[:a])
    h.update(np.asarray([*range(a), token, *([201818] * (w - 1)), *range(a, a + w)], dtype="<i4"))
    return h.hexdigest()


def prepare():
    result = {}
    for name, (run, i) in sources().items():
        row = run.rows[i]
        assert row.prompt == ROWS[name][0] and row.category == "greedy-" + (
            "thinking" if i == 3 else "direct"
        )
        _, t = run.read(i)
        x = expanded(t)
        entries = {}
        with ThreadPoolExecutor(3) as pool:
            for a in ROWS[name]:
                key = f"{name}-{a}"
                n = min(row.length - a - 1, 15)
                assert (
                    n >= 5
                    and t["answer"][a : a + n + 1].all()
                    and t["next_answer"][a : a + n].all()
                )
                token = int(t["tokens"][a])
                y = t["tokens"][a + 1 : a + n + 1].tolist()
                hashes = dict(
                    zip(
                        (4, 6, 16),
                        pool.map(partial(fixture, x, a, token), (4, 6, 16)),
                        strict=True,
                    )
                )
                for model in MODELS:
                    info = dict(
                        key=key,
                        capture=row.capture_sha256,
                        seal=run.complete_sha256,
                        category=row.category,
                        model=MODELPINS[model],
                        context=hashes[16],
                        anchor=a,
                        token=token,
                        labels=y,
                        overlap=0,
                    )
                    old = json.loads((S / "control" / model / f"{key}.json").read_text())
                    assert old["info"] == info and old["head_match"]
                    for engine in ENGINES:
                        for width in (4, 6):
                            s = json.loads(
                                location(S / "original", model, engine, key, width).read_text()
                            )
                            assert s["info"] == info and s["fixture"] == hashes[width]
                entries[key] = dict(token=token, labels=y, hashes=hashes)
                print(key, hashes[4], hashes[6])
        result[name] = dict(
            fp32=hashlib.sha256(x).hexdigest(), entries=entries, capture=row.capture_sha256
        )
    print(json.dumps(result, sort_keys=True, separators=(",", ":")), file=open("index.tmp", "x"))
    if Path("index.json").exists():
        assert check(Path("index.tmp")) == check(Path("index.json"))
        Path("index.tmp").unlink()
    else:
        Path("index.tmp").rename("index.json")
    print("INDEX_OK", check(Path("index.json")), "peak", (CGROUP / "memory.peak").read_text())


if __name__ == "__main__":
    prepare()
