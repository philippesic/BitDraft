import json
import os
import re
import resource
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from compact import BASE, HERE, SRC, TABLES, TEST, D, V, save, sha, write

INPUT = BASE / "native-input.bin"
REF = BASE / "w1a8-output.bin"


def unpack(path):
    with path.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x4F324644, 16, D, V, 1)
        hidden, logits, selector = [
            np.fromfile(f, "<f4", count=16 * n).reshape(16, n) for n in (D, V, D)
        ]
        assert not f.read(1)
    assert all(np.isfinite(x).all() for x in (hidden, logits, selector))
    ids = selector[:, :16].astype(np.int32)
    assert np.array_equal(ids, selector[:, :16]) and ids.min() >= 0 and ids.max() < V
    scores = selector[:, 16:272].reshape(16, 16, 16)
    index = 0
    draft = []
    for pos in range(1, 16):
        index = scores[pos, index].argmax()
        draft.append(int(ids[pos, index]))
    return hidden[1:], logits[1:], ids[1:], draft


def compare(path):
    a, b, c, d = unpack(path)
    x, y, z, w = unpack(REF)
    assert w == json.loads((BASE / "w1a8-native.json").read_text())["draft"]
    rec = {
        "draft": d,
        "draft_matches": sum(p == q for p, q in zip(d, w, strict=True)),
        "unary_matches": int((b.argmax(1) == y.argmax(1)).sum()),
        "shared_candidates": sum(
            len(set(s) & set(t)) for s, t in zip(c, z, strict=True)
        ),
    }
    for key, l, r in (("hidden", a, x), ("logits", b, y)):
        l, r = l.astype(np.float64), r.astype(np.float64)
        cos = (l * r).sum(1) / (np.linalg.norm(l, axis=1) * np.linalg.norm(r, axis=1))
        rec[key] = {
            "mean_cosine": float(cos.mean()),
            "relative_l2": float(np.linalg.norm(l - r) / np.linalg.norm(r)),
            "max_abs": float(np.abs(l - r).max()),
        }
    return rec


def run(out, tag):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    path = SRC if tag == "source" else out / ("w1a8-" + tag + ".gguf")
    assert sha(path) == json.loads((out / "audit.json").read_text())[tag]["sha256"]
    with INPUT.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x49324644, 8, D * 5, 1, 16)
    pins = json.loads((BASE / "assets.json").read_text())
    result = out / (tag + "-output.bin")
    if result.exists():
        raise FileExistsError(result)
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::"
    )[1].lstrip("/")
    assert int((cg / "memory.max").read_text()) <= 3 << 30
    with tempfile.TemporaryFile(dir=out) as fd, tempfile.TemporaryFile(dir=out) as buf:
        write(path, fd, private=True)
        with (out / (tag + "-run.log")).open("xb") as log:
            subprocess.run(
                [
                    TEST,
                    "--run-parity",
                    f"/proc/self/fd/{fd.fileno()}",
                    "none",
                    INPUT,
                    f"/proc/self/fd/{buf.fileno()}",
                    "--ngl",
                    "0",
                    "--fa",
                    "off",
                ],
                pass_fds=(fd.fileno(), buf.fileno()),
                check=True,
                stderr=log,
                stdout=log,
            )
        buf.seek(0)
        with result.open("xb") as f:
            f.write(buf.read())
    log = (out / (tag + "-run.log")).read_text()
    assert (
        "PARITY_RUN_OK n_tokens=16 n_embd=6656 n_vocab=202048 has_nextn=1 ngl=0 fa=0"
        in log
    )
    assert "DFlash W1A8 v2 admitted" in log
    if tag != "source":
        assert re.search(r"type +" + tag.lower() + r": +21 tensors", log.lower())
    else:
        assert "type q4_k:" not in log.lower() and "type q6_k:" not in log.lower()
    rec = {
        "test_sha256": sha(TEST),
        "input_sha256": sha(INPUT),
        "output_sha256": sha(result),
        "reference_sha256": sha(REF),
        "native_rss": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
        "scope_peak": int((cg / "memory.peak").read_text()),
        "drift_vs_native_w1a8": compare(result),
    }
    print(rec, flush=True)
    save(out / (tag + "-native.json"), rec)
    if tag == "source":
        assert rec["output_sha256"] == rec["reference_sha256"]
        for table in TABLES.values():
            assert sha(table) == pins[table.stem]["sha256"]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    assert out.resolve().is_relative_to(HERE)
    assert sys.argv[2] in {"source", "Q4_K", "Q6_K"}
    run(out, sys.argv[2])
