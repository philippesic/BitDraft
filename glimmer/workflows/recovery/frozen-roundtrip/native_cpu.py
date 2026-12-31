import re
import resource
import struct
import subprocess
import tempfile

import numpy as np
from common import (
    GGUF,
    INPUT,
    INPUT_SHA,
    OUT,
    TABLES,
    TEST_SHA,
    R,
    check,
    finish,
    read,
)
from compact import TABLES as FILES
from compact import TEST, write
from metrics import compare

D, V = 6656, 202048


def read_output(path):
    with path.open("rb") as f:
        assert struct.unpack("<Iiiii", f.read(20)) == (0x4F324644, 16, D, V, 1)
        hidden, logits, selector = [np.fromfile(f, "<f4", 16 * n).reshape(16, n) for n in (D, V, D)]
        assert not f.read(1)
    assert all(np.isfinite(t).all() for t in (hidden, logits, selector))
    candidates = selector[:, :16].astype(np.int64)
    assert (
        np.array_equal(candidates, selector[:, :16])
        and candidates.min() >= 0
        and candidates.max() < V
    )
    scores = selector[:, 16:272].reshape(16, 16, 16)
    index = 0
    draft = []
    for pos in range(1, 16):
        index = scores[pos, index].argmax()
        draft.append(int(candidates[pos, index]))
    return dict(hidden=hidden, logits=logits, candidates=candidates, draft=draft)


def invoke(name, args, marker, fds=()):
    log = OUT / (name + ".log")
    with log.open("xb") as f:
        subprocess.run([TEST, *args], stdout=f, stderr=f, check=True, pass_fds=fds, timeout=75)
    content = log.read_text()
    assert marker in content
    assert (
        "DFlash W1A8 v2 admitted (variant=dflash2, profile=dflash2_ffn15, layers=5, n_embd=6656, n_ff=19968)"
        in content
    )
    assert re.search(r"type +q4_K: +21 tensors", content)
    for key in ("logit_scale", "final_logit_softcapping"):
        assert re.search(r"dflash\." + key + r" +f32 += 0\.000000", content)
    print(marker)


def main():
    check(TEST, TEST_SHA)
    check(INPUT, INPUT_SHA)
    ref = read("reload")
    check(GGUF, ref["gguf"])
    assert {p.stem: check(p) for p in FILES.values()} == TABLES
    invoke("shared", ["--check-load", GGUF, "--ngl", "0"], "LOAD_OK layers=5 n_embd=6656")
    output = OUT / "native.bin"
    assert not output.exists()
    with tempfile.TemporaryFile(dir=OUT) as fd:
        write(GGUF, fd, private=True)
        size = fd.tell()
        invoke(
            "private",
            [
                "--run-parity",
                f"/proc/self/fd/{fd.fileno()}",
                "none",
                INPUT,
                output,
                "--ngl",
                "0",
                "--fa",
                "off",
            ],
            "PARITY_RUN_OK n_tokens=16 n_embd=6656 n_vocab=202048 has_nextn=1 ngl=0 fa=0",
            (fd.fileno(),),
        )
    actual = read_output(output)
    check(OUT / "after.npz", ref["inference"]["sha256"])
    with np.load(OUT / "after.npz") as python:
        parity = compare(actual, python)
    source = R / "raw-head/v1/native-raw.bin"
    original = check(source, "a4ee1568e7792ff685d9cbc841ea9f73667b66516856c390c2c0d005ad1a076c")
    delta = compare(actual, read_output(source))
    print("versus Python", parity, "versus native source", delta)
    finish(
        gguf=check(GGUF, ref["gguf"]),
        input=INPUT_SHA,
        test=TEST_SHA,
        output=check(output),
        original=original,
        private_bytes=size,
        child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        draft=actual["draft"],
        vs_python=parity,
        vs_native_source=delta,
    )


if __name__ == "__main__":
    main()
