import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from compact import HERE, TEST, sha, write

from native import INPUT, unpack

OUT = Path(__file__).resolve().parent / sys.argv[1]
assert OUT.resolve().parent == Path(__file__).resolve().parent
assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
src = OUT / "w1a8-Q4_K.gguf"
ref = HERE / "Q4_K-output.bin"
pins = json.loads((HERE / "Q4_K-native.json").read_bytes())
assert sha(src) == json.loads((OUT / "manifest.json").read_bytes())[src.stem]["sha256"]
assert sha(TEST) == pins["test_sha256"] and sha(INPUT) == pins["input_sha256"]
assert sha(ref) == pins["output_sha256"]
with tempfile.TemporaryFile(dir=OUT) as fd, tempfile.TemporaryFile(dir=OUT) as buf:
    write(src, fd, private=True)
    fd.flush()
    with (OUT / "native-raw.log").open("xb") as log:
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
            stderr=log,
            stdout=log,
            check=True,
        )
    buf.seek(0)
    result = OUT / "native-raw.bin"
    with result.open("xb") as out:
        out.write(buf.read())
assert "PARITY_RUN_OK" in (OUT / "native-raw.log").read_text()
h0, scaled, c0, d0 = unpack(ref)
h, raw, c, d = unpack(result)
err = np.max(np.abs(20 * np.tanh(raw * np.float32(0.19611613513818404) / 20) - scaled))
print(
    "hidden exact",
    np.array_equal(h0, h),
    "max undo-check error",
    float(err),
    "max logit difference",
    float(np.max(np.abs(raw - scaled))),
    "candidate overlap",
    sum(len(set(a) & set(b)) for a, b in zip(c, c0, strict=True)),
    "draft changes",
    sum(a != b for a, b in zip(d, d0, strict=True)),
    "sha256",
    sha(result),
)
assert np.array_equal(h0, h) and err < 1e-5 and not np.array_equal(raw, scaled)
