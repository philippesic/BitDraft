import json
import os
import resource
import sys
import time
from hashlib import sha256
from pathlib import Path

START = time.monotonic()
ROOT = Path(__file__).resolve().parent
R = ROOT.parent
SOURCE = R / "raw-head/v1/w1a8-Q4_K.gguf"
SOURCE_SHA = "04dbe552e48b72f8039b7ef84b02493a2f58b89ef75f9b8467e3544e80792f71"
TABLES = {
    "model.language_model.embed_tokens": "ae60ce82061b2564a2d5d86a59d632f923611f5e23f902687a679530888dcf13",
    "lm_head": "a27ee7b42185f1a66a759765ae1b0ac56465c31cd5562d76394132d4f4a0a608",
}
TEST_SHA = "058ce987c853b62d2d3ad72926c0b884a04613ab419959944bfd1b9b4b7b6112"
INPUT = R / "compression/native-input.bin"
INPUT_SHA = "105aa9085ff9b56c0ae35bd39dd306c0ce3a24a8a8c8778e227fd509c165b092"
OUT = Path(sys.argv[1]).resolve()
PHASE = sys.argv[2]
GGUF = OUT / "synthetic-step2.gguf"
CGROUP = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
    1
].lstrip("/")
assert __debug__ and OUT.parent == ROOT and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert int((CGROUP / "memory.max").read_text()) <= 16 << 30
assert int((CGROUP / "memory.swap.max").read_text()) == 0


def check(path, pin=None):
    import hashlib

    with path.open("rb") as f:
        result = hashlib.file_digest(f, "sha256").hexdigest()
    assert pin is None or pin == result, path
    return result


def identity(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(phase):
    return json.loads((OUT / (phase + ".json")).read_text())


def finish(**fields):
    fields.update(
        phase=PHASE,
        seconds=time.monotonic() - START,
        process=os.getpid(),
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope_peak=int((CGROUP / "memory.peak").read_text()),
        scope_max=int((CGROUP / "memory.max").read_text()),
    )
    with (OUT / (PHASE + ".json")).open("x") as f:
        json.dump(fields, f, indent=2, allow_nan=False)
        f.write("\n")
    print("PASS", PHASE, fields["seconds"], "s, peak RSS KiB", fields["rss_kib"])
