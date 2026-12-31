import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from bitdraft.config import native_environment

LIB = HERE / "build/bin"
WORK = HERE.parent / "native/tests/work"
CASES = [
    ("off", 0, 0, 0),
    ("on", 1, 0, 0),
    ("wide-off", 0, 2, 0),
    ("wide-on", 1, 2, 0),
    ("override", 1, 2, 1),
]


def check_trace(log, active, wide):
    assert f"fusion=off dc_w1ax={int(active)}" in log
    assert ("W1_M fused gate+up+swiglu+down_pack launched" in log) == active
    line = next(line for line in log.splitlines() if "BITDRAFT_PACK_W1 summary" in line)
    stats = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    assert stats["mode"] == wide
    assert sum(v for k, v in stats.items() if k.startswith("down_")) > 0
    assert (sum(v for k, v in stats.items() if k.startswith("swiglu_")) > 0) == active
    return stats


def graph(out, previous=None):
    out.mkdir()
    step = 0
    hashes = {}
    records = {}
    for case, enable, wide, disable in CASES:
        env = native_environment(LIB)
        env.update(
            BITDRAFT_PACK_TRACE="1",
            BITDRAFT_PACK_W1WIDE=str(wide),
            GGML_CUDA_DC_TILE="4",
            GGML_CUDA_DECODE_CONSISTENT_SPLIT_KV="8",
        )
        if enable:
            env["GGML_CUDA_DC_W1AX_FUSION"] = "1"
        if disable:
            env["GGML_CUDA_DISABLE_FUSION"] = "1"
        for shape, fixture in [("ops", ""), ("a4a8", "a4"), ("5l_a8", "5l")]:
            name = f"{case}-{shape}"
            binary = out / f"{name}.bin"
            if shape == "ops":
                cmd = [LIB / "test_w1ax_ops", "--backend", "cuda"]
            else:
                cmd = [
                    LIB / "test_dflash2_native",
                    "--run-parity",
                    WORK / f"dflash2_{shape}_w1ax.gguf",
                    WORK / f"dflash2_{shape}_target.gguf",
                    WORK / f"fix_{fixture}_in.bin",
                    binary,
                    "--ngl",
                    "99",
                    "--fa",
                    "on",
                ]
            logfile = out / f"{name}.log"
            if previous and case in ("off", "on", "wide-off"):
                logfile.symlink_to((previous / logfile.name).resolve())
                if shape != "ops":
                    binary.symlink_to((previous / binary.name).resolve())
            else:
                with logfile.open("xb") as log:
                    subprocess.run(
                        cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60
                    )
            log = logfile.read_text()
            stats = check_trace(log, bool(enable and not disable), wide)
            if shape == "ops":
                assert log.count("[PASS]") == log.count("max_abs=0.000e+00") == 13
                assert "RESULT: ALL_PASS" in log
            else:
                assert "DFlash W1A8 v2 admitted" in log and "has_nextn=1 ngl=99 fa=1" in log
                data = binary.read_bytes()
                magic, n, h, v, selector = struct.unpack_from("<Iiiii", data)
                assert (
                    magic == 0x4F324644 and selector == 1 and len(data) == 20 + 4 * n * (2 * h + v)
                )
                assert np.isfinite(np.frombuffer(data, dtype="<f4", offset=20)).all()
                digest = hashlib.sha256(data).hexdigest()
                assert hashes.setdefault(shape, digest) == digest, name
                stats["sha256"] = digest
            records[name] = stats
            step += 1
            print(f"step={step}", name, stats, flush=True)
    (out / "results.json").write_text(json.dumps(records, indent=2))
    print("GRAPH_PASS")


if __name__ == "__main__":
    graph(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
