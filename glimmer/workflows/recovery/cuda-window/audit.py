import hashlib
import re
import struct
import sys
from pathlib import Path

assert __debug__
for model, job, ops in (("w1", sys.argv[1], 240), ("q4", sys.argv[2], 0)):
    log = Path(job + ".log").read_text()
    runtime = Path(job + "-runtime.log").read_text()
    assert "CUDA_WINDOW_PASS" in log
    assert "DFlash target features via device buffer" in runtime
    assert "adding speculative implementation 'draft-dflash2'" in runtime
    assert "n_max=3," in runtime and "n_extract=5" in runtime
    assert "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0" in runtime
    assert "CUDA0 layer input buffer size" in runtime
    assert "raw-head/v1/" + ("w1a8" if ops else "matched") + "-Q4_K.gguf" in runtime
    assert ("W1A8 v2 admitted" in runtime) == bool(ops)
    assert "model=" + model in log
    assert f"PASS flash=80 cells=737280 fc_positions=2065 kv_writes=21290 binary_matmuls={ops}" in log
    assert "future target rollback exact, stale physical row=2064" in log
    assert re.findall(r"gather=layer_inp_dev source=CUDA0 destination=CUDA0 start=(\d+) rows=(\d+)", log) == [
        (str(k * 256), "256") for k in range(8)
    ] + [("2048", "12"), ("2060", "5")]
    assert re.findall(r"layer=(\d) FA=CUDA0 mask=CUDA0 dtype=f16 n=9216", log) == list("0123401234")
    for phase in ("unsplit", "rollback", "repeat"):
        assert re.search(rf"^{phase} proposals_equal=1 packed_equal=\d moved=\d+ missing=0 score_diff=0 max_err=0$", log, re.M)
    expected = []
    for arm in ("native", "inclusive"):
        keys = [11, 12, 13, 14, 15] if arm == "inclusive" else [2064, 11, 12, 13, 14, 15, 2063]
        for key in keys:
            pattern = "".join(str(int(key < 2064 and q-key < 2048 + (arm == "inclusive"))) for q in range(2060, 2064))
            expected.append((arm, str(key), pattern, str(int("1" in pattern))))
    assert re.findall(r"^(native|inclusive) V\[(\d+)\] changed_first_FA=(\d{4}) hidden=(\d)$", log, re.M) == expected
    for phase in ("clean", "rollback"):
        base = Path(model + "-" + phase)
        assert base.with_suffix(".txt").read_bytes() == Path("../native-window", model + "-mask-2060-4.txt").read_bytes()
        raw = base.with_suffix(".f16").read_bytes()
        cells = struct.unpack("<46080e", raw)
        for i, value in enumerate(cells):
            query, key = divmod(i, 2304)
            q = 2060 + query % 4
            assert value == (0 if key < 2064 and q-key < 2048 else float("-inf"))
        print(model, phase, len(cells), "cells", cells.count(0), "visible", hashlib.sha256(raw).hexdigest())
    print(model, "10 live CUDA gathers, 12 first-FA perturbations, 3 selector comparisons passed")
