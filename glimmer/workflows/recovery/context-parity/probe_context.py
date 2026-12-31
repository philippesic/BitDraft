import json
import os
import re
import struct
import subprocess
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from common import CGROUP, GGUF, PHASE, SOURCE, SOURCE_SHA, TABLES, R, check, read
from compact import TABLES as FILES
from compact import write
from sealed_input import PINS, SYNTH1, SealedRun

here = Path(__file__).resolve().parent
start = time.monotonic()
model_name, backend = PHASE.split("-")
native = backend == "native"
assert backend in ("native", "python") and model_name in ("raw", "step2")
path, pin = (
    (SOURCE, SOURCE_SHA)
    if model_name == "raw"
    else (GGUF, "5f2539b0aa4809485895f557ff11789a72c8c793ac1e663006ab608a57543453")
)
D, V = 6656, 202048
assert torch.get_num_threads() == 3 and len(os.sched_getaffinity(0)) == 3
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(31)
ref = read("reference")
assert ref["seal"] == PINS["raw"] and [ref[k]["anchor"] for k in ("first", "next")] == [148, 149]
synth = SealedRun.open(SYNTH1 / "raw", PINS["raw"])
mixed = SealedRun.open(
    R / "fast-writer/synthetic/mixed01",
    "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e",
)
assert synth.kind == mixed.kind == "raw"
assert mixed.rows[4].raw_sha256 == synth.rows[0].raw_sha256
streams = [("short", synth, 0), ("leaves", synth, 3), ("padded", mixed, 0), ("long", mixed, 3)]
plan = []
for name, run, i in streams:
    row = run.rows[i]
    assert row.category == "greedy-" + ("thinking" if i == 3 else "direct")
    anchors = range(
        row.prompt, row.length - (15 if name == "long" else 5), 64 if name == "long" else 1
    )
    for a in anchors:
        plan.append((name, run, i, a, f"{name}-{a}"))
assert len(plan) == 78
work = here / model_name
work.mkdir(exist_ok=True)


def record(key):
    return work / (key + ".json")


def binary(key):
    return work / (key + ".bin")


def receipt(key):
    return work / (key + ".native")


def ready(key):
    return (receipt if native else record)(key).is_file()


def save(dest, data):
    tmp = dest.with_suffix(dest.suffix + ".partial")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(dest)


def inputs(name, run, i, a, key, t):
    row = run.rows[i]
    length = min(15, row.length - a - 1)
    assert (
        length >= 5
        and t["answer"][a : a + length + 1].all()
        and t["next_answer"][a : a + length].all()
    )
    x = t["raw"][:a].float().contiguous()
    token = t["tokens"][a].item()
    header = struct.pack("<Iiiii", 0x49324644, a, 5 * D, 1, 16)
    suffix = np.asarray([*range(a), token, *([201818] * 15), *range(a, a + 16)], dtype="<i4")
    import hashlib

    digest = hashlib.sha256(header)
    digest.update(x.numpy())
    digest.update(suffix)
    labels = t["tokens"][a + 1 : a + 1 + length].tolist()
    overlap = max(0, min(length, 164 - a)) if name == "short" else 0
    info = dict(
        key=key,
        capture=row.capture_sha256,
        seal=run.complete_sha256,
        category=row.category,
        model=pin,
        context=digest.hexdigest(),
        anchor=a,
        token=token,
        labels=labels,
        overlap=overlap,
    )
    return info, (header, x.numpy(), suffix)


def invoke(fd, key, info, parts):
    with tempfile.TemporaryFile(dir=here) as f:
        for p in parts:
            f.write(p)
        f.flush()
        result = subprocess.run(
            [
                here / "test3",
                "--run-parity",
                f"/proc/self/fd/{fd.fileno()}",
                "none",
                f"/proc/self/fd/{f.fileno()}",
                binary(key),
                "--ngl",
                "0",
                "--fa",
                "off",
            ],
            pass_fds=(fd.fileno(), f.fileno()),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=75,
        )
    log = result.stdout.decode(errors="replace")
    if result.returncode:
        print(log[-3000:])
    result.check_returncode()
    assert "PARITY_RUN_OK n_tokens=16 n_embd=6656 n_vocab=202048 has_nextn=1 ngl=0 fa=0" in log
    assert (
        "DFlash W1A8 v2 admitted (variant=dflash2, profile=dflash2_ffn15, layers=5, n_embd=6656, n_ff=19968)"
        in log
    )
    assert re.search(r"type +q4_K: +21 tensors", log)
    assert "backend_ptrs.size() = 1" in log
    for field in ("logit_scale", "final_logit_softcapping"):
        assert re.search(r"dflash\." + field + r" +f32 += 0\.000000", log)
    if not (work / "markers.txt").exists():
        (work / "markers.txt").write_text(
            "\n".join(
                line
                for line in log.splitlines()
                if any(
                    s in line
                    for s in [
                        "PARITY_RUN_OK",
                        "W1A8 v2 admitted",
                        "backend_ptrs.size",
                        "q4_K: ",
                        "dflash.logit_scale",
                        "dflash.final_logit_softcapping",
                        "ggml_cuda_init",
                    ]
                )
            )
            + "\n"
        )
    assert binary(key).stat().st_size == 20 + 4 * 16 * (D * 2 + V)
    save(receipt(key), dict(info=info, output=check(binary(key)), runner=check(here / "test3")))


@torch.no_grad()
def run():
    pending = [
        item for item in plan if not ready(item[-1]) and (native or receipt(item[-1]).exists())
    ]
    if pending:
        if native:
            check(path, pin)
            assert {p.stem: check(p) for p in FILES.values()} == TABLES
        else:
            from paired import evaluate
            from roundtrip import load

            model = load(path, pin)
            assert model.baseline_sha256 == ref["inputs"]["baseline"]
        with tempfile.TemporaryFile(dir=here) if native else nullcontext() as fd:
            if native:
                write(path, fd, private=True)
                overhead = fd.tell() - path.stat().st_size - 4 * V * D
                print("standalone", fd.tell(), "metadata delta", overhead)
                assert overhead in (96, 128)
            previous = None
            for _idx, (name, run, i, a, key) in enumerate(pending):
                if (
                    native
                    and subprocess.run(
                        ["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL
                    ).returncode
                    == 0
                ):
                    print("Yielding before another load")
                    break
                before = time.monotonic()
                if name != previous:
                    _, t = run.read(i)
                    previous = name
                info, parts = inputs(name, run, i, a, key, t)
                if native:
                    invoke(fd, key, info, parts)
                else:
                    rec = json.loads(receipt(key).read_text())
                    assert rec["info"] == info and rec["output"] == check(binary(key))
                    del parts
                    obs = evaluate(model, t, a, info, binary(key))
                    save(record(key), dict(**rec, **obs))
                    binary(key).unlink()
                elapsed = time.monotonic() - start
                print(
                    PHASE,
                    key,
                    round(time.monotonic() - before, 2),
                    "sec",
                    round(elapsed, 1),
                    "total",
                )
                if elapsed > 100:
                    break
            if not native:
                for _, p in model.named_projections():
                    assert p.calls == [_idx + 1, 0]
                assert len(model.chunks) == 2 * (_idx + 1)
    completed = sum(ready(item[-1]) for item in plan)
    data = dict(
        phase=PHASE,
        completed=completed,
        seconds=time.monotonic() - start,
        peak=int((CGROUP / "memory.peak").read_text()),
        threads=torch.get_num_threads(),
        model=pin,
        tables=TABLES,
        torch=str(torch.__version__),
    )
    with (here / "scopes.jsonl").open("a") as f:
        print(json.dumps(data), file=f)
    print(data)
    if completed == len(plan):
        save(here / (PHASE + ".done"), data)


run()
