import hashlib
import json
import mmap
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import monotonic as now

start = now()

import numpy as np
from compact import TABLES as FILES
from compact import write
from grid import ALL
from inputs import HERE, INDEX, RAW, RAW_SHA, TABLES, R, V, W, sha, validate
from sealed_input import PINS, SYNTH1, SealedRun

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[
    1
].lstrip("/")
assert int((scope / "memory.max").read_text()) <= 14 << 30
assert int((scope / "memory.swap.max").read_text()) == 0
folder = HERE / sys.argv[1]
candidate = Path((folder / "path").read_text())
pin = (folder / "pin").read_text().strip()
proof = sys.argv[2] == "proof"
index = json.loads(INDEX.read_bytes())
runner = R / "selector-fast/fast"


def fixture(src):
    synth = SealedRun.open(SYNTH1 / "raw", PINS["raw"])
    mixed = SealedRun.open(
        R / "fast-writer/synthetic/mixed01",
        "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e",
    )
    assert synth.kind == mixed.kind == "raw"
    offsets = {}
    for name, run, i in (("leaves", synth, 3), ("padded", mixed, 0), ("long", mixed, 3)):
        row = index[name]
        assert run.rows[i].capture_sha256 == row["capture"]
        _, t = run.read(i)
        x = t["raw"].float().contiguous().numpy()
        assert hashlib.sha256(x).hexdigest() == row["fp32"]
        offsets[name] = src.tell() // (4 * 5 * W)
        for key, entry in row["entries"].items():
            a = int(key.split("-")[1])
            assert int(t["tokens"][a]) == entry["token"]
            assert t["tokens"][a + 1 : a + 16].tolist() == entry["labels"]
            assert t["answer"][a : a + 6].all() and t["next_answer"][a : a + 5].all()
        assert src.write(x) == x.nbytes
        del t, x
    src.flush()
    return offsets


def inspect(data, w, dump):
    y = np.frombuffer(data, "<f4", w * (V + 2 * W))
    assert np.isfinite(y).all()
    if dump:
        assert dump.write(y) == y.nbytes
    h = y[: w * W]
    logits = y[w * W : w * (W + V)].reshape(w, V)
    p = y[-w * W :].reshape(w, W)
    c = p[:, :16].astype("<i8")
    s = p[:, 16:272].reshape(w, 16, 16)
    assert (c == p[:, :16]).all() and (s[1] == s[1, 0]).all()
    assert (c[1:] >= 0).all() and (c[1:] < V).all()
    assert (np.diff(np.sort(c[1:], axis=1), axis=1) > 0).all()
    values = np.take_along_axis(logits[1:], c[1:], axis=1)
    assert (
        np.sort(values, axis=1) == np.sort(np.partition(logits[1:], -16, axis=1)[:, -16:], axis=1)
    ).all()
    canonical = hashlib.sha256()
    pred = 0
    walk, decisions = [], []
    for j in range(1, w):
        scores = s[j, pred]
        pred = int(scores.argmax())
        walk.append(int(c[j, pred]))
        order = c[j].argsort()
        previous = c[j - 1].argsort() if j > 1 else [0]
        canonical.update(c[j, order])
        canonical.update(s[j][previous][:, order].copy(order="C"))
        decisions.append(scores.tolist())
    return dict(
        hidden=hashlib.sha256(h).hexdigest(),
        logits=hashlib.sha256(logits[1:]).hexdigest(),
        anchor=hashlib.sha256(logits[0]).hexdigest(),
        lattice=canonical.hexdigest(),
        selector=walk,
        unary=logits[1:].argmax(1).tolist(),
        candidates=c[1:].tolist(),
        decisions=decisions,
    )


def launch(arm, path, src, offsets):
    tick = now()
    with (
        tempfile.TemporaryFile() as model,
        tempfile.TemporaryFile() as out,
        (folder / f"{arm}.log").open("xb") as log,
        (folder / f"{arm}.jsonl").open("x") as records,
        (folder / f"{arm}.bin").open("xb") if proof else nullcontext() as dump,
    ):
        write(path, model, private=True)
        assert 0 <= model.tell() - path.stat().st_size - 4 * V * W <= 256
        out.truncate(4 * 6 * (V + 2 * W))
        fds = [f.fileno() for f in (model, src, out)]
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=str(R / "integrated/build/bin")
        )
        built = now()
        with (
            mmap.mmap(out.fileno(), 0, access=mmap.ACCESS_READ) as data,
            subprocess.Popen(
                [runner, f"/proc/self/fd/{fds[0]}", str(fds[1]), str(fds[2])],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                env=env,
                pass_fds=fds,
            ) as proc,
        ):

            def ask(line):
                proc.stdin.write((line + "\n").encode())
                proc.stdin.flush()
                return proc.stdout.readline().decode().strip()

            assert proc.stdout.readline().strip() == b"READY", f"load failed, see {arm}.log"
            loaded = now()
            for key in reversed(ALL):
                name, pos = key.split("-")
                a = int(pos)
                entry = index[name]["entries"][key]
                post = int(key in ("leaves-147", "padded-2066", "long-4032"))
                for w in (4, 6):
                    line = f"descending {offsets[name]} {a} {entry['token']} {w}"
                    raw = ask(f"{line} {post}")
                    assert raw.startswith(f"OK {line} "), (key, w, raw)
                    init, added, verified, sent = map(int, raw.split()[6:10])
                    assert added == (a if w == 4 else 0) and verified == post * (27 + int(w == 4))
                    ms = dict(
                        zip(
                            ["setup", "upload", "inject", "block", "copy", "release"],
                            map(float, raw.split()[10:]),
                            strict=True,
                        )
                    )
                    rec = dict(
                        key=key,
                        width=w,
                        fixture=entry["hashes"][str(w)],
                        ms=ms,
                        added=added,
                        verified=verified,
                        init=init,
                        sent=sent,
                        **inspect(data, w, dump),
                    )
                    print(json.dumps(rec, separators=(",", ":"), allow_nan=False), file=records)
            assert ask("end") == "END"
            finished = now()
            proc.stdin.close()
            assert proc.wait(timeout=15) == 0
    times = dict(
        assembly=built - tick,
        load=loaded - built,
        replay=finished - loaded,
        shutdown=now() - finished,
    )
    print(arm, times)
    return times


def state(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


paths = [RAW, candidate, *FILES.values(), runner, INDEX]
before = list(map(state, paths))
timings = {"import": now() - start}
with ThreadPoolExecutor(3) as pool:
    control = pool.submit(sha, RAW)
    tables = {p.stem: pool.submit(sha, p) for p in FILES.values()}
    assert control.result() == RAW_SHA and {k: v.result() for k, v in tables.items()} == TABLES
    validate(candidate, pin)
verified = now()
timings["verification"] = verified - start - timings["import"]
with tempfile.TemporaryFile() as src:
    offsets = fixture(src)
    timings["fixture"] = now() - verified
    print("ready", offsets, timings)
    for arm, path in (("raw", RAW), ("candidate", candidate)):
        timings[arm] = launch(arm, path, src, offsets)
assert before == list(map(state, paths)), "input changed during measurement"
timings["total"] = now() - start
receipt = dict(
    candidate=pin,
    raw=RAW_SHA,
    tables=TABLES,
    runner=sha(runner),
    index=sha(INDEX),
    timings=timings,
    memory={
        k: int((scope / ("memory." + k)).read_text())
        for k in ("peak", "max", "swap.current", "swap.max")
    },
)
with (folder / "receipt.json").open("x") as f:
    json.dump(receipt, f, indent=2)
print("measured", timings["total"], receipt["memory"])
