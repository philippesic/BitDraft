import ast
import hashlib
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic as now

start = now()

import numpy as np
from common import CGROUP, GGUF, SOURCE, TABLES, R, check
from compact import TABLES as FILES
from compact import write
from fixtures import MODELPINS, D, V, W, expanded, sources
from grid import ALL

folder, mode = Path(sys.argv[3]).resolve(), sys.argv[4]
assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert folder.parent == Path.cwd() and folder == Path(__file__).resolve().parent
index = json.loads((D / "index.json").read_bytes())
probe = [
    "leaves-147",
    "leaves-148",
    "padded-2049",
    "padded-2050",
    "padded-2066",
    "long-2048",
    "long-2112",
    "long-2560",
    "long-3968",
    "long-4032",
]
keys = probe if mode in ("probe", "tune") else ALL
policies = {
    "probe": ["fresh", "reset", "pair", "delta", "tail"],
    "tune": ["lean", "resident", "fresh", "resident"],
    "full": ["descending"],
    "repeat": ["resident", "descending"],
}[mode]
last = 0


def guard():
    global last
    if now() - last > 35:
        q = ast.literal_eval(
            subprocess.check_output(
                ["timeout", "8", "python3", R / "astra_remaining.py"], text=True
            )
        )
        print(q)
        if q["primary"] < 10:
            raise SystemExit(10)
        last = now()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(src):
    offsets = {}
    for name, (run, i) in sources().items():
        row = index[name]
        assert run.rows[i].capture_sha256 == row["capture"]
        _, t = run.read(i)
        x = expanded(t)
        assert sha(x) == row["fp32"]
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


def inspect(data, w, ref):
    y = np.frombuffer(data, "<f4", w * (V + 2 * W)).reshape(-1)
    assert np.isfinite(y).all()
    logits = y[w * W : w * (W + V)].reshape(w, V)
    h = y[: w * W]
    p = y[-w * W :].reshape(w, W)
    c = p[:, :16].astype("<i8")
    s = p[:, 16:272].reshape(w, 16, 16)
    assert (c == p[:, :16]).all() and (s[1] == s[1, 0]).all()
    assert (c[1:] >= 0).all() and (c[1:] < V).all()
    assert (np.diff(np.sort(c[1:], axis=1), axis=1) > 0).all()
    canonical = hashlib.sha256()
    pred = 0
    walk = []
    decisions = []
    for j in range(1, w):
        scores = s[j, pred]
        pred = int(scores.argmax())
        walk.append(int(c[j, pred]))
        order = c[j].argsort()
        previous = c[j - 1].argsort() if j > 1 else [0]
        canonical.update(c[j, order])
        canonical.update(s[j][previous][:, order].copy(order="C"))
        decisions.append(scores.tolist())
    aligned = p.copy()
    previous = np.arange(16)
    compatible = True
    for j, ids in enumerate(ref["candidates"], 1):
        idx = {int(v): k for k, v in enumerate(c[j])}
        if set(ids) != set(idx):
            compatible = False
            break
        order = [idx[v] for v in ids]
        aligned[j, :16] = p[j, order]
        aligned[j, 16:272] = s[j][previous][:, order].ravel()
        previous = order
    digest = hashlib.sha256(struct.pack("<Iiiii", 0x4F324644, w, W, V, 1))
    digest.update(h)
    digest.update(logits)
    digest.update(aligned)
    result = {
        "output": digest.hexdigest() if compatible else None,
        "hidden": sha(h),
        "logits": sha(logits[1:]),
        "anchor": sha(logits[0]),
        "lattice": canonical.hexdigest(),
        "selector": walk,
        "unary": logits[1:].argmax(1).tolist(),
        "candidates": c[1:].tolist(),
        "decisions": decisions,
    }
    return result


def reference(phase, key, w, entry):
    obj = json.loads((D / "selector-cuda03" / f"{phase}-{key}-1-{w}.json").read_bytes())
    assert (obj["key"], obj["width"], obj["fa"], obj["model"], obj["fixture"]) == (
        key,
        w,
        1,
        MODELPINS[phase],
        entry["hashes"][str(w)],
    )
    return next(x for x in obj["records"] if x["mode"] == 1)


def launch(phase, path, src, offsets):
    with (
        tempfile.TemporaryFile() as fd,
        tempfile.TemporaryFile() as out,
        (folder / f"{phase}.log").open("xb") as log,
        (folder / f"{phase}.jsonl").open("x") as records,
    ):
        begin = now()
        write(path, fd, private=True)
        assert fd.tell() - path.stat().st_size - 4 * V * W == (128 if phase == "raw" else 96)
        print("built", phase, now() - begin)
        out.truncate(4 * 6 * (V + 2 * W))
        fds = [f.fileno() for f in (fd, src, out)]
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=str(R / "integrated/build/bin")
        )
        guard()
        launch_time = now()
        count = 0
        fresh = {}
        with (
            mmap.mmap(out.fileno(), 0, access=mmap.ACCESS_READ) as data,
            subprocess.Popen(
                [folder / "fast", f"/proc/self/fd/{fds[0]}", str(fds[1]), str(fds[2])],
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

            assert proc.stdout.readline().strip() == b"READY"
            print("loaded", phase, now() - launch_time)
            for run, policy in enumerate(policies):
                tick = now()
                counts = {}
                sums = {4: 0, 6: 0}
                n_ctx = n_rows = n_sent = n_verified = 0
                for key in reversed(keys) if policy == "descending" else keys:
                    guard()
                    name, pos = key.split("-")
                    a = int(pos)
                    entry = index[name]["entries"][key]
                    row, token = offsets[name], entry["token"]
                    for w in (4, 6):
                        ref = reference(phase, key, w, entry)
                        post = int(
                            (mode == "tune" and run == 3)
                            or (
                                mode in ("repeat", "full")
                                and key in ("leaves-147", "padded-2066", "long-4032")
                            )
                        )
                        line = f"{policy} {row} {a} {token} {w}"
                        before = now()
                        raw = ask(f"{line} {post}")
                        received = now()
                        assert raw.startswith(f"OK {line} "), raw
                        init, added, verified, sent = map(int, raw.split()[6:10])
                        timing = dict(
                            zip(
                                ["setup", "upload", "inject", "block", "copy", "release"],
                                map(float, raw.split()[10:]),
                                strict=True,
                            )
                        )
                        if policy in ("resident", "descending"):
                            assert added == (a if w == 4 else 0)
                            assert verified == post * (27 + int(w == 4))
                        n_ctx += init
                        n_rows += added
                        n_sent += sent
                        n_verified += verified
                        result = inspect(data, w, ref)
                        for choice, label in zip(result["selector"], entry["labels"]):
                            if choice != label:
                                break
                            sums[w] += 1
                        if policy == "fresh":
                            fresh[key, w] = result["anchor"]
                        diff = [
                            f
                            for f in ("hidden", "logits", "lattice", "selector", "unary", "output")
                            if result[f] != ref[f]
                        ]
                        if (key, w) in fresh and result["anchor"] != fresh[key, w]:
                            diff.append("anchor")
                        for f in diff:
                            counts[f] = counts.get(f, 0) + 1
                        reordered = ref["candidates"] != result["candidates"]
                        record = dict(
                            policy=policy,
                            run=run,
                            key=key,
                            width=w,
                            added=added,
                            sent=sent,
                            init=init,
                            verified=verified,
                            diff=diff,
                            reordered=reordered,
                            ms=timing,
                            roundtrip=1000 * (received - before),
                            host=1000 * (now() - received),
                            **result,
                        )
                        print(
                            json.dumps(record, separators=(",", ":"), allow_nan=False),
                            file=records,
                            flush=True,
                        )
                        count += 1
                assert ask("end") == "END"
                elapsed = now() - tick
                print(
                    "pass",
                    phase,
                    run,
                    policy,
                    "calls",
                    2 * len(keys),
                    "wall",
                    elapsed,
                    "mismatch",
                    counts,
                )
                print(
                    "summary",
                    phase,
                    run,
                    "prefix",
                    sums,
                    "contexts",
                    n_ctx,
                    "projected",
                    n_rows,
                    "host_rows",
                    n_sent,
                    "observed",
                    n_verified,
                )
                if mode in ("full", "repeat"):
                    assert n_ctx == 1 and n_sent == 150 + 2071 + 4032
                    assert n_rows == 145254 and n_verified == 165
                    assert sums == {4: 110, 6: 152 + int(phase == "step2")}
                if mode != "probe" or policy in ("fresh", "reset", "pair"):
                    assert not counts, counts
            proc.stdin.close()
            assert proc.wait(timeout=20) == 0
    text = (folder / f"{phase}.log").read_text()
    for tag in (
        "W1A8 v2 admitted (variant=dflash2, profile=dflash2_ffn15, layers=5, n_embd=6656, n_ff=19968)",
        "using device CUDA0 (NVIDIA GeForce RTX 5080)",
        "offloaded 6/6 layers to GPU",
        "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0",
        "set_causal_attn: value = 0",
        "set_embeddings_nextn: value = 1, masked = 0",
    ):
        assert tag in text, tag
    assert re.search(r"type +q4_K: +21 tensors", text)
    assert len(re.findall(r"w1ax.bits u32 += 8\n", text)) == 15
    for field in ("logit_scale", "final_logit_softcapping"):
        assert re.search(r"dflash\." + field + r" +f32 += 0\.000000", text)
    assert re.search(r"flash_attn += enabled", text)
    if mode in ("full", "repeat"):
        assert text.count("set_embeddings: value = 0") == len(keys) * len(policies)
        assert text.count("set_embeddings: value = 1") == len(keys) * len(policies)
        assert len(re.findall(r"llama_context: n_ctx += 4352", text)) == len(policies)
        assert len(re.findall(r"llama_context: flash_attn += enabled", text)) == len(policies)
    assert len(re.findall("^trace ", text, re.MULTILINE)) == count
    assert int(re.search(r"fattn_split=(\d+)\(", text)[1]) == 5 * count
    print("verified dispatch", phase, count)


paths = {"raw": SOURCE, "step2": GGUF}
print("imports", now() - start)
with ThreadPoolExecutor(3) as pool:
    futures = [pool.submit(check, p, TABLES[p.stem]) for p in FILES.values()]
    futures.extend(pool.submit(check, p, MODELPINS[phase]) for phase, p in paths.items())
    for f in futures:
        f.result()
print("pins", now() - start)
with tempfile.TemporaryFile() as src:
    offsets = fixture(src)
    print("inputs", offsets, now() - start)
    for phase, path in paths.items():
        launch(phase, path, src, offsets)
        if mode in ("probe", "tune"):
            break
print(
    "total",
    now() - start,
    {
        k: (CGROUP / k).read_text().strip()
        for k in ["memory.peak", "memory.max", "memory.swap.current", "memory.swap.max"]
    },
)
