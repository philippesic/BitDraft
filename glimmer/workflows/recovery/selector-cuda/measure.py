import ast
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from common import CGROUP, GGUF, PHASE, SOURCE, TABLES, R, check
from compact import TABLES as FILES
from compact import write
from fixtures import MODELPINS, D, V, W, expanded, sources
from grid import ALL, FIRSTS
from trainer.dflash2_model import greedy_walk_lattice

start = time.monotonic()
folder, mode = Path(sys.argv[3]), sys.argv[4]
index_sha = check(
    D / "index.json", "8ede5ed3199d05e0a41631651610bc54d78b8732f4b3ebf4d4000302b72fa516"
)
index = json.loads((D / "index.json").read_bytes())
path = SOURCE if PHASE == "raw" else GGUF
runner = check(D / "replay")
assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
smoke = ["leaves-147", "long-2560", "long-4032"]
keys = smoke if mode == "smoke" else ALL
models = sources()
last = 0


def guard():
    global last
    if time.monotonic() - last > 50:
        q = ast.literal_eval(
            subprocess.check_output(
                ["timeout", "8", "python3", R / "astra_remaining.py"], text=True
            )
        )
        print(q)
        if q["primary"] < 10:
            raise SystemExit(10)
        last = time.monotonic()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def inspect_result(data, w, labels):
    assert len(data) == 20 + 4 * w * (2 * W + V)
    assert struct.unpack("<Iiiii", data[:20]) == (0x4F324644, w, W, V, 1)
    h, logits, packed = torch.from_numpy(np.frombuffer(data, "<f4", offset=20).copy()).split(
        [w * W, w * V, w * W]
    )
    assert all(torch.isfinite(x).all() for x in (h, logits, packed))
    logits = logits.view(w, V)[1:]
    p = packed.view(w, W)
    c, s = p[:, :16].long(), p[:, 16:272].reshape(w, 16, 16)
    assert torch.equal(p[:, :16], c.float()) and torch.equal(s[1], s[1, 0].expand(16, 16))
    assert c[1:].min() >= 0 and c[1:].max() < V and all(len(set(r)) == 16 for r in c[1:].tolist())
    top = logits.topk(17, dim=1).values
    actual = logits.gather(1, c[1:]).sort(dim=1, descending=True).values
    assert torch.equal(actual, top[:, :16])
    walk = greedy_walk_lattice(c[None], s[None])[0]
    candidates = c[1:].tolist()
    pred, rows = 0, []
    canonical = hashlib.sha256()
    for j, choice in enumerate(walk, 1):
        row = s[j, pred].tolist()
        pred = row.index(max(row))
        assert candidates[j - 1][pred] == choice
        rows.append(row)
        order = c[j].argsort()
        previous = c[j - 1].argsort() if j > 1 else [0]
        canonical.update(c[j][order].numpy())
        canonical.update(s[j][previous][:, order].contiguous().numpy())
    y = torch.tensor(labels[: w - 1])
    ce = torch.nn.functional.cross_entropy(logits[: len(y)], y, reduction="none")
    return dict(
        output=sha(data),
        hidden=sha(h.numpy()),
        logits=sha(logits.numpy()),
        lattice=canonical.hexdigest(),
        candidates=candidates,
        decisions=rows,
        selector=walk,
        unary=logits.argmax(1).tolist(),
        covered=[v in candidates[i] for i, v in enumerate(y.tolist())],
        ce=ce.tolist(),
        tie16=(top[:, 15] == top[:, 16]).tolist(),
    )


def measure():
    check(path, MODELPINS[PHASE])
    assert {p.stem: check(p) for p in FILES.values()} == TABLES
    print("inputs verified", PHASE, round(time.monotonic() - start, 3))
    with (
        tempfile.TemporaryFile() as fd,
        tempfile.TemporaryFile() as src,
        tempfile.TemporaryFile() as out,
        (folder / f"{PHASE}.log").open("xb+") as log,
    ):
        write(path, fd, private=True)
        assert fd.tell() - path.stat().st_size - 4 * V * W == (128 if PHASE == "raw" else 96)
        fds = [f.fileno() for f in (fd, src, out)]
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=str(R / "integrated/build/bin")
        )
        guard()
        print("launch", PHASE, round(time.monotonic() - start, 3), "s")
        with subprocess.Popen(
            [D / "replay", *(f"/proc/self/fd/{n}" for n in fds)],
            pass_fds=fds,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
        ) as proc:
            prev, offset, count = None, 0, 0
            for key in keys:
                guard()
                name, a = key.split("-")
                a = int(a)
                row = index[name]
                entry = row["entries"][key]
                token = entry["token"]
                n = 0
                if name != prev:
                    source, i = models[name]
                    assert source.rows[i].capture_sha256 == row["capture"]
                    _, t = source.read(i)
                    x = expanded(t)
                    assert sha(x) == row["fp32"]
                    n = len(x)
                    src.seek(0)
                    src.write(x)
                    src.truncate()
                    src.flush()
                    del x
                    prev = name
                assert int(t["tokens"][a]) == token
                assert t["tokens"][a + 1 : a + 16].tolist() == entry["labels"]
                widths = [(1, 4), (1, 6), (1, 16), (0, 4), (0, 6)]
                for fa, w in widths:
                    records = []
                    checks = (2, 1, 0) if key in (FIRSTS | set(smoke)) else (1,)
                    for trace in checks:
                        before = time.monotonic()
                        line = f"{a} {token} {w} {fa} {trace}"
                        proc.stdin.write(f"{n} {line}\n".encode())
                        proc.stdin.flush()
                        n = 0
                        marker = proc.stdout.readline().decode().strip()
                        logs = os.pread(
                            log.fileno(), os.fstat(log.fileno()).st_size - offset, offset
                        )
                        first = offset == 0
                        offset += len(logs)
                        text = logs.decode(errors="replace")
                        if marker != "OK " + line:
                            print(text[-3800:])
                            raise RuntimeError(marker)
                        if first:
                            for tag in (
                                "W1A8 v2 admitted (variant=dflash2, profile=dflash2_ffn15, layers=5, n_embd=6656, n_ff=19968)",
                                "using device CUDA0 (NVIDIA GeForce RTX 5080)",
                                "offloaded 6/6 layers to GPU",
                                "bitdraft_dc limit=32 split_kv_cap=8 moe=0 fusion=off dc_w1ax=0",
                            ):
                                assert tag in text, tag
                            assert re.search(r"type +q4_K: +21 tensors", text)
                            for field in ("logit_scale", "final_logit_softcapping"):
                                assert re.search(r"dflash\." + field + r" +f32 += 0\.000000", text)
                        assert (
                            "set_causal_attn: value = 0" in text
                            and "set_embeddings_nextn: value = 1, masked = 0" in text
                        )
                        assert re.search(
                            r"flash_attn += " + ("enabled" if fa else "disabled"), text
                        )
                        receipt = [s for s in text.splitlines() if s.startswith("trace ")]
                        assert len(receipt) == 1
                        out.seek(0)
                        result = inspect_result(out.read(), w, entry["labels"])
                        records.append(
                            dict(
                                mode=trace,
                                dispatch=receipt[0],
                                seconds=time.monotonic() - before,
                                **result,
                            )
                        )
                        count += 1
                    record = dict(
                        key=key,
                        model=MODELPINS[PHASE],
                        fixture=entry["hashes"][str(w)],
                        width=w,
                        fa=fa,
                        records=records,
                    )
                    file = folder / f"{PHASE}-{key}-{fa}-{w}.json"
                    with file.open("x") as f:
                        print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=f)
                print("calls", count, PHASE, key, "elapsed", round(time.monotonic() - start, 3))
            proc.stdin.close()
            assert proc.wait(timeout=20) == 0
    summary = dict(
        phase=PHASE,
        runner=runner,
        index=index_sha,
        tables=TABLES,
        model=MODELPINS[PHASE],
        calls=count,
        seconds=time.monotonic() - start,
        peak=int((CGROUP / "memory.peak").read_text()),
        swap=int((CGROUP / "memory.swap.current").read_text()),
        limit=int((CGROUP / "memory.max").read_text()),
    )
    print(summary)
    with (folder / f"{PHASE}.done").open("x") as f:
        print(json.dumps(summary), file=f)


measure()
