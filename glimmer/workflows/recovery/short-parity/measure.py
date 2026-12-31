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
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from common import CGROUP, GGUF, PHASE, R, SOURCE, SOURCE_SHA, TABLES, check, read
from compact import TABLES as FILES
from compact import write
from grid import ALL, ENGINES, HERE, MODELS, QUICK, ROWS, grid, location
from sealed_input import PINS, SYNTH1, SealedRun
from trainer.dflash2_model import greedy_walk_lattice

start = time.monotonic()
tag, mode = sys.argv[3:]
model, engine = PHASE.split("-")
assert model in MODELS and engine in ENGINES
folder = HERE / tag
(folder / model).mkdir(exist_ok=True)
W, V = 6656, 202048
control = R / "context-parity"
check(control / "SHA256SUMS", "9159b2bc67aeac7a4ba24c21a804a0e29da92c9f29dc1cbdf6c65440714fc28e")
pins = {
    p: h for h, p in (line.split() for line in (control / "SHA256SUMS").read_text().splitlines())
}
path, pin = (
    (SOURCE, SOURCE_SHA)
    if model == "raw"
    else (GGUF, "5f2539b0aa4809485895f557ff11789a72c8c793ac1e663006ab608a57543453")
)
assert int((CGROUP / "memory.max").read_text()) <= 15 << 30
assert torch.get_num_threads() == 3 and os.sched_getaffinity(0) == {4, 5, 6}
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
sources = {"leaves": (synth, 3), "padded": (mixed, 0), "long": (mixed, 3)}
keys = {"smoke": QUICK[:1], "quick": QUICK, "full": ALL}[mode]


def save(dest, data):
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(dest)


def dest(k, w):
    return location(folder, model, engine, k, w)


def fixture(a, token, x, w):
    return (
        struct.pack("<Iiiii", 0x49324644, a, 5 * W, 1, w),
        x.numpy(),
        np.asarray([*range(a), token, *([201818] * (w - 1)), *range(a, a + w)], dtype="<i4"),
    )


def digest(parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def inputs(key, t):
    name, a = key.split("-")
    run, i = sources[name]
    row = run.rows[i]
    a = int(a)
    assert row.prompt == ROWS[name][0] and row.category == "greedy-" + (
        "thinking" if i == 3 else "direct"
    )
    length = min(15, row.length - a - 1)
    assert (
        length >= 5
        and t["answer"][a : a + length + 1].all()
        and t["next_answer"][a : a + length].all()
    )
    x = t["raw"][:a].float().contiguous()
    token = t["tokens"][a].item()
    info = dict(
        key=key,
        capture=row.capture_sha256,
        seal=run.complete_sha256,
        category=row.category,
        model=pin,
        context=digest(fixture(a, token, x, 16)),
        anchor=a,
        token=token,
        labels=t["tokens"][a + 1 : a + 1 + length].tolist(),
        overlap=0,
    )
    rel = f"{model}/{key}.json"
    check(control / rel, pins[rel])
    old = json.loads((control / rel).read_text())
    assert old["info"] == info and old["head_match"] and old["runner"] == pins["test3"]
    return old, x, pins[rel]


@contextmanager
def native():
    check(path, pin)
    assert {p.stem: check(p) for p in FILES.values()} == TABLES
    runner = check(HERE / "resident")
    with (
        tempfile.TemporaryFile() as fd,
        tempfile.TemporaryFile() as src,
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as log,
    ):
        write(path, fd, private=True)
        assert fd.tell() - path.stat().st_size - 4 * V * W == (128 if model == "raw" else 96)
        fds = [f.fileno() for f in (fd, src, out)]
        with subprocess.Popen(
            [HERE / "resident", *(f"/proc/self/fd/{n}" for n in fds)],
            pass_fds=fds,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as p:
            offset = 0

            def invoke(a, token, x, parts, w):
                nonlocal offset
                src.seek(0)
                for part in parts:
                    src.write(part)
                src.truncate()
                src.flush()
                p.stdin.write(b"R")
                p.stdin.flush()
                marker = p.stdout.readline().decode().strip()
                logs = os.pread(log.fileno(), os.fstat(log.fileno()).st_size - offset, offset)
                first = offset == 0
                offset += len(logs)
                text = logs.decode(errors="replace")
                if not marker:
                    print(text[-3000:])
                assert (
                    marker
                    == f"PARITY_RUN_OK n_tokens={w} n_embd=6656 n_vocab=202048 has_nextn=1 ngl=0 fa=0 ctx={a} threads=3 batch=3"
                ), marker
                if first:
                    assert (
                        "DFlash W1A8 v2 admitted (variant=dflash2, profile=dflash2_ffn15, layers=5, n_embd=6656, n_ff=19968)"
                        in text
                    )
                    assert re.search(r"type +q4_K: +21 tensors", text)
                    for fld in ("logit_scale", "final_logit_softcapping"):
                        assert re.search(r"dflash\." + fld + r" +f32 += 0\.000000", text)
                    markers = (
                        "W1A8 v2 admitted",
                        "q4_K: ",
                        "dflash.logit_scale",
                        "dflash.final_logit_softcapping",
                        "ggml_cuda_init",
                        "backend_ptrs.size",
                    )
                    print(*(l for l in text.splitlines() if any(m in l for m in markers)), sep="\n")
                assert text.count("backend_ptrs.size() = 1\n") == 1
                out.seek(0)
                payload = out.read()
                assert len(payload) == 20 + 4 * w * (2 * W + V)
                assert struct.unpack("<Iiiii", payload[:20]) == (0x4F324644, w, W, V, 1)
                h, l, s = torch.from_numpy(np.frombuffer(payload, "<f4", offset=20).copy()).split(
                    [w * W, w * V, w * W]
                )
                s = s.view(w, W)
                c = s[:, :16].long()
                assert torch.equal(s[:, :16], c.float())
                meta = dict(
                    marker=marker, runner=runner, output=hashlib.sha256(payload).hexdigest()
                )
                return h.view(w, W), l.view(w, V), c, s[:, 16:272].reshape(w, 16, 16), meta

            yield invoke
            p.stdin.close()
            assert p.wait(timeout=20) == 0


@contextmanager
def python():
    from roundtrip import load

    m = load(path, pin)
    assert m.baseline_sha256 == ref["inputs"]["baseline"]
    assert m.tok_embd.data_ptr() != m.lm_head.data_ptr() and m.mask == 201818
    projections = [p for _, p in m.named_projections()]
    assert len(projections) == 15 and all(p.bits == 8 for p in projections)

    def invoke(a, token, x, parts, w):
        seen = []
        original = m.scores

        def capture(*args, **kwargs):
            logits = original(*args, **kwargs)
            seen.append(logits)
            return logits

        features = torch.empty((a + 1, 5 * W), dtype=torch.bfloat16)
        features[:a].copy_(x)
        features[a].zero_()
        assert torch.equal(features[:a].float(), x)
        h = m.group_hidden(features, (0,) * a + (token,), (a,), slots=w)
        with patch.object(m, "scores", capture):
            c, s, _ = m.selector_lattice(h, torch.tensor([token]))
        assert h.shape == (1, w, W) and len(seen) == 1 and m.chunks[-1] == [1, w, V]
        assert all(p.calls == [len(m.chunks), 0] for p in projections)
        meta = dict(
            hidden=list(h.shape),
            logits=m.chunks[-1],
            projections=len(projections),
            calls=projections[0].calls.copy(),
            lattice=list(s.shape),
            baseline=m.baseline_sha256,
        )
        return h[0], seen[0][0], c[0], s[0], meta

    yield invoke


def inspect(h, logits, c, s, meta, y, w):
    assert all(torch.isfinite(v).all() and v.device.type == "cpu" for v in (h, logits, s))
    assert c.shape == (w, 16) and s.shape == (w, 16, 16)
    assert (
        c[1:].min() >= 0 and c[1:].max() < V and all(len(set(row)) == 16 for row in c[1:].tolist())
    )
    values = logits[1:].topk(17, dim=1).values
    actual = logits[1:].gather(1, c[1:]).sort(dim=1, descending=True).values
    assert torch.equal(actual, values[:, :16])
    walk = greedy_walk_lattice(c[None], s[None])[0]
    picked = []
    pred = 0
    for j, choice in enumerate(walk, 1):
        row = s[j, pred]
        picked.append(row.tolist())
        pred = int(row.argmax())
        assert int(c[j, pred]) == choice
    labels = torch.tensor(y[: w - 1])
    n = len(labels)
    ce = torch.nn.functional.cross_entropy(logits[1 : n + 1], labels, reduction="none")
    return dict(
        dispatch=meta,
        candidates=c[1:].tolist(),
        decisions=picked,
        selector=walk,
        unary=logits[1:].argmax(-1).tolist(),
        covered=(c[1 : n + 1] == labels[:, None]).any(1).tolist(),
        ce=ce.tolist(),
        tie16=(values[:, 15] == values[:, 16]).tolist(),
        hidden_sha=digest([h.numpy()]),
        logits_sha=digest([logits.numpy()]),
    )


def available():
    return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])


@torch.no_grad()
def measure():
    minimum = available()
    prev = None
    last_check = start
    done = 0
    with (native if engine == "native" else python)() as invoke:
        for key, w in grid(keys):
            if dest(key, w).exists():
                continue
            before = time.monotonic()
            minimum = min(minimum, available())
            if (
                before - start > 260
                or minimum < 9 * 1024**2
                or subprocess.run(
                    ["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL
                ).returncode
                == 0
            ):
                break
            if before - last_check > 90:
                quota = ast.literal_eval(
                    subprocess.check_output(
                        ["timeout", "8", "python3", R / "astra_remaining.py"], text=True
                    )
                )
                print(quota)
                if quota["primary"] < 10:
                    raise SystemExit(10)
                last_check = before
            if key != prev:
                name = key.split("-")[0]
                if prev is None or name != prev.split("-")[0]:
                    run, i = sources[name]
                    _, t = run.read(i)
                old, x, control_sha = inputs(key, t)
                info = old["info"]
                prev = key
            a, token = info["anchor"], info["token"]
            parts = fixture(a, token, x, w)
            fixture_sha = digest(parts)
            result = inspect(*invoke(a, token, x, parts, w), info["labels"], w)
            if w == 16:
                assert fixture_sha == info["context"]
                if engine == "native":
                    assert result["dispatch"]["output"] == old["output"]
                for k in ("unary", "selector", "covered", "tie16", "ce"):
                    assert result[k] == old[engine][k], (key, k)
            elapsed = time.monotonic() - before
            save(
                dest(key, w),
                dict(
                    info=info,
                    engine=engine,
                    width=w,
                    fixture=fixture_sha,
                    control=control_sha,
                    seconds=elapsed,
                    **result,
                ),
            )
            done += 1
            print(PHASE, key, w, round(elapsed, 3), "seconds", result["dispatch"])
            del parts
    completed = sum(dest(k, w).exists() for k, w in grid(keys))
    summary = dict(
        phase=PHASE,
        mode=mode,
        measured=done,
        completed=completed,
        model=pin,
        tables=TABLES,
        seconds=time.monotonic() - start,
        minimum_available_kib=minimum,
        peak=int((CGROUP / "memory.peak").read_text()),
        swap=int((CGROUP / "memory.swap.current").read_text()),
        torch=str(torch.__version__),
        cpu=sorted(os.sched_getaffinity(0)),
    )
    with (folder / "usage.jsonl").open("a") as f:
        print(json.dumps(summary), file=f)
    print(summary)
    if completed == len(list(grid(keys))):
        save(folder / f"{mode}-{PHASE}.done", summary)


measure()
