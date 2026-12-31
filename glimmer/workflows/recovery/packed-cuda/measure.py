import gc
import json
import math
import os
import resource
import sys
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from time import perf_counter as clock

mode, destination = sys.argv[1:]
assert mode in ("control", "packed", "resume")
direct = mode != "control"
denied = ("archives/", "packed-writer/banks/", "fast-writer/runs/", ".bf16")
denied += (
    ("synthetic/", "capture.safetensors") if direct else ("packed-mixed/mixed01", "taps5.i8g128")
)


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.path.abspath(os.fsdecode(args[0]))
        if any(term in path for term in denied):
            raise PermissionError("foreign bank access: " + path)


sys.addaudithook(guard)

import archive
import torch
import train_input
from bridge import D, POLICY, FC, INITIAL, FROZEN, LiveArchive, LivePrefix
from fixed_width import FixedWidthConfig, FixedWidthTrainer
from glimmer_writer import codec
from qualify import CAP, DATA, PIN, MiB, Trace, make_model, narrow, state, stats
from sealed_input import SealedRun
from torch import cuda
from trainer.dflash2_trainer import DFlash2Trainer

from bitdraft.io import sha256_file

WORK = Path(os.environ["TMPDIR"])
OUT = Path(destination)
assert OUT.parent.parent == D and not OUT.exists() and WORK.parent == D
assert archive.codec is train_input.codec is codec
counts = Counter()


def observe(owner, attr, tag, allowed):
    original = getattr(owner, attr)

    @wraps(original)
    def observed(*args, **kwargs):
        counts[tag] += 1
        if not allowed:
            raise AssertionError(tag)
        return original(*args, **kwargs)

    setattr(owner, attr, observed)


observe(LiveArchive, "read", "live", direct)
observe(SealedRun, "read", "control", not direct)
observe(archive.Archive, "read", "offline", False)
observe(train_input, "int8_roundtrip", "roundtrip", not direct)
observe(codec, "encode_fused_int8_g128", "encode", not direct)
observe(codec, "encode_fused_int8_g128_chunk", "chunk", not direct)
observe(codec, "decode_fused_int8_g128", "decode", True)
observe(DFlash2Trainer, "verify_finite", "finite", True)


def advance(t):
    pos = t.cursor
    group = pos % len(t.corpus)
    ordinal = bisect_right(t.corpus.ends, group)
    row = t.corpus.run.rows[ordinal]
    begin = t.corpus.ends[ordinal - 1] if ordinal else 0
    lo = row.prompt + (group - begin) * 48
    n = min(48, row.length - 15 - lo)
    labels = t.clocks.observed_labels
    data, update = t.clocks.data_seconds, t.clocks.successful_update_seconds
    before = counts.copy()
    cuda.synchronize()
    start = clock()
    loss = t.step()
    cuda.synchronize()
    wall = clock() - start
    assert t.clocks.observed_labels == t.clocks.dataset_labels == labels + n * t.config.depth
    assert t.cursor == t.updates == t.pieces == t.optimizer_age == pos + 1
    assert math.isfinite(loss) and 0 < t.last_gradient_norm < math.inf
    assert len(t.corpus._row) == 1 and ordinal in t.corpus._row
    return dict(
        cursor=pos,
        row=ordinal,
        first=lo,
        windows=n,
        labels=n * t.config.depth,
        wall=wall,
        data=t.clocks.data_seconds - data,
        update=t.clocks.successful_update_seconds - update,
        calls=dict(counts - before),
        loss=loss,
        norm=t.last_gradient_norm,
    )


def train(model, data, depth, initial):
    width = depth + 1
    path = WORK / f"d{depth}.pt"
    cfg = FixedWidthConfig(
        WORK,
        59,
        width=width,
        depth=depth,
        head_rows=128,
        binary_update="recompute",
        telemetry=False,
    )
    if mode == "resume":
        cfg = replace(cfg, parent=path, mode="resume")
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for p, v in zip(model.parameters(), initial, strict=True):
            p.copy_(v)
    gc.collect()
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    cuda.reset_accumulated_memory_stats()
    counts.clear()
    start = clock()
    if direct:
        t = LivePrefix(data, POLICY, projection_sha256=FC, depth=depth).trainer(model, cfg)
    else:
        t = FixedWidthTrainer(model, train_input.TrainingCorpus(data, POLICY), cfg)
    assert t._initial_parameters == INITIAL and t._initial_buffers == FROZEN
    assert len(t.corpus) == 57 and t.corpus.progress(57) == (2559 * depth, 57, 0, 1)
    out = dict(
        depth=depth,
        width=width,
        recipe=t.recipe,
        binding=t._resume_inputs(),
        init_calls=dict(counts),
        init_s=clock() - start,
        steps=[],
    )
    print(mode, depth, "initialized", out["init_s"], counts)
    if mode == "resume":
        saved = json.loads(path.with_suffix(".json").read_text())
        assert sha256_file(path) == saved["checkpoint"] and saved["binding"] == out["binding"]
        torch.rand(50)
        torch.rand(50, device="cuda")
        start = clock()
        t.restore(path)
        out.update(checkpoint=saved["checkpoint"], restore_s=clock() - start)
        assert state(t) == saved["before"] and t.clocks.encode() == saved["clocks"]
        out["restored"] = True
    else:
        out["steps"] = [advance(t) for _ in range(31)]
        out.update(before=state(t), clocks=t.clocks.encode())
        if direct:
            start = clock()
            t.save_checkpoint(path)
            out.update(
                save_s=clock() - start, checkpoint=sha256_file(path), size=path.stat().st_size
            )
            path.with_suffix(".json").write_text(json.dumps(out))
        print(mode, depth, "step 31", counts)
    out["steps"].append(advance(t))
    out["at32"] = state(t, True)
    out["steps"].extend(advance(t) for _ in range(25))
    assert t.cursor == len(t.corpus) == 57
    out.update(epoch=stats(t, len(out["steps"])), final=state(t, True))
    assert out["epoch"]["state"]["tensors"] == 87
    print(mode, depth, "epoch", out["final"]["labels"], counts, out["epoch"]["memory"])
    if mode != "resume":
        out["wrap"] = advance(t)
        cap, windows, limit = t.corpus.sample(t.cursor)
        assert cap.features.is_pinned() and len(windows) == 48 and limit is None
        trace = Trace(cap, windows, width, depth, 48)
        with trace.watch():
            out["traced"] = advance(t)
        out.update(witness=trace.verify(), after_trace=stats(t, 59))
    else:
        saved_case = next(
            c
            for c in json.loads((OUT.parent / "packed.json").read_text())["cases"]
            if c["depth"] == depth
        )
        assert saved_case["at32"] == out["at32"] and saved_case["final"] == out["final"]
        print(mode, depth, "exact at 32 and 57")
    out["calls"] = dict(counts)
    return out


def main():
    assert cuda.device_count() == 1 and "RTX 5080" in cuda.get_device_name()
    free, total = cuda.mem_get_info()
    assert free >= CAP + 1024 * MiB, (free, total)
    assert (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >= 16 * 1024**2
    )
    cuda.set_per_process_memory_fraction(
        CAP / max(total, cuda.get_device_properties(0).total_memory)
    )
    started = clock()
    data = LiveArchive() if direct else SealedRun.open(DATA, PIN)
    assert len(data.rows) == 5 and data.kind == "raw"
    report = dict(
        mode=mode,
        gpu=cuda.get_device_name(),
        free=free,
        total=total,
        cap=CAP,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        geometry=narrow.to_dict(),
        sources={
            n: sha256_file(D / n)
            for n in ("inputs.sha256", "bridge.py", "measure.py", "env", "run")
        },
        policy=asdict(POLICY),
        seal=data.complete_sha256,
        root=str(data.root),
        open_s=clock() - started,
        rows=[asdict(r) for r in data.rows],
        cases=[],
    )
    model = make_model(narrow)
    assert len({id(layer) for layer in model.blocks}) == 5
    assert len({p.latent_sign.data_ptr() for _, p in model.named_projections()}) == 15
    initial = [p.detach().cpu() for p in model.parameters()]
    for depth in (3, 5):
        result = train(model, data, depth, initial)
        report["cases"].append(result)
        report.update(
            elapsed=clock() - started, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
        OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(mode, "finished", report["elapsed"])


if __name__ == "__main__":
    main()
