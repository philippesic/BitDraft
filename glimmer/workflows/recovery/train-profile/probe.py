from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import statistics
import time
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from budget import MiB, V, budget, narrow, wide
from torch import cuda
from trainer.dflash2_model import GLIMMER_MASK_TOKEN_ID, DFlash2Control, dflash2_shapes
from trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer, SyntheticCorpus

from bitdraft.model.w1m import bound_latents
from bitdraft.train.dataset import Capture, Window, position_count

ROOT = Path(__file__).resolve().parent
CAP = 14208 * MiB
SEED = 31
WARM, TIMED, TRACED = 2, 10, 3


def memory():
    return dict(
        allocated=cuda.memory_allocated(),
        reserved=cuda.memory_reserved(),
        peak_allocated=cuda.max_memory_allocated(),
        peak_reserved=cuda.max_memory_reserved(),
    )


def check_inputs():
    sources = [
        Path(__file__),
        ROOT / "budget.py",
        ROOT.parent / "trainer/dflash2_model.py",
        ROOT.parent / "trainer/dflash2_trainer.py",
        Path("bitdraft/train/trainer.py"),
        Path("bitdraft/model/binary_update.py"),
        Path("bitdraft/model/w1m.py"),
        Path("bitdraft/config.py"),
    ]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}


class Tensors(dict):
    def __missing__(self, name):
        shape = self.shapes[name]
        if len(shape) == 1:
            return torch.ones(shape)
        if len(shape) == 3:
            t = torch.empty(shape).normal_(0, 0.025)
            t[:, 0].add_(1)
            return t
        return torch.empty(shape).normal_(0, shape[-1] ** -0.5)


def make_model(cfg):
    torch.manual_seed(SEED)
    source = Tensors()
    source.shapes = dflash2_shapes(cfg, V)
    placeholder = torch.zeros((), dtype=torch.bfloat16).expand(V, cfg.hidden)
    model = DFlash2Control(
        source,
        placeholder,
        placeholder,
        GLIMMER_MASK_TOKEN_ID,
        cfg,
        gate_up_bits=8,
        vocab_dtype=torch.bfloat16,
    )
    bound_latents(model, 3.0)
    model.cuda()
    model.tok_embd.normal_(0, 0.1)
    model.lm_head.normal_(0, cfg.hidden**-0.5)
    assert model.tok_embd.data_ptr() != model.lm_head.data_ptr()
    assert cfg.logit_scale == cfg.final_logit_softcapping == 0
    assert (model.vocab_size, cfg.hidden, cfg.slots) == (202048, 6656, 16)
    assert all(t.is_cuda for t in [*model.parameters(), *model.buffers()])
    with torch.no_grad():
        h = torch.randn(128, cfg.hidden, device="cuda")
        scores = model.scores(h)
        assert torch.equal(scores, torch.nn.functional.linear(h.bfloat16(), model.lm_head).float())
    return model


def synthetic(cfg, anchors, piece):
    gen = torch.Generator().manual_seed(SEED + 1)
    n = 256 + cfg.slots
    tokens = tuple(torch.randint(1, GLIMMER_MASK_TOKEN_ID, (n,), generator=gen).tolist())
    windows = tuple(Window(a, tokens[a + 1 : a + cfg.slots]) for a in range(257 - anchors, 257))
    features = torch.randn(n, cfg.taps * cfg.hidden, generator=gen).mul_(0.2).bfloat16()
    features[256:].zero_()
    cap = Capture("random-profile", tokens, features, windows, False)
    tag = sha256(
        features.view(torch.uint8).numpy().tobytes() + repr((tokens, windows, piece)).encode()
    ).hexdigest()
    return SyntheticCorpus(tag, ((cap, windows, piece),), slots=cfg.slots, seed=SEED + 1)


def trace_step(trainer):
    model = trainer.model
    events = []
    rows = []
    stages = []
    hidden = model.group_hidden
    scores = model.scores
    group = trainer.group_loss

    def mark(name):
        event = cuda.Event(enable_timing=True)
        event.record()
        events.append(event)
        stages.append(dict(end=name, **memory()))
        cuda.reset_peak_memory_stats()

    def body(*args, **kwargs):
        mark("prepare")
        result = hidden(*args, **kwargs)
        mark("forward")
        result.register_hook(lambda g: mark("head"))
        return result

    def record_head(*args, **kwargs):
        result = scores(*args, **kwargs)
        rows.append(list(result.shape))
        return result

    def loss(*args, **kwargs):
        result = group(*args, **kwargs)
        mark("backward")
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "group_hidden", body))
        stack.enter_context(patch.object(model, "scores", record_head))
        stack.enter_context(patch.object(trainer, "group_loss", loss))
        stack.enter_context(
            trainer.optimizer.register_step_pre_hook(lambda *_: mark("clip_verify"))
        )
        stack.enter_context(trainer.optimizer.register_step_post_hook(lambda *_: mark("adam")))
        cuda.reset_peak_memory_stats()
        mark("begin")
        trainer.step()
        mark("finish")
        cuda.synchronize()
    for i in range(1, len(events)):
        stages[i]["ms"] = events[i - 1].elapsed_time(events[i])
    return dict(stages=stages, chunks=rows)


def inspect_state(trainer):
    model = trainer.model
    state = trainer.optimizer.state
    assert all(
        p.grad is not None and p.grad.dtype == p.dtype == torch.float32 for p in model.parameters()
    )
    assert all(float(s["step"]) == trainer.updates for s in state.values())
    assert all(t.is_cuda for s in state.values() for t in s.values())
    frozen, trained = model.resident_bytes()
    keys = Counter()
    for s in state.values():
        for k, t in s.items():
            keys[k] += t.nbytes
    live = dict(
        frozen=frozen,
        parameters=trained,
        gradients=sum(p.grad.nbytes for p in model.parameters()),
        moments=keys["exp_avg"] + keys["exp_avg_sq"],
        step_scalars=keys["step"],
    )
    expected = budget(model.geometry)
    assert live == expected["persistent"], (live, expected)
    assert len(state) == expected["parameter_tensors"]
    return dict(
        live=live,
        tensors=len(state),
        state_bytes=dict(keys),
        groups={k: sum(t.nbytes for t in ts) for k, ts in model.parameter_groups().items()},
    )


def run(model, initial, anchors, piece, rows):
    cfg = model.geometry
    with torch.no_grad():
        for p, snapshot in zip(model.parameters(), initial, strict=True):
            p.copy_(snapshot)
    model.zero_grad(set_to_none=True)
    gc.collect()
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    corpus = synthetic(cfg, anchors, piece)
    steps = WARM + TIMED + TRACED
    config = DFlash2TrainConfig(
        ROOT, updates=steps, slots=16, binary_update="recompute", head_rows=rows, telemetry=False
    )
    trainer = DFlash2Trainer(model, corpus, config)
    cap, windows, _ = corpus.sample(0)
    labels = sum(len(w.labels) for w in windows)
    info = dict(
        anchors=anchors,
        head_rows=rows,
        piece_limit=piece,
        labels=labels,
        distinct=position_count(windows),
        features=list(cap.features.shape),
        anchor_range=[windows[0].anchor, windows[-1].anchor],
        policy=config.recipe_hash(),
        model_ready=memory(),
        optimizer=config.optimization.encode(),
    )
    assert config.calibration_sample is None
    losses = []
    norms = []
    samples = []
    for i in range(WARM + TIMED):
        if i == WARM:
            info["warmup"] = memory()
            cuda.reset_peak_memory_stats()
        cuda.synchronize()
        start = time.perf_counter()
        loss = trainer.step()
        elapsed = time.perf_counter() - start
        losses.append(loss)
        norms.append(trainer.last_gradient_norm)
        if i >= WARM:
            samples.append(elapsed)
        assert math.isfinite(loss) and math.isfinite(norms[-1]) and norms[-1] > 0
    info.update(
        seconds=samples,
        warm_losses=losses,
        gradient_norms=norms,
        median_ms=statistics.median(samples) * 1000,
        labels_per_s=TIMED * labels / sum(samples),
        timed=memory(),
        timed_free=cuda.mem_get_info()[0],
    )
    info.update(inspect_state(trainer))
    traces = [trace_step(trainer) for _ in range(TRACED)]
    assert all(
        sum(s[0] for s in t["chunks"]) == labels
        and all(s[1] == V and s[0] <= rows for s in t["chunks"])
        for t in traces
    )
    counts = trainer.binary_counts
    assert (
        counts["tf32_calls"]
        == counts["packs"]
        == counts["recomputed"]
        == 3 * cfg.layers * trainer.pieces
    )
    assert counts["adam"] == counts["clamps"] == steps == trainer.updates
    assert trainer.clocks.observed_labels == steps * labels
    moved = []
    for (name, p), snapshot in zip(model.named_parameters(), initial, strict=True):
        if not torch.equal(p.detach().flatten()[:4096].cpu(), snapshot.flatten()[:4096]):
            moved.append(name)
    assert all(name + ".latent_sign" in moved for name, _ in model.named_projections())
    info.update(
        traces=traces,
        binary=counts,
        clocks=trainer.clocks.encode(),
        changed_samples=moved,
        pieces=trainer.pieces,
        updates=trainer.updates,
        retries=cuda.memory_stats()["num_alloc_retries"],
    )
    print(
        "completed",
        anchors,
        piece,
        rows,
        "labels/s",
        round(info["labels_per_s"], 1),
        "peak MiB",
        round(info["timed"]["peak_allocated"] / MiB, 1),
        round(info["timed"]["peak_reserved"] / MiB, 1),
        flush=True,
    )
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["wide", "narrow"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert args.out.resolve().parent == ROOT and not args.out.exists()
    assert os.environ.get("PYTORCH_ALLOC_CONF") == "expandable_segments:True"
    assert "RTX 5080" in cuda.get_device_name()
    free, total = cuda.mem_get_info()
    assert free >= CAP + 1024 * MiB, (free, total)
    assert (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >= 18 * 1024**2
    )
    cuda.set_per_process_memory_fraction(
        CAP / max(total, cuda.get_device_properties(0).total_memory)
    )
    cfg = wide if args.mode == "wide" else narrow
    assert budget(cfg)["total"] < CAP - 1360 * MiB
    started = time.perf_counter()
    data = dict(
        gpu=cuda.get_device_name(),
        total=total,
        free=free,
        cap=CAP,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sources=check_inputs(),
        geometry=cfg.to_dict(),
        cases=[],
    )
    print(data, flush=True)
    model = make_model(cfg)
    cuda.synchronize()
    data.update(init=memory(), init_s=time.perf_counter() - started)
    initial = [p.detach().cpu() for p in model.parameters()]
    print("model ready", data["init"], "elapsed", data["init_s"], flush=True)
    cases = [(16, None, 128), (16, None, 32), (16, 4, 128)]
    for case in cases:
        data["cases"].append(run(model, initial, *case))
        data.update(
            elapsed_s=time.perf_counter() - started,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    assert data["sources"] == check_inputs()
    print("profile complete", data["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
