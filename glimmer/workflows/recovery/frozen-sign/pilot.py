from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import time
from hashlib import sha256
from pathlib import Path

import torch
from budget import MiB, V, official
from control import (
    ROOT,
    account,
    inspect_update,
    make_model,
    make_trainer,
    signatures,
    snapshot,
    tiny,
)
from probe import memory
from torch import cuda

from bitdraft.train.dataset import position_count

CAP = 14080 * MiB
WARMUP = 2
TIMED = 5


def sources():
    paths = [
        ROOT / "control.py",
        ROOT / "pilot.py",
        ROOT / "run",
        ROOT / "queue",
        ROOT.parent / "train-profile/probe.py",
        ROOT.parent / "train-profile/budget.py",
        ROOT.parent / "train-profile/activation1.json",
        ROOT.parent / "trainer/dflash2_model.py",
        ROOT.parent / "trainer/dflash2_trainer.py",
        Path("bitdraft/model/w1m.py"),
        Path("bitdraft/model/binary_update.py"),
        Path("bitdraft/train/trainer.py"),
        Path("bitdraft/train/dataset.py"),
        Path("bitdraft/config.py"),
    ]
    return {
        str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in paths
    }


def plan():
    previous = json.loads((ROOT.parent / "train-profile/activation1.json").read_text())
    case = next(c for c in previous["cases"] if c["context"] == 256)
    assert case["hidden"] == [16, 16, 6656] and previous["geometry"] == official.to_dict()
    live = account()
    forward = math.ceil(case["peak_delta_mib"] * MiB)
    allowance = 768 * MiB
    estimate = sum(live.values()) + forward + allowance
    assert estimate < CAP and sum(live.values()) < 10100 * MiB
    return dict(
        live=live,
        previous_forward=forward,
        extra_allowance=allowance,
        estimate=estimate,
        allocator_limit=CAP,
        min_free=CAP + 1024 * MiB,
    )


def preflight(data):
    assert os.environ.get("PYTORCH_ALLOC_CONF") == "expandable_segments:True"
    host = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    assert host >= 18 * 1024**3, host
    assert cuda.device_count() == 1 and "RTX 5080" in cuda.get_device_name()
    free, total = cuda.mem_get_info()
    assert free >= data["plan"]["min_free"], (free, total)
    cuda.set_per_process_memory_fraction(
        CAP / max(total, cuda.get_device_properties(0).total_memory)
    )
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert not torch.is_autocast_enabled("cuda")
    data["device"] = dict(
        host_free=host,
        free=free,
        total=total,
        gpu=cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        precision="ieee",
    )
    print("preflight", data["device"], data["plan"])


def full():
    started = time.perf_counter()
    model = make_model(official, "cuda", True)
    trainer = make_trainer(model, WARMUP + TIMED)
    assert trainer.telemetry is None and not trainer.config.calibration_sample
    cap, windows, piece = trainer.corpus.sample(0)
    labels = sum(len(w.labels) for w in windows)
    assert piece is None and labels == 240 and position_count(windows) == 30
    assert cap.features.shape == (272, 33280) and cap.features.dtype == torch.bfloat16
    assert not cap.fused and cap.features.device.type == "cpu"
    initial = snapshot(model)
    before = signatures(model)
    assert sum(model.resident_bytes()) == sum(
        account()[k] for k in ("frozen", "signs", "parameters")
    )
    cuda.synchronize()
    info = dict(
        geometry=model.geometry.to_dict(),
        mask=model.mask,
        vocab=model.vocab_size,
        vocab_dtype=str(model.lm_head.dtype),
        projection_bits=[p.bits for _, p in model.named_projections()],
        blocks=len(set(map(id, model.blocks))),
        resident=model.resident_bytes(),
        recipe=trainer.config.recipe_hash(),
        optimizer=trainer.config.optimization.encode(),
        dataset=trainer.corpus.dataset_sha256,
        anchors=[w.anchor for w in windows],
        features=list(cap.features.shape),
        distinct=position_count(windows),
        labels=labels,
        warmup=WARMUP,
        timed=TIMED,
        setup=memory(),
        setup_s=time.perf_counter() - started,
        steps=[],
    )
    print("model ready", info["setup"], info["setup_s"])
    assert info["setup"]["allocated"] < 10240 * MiB
    for i in range(WARMUP + TIMED):
        if i in (0, WARMUP):
            cuda.reset_peak_memory_stats()
        model.chunks.clear()
        cuda.synchronize()
        start = time.perf_counter()
        loss = trainer.step()
        cuda.synchronize()
        elapsed = time.perf_counter() - start
        norm = trainer.last_gradient_norm
        assert math.isfinite(loss) and math.isfinite(norm) and norm > 0
        assert model.chunks == [[128, V], [112, V]]
        assert all(p.calls == [i + 1, i + 1] for _, p in model.named_projections())
        step = dict(
            seconds=elapsed,
            loss=loss,
            norm=norm,
            chunks=model.chunks.copy(),
            memory=memory(),
            free_after=cuda.mem_get_info()[0],
        )
        info["steps"].append(step)
        print("step", i + 1, step)
        assert step["memory"]["peak_reserved"] <= CAP
    info["calls"] = {name: p.calls for name, p in model.named_projections()}
    info["clocks"] = trainer.clocks.encode()
    assert trainer.clocks.observed_labels == (WARMUP + TIMED) * labels
    assert trainer.updates == trainer.optimizer_age == trainer.pieces == WARMUP + TIMED
    info["updates"] = trainer.updates
    info["labels_per_s"] = TIMED * labels / sum(s["seconds"] for s in info["steps"][WARMUP:])
    info["audit"] = inspect_update(trainer, initial, before)
    info["post_audit"] = memory()
    info["retries"] = cuda.memory_stats()["num_alloc_retries"]
    info["ooms"] = cuda.memory_stats()["num_ooms"]
    assert info["ooms"] == 0
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cpu", "pilot"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert args.output.resolve().parent == ROOT and not args.output.exists()
    data = dict(sources=sources(), plan=plan())
    if args.mode == "cpu":
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        data["tiny"] = tiny("cpu")
    else:
        start = time.perf_counter()
        preflight(data)
        data["tiny"] = tiny("cuda")
        cuda.synchronize()
        data["tiny_peak"] = memory()
        print("tiny CUDA verified", max(data["tiny"]["max_abs"].values()))
        gc.collect()
        cuda.empty_cache()
        cuda.reset_peak_memory_stats()
        data["full"] = full()
        data["elapsed_s"] = time.perf_counter() - start
        data["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert data["sources"] == sources()
    with args.output.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    print("frozen sign verified", args.mode)


if __name__ == "__main__":
    main()
