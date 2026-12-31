from __future__ import annotations

import gc
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from budget import MiB, official, wide
from probe import ROOT, SEED, check_inputs, make_model, memory
from torch import cuda
from trainer.dflash2_model import GLIMMER_MASK_TOKEN_ID

from bitdraft.model.binary_update import BinaryUpdate, binary_counts


def measure(model, context):
    gen = torch.Generator().manual_seed(SEED + 1)
    n = context + official.slots
    tokens = tuple(torch.randint(1, GLIMMER_MASK_TOKEN_ID, (n,), generator=gen).tolist())
    anchors = tuple(range(context - 15, context + 1))
    features = torch.randn(n, official.taps * official.hidden, generator=gen).mul_(0.2).bfloat16()
    features[context:].zero_()
    block = model.blocks[0]
    counts = binary_counts()
    update = BinaryUpdate([p.latent_sign for _, p in model.named_projections()], True, counts)
    update.begin()
    gc.collect()
    cuda.synchronize()
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    stages = []
    group = block.group

    def mark(label):
        stages.append(dict(end=label, **memory()))
        cuda.reset_peak_memory_stats()

    def layer(*args, **kwargs):
        out = group(*args, **kwargs)
        mark("block")
        return out

    mark("begin")
    with patch.object(block, "group", layer):
        hidden = model.group_hidden(features, tokens, anchors, slots=16, fused=False, update=update)
    cuda.synchronize()
    mark("hidden")
    update.verify()
    assert hidden.shape == (16, 16, 6656) and hidden.requires_grad and torch.isfinite(hidden).all()
    assert len(stages) == official.layers + 2
    assert counts["tf32_calls"] == counts["packs"] == 15
    assert counts["recomputed"] == counts["adam"] == 0
    del hidden
    gc.collect()
    cuda.synchronize()
    mark("release")
    assert abs(stages[-1]["allocated"] - stages[0]["allocated"]) < 32 * MiB
    return dict(
        context=context,
        features=list(features.shape),
        hidden=[16, 16, 6656],
        counts=counts,
        stages=stages,
        retained_mib=(stages[-2]["allocated"] - stages[0]["allocated"]) / MiB,
        peak_delta_mib=(max(s["peak_allocated"] for s in stages) - stages[0]["allocated"]) / MiB,
    )


def main():
    out = Path(sys.argv[1])
    assert out.resolve().parent == ROOT and not out.exists()
    assert os.environ.get("PYTORCH_ALLOC_CONF") == "expandable_segments:True"
    assert "RTX 5080" in cuda.get_device_name()
    free, total = cuda.mem_get_info()
    cap = 13600 * MiB
    assert free >= cap + 1024 * MiB, (free, total)
    assert (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) >= 18 * 1024**2
    )
    cuda.set_per_process_memory_fraction(cap / total)
    started = time.perf_counter()
    sources = check_inputs() | {"activation.py": sha256(Path(__file__).read_bytes()).hexdigest()}
    model = make_model(wide)
    model.blocks = torch.nn.ModuleList([model.blocks[0]] * official.layers)
    model.geometry = official
    assert len({id(b) for b in model.blocks}) == 1
    data = dict(
        gpu=cuda.get_device_name(),
        total=total,
        free=free,
        cap=cap,
        torch=str(torch.__version__),
        sources=sources,
        geometry=official.to_dict(),
        distinct_blocks=1,
        cases=[],
    )
    print("activation probe ready", free, total, flush=True)
    for context in (256, 2048):
        result = measure(model, context)
        data["cases"].append(result)
        data["elapsed_s"] = time.perf_counter() - started
        print(context, result["retained_mib"], result["peak_delta_mib"], flush=True)
        out.write_text(json.dumps(data, indent=2) + "\n")
    print("profile complete", data["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
