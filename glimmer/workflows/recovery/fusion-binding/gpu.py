from __future__ import annotations

import json
import time

import torch
from cpu import ORIGINAL_PIN, original
from provenance import (
    BF,
    DRAFT,
    FUSED,
    HERE,
    MANIFEST,
    MODEL,
    RAW,
    WEIGHTS,
    expand,
    features,
    official,
    pairs,
    require,
    tensor_sha,
)
from safetensors import safe_open
from torch.nn.functional import linear

from bitdraft.io import sha256_file
from bitdraft.model.weights import fusion_identity


def mismatches(z, y):
    require(z.dtype == y.dtype == BF and z.shape == y.shape, "projection contract")
    return (z.cpu().view(torch.int16) != y.view(torch.int16)).sum().item()


@torch.inference_mode()
def main():
    start = time.monotonic()
    raw, fused = pairs()
    rows = [features(raw, fused, i) for i in range(4)]
    packed = official()
    dense = expand(*packed)
    wrong = original()
    import pilot

    require(
        pilot.a == DRAFT
        and pilot.root == HERE.parent / "official-run"
        and torch.cuda.get_device_capability() == (12, 0)
        and __debug__,
        "runtime",
    )
    with safe_open(MODEL, framework="pt", device="cpu") as f:
        fc = pilot.Packed(f.get_tensor, "fc")
    require(fc.act is None and not pilot.counts, "unexpected activation path")
    native = pilot.expand(fc.w, fc.s, fc.g)
    actual = native.cpu()
    require(mismatches(actual, dense) == 0, "CPU vs Triton FC bits")
    pin = fusion_identity(actual)
    require(pin == fusion_identity(dense), "fusion identity")
    print("matched weights", actual.numel(), pin)
    cpu_fc = dense.cuda()
    control = wrong.cuda()
    evidence = []
    reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    for i, (x, y) in enumerate(rows):
        device_x = x.cuda()
        writer = fc(device_x)
        independent = linear(device_x, cpu_fc)
        negative = linear(device_x, control)
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            strict = linear(device_x, cpu_fc)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduction
        values = dict(
            index=i,
            positions=len(x),
            elements=y.numel(),
            raw=tensor_sha(x),
            fused=tensor_sha(y),
            writer=mismatches(writer, y),
            cpu_expanded_cuda=mismatches(independent, y),
            original_bf16=mismatches(negative, y),
            reduced_off=mismatches(strict, y),
        )
        print("row", values)
        require(
            values["writer"] == values["cpu_expanded_cuda"] == 0 and values["original_bf16"] > 0,
            "replay",
        )
        evidence.append(values)
    require(dict(pilot.counts) == {"fc": 4}, "execution counters")
    proof = dict(
        schema="synth1-fc-replay-v1",
        raw=RAW,
        fused=FUSED,
        assistant=MANIFEST,
        model=WEIGHTS,
        control=ORIGINAL_PIN,
        packed=[tensor_sha(p) for p in packed],
        global_scale=packed[-1].item(),
        expanded_bf16=tensor_sha(actual),
        elements=actual.numel(),
        fusion_identity=pin,
        rows=evidence,
        counts=dict(pilot.counts),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        triton=pilot.triton.__version__,
        cuda=torch.version.cuda,
        allow_bf16_reduced_precision_reduction=reduction,
        source={k: sha256_file(HERE / k) for k in ("run", "provenance.py", "cpu.py", "gpu.py")},
    )
    print("proof", json.dumps(proof, sort_keys=True, separators=(",", ":")))
    print("seconds", time.monotonic() - start, "peak_allocated", torch.cuda.max_memory_allocated())
    print("verified synth1 replay")


if __name__ == "__main__":
    main()
