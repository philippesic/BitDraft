from __future__ import annotations

import json

import gguf
import torch
from provenance import (
    ARTIFACTS,
    BF,
    PRODUCTION,
    SHAPE,
    D,
    checked,
    expand,
    features,
    official,
    pairs,
    require,
    tensor_sha,
)
from safetensors import safe_open
from torch.nn.functional import linear

from bitdraft.model.gguf_io import open_gguf
from bitdraft.model.w1m import Table
from bitdraft.model.weights import fusion_identity

ORIGINAL = PRODUCTION / "Muse-Glimmer-1.5-30B-assistant/model.safetensors"
Q4 = ARTIFACTS / "glimmer-pilot/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
ORIGINAL_PIN = "8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa"
Q4_PIN = "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745"


def original():
    checked(ORIGINAL, ORIGINAL_PIN)
    with safe_open(ORIGINAL, framework="pt", device="cpu") as f:
        fc = f.get_tensor("fc.weight")
        require(fc.dtype == BF and fc.shape == SHAPE, "original FC")
        return fc


def baseline():
    checked(Q4, Q4_PIN)
    with open_gguf(Q4) as reader:
        (fc,) = (t for t in reader.tensors if t.name == "fc.weight")
        require(fc.tensor_type.name == "Q4_K" and tuple(fc.shape) == (33280, D, 1, 1), "GGUF FC")
        blocks = fc.data.reshape(D, -1)
        out = torch.empty(SHAPE, dtype=torch.float32)
        for i in range(0, D, 128):
            out[i : i + 128].copy_(
                torch.from_numpy(gguf.dequantize(blocks[i : i + 128], fc.tensor_type))
            )
        return out


def report(label, rows, wrong=False):
    y = torch.cat([b for a, b in rows]).float()
    z = torch.cat([a for a, b in rows]).float()
    err = z - y
    unequal = [(a.to(BF).view(torch.int16) != b.view(torch.int16)).sum().item() for a, b in rows]
    require(torch.isfinite(err).all() and (not wrong or min(unequal) > 0), label)
    print(
        label,
        json.dumps(
            dict(
                bf16_mismatches=unequal,
                total=sum(unequal),
                elements=y.numel(),
                rel_l2=(err.double().norm() / y.double().norm()).item(),
                max_abs=err.abs().max().item(),
            )
        ),
    )


@torch.no_grad()
def main():
    require(not torch.cuda.is_available(), "CPU only")
    print("torch", torch.__version__, torch.get_num_threads(), torch.get_float32_matmul_precision())
    raw, fused = pairs()
    rows = [features(raw, fused, i) for i in range(4)]
    packed = official()
    print("packed", [tensor_sha(x) for x in packed], "global", packed[-1].item())
    dense = expand(*packed)
    table = Table(dense)
    pin = fusion_identity(table.operand)
    print("nvfp4", tensor_sha(dense), "fusion_identity", pin)
    report("NVFP4 CPU BF16", [(linear(x, dense), y) for x, y in rows])
    fp = [(table(x.float()), y) for x, y in rows]
    report("NVFP4 trainer CPU FP32 before output rounding", fp)
    report("NVFP4 trainer CPU FP32 then BF16", [(z.to(BF), y) for z, y in fp])
    del table
    for name, load in [
        ("NVFP4 without weight BF16 rounding", lambda: expand(*packed, rounded=False)),
        ("Original BF16", original),
        ("Q4_K", baseline),
    ]:
        w = load()
        other = fusion_identity(w)
        require(other != pin, "wrong operand accepted")
        diff = sum(
            (a != b).sum().item() for a, b in zip(w.split(128), dense.split(128), strict=True)
        )
        print(name, "fusion_identity", other, "different weights", diff)
        report(
            name + " CPU FP32 then BF16",
            [(linear(x.float(), w.float()).to(BF), y) for x, y in rows],
            True,
        )
        if w.dtype == BF:
            report(name + " CPU BF16", [(linear(x, w), y) for x, y in rows], True)
        del w
    print("cpu controls complete")


if __name__ == "__main__":
    main()
