from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from sealed_input import (
    ASSISTANT,
    MASKS,
    PACKAGE,
    PINS,
    SYNTH1,
    SealedRun,
    directory,
    regular,
    require,
)

from bitdraft.data.protection import canonical_identity
from bitdraft.io import read_json, sha256_file

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[1]
PRODUCTION = ARTIFACTS / "glimmer-production"
DRAFT = PRODUCTION / (PACKAGE + "-assistant")
MODEL = DRAFT / "model.safetensors"
RAW = "07e745feaee5fa730912659de106e8765aaf7670265ba6a3d0de6369e90db95a"
FUSED = "378dcbd4f4b17fefefa20db819ae44917c9eb3ad196f158c3ded03a9782fc6f3"
MANIFEST = "02500436e0662d12dfb03a25e93c2fb59941ed786d0abe055519dd6ccba6ca65"
SUMS = "508103cedf4a7f68884115d3908a276dcc905ca9de200b347efb7e4146fae2c9"
WEIGHTS = "afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe"
D = 6656
SHAPE = (D, D * 5)
BF = torch.bfloat16


def tensor_sha(x: torch.Tensor) -> str:
    return hashlib.sha256(x.contiguous().reshape(-1).view(torch.uint8).cpu().numpy()).hexdigest()


def checked(path: Path, expected: str) -> None:
    require(sha256_file(regular(path, 8 << 30)) == expected, "file digest " + path.name)


def official() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    directory(PRODUCTION)
    directory(DRAFT)
    sums = PRODUCTION / "SHA256SUMS"
    checked(sums, SUMS)
    lines = [l for l in sums.read_text().splitlines() if l.split()[1].startswith(DRAFT.name + "/")]
    require(len(lines) == 8 and canonical_identity(lines) == MANIFEST == ASSISTANT, "manifest")
    pins = {line.split()[1]: line.split()[0] for line in lines}
    require(pins[str(MODEL.relative_to(PRODUCTION))] == WEIGHTS, "model pin")
    for name, sha in pins.items():
        checked(PRODUCTION / name, sha)
    cfg = read_json(DRAFT / "config.json")
    q = cfg["quantization_config"]
    require(
        cfg["hidden_size"] == D
        and cfg["rms_norm_eps"] == 1e-5
        and cfg["dflash_config"]["target_layer_ids"] == [1, 13, 25, 37, 49]
        and q["quant_algo"] == "W4A16_NVFP4"
        and q["group_size"] == 16,
        "assistant geometry",
    )
    with safe_open(MODEL, framework="pt", device="cpu") as f:
        keys = ("fc.weight", "fc.weight_scale", "fc.weight_scale_2")
        require({k for k in f.keys() if k.startswith("fc.")} == set(keys), "FC inventory")
        w, s, g = (f.get_tensor(k).clone() for k in keys)
    require(
        w.shape == (D, 16640)
        and w.dtype == torch.uint8
        and s.shape == (D, 2080)
        and s.dtype == torch.float8_e4m3fn
        and g.shape == ()
        and g.dtype == torch.float32
        and torch.isfinite(g)
        and g > 0
        and torch.isfinite(s.float()).all()
        and s.float().min() > 0,
        "invalid packed FC",
    )
    return w, s, g


def expand(
    w: torch.Tensor, s: torch.Tensor, g: torch.Tensor, *, rounded: bool = True
) -> torch.Tensor:
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    levels = torch.cat([magnitudes, -magnitudes])
    bits = s.view(torch.uint8).int()
    exponent = bits >> 3
    scales = torch.ldexp((bits % 8).float() + 8 * (exponent > 0), exponent.clamp_min(1) - 10)
    require(torch.equal(scales, s.float()), "E4M3FN scales")
    out = torch.empty(SHAPE, dtype=BF if rounded else torch.float32)
    for i in range(0, D, 64):
        b = w[i : i + 64]
        codes = torch.stack((b % 16, b >> 4), -1).view(len(b), -1, 16)
        values = levels[codes.long()] * scales[i : i + 64, :, None] * g
        out[i : i + 64].copy_(values.flatten(1))
    return out


def pairs() -> tuple[SealedRun, SealedRun]:
    require(PINS["raw"] == RAW and PINS["fused"] == FUSED, "seal constants")
    directory(SYNTH1)
    raw = SealedRun.open(SYNTH1 / "raw", RAW)
    fused = SealedRun.open(SYNTH1 / "fused", FUSED)
    require(
        raw.kind == "raw" and fused.kind == "fused" and len(raw.rows) == len(fused.rows) == 4,
        "runs",
    )
    specs = [read_json(run.root / "specification.json") for run in (raw, fused)]
    for spec in specs:
        del spec["settings"]["features"]
    require(specs[0] == specs[1], "writer settings")
    runtime = specs[0]["runtime"]
    checked(SYNTH1.parent / "capture.py", runtime["dependencies"]["capture.py"])
    for name in ("pilot.py", "native.py"):
        checked(HERE.parent / "official-run" / name, runtime["pilot"][name])
    for a, b in zip(raw.rows, fused.rows, strict=True):
        require(
            a.index == b.index
            and a.raw_sha256 == b.raw_sha256
            and a.stream_sha256 == b.stream_sha256
            and a.length == b.length
            and a.prompt == b.prompt
            and a.category == b.category,
            "row pairing",
        )
        records = [read_json(run.root / f"rows/{a.index:05d}/record.json") for run in (raw, fused)]
        for record in records:
            del record["run_sha256"], record["counts"]["fc"]
        require(records[0] == records[1], "row metadata")
    return raw, fused


def features(raw: SealedRun, fused: SealedRun, i: int) -> tuple[torch.Tensor, torch.Tensor]:
    name, x = raw.read(i)
    other, y = fused.read(i)
    require(name == other and all(torch.equal(x[k], y[k]) for k in (*MASKS, "tokens")), "alignment")
    return x["raw"], y["fused"]
