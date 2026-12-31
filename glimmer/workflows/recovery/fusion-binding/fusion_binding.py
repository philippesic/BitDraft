from __future__ import annotations

import torch
from provenance import (
    FUSED,
    HERE,
    MANIFEST,
    RAW,
    SHAPE,
    WEIGHTS,
    expand,
    features,
    official,
    pairs,
    tensor_sha,
)
from sealed_input import digest, regular, require
from train_input import FusionBinding, Policy, TrainingCorpus
from trainer.dflash2_model import DFlash2Control
from trainer.dflash2_trainer import DFlash2TrainConfig, DFlash2Trainer

from bitdraft.io import parse_json, sha256_bytes, sha256_file
from bitdraft.model.w1m import Table
from bitdraft.model.weights import fusion_identity

DEFAULT_POLICY = Policy()
RECEIPT = "a878b63d99532b8e0b59347c787d8d37e0f1ab04f4809993d090d2d1f378c5a1"


def _receipt(data: bytes):
    require(sha256_bytes(data) == digest(RECEIPT), "unverified replay")
    proof = parse_json(data.decode("utf-8"))
    require(
        proof["schema"] == "synth1-fc-replay-v1"
        and (proof["raw"], proof["fused"], proof["assistant"], proof["model"])
        == (RAW, FUSED, MANIFEST, WEIGHTS)
        and proof["counts"] == {"fc": 4}
        and proof["elements"] == SHAPE[0] * SHAPE[1]
        and len(proof["rows"]) == 4,
        "replay scope",
    )
    for name, pin in proof["source"].items():
        require(sha256_file(regular(HERE / name)) == pin, "replay source drift")
    return proof


def _evidence():
    proof = _receipt(regular(HERE / "replay.json").read_bytes())
    packed = official()
    require([tensor_sha(t) for t in packed] == proof["packed"], "packed FC mismatch")
    return proof, packed


def load_fc_weight() -> torch.Tensor:
    proof, packed = _evidence()
    weight = expand(*packed)
    require(
        tensor_sha(weight) == proof["expanded_bf16"]
        and fusion_identity(weight) == proof["fusion_identity"],
        "expansion mismatch",
    )
    return weight


def open_synth1(
    model: DFlash2Control, config: DFlash2TrainConfig, policy: Policy = DEFAULT_POLICY
) -> DFlash2Trainer:
    require(
        type(model) is DFlash2Control and type(model.fusion) is Table, "expected frozen DFlash2 FC"
    )
    require(model.plain == config.optimization.plain, "optimizer groups differ from model")
    operand = model.fusion.operand
    require(
        operand.device.type == "cpu"
        and operand.shape == SHAPE
        and operand.dtype == torch.float32
        and not operand.requires_grad
        and not isinstance(operand, torch.nn.Parameter)
        and dict(model.named_buffers()).get("fusion.operand") is operand,
        "expected frozen CPU float32 FC buffer",
    )
    require(type(policy) is Policy and policy.fixture_width is None, "full-width policy required")
    proof, packed = _evidence()
    del packed
    require(fusion_identity(operand) == proof["fusion_identity"], "model FC differs from replay")
    raw, fused = pairs()
    for i, row in enumerate(proof["rows"]):
        x, y = features(raw, fused, i)
        require(
            i == row["index"]
            and row["positions"] == len(x)
            and row["elements"] == y.numel()
            and row["raw"] == tensor_sha(x)
            and row["fused"] == tensor_sha(y)
            and row["writer"] == row["cpu_expanded_cuda"] == 0
            and row["original_bf16"] > 0,
            "projection replay mismatch",
        )
    binding = FusionBinding(FUSED, MANIFEST, proof["fusion_identity"])
    return TrainingCorpus(fused, policy, binding).trainer(model, config)
