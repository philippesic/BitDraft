from __future__ import annotations

import json
from dataclasses import replace
from math import prod

from trainer.dflash2_model import (
    GLIMMER_VOCAB_SIZE,
    DFlash2Geometry,
    dflash2_shapes,
    is_dflash2_ffn,
)

MiB = 2**20
V = GLIMMER_VOCAB_SIZE
official = DFlash2Geometry.glimmer_official()
wide = replace(official, layers=1, swa_pattern=(True,))
narrow = replace(official, intermediate=2560)


def budget(cfg: DFlash2Geometry, table_bytes: int = 2) -> dict:
    frozen = dict(
        embedding=V * cfg.hidden * table_bytes,
        head=V * cfg.hidden * table_bytes,
        selector=0,
        fusion=0,
        attention=0,
        convolution=0,
    )
    train = dict(
        sign=0,
        norm=0,
        scale=0,
        midpoint=0,
        gain=(cfg.hidden + cfg.intermediate) * cfg.layers * 4,
        clip=cfg.layers * 2 * 4,
    )
    for name, shape in dflash2_shapes(cfg, V).items():
        size = prod(shape) * 4
        if name.startswith("selector_"):
            frozen["selector"] += size
        elif name == "fc.weight":
            frozen["fusion"] += size
        elif name.endswith("norm.weight"):
            train["norm"] += size
        elif is_dflash2_ffn(name):
            train["sign"] += size
            train["scale"] += shape[0] * 4
            train["midpoint"] += shape[0] * 4
        elif "_conv_" in name:
            frozen["convolution"] += size
        else:
            assert ".attn_" in name
            frozen["attention"] += size
    params = sum(train.values())
    tensors = 2 + cfg.layers * (4 + 3 * 3 + 2 * 2)
    persistent = dict(
        frozen=sum(frozen.values()),
        parameters=params,
        gradients=params,
        moments=2 * params,
        step_scalars=tensors * 4,
    )
    return dict(
        frozen=frozen,
        trainable=train,
        persistent=persistent,
        total=sum(persistent.values()),
        no_gradients=sum(persistent.values()) - params,
        parameter_tensors=tensors,
        one_projection=cfg.hidden * cfg.intermediate * 4,
        saved_signs_guarded=train["sign"],
        telemetry_bits=train["sign"] // 32,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                k: budget(c, b)
                for k, c, b in (
                    ("original_f32", official, 4),
                    ("original_bf16", official, 2),
                    ("wide", wide, 2),
                    ("narrow", narrow, 2),
                )
            },
            indent=2,
        )
    )
