import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from bitdraft.cli import build_parser
from bitdraft.config import (
    CONTEXT_COPIES,
    PARAMETER_GROUPS,
    PLAIN_GROUPS,
    ROW_COPIES,
    ROW_TOKEN_COPIES,
    Features,
    Grouping,
    Optimization,
    Sample,
    Schedule,
    TrainConfig,
    default_step_sizes,
    plain_step_sizes,
)
from bitdraft.io import Record, file_ref, read_json, resolve_ref, write_json


@dataclass(frozen=True)
class _Shape:
    hidden: int = 2560
    intermediate: int = 9216
    heads: int = 32
    layers: int = 6
    slots: int = 16
    taps: int = 8


class _Parsed(argparse.Namespace):
    command: str = ""


def test_io_json_and_refs(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "payload.json"
    data: Record = {"b": [1, 2], "a": True}
    write_json(target, data)
    assert read_json(target) == data
    compact = tmp_path / "compact.json"
    write_json(compact, data, indent=None)
    assert compact.read_text(encoding="utf-8") == '{"a":true,"b":[1,2]}\n'
    with pytest.raises(ValueError):
        write_json(tmp_path / "nan.json", {"x": float("nan")})

    for bad_text in (
        '{"a": 1, "a": 2}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
    ):
        bad = tmp_path / "bad.json"
        bad.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ValueError):
            read_json(bad)

    blob = tmp_path / "sub" / "data.bin"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"abcdef")
    rel_ref = file_ref(blob, base=tmp_path)
    abs_ref = file_ref(blob)
    assert rel_ref["path"] == "sub/data.bin"
    assert abs_ref["path"] == str(blob.resolve())
    assert resolve_ref(rel_ref, tmp_path, verify=True) == blob.resolve()
    assert resolve_ref("sub/data.bin", tmp_path) == blob.resolve()

    blob.write_bytes(b"abcdeg")
    with pytest.raises(ValueError, match="sha256"):
        resolve_ref(rel_ref, tmp_path, verify=True)
    blob.write_bytes(b"abc")
    with pytest.raises(ValueError, match="size"):
        resolve_ref(rel_ref, tmp_path, verify=True)
    blob.unlink()
    with pytest.raises(ValueError, match="missing"):
        resolve_ref(rel_ref, tmp_path, verify=True)


def test_grouping_and_device_admission() -> None:
    shape = _Shape()
    grouping = Grouping(max_windows=32, activation_bytes=2 * 1024**3, device_bytes=12 * 1024**3)
    context = 2048
    block = 4
    row = ROW_COPIES * (shape.hidden + shape.intermediate) * shape.layers
    row += ROW_TOKEN_COPIES * shape.heads * shape.layers * context
    shared = CONTEXT_COPIES * (shape.taps + shape.layers) * shape.hidden * context
    expected = max(1, min(32 * 16 // block, int((2 * 1024**3 - 4 * shared) // (4 * block * row))))
    assert grouping.windows(shape, context, block) == expected
    assert grouping.windows(shape, 4096, 4) <= grouping.windows(shape, 512, 4)
    assert grouping.windows(shape, 512, 4) >= grouping.windows(shape, 512, 16)
    tiny = Grouping(max_windows=4, activation_bytes=1024, device_bytes=2048)
    assert tiny.windows(shape, 128, 4) == 1

    demand = grouping.admit_device(1000, 250, retained_bytes=500)
    assert demand == 1000 + 4 * 250 + 500 + 2 * 1024**3
    with pytest.raises(ValueError, match="exceeds device_bytes"):
        grouping.admit_device(11 * 1024**3, 0)
    with pytest.raises(ValueError):
        Grouping(max_windows=0)
    with pytest.raises(ValueError):
        Grouping(activation_bytes=100, device_bytes=50)
    with pytest.raises(ValueError):
        grouping.windows(shape, -1, 4)


def test_schedule_curves_and_refusals() -> None:
    constant = Schedule(decay="constant", warmup_updates=2, start_update=5)
    assert constant.multiplier(5) == pytest.approx(0.5)
    assert constant.multiplier(6) == pytest.approx(1.0)
    assert constant.multiplier(100) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        Schedule(decay="constant", final_update=10)
    with pytest.raises(ValueError):
        constant.multiplier(4)

    cosine = Schedule(decay="cosine", warmup_updates=4, start_update=10, final_update=24)
    for update, expected_mult in zip(range(10, 14), (0.25, 0.5, 0.75, 1.0), strict=True):
        assert math.isclose(cosine.multiplier(update), expected_mult)
    assert math.isclose(cosine.multiplier(14), 1.0)
    assert math.isclose(cosine.multiplier(19), 0.5)
    assert math.isclose(cosine.multiplier(23), 0.5 * (1.0 + math.cos(math.pi * 9 / 10)))
    with pytest.raises(ValueError):
        cosine.multiplier(9)
    with pytest.raises(ValueError):
        cosine.multiplier(24)
    with pytest.raises(ValueError):
        Schedule(decay="cosine", warmup_updates=4, start_update=10, final_update=14)


def test_optimization_and_features() -> None:
    w1m_opt = Optimization()
    assert not w1m_opt.plain
    assert w1m_opt.groups == PARAMETER_GROUPS
    assert w1m_opt.encode()["latent_scale"] == {"kind": "row", "multiple": 3.0}

    plain_opt = Optimization(step_sizes=plain_step_sizes(), latent_multiple=None)
    assert plain_opt.plain
    assert plain_opt.groups == PLAIN_GROUPS
    assert plain_opt.encode()["latent_scale"] == {"kind": "raw"}

    with pytest.raises(ValueError):
        Optimization(step_sizes=plain_step_sizes(), latent_multiple=2.0)
    with pytest.raises(ValueError):
        Optimization(step_sizes={"sign": 1e-3})
    bad_rates = default_step_sizes() | {"sign": 0.0}
    with pytest.raises(ValueError):
        Optimization(step_sizes=bad_rates)

    default_feat = Features()
    assert default_feat.untrained == frozenset()
    assert default_feat.off == frozenset()
    restricted = Features(scale="fixed", clip="fixed", gain="off", midpoint="off")
    assert restricted.untrained == frozenset({"scale", "clip", "gain", "midpoint"})
    assert restricted.off == frozenset({"gain", "midpoint"})
    assert restricted.encode() == {
        "scale": "fixed",
        "clip": "fixed",
        "gain": "off",
        "midpoint": "off",
    }


def test_train_config_from_file_and_recipe_hash(tmp_path: Path) -> None:
    for name in ("source.gguf", "base.gguf", "vocab.gguf", "corpus.json", "dev.json", "parent.pt"):
        (tmp_path / name).write_bytes(b"ok")
    spec: Record = {
        "source": "source.gguf",
        "baseline": "base.gguf",
        "vocabulary": "vocab.gguf",
        "corpus": "corpus.json",
        "output": "out-a",
        "device": "cpu",
        "seed": 1234,
        "blocks": {"slots": {"8": 1.0}},
        "budget": {"updates": 50},
        "grouping": {"max_windows": 8, "activation_bytes": 4096, "device_bytes": 8192},
        "optimization": {
            "step_sizes": default_step_sizes(),
            "schedule": {
                "decay": "cosine",
                "warmup_updates": 2,
                "start_update": 0,
                "final_update": 50,
            },
            "latent_scale": {"kind": "row", "multiple": 3.0},
        },
        "features": {"scale": "learned", "clip": "fixed", "gain": "off", "midpoint": "learned"},
        "calibration": {"sample": {"sequences": 4, "windows": 2, "seed": 7}},
        "development": {"corpus": "dev.json", "cadence_updates": 10},
    }
    cfg_a_path = write_json(tmp_path / "cfg-a.json", spec)
    cfg_b_path = write_json(
        tmp_path / "cfg-b.json",
        spec | {"output": "out-b", "device": "cuda", "budget": {"updates": 100}},
    )
    cfg_c_path = write_json(tmp_path / "cfg-c.json", spec | {"seed": 9999})

    cfg_a = TrainConfig.from_file(cfg_a_path)
    cfg_b = TrainConfig.from_file(cfg_b_path)
    cfg_c = TrainConfig.from_file(cfg_c_path)
    assert cfg_a.slots == 8
    assert cfg_a.updates == 50
    assert cfg_a.dev_every == 10
    assert cfg_a.calibration == Sample(4, 2, 7)
    assert cfg_a.recipe_hash() == cfg_b.recipe_hash()
    assert cfg_a.recipe_hash() != cfg_c.recipe_hash()

    with pytest.raises(ValueError, match="parent"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            mode="resume",
        )
    with pytest.raises(ValueError, match="calibration"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            plain=True,
            optimization=Optimization(step_sizes=plain_step_sizes(), latent_multiple=None),
            calibration=Sample(1, 1, 0),
        )


def test_cli_parser_all_subcommands() -> None:
    parser = build_parser()
    cases: list[tuple[str, list[str]]] = [
        ("train", ["train", "cfg.json", "out"]),
        ("fuse", ["fuse", "corpus.json", "base.gguf", "out", "--dtype", "f16", "--device", "cpu"]),
        ("shortlist", ["shortlist", "exp.gguf", "corpus.json", "out", "--size", "32", "--derived"]),
        ("eval-dev", ["eval-dev", "cfg.json", "dev.json", "--slots", "8"]),
        ("replay-agreement", ["replay-agreement", "ref.json", "rep.json"]),
        ("wsp-export", ["wsp-export", "base.gguf", "pkg", "out.gguf", "--expand-f32", "f32.gguf"]),
        ("wsp-verify", ["wsp-verify", "compact.gguf", "base.gguf", "pkg"]),
        ("wsp-polish", ["wsp-polish", "init", "out", "draft.gguf", "cap1", "cap2", "--steps", "4"]),
        ("local-runtime", ["local-runtime", "src", "build", "out"]),
        ("build-helpers", ["build-helpers", "rt", "out"]),
        ("select-retrain", ["select-retrain", "spec.json", "out"]),
        ("write-bank", ["write-bank", "spec.json", "out"]),
        ("capture", ["capture", "spec.json", "out"]),
        ("replay-tokens", ["replay-tokens", "spec.json", "out"]),
        ("compare", ["compare", "spec.json", "out"]),
        ("live", ["live", "spec.json", "out"]),
        ("calibrate-depth", ["calibrate-depth", "spec.json", "out"]),
        ("verify-sampler", ["verify-sampler", "spec.json", "out"]),
        ("verify-greedy", ["verify-greedy", "spec.json", "out"]),
        ("prepare-gate", ["prepare-gate", "spec.json", "out"]),
        ("gate-verdict", ["gate-verdict", "spec.json", "out"]),
    ]
    for expected, argv in cases:
        parsed = parser.parse_args(argv, namespace=_Parsed())
        assert parsed.command == expected
