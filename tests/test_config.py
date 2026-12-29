import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from bitdraft.cli import build_parser
from bitdraft.config import (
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
    for bad_text in ('{"a": 1, "a": 2}', '{"x": NaN}'):
        bad = tmp_path / "bad.json"
        bad.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ValueError):
            read_json(bad)

    blob = tmp_path / "data.bin"
    blob.write_bytes(b"abcdef")
    ref = file_ref(blob, base=tmp_path)
    assert resolve_ref(ref, tmp_path, verify=True) == blob.resolve()
    blob.write_bytes(b"abcdeg")
    with pytest.raises(ValueError, match="sha256"):
        resolve_ref(ref, tmp_path, verify=True)
    blob.unlink()
    with pytest.raises(ValueError, match="missing"):
        resolve_ref(ref, tmp_path, verify=True)


def test_grouping_and_device_admission() -> None:
    shape = _Shape()
    grouping = Grouping(max_windows=32, activation_bytes=2 * 1024**3, device_bytes=12 * 1024**3)
    assert grouping.windows(shape, 4096, 4) <= grouping.windows(shape, 512, 4)
    assert grouping.windows(shape, 512, 4) >= grouping.windows(shape, 512, 16)
    assert (
        Grouping(max_windows=4, activation_bytes=1024, device_bytes=2048).windows(shape, 128, 4)
        == 1
    )
    assert grouping.admit_device(1000, 250, retained_bytes=500) == 2500 + 2 * 1024**3
    with pytest.raises(ValueError, match="exceeds device_bytes"):
        grouping.admit_device(11 * 1024**3, 0)


def test_schedule_curves_and_refusals() -> None:
    constant = Schedule(decay="constant", warmup_updates=2, start_update=5)
    assert constant.multiplier(5) == pytest.approx(0.5)
    assert constant.multiplier(100) == pytest.approx(1.0)
    cosine = Schedule(decay="cosine", warmup_updates=4, start_update=10, final_update=24)
    assert math.isclose(cosine.multiplier(10), 0.25)
    assert math.isclose(cosine.multiplier(14), 1.0)
    assert math.isclose(cosine.multiplier(19), 0.5)
    with pytest.raises(ValueError):
        cosine.multiplier(9)
    with pytest.raises(ValueError):
        cosine.multiplier(24)


def test_optimization_and_features() -> None:
    assert not Optimization().plain
    assert Optimization(step_sizes=plain_step_sizes(), latent_multiple=None).plain
    with pytest.raises(ValueError):
        Optimization(step_sizes=plain_step_sizes(), latent_multiple=2.0)
    restricted = Features(scale="fixed", clip="fixed", gain="off", midpoint="off")
    assert restricted.untrained == frozenset({"scale", "clip", "gain", "midpoint"})
    assert restricted.off == frozenset({"gain", "midpoint"})


def test_train_config_from_file_and_recipe_hash(tmp_path: Path) -> None:
    for name in ("source.gguf", "base.gguf", "vocab.gguf", "corpus.json", "dev.json"):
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
        "calibration": {"sample": {"sequences": 4, "windows": 2, "seed": 7}},
        "development": {"corpus": "dev.json", "cadence_updates": 10},
    }
    cfg_a = TrainConfig.from_file(write_json(tmp_path / "a.json", spec))
    cfg_b = TrainConfig.from_file(write_json(tmp_path / "b.json", spec | {"output": "out-b"}))
    cfg_c = TrainConfig.from_file(write_json(tmp_path / "c.json", spec | {"seed": 9999}))
    assert cfg_a.slots == 8 and cfg_a.calibration == Sample(4, 2, 7)
    assert cfg_a.recipe_hash() == cfg_b.recipe_hash() != cfg_c.recipe_hash()
    with pytest.raises(ValueError, match="parent"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            mode="resume",
        )


def test_cli_parser_all_subcommands() -> None:
    parser = build_parser()
    for expected, argv in (
        ("train", ["train", "cfg.json", "out"]),
        ("fuse", ["fuse", "corpus.json", "base.gguf", "out"]),
        ("shortlist", ["shortlist", "exp.gguf", "corpus.json", "out"]),
        ("eval-dev", ["eval-dev", "cfg.json", "dev.json"]),
        ("replay-agreement", ["replay-agreement", "ref.json", "rep.json"]),
        ("wsp-export", ["wsp-export", "base.gguf", "pkg", "out.gguf"]),
        ("wsp-verify", ["wsp-verify", "compact.gguf", "base.gguf", "pkg"]),
        ("wsp-polish", ["wsp-polish", "init", "out", "draft.gguf", "cap1"]),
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
    ):
        assert parser.parse_args(argv, namespace=_Parsed()).command == expected


@pytest.mark.parametrize(
    "key", ["source", "baseline", "vocabulary", "corpus", "parent", "dev_corpus", "table_quantizer"]
)
def test_train_rejects_changed_file_pin(tmp_path: Path, key: str) -> None:
    blob = tmp_path / "file"
    blob.write_bytes(b"original")
    config = write_json(
        tmp_path / "config.json",
        {"source": "file", "vocabulary": "file", "corpus": "file", key: file_ref(blob, tmp_path)},
    )
    blob.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        TrainConfig.from_file(config)


def test_qualified_runtime_env_profiles(tmp_path: Path) -> None:
    from bitdraft.config import native_environment, qualified_runtime_env

    b1 = qualified_runtime_env(1)
    assert b1["BITDRAFT_GPU_TOP1"] == "1"
    assert b1["BITDRAFT_ADAPT_DEPTH"] == "0"
    assert b1["BITDRAFT_FA_WIDE"] == "0"
    assert b1["BITDRAFT_CG_CACHE"] == "0"
    assert "BITDRAFT_PACK_DRAFT" not in b1
    assert "BITDRAFT_WIDE_MMVQ" not in b1

    b4_draft = qualified_runtime_env(4, speculative=True)
    assert b4_draft["BITDRAFT_WIDE_MMVQ"] == "34"
    assert b4_draft["BITDRAFT_PACK_DRAFT"] == "1"
    assert b4_draft["BITDRAFT_PACK_FA_CONSISTENT"] == "1"
    assert b4_draft["BITDRAFT_PACK_WSP_CONSISTENT"] == "1"

    b4_target = qualified_runtime_env(4, speculative=False)
    assert b4_target["BITDRAFT_WIDE_MMVQ"] == "34"
    assert "BITDRAFT_PACK_DRAFT" not in b4_target

    env = native_environment(tmp_path, device="cpu", extra_env=b4_draft)
    assert env["BITDRAFT_GPU_TOP1"] == "1"
    assert env["BITDRAFT_PACK_FA_CONSISTENT"] == "1"
    with pytest.raises(ValueError, match="positive slot count"):
        qualified_runtime_env(0)
