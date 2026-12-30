import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from bitdraft.cli import build_parser
from bitdraft.config import (
    BinaryCalibration,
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
        (
            "replay-fuse",
            [
                "replay-fuse",
                "spec.json",
                "base.gguf",
                "out",
                "--clearance-bundle",
                "c.json",
                "--clearance-bundle-sha256",
                "a" * 64,
            ],
        ),
        (
            "shortlist",
            ["shortlist", "exp.gguf", "corpus.json", "out", "--min-labels", "3", "--slots", "4"],
        ),
        (
            "shortlist",
            [
                "shortlist",
                "exp.gguf",
                "out",
                "--shortlist-i32",
                "sl.i32",
                "--derived",
                "--no-full",
                "--no-rows-only",
            ],
        ),
        (
            "shortlist-verify",
            ["shortlist-verify", "compact.gguf", "--require-target-table"],
        ),
        ("a8-export", ["a8-export", "src.gguf", "dst.gguf"]),
        ("a8-verify", ["a8-verify", "dst.gguf", "--source", "src.gguf"]),
        (
            "eval-dev",
            ["eval-dev", "cfg.json", "dev.json", "--checkpoint", "ckpt.pt", "--slots", "4"],
        ),
        ("replay-agreement", ["replay-agreement", "ref.json", "rep.json"]),
        ("wsp-export", ["wsp-export", "base.gguf", "pkg", "out.gguf"]),
        ("wsp-verify", ["wsp-verify", "compact.gguf", "base.gguf", "pkg"]),
        ("wsp-polish", ["wsp-polish", "init", "out", "draft.gguf", "cap1"]),
        ("local-runtime", ["local-runtime", "src", "build", "out"]),
        ("build-helpers", ["build-helpers", "rt", "out"]),
        ("select-retrain", ["select-retrain", "spec.json", "out"]),
        (
            "write-bank",
            [
                "write-bank",
                "spec.json",
                "out",
                "--clearance-bundle",
                "c.json",
                "--clearance-bundle-sha256",
                "a" * 64,
            ],
        ),
        ("capture", ["capture", "spec.json", "out"]),
        (
            "replay-tokens",
            [
                "replay-tokens",
                "spec.json",
                "out",
                "--clearance-bundle",
                "c.json",
                "--clearance-bundle-sha256",
                "a" * 64,
            ],
        ),
        ("bank-audit", ["bank-audit", "bank.jsonl", "out.json"]),
        ("stream-quality", ["stream-quality", "writer", "vocab.gguf", "out.json"]),
        (
            "export-dataset",
            [
                "export-dataset",
                "--banks",
                "b.jsonl",
                "--writers",
                "w",
                "--replays",
                "r",
                "--vocab",
                "v.gguf",
                "--output",
                "out",
            ],
        ),
        (
            "worker-clearance",
            [
                "worker-clearance",
                "rcpt.json",
                "out.json",
                "--phase",
                "write",
                "--target",
                "a",
                "--purpose",
                "train",
            ],
        ),
        (
            "carry-forward-review",
            [
                "carry-forward-review",
                "p.json",
                "pr.json",
                "n.json",
                "out.json",
                "--reviewer",
                "alice",
                "--prior-spec",
                "spec.json",
            ],
        ),
        (
            "plan-replay-chunks",
            [
                "plan-replay-chunks",
                "w",
                "out",
                "--binary",
                "bin",
                "--target",
                "t.gguf",
                "--dtype",
                "f16",
                "--rows",
                "512",
                "--device",
                "cpu",
                "--keep-raw",
                "--soft-top-k",
                "64",
            ],
        ),
        (
            "assemble-fused-mixture",
            ["assemble-fused-mixture", "out", "a", "b", "--plan", "plan.json"],
        ),
        ("compare", ["compare", "spec.json", "out"]),
        ("live", ["live", "spec.json", "out"]),
        ("calibrate-depth", ["calibrate-depth", "spec.json", "out"]),
        ("verify-sampler", ["verify-sampler", "spec.json", "out"]),
        ("verify-greedy", ["verify-greedy", "spec.json", "out"]),
        ("prepare-gate", ["prepare-gate", "spec.json", "out"]),
        ("gate-verdict", ["gate-verdict", "spec.json", "out"]),
        (
            "suite13-v2",
            [
                "suite13-v2",
                "verdict",
                "art",
                "prep",
                "--run",
                "run",
                "--release",
                "rel.json",
                "--policy",
                "pol.json",
                "--out",
                "out",
            ],
        ),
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


def test_exact_b1_greedy_runtime_env_and_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bitdraft.config import (
        exact_b1_greedy_runtime_env,
        native_environment,
        qualified_runtime_env,
    )

    b1_default = qualified_runtime_env(1)
    assert set(b1_default) == {
        "BITDRAFT_GPU_TOP1",
        "BITDRAFT_PREFILL",
        "BITDRAFT_VECTOR",
        "BITDRAFT_ADAPT_DEPTH",
        "BITDRAFT_FA_WIDE",
        "BITDRAFT_CG_CACHE",
    }

    exact_b1 = exact_b1_greedy_runtime_env()
    assert exact_b1 == {
        **b1_default,
        "BITDRAFT_Q8_REUSE": "1",
        "BITDRAFT_RS_OPT": "1",
        "BITDRAFT_WIDE_MMVQ": "0",
        "GGML_CUDA_GRAPH_CHUNK_SIZE": "0",
    }

    monkeypatch.setenv("BITDRAFT_WIDE_MMVQ", "34")
    monkeypatch.setenv("BITDRAFT_WIDE_MMVQ_MIN", "4")
    monkeypatch.setenv("BITDRAFT_PACK_DRAFT", "1")
    monkeypatch.setenv("BITDRAFT_GPU_TOP1", "0")
    monkeypatch.setenv("GGML_CUDA_GRAPH_CHUNK_SIZE", "512")
    monkeypatch.setenv("GGML_CUDA_DISABLE_GRAPHS", "1")

    on_env = native_environment(tmp_path, device="cpu", consistent=32, extra_env=exact_b1)
    assert on_env["GGML_CUDA_DECODE_CONSISTENT"] == "32"
    assert on_env["GGML_CUDA_GRAPH_CHUNK_SIZE"] == "0"
    assert on_env["BITDRAFT_Q8_REUSE"] == "1"
    assert on_env["BITDRAFT_RS_OPT"] == "1"
    assert on_env["BITDRAFT_WIDE_MMVQ"] == "0"
    assert on_env["BITDRAFT_GPU_TOP1"] == "1"
    assert "BITDRAFT_WIDE_MMVQ_MIN" not in on_env
    assert "BITDRAFT_PACK_DRAFT" not in on_env
    assert "GGML_CUDA_DISABLE_GRAPHS" not in on_env

    off_env = native_environment(tmp_path, device="cpu", consistent=32, extra_env=b1_default)
    assert off_env["GGML_CUDA_DECODE_CONSISTENT"] == "32"
    assert "GGML_CUDA_GRAPH_CHUNK_SIZE" not in off_env
    assert "BITDRAFT_Q8_REUSE" not in off_env
    assert "BITDRAFT_RS_OPT" not in off_env
    assert "BITDRAFT_WIDE_MMVQ" not in off_env
    assert "BITDRAFT_PACK_DRAFT" not in off_env

    legacy_env = native_environment(tmp_path, device="cpu", consistent=32)
    assert "GGML_CUDA_GRAPH_CHUNK_SIZE" not in legacy_env
    assert "BITDRAFT_WIDE_MMVQ" not in legacy_env
    assert legacy_env["GGML_CUDA_DECODE_CONSISTENT"] == "32"

    for bad in (
        {"GGML_CUDA_GRAPH_CHUNK_SIZE": "512"},
        {"GGML_CUDA_GRAPH_CHUNK_SIZE": "1"},
        {"GGML_CUDA_DECODE_CONSISTENT": "0"},
        {"GGML_CUDA_DISABLE_GRAPHS": "1"},
        {"LD_PRELOAD": "/tmp/fake.so"},
        {"CUDA_VISIBLE_DEVICES": "1"},
    ):
        with pytest.raises(ValueError, match="extra_env"):
            native_environment(tmp_path, device="cpu", consistent=32, extra_env=bad)


def test_train_config_t07_validation_and_recipe_stability(tmp_path: Path) -> None:
    import stat

    for name in ("source.gguf", "base.gguf", "vocab.gguf", "corpus.json", "dev.json", "parent.pt"):
        (tmp_path / name).write_bytes(b"ok")
    non_exec = tmp_path / "nonexec-quant"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    non_exec.chmod(0o644)
    exec_quant = tmp_path / "exec-quant"
    exec_quant.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exec_quant.chmod(exec_quant.stat().st_mode | stat.S_IXUSR)

    base_spec: Record = {
        "source": "source.gguf",
        "baseline": "base.gguf",
        "vocabulary": "vocab.gguf",
        "corpus": "corpus.json",
        "output": "out",
        "device": "cpu",
        "updates": 20,
        "optimization": {
            "step_sizes": default_step_sizes(),
            "schedule": {
                "decay": "cosine",
                "warmup_updates": 2,
                "start_update": 0,
                "final_update": 20,
            },
            "latent_scale": {"kind": "row", "multiple": 3.0},
        },
        "features": {
            "scale": "learned",
            "clip": "learned",
            "gain": "learned",
            "midpoint": "learned",
        },
    }

    def parse(spec: Record, name: str = "cfg.json") -> TrainConfig:
        return TrainConfig.from_file(write_json(tmp_path / name, spec))

    valid_a = parse(base_spec, "valid_a.json")
    valid_null_cal = parse(base_spec | {"calibration_corpus": None}, "valid_null_cal.json")
    assert valid_null_cal.calibration_corpus is None
    assert valid_a.recipe_hash() == valid_null_cal.recipe_hash()

    valid_w1m = parse(base_spec | {"feed_forward": "w1m"}, "valid_w1m.json")
    assert valid_w1m.recipe_hash() == valid_a.recipe_hash()

    # Invalid schedule decay (direct and from_file)
    with pytest.raises(ValueError, match="decay"):
        Schedule(decay="linear")  # type: ignore[arg-type]
    bad_decay = base_spec | {
        "optimization": {
            "step_sizes": default_step_sizes(),
            "schedule": {
                "decay": "linear",
                "warmup_updates": 0,
                "start_update": 0,
                "final_update": 20,
            },
            "latent_scale": {"kind": "row", "multiple": 3.0},
        }
    }
    with pytest.raises(ValueError, match="decay"):
        parse(bad_decay)

    # Invalid features switches (direct and from_file)
    with pytest.raises(ValueError, match="feature"):
        Features(scale="off")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scale and clip"):
        parse(base_spec | {"features": {"scale": "off"}})
    with pytest.raises(ValueError, match="gain and midpoint"):
        parse(base_spec | {"features": {"gain": "fixed"}})

    # Invalid latent_scale.kind
    bad_latent = base_spec | {
        "optimization": {
            "step_sizes": default_step_sizes(),
            "schedule": {
                "decay": "constant",
                "warmup_updates": 0,
                "start_update": 0,
                "final_update": None,
            },
            "latent_scale": {"kind": "column", "multiple": 3.0},
        }
    }
    with pytest.raises(ValueError, match="latent_scale kind"):
        parse(bad_latent)

    # Unknown top-level and nested keys
    with pytest.raises(ValueError, match="unknown train config keys"):
        parse(base_spec | {"unexpected_top": 1})
    with pytest.raises(ValueError, match="unknown grouping keys"):
        parse(base_spec | {"grouping": {"max_windows": 8, "extra": 1}})
    with pytest.raises(ValueError, match="unknown optimization keys"):
        parse(
            base_spec
            | {
                "optimization": {
                    "step_sizes": default_step_sizes(),
                    "schedule": {
                        "decay": "constant",
                        "warmup_updates": 0,
                        "start_update": 0,
                        "final_update": None,
                    },
                    "latent_scale": {"kind": "raw"},
                    "extra": True,
                }
            }
        )
    with pytest.raises(ValueError, match="unknown schedule keys"):
        parse(
            base_spec
            | {
                "optimization": {
                    "step_sizes": default_step_sizes(),
                    "schedule": {
                        "decay": "constant",
                        "warmup_updates": 0,
                        "start_update": 0,
                        "final_update": None,
                        "extra": 1,
                    },
                    "latent_scale": {"kind": "raw"},
                }
            }
        )
    with pytest.raises(ValueError, match="unknown latent_scale keys"):
        parse(
            base_spec
            | {
                "optimization": {
                    "step_sizes": default_step_sizes(),
                    "schedule": {
                        "decay": "constant",
                        "warmup_updates": 0,
                        "start_update": 0,
                        "final_update": None,
                    },
                    "latent_scale": {"kind": "raw", "extra": 2},
                }
            }
        )
    with pytest.raises(ValueError, match="unknown features keys"):
        parse(base_spec | {"features": {"scale": "learned", "extra": "on"}})
    with pytest.raises(ValueError, match="unknown development keys"):
        parse(base_spec | {"development": {"corpus": "dev.json", "extra": 1}})
    with pytest.raises(ValueError, match="unknown distillation keys"):
        parse(base_spec | {"distillation": {"alpha": 0.5, "extra": 1}})

    # Cosine updates > final_update
    with pytest.raises(ValueError, match="cosine schedule final_update"):
        parse(base_spec | {"updates": 25})

    # Invalid fresh start_update
    bad_fresh_start = base_spec | {
        "optimization": {
            "step_sizes": default_step_sizes(),
            "schedule": {
                "decay": "cosine",
                "warmup_updates": 2,
                "start_update": 5,
                "final_update": 20,
            },
            "latent_scale": {"kind": "row", "multiple": 3.0},
        }
    }
    with pytest.raises(ValueError, match="start_update == 0"):
        parse(bad_fresh_start)

    # Plain mode: branch rejected, missing/non-executable table_quantizer rejected, executable accepted
    plain_spec: Record = {
        "source": "source.gguf",
        "baseline": "base.gguf",
        "vocabulary": "vocab.gguf",
        "corpus": "corpus.json",
        "output": "out-plain",
        "device": "cpu",
        "updates": 10,
        "plain": True,
    }
    with pytest.raises(ValueError, match="executable table_quantizer"):
        parse(plain_spec)
    with pytest.raises(ValueError, match="executable table_quantizer"):
        parse(plain_spec | {"table_quantizer": str(non_exec)})
    with pytest.raises(ValueError, match="branch"):
        parse(
            plain_spec
            | {"mode": "branch", "parent": "parent.pt", "table_quantizer": str(exec_quant)}
        )
    with pytest.raises(ValueError, match="disagree"):
        parse(plain_spec | {"feed_forward": "binary", "table_quantizer": str(exec_quant)})
    plain_ok = parse(plain_spec | {"table_quantizer": str(exec_quant)}, "plain_ok.json")
    assert plain_ok.plain and plain_ok.table_quantizer == exec_quant.resolve()


def test_train_config_wave2_aliases_blocks_clearance_and_native_env(tmp_path: Path) -> None:
    from bitdraft.config import native_environment

    for name in (
        "source.gguf",
        "base.gguf",
        "base2.gguf",
        "vocab.gguf",
        "corpus.json",
        "dev.json",
        "dev2.json",
    ):
        (tmp_path / name).write_bytes(b"ok")
    bundle = tmp_path / "clearance.json"
    bundle.write_text('{"schema": "worker-clearance-v1"}\n', encoding="utf-8")

    base_spec: Record = {
        "source": "source.gguf",
        "baseline": "base.gguf",
        "vocabulary": "vocab.gguf",
        "corpus": "corpus.json",
        "output": "out",
        "device": "cpu",
        "updates": 20,
    }

    def parse(spec: Record, name: str = "cfg.json") -> TrainConfig:
        return TrainConfig.from_file(write_json(tmp_path / name, spec))

    # Conflicting aliases rejected; agreeing aliases accepted
    with pytest.raises(ValueError, match="updates and budget.updates disagree"):
        parse(base_spec | {"updates": 20, "budget": {"updates": 30}})
    assert parse(base_spec | {"updates": 20, "budget": {"updates": 20}}).updates == 20

    with pytest.raises(ValueError, match="slots and blocks.slots disagree"):
        parse(base_spec | {"slots": 4, "blocks": {"slots": {"8": 1.0}}})
    assert parse(base_spec | {"slots": 8, "blocks": {"slots": {"8": 1.0}}}).slots == 8

    with pytest.raises(ValueError, match="baseline and frozen_baseline disagree"):
        parse(base_spec | {"frozen_baseline": "base2.gguf"})

    with pytest.raises(ValueError, match="logical_windows and grouping.logical_windows disagree"):
        parse(base_spec | {"logical_windows": 4, "grouping": {"logical_windows": 8}})

    with pytest.raises(ValueError, match="dev_corpus and development.corpus disagree"):
        parse(base_spec | {"dev_corpus": "dev.json", "development": {"corpus": "dev2.json"}})

    with pytest.raises(ValueError, match="dev_every and development cadence disagree"):
        parse(
            base_spec
            | {
                "dev_corpus": "dev.json",
                "dev_every": 5,
                "development": {"corpus": "dev.json", "cadence_updates": 10},
            }
        )

    with pytest.raises(ValueError, match="cadence_updates and development.every disagree"):
        parse(
            base_spec | {"development": {"corpus": "dev.json", "cadence_updates": 5, "every": 10}}
        )

    # blocks.slots validation: bool / non-positive / non-digit / multi-slot rejected
    for bad_slots in (
        {"8": False},
        {"8": True},
        {"8": 0.0},
        {"8": -1.0},
        {"eight": 1.0},
        {"4": 0.5, "8": 0.5},
    ):
        with pytest.raises(ValueError):
            parse(base_spec | {"blocks": {"slots": bad_slots}})

    # Unknown keys in calibration, sample, budget, blocks rejected
    with pytest.raises(ValueError, match="unknown calibration keys"):
        parse(
            base_spec
            | {
                "calibration": {
                    "sample": {"sequences": 2, "windows": 2, "seed": 7},
                    "extra": 1,
                }
            }
        )
    with pytest.raises(ValueError, match="unknown calibration sample keys"):
        parse(
            base_spec
            | {"calibration": {"sample": {"sequences": 2, "windows": 2, "seed": 7, "extra": 1}}}
        )
    with pytest.raises(ValueError, match="unknown calibration sample keys"):
        parse(base_spec | {"calibration": {"sequences": 2, "windows": 2, "seed": 7, "extra": 1}})
    with pytest.raises(ValueError, match="unknown budget keys"):
        parse(base_spec | {"budget": {"updates": 20, "extra": 1}})
    with pytest.raises(ValueError, match="unknown blocks keys"):
        parse(base_spec | {"blocks": {"slots": {"8": 1.0}, "extra": 1}})

    # clearance_bundle requires pinned sha256
    with pytest.raises(ValueError):
        parse(base_spec | {"clearance_bundle": "clearance.json"})
    with pytest.raises(ValueError, match="pinned file_ref with sha256"):
        parse(base_spec | {"clearance_bundle": {"path": "clearance.json"}})
    pinned_ref = file_ref(bundle, tmp_path)
    parsed_cb = parse(base_spec | {"clearance_bundle": pinned_ref}, "pinned_cb.json")
    assert parsed_cb.clearance_bundle == bundle.resolve()
    assert parsed_cb.clearance_bundle_sha256 == pinned_ref["sha256"]

    with pytest.raises(ValueError, match="supplied together"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            clearance_bundle=bundle,
        )
    with pytest.raises(ValueError, match="64-character lowercase hex"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            clearance_bundle=bundle,
            clearance_bundle_sha256="not-a-sha256",
        )

    # native_environment rejects non-BITDRAFT_* keys in extra_env
    for forbidden_key in (
        "CUDA_VISIBLE_DEVICES",
        "GGML_CUDA_DECODE_CONSISTENT",
        "LD_LIBRARY_PATH",
    ):
        with pytest.raises(ValueError, match="only permits BITDRAFT_\\*"):
            native_environment(tmp_path, device="cpu", extra_env={forbidden_key: "1"})
    ok_env = native_environment(tmp_path, device="cpu", extra_env={"BITDRAFT_TEST_FLAG": "1"})
    assert ok_env["BITDRAFT_TEST_FLAG"] == "1"


def test_train_config_calibration_clearance_bundle_validation(tmp_path: Path) -> None:
    for name in ("source.gguf", "base.gguf", "vocab.gguf", "corpus.json", "cal.json"):
        (tmp_path / name).write_bytes(b"ok")
    fit_bundle = tmp_path / "fit-clearance.json"
    fit_bundle.write_text('{"schema": "worker-clearance-v1", "purpose": "fit"}\n', encoding="utf-8")
    cal_bundle = tmp_path / "cal-clearance.json"
    cal_bundle.write_text(
        '{"schema": "worker-clearance-v1", "purpose": "calibration"}\n', encoding="utf-8"
    )
    fit_ref = file_ref(fit_bundle, tmp_path)
    cal_ref = file_ref(cal_bundle, tmp_path)

    base_spec: Record = {
        "source": "source.gguf",
        "baseline": "base.gguf",
        "vocabulary": "vocab.gguf",
        "corpus": "corpus.json",
        "output": "out",
        "device": "cpu",
        "updates": 10,
        "calibration": {"sequences": 2, "windows": 2, "seed": 7},
        "calibration_corpus": "cal.json",
    }

    def parse(spec: Record, name: str = "cfg.json") -> TrainConfig:
        return TrainConfig.from_file(write_json(tmp_path / name, spec))

    # Rejects bare string and dict missing sha256
    with pytest.raises(ValueError):
        parse(base_spec | {"calibration_clearance_bundle": "cal-clearance.json"})
    with pytest.raises(ValueError, match="pinned file_ref with sha256"):
        parse(base_spec | {"calibration_clearance_bundle": {"path": "cal-clearance.json"}})

    # Rejects calibration_clearance_bundle without calibration_corpus
    no_cal = {k: v for k, v in base_spec.items() if k != "calibration_corpus"}
    with pytest.raises(
        ValueError, match="calibration_clearance_bundle requires calibration_corpus"
    ):
        parse(no_cal | {"calibration_clearance_bundle": cal_ref})

    # Accepts valid pinned fit + calibration clearance bundles
    parsed = parse(
        base_spec | {"clearance_bundle": fit_ref, "calibration_clearance_bundle": cal_ref},
        "both_bundles.json",
    )
    assert parsed.clearance_bundle == fit_bundle.resolve()
    assert parsed.clearance_bundle_sha256 == fit_ref["sha256"]
    assert parsed.calibration_clearance_bundle == cal_bundle.resolve()
    assert parsed.calibration_clearance_bundle_sha256 == cal_ref["sha256"]

    # Direct constructor guards
    with pytest.raises(ValueError, match="supplied together"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            calibration=Sample(2, 2, 7),
            calibration_corpus=tmp_path / "cal.json",
            calibration_clearance_bundle=cal_bundle,
        )
    with pytest.raises(ValueError, match="64-character lowercase hex"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            calibration=Sample(2, 2, 7),
            calibration_corpus=tmp_path / "cal.json",
            calibration_clearance_bundle=cal_bundle,
            calibration_clearance_bundle_sha256="BAD",
        )
    with pytest.raises(
        ValueError, match="calibration_clearance_bundle requires calibration_corpus"
    ):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "out",
            calibration_clearance_bundle=cal_bundle,
            calibration_clearance_bundle_sha256=str(cal_ref["sha256"]),
        )


def test_gate_up_bits_and_col_gptq_config_validation(tmp_path: Path) -> None:
    for name in ("source.gguf", "base.gguf", "vocab.gguf", "corpus.json"):
        (tmp_path / name).write_bytes(b"ok")
    base_spec: Record = {
        "source": "source.gguf",
        "baseline": "base.gguf",
        "vocabulary": "vocab.gguf",
        "corpus": "corpus.json",
        "output": "out",
        "device": "cpu",
        "calibration": {"sequences": 4, "windows": 2, "seed": 7},
    }
    cfg_default = TrainConfig.from_file(write_json(tmp_path / "default.json", base_spec))
    cfg_ref = TrainConfig.from_file(
        write_json(
            tmp_path / "ref.json",
            base_spec
            | {
                "gate_up_bits": 4,
                "calibration": {"sequences": 4, "windows": 2, "seed": 7, "mode": "reference"},
            },
        )
    )
    assert cfg_default.gate_up_bits == 4
    assert cfg_default.recipe_hash() == cfg_ref.recipe_hash()

    cfg_a8 = TrainConfig.from_file(
        write_json(tmp_path / "a8.json", base_spec | {"gate_up_bits": 8})
    )
    assert cfg_a8.gate_up_bits == 8
    assert cfg_a8.recipe_hash() != cfg_default.recipe_hash()

    cfg_gptq = TrainConfig.from_file(
        write_json(
            tmp_path / "gptq.json",
            base_spec
            | {
                "gate_up_bits": 8,
                "calibration": {
                    "sequences": 4,
                    "windows": 2,
                    "seed": 7,
                    "mode": "col_gptq",
                    "damp_gate_up": 0.25,
                    "damp_down": 0.5,
                    "passes_gate_up": 3,
                    "passes_down": 2,
                    "match_source_path": True,
                },
            },
        )
    )
    assert cfg_gptq.calibration_policy == BinaryCalibration(mode="col_gptq")
    assert cfg_gptq.recipe_hash() != cfg_a8.recipe_hash()

    with pytest.raises(ValueError, match="gate_up_bits"):
        TrainConfig.from_file(
            write_json(tmp_path / "bad_bits.json", base_spec | {"gate_up_bits": 2})
        )
    with pytest.raises(ValueError, match="plain"):
        TrainConfig.from_file(
            write_json(
                tmp_path / "bad_plain.json",
                {
                    "source": "source.gguf",
                    "baseline": "base.gguf",
                    "vocabulary": "vocab.gguf",
                    "corpus": "corpus.json",
                    "device": "cpu",
                    "plain": True,
                    "gate_up_bits": 8,
                },
            )
        )
    with pytest.raises(ValueError, match="calibration sample"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "o",
            device="cpu",
            calibration_policy=BinaryCalibration(mode="col_gptq"),
        )
    with pytest.raises(ValueError, match="learned input gains"):
        TrainConfig(
            source=tmp_path / "source.gguf",
            baseline=tmp_path / "base.gguf",
            vocabulary=tmp_path / "vocab.gguf",
            corpus=tmp_path / "corpus.json",
            output=tmp_path / "o",
            device="cpu",
            calibration=Sample(4, 2, 7),
            features=Features(gain="off"),
            calibration_policy=BinaryCalibration(mode="col_gptq"),
        )
    with pytest.raises(ValueError, match="damping"):
        BinaryCalibration(mode="col_gptq", damp_gate_up=0.0)
    with pytest.raises(ValueError, match="gain bounds"):
        BinaryCalibration(mode="col_gptq", min_gain=2.0, max_gain=5.0)
    with pytest.raises(ValueError, match="passes"):
        BinaryCalibration(mode="col_gptq", passes_gate_up=0)
    with pytest.raises(ValueError, match="explicit calibration.mode"):
        TrainConfig.from_file(
            write_json(
                tmp_path / "implicit_mode.json",
                base_spec
                | {"calibration": {"sequences": 4, "windows": 2, "seed": 7, "damp_gate_up": 0.2}},
            )
        )
    with pytest.raises(ValueError, match="not both"):
        TrainConfig.from_file(
            write_json(
                tmp_path / "dual_policy.json",
                base_spec
                | {
                    "calibration": {"sequences": 4, "windows": 2, "seed": 7, "mode": "col_gptq"},
                    "calibration_policy": {"mode": "reference"},
                },
            )
        )
