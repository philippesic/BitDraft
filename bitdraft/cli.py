import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from bitdraft.config import TrainConfig
from bitdraft.data.bank import select_retrain
from bitdraft.data.isolation import audit
from bitdraft.data.replay import capture, replay_and_fuse, replay_tokens
from bitdraft.data.writer import write_bank
from bitdraft.eval.calibrate import calibrate_depth
from bitdraft.eval.compare import run_comparison
from bitdraft.eval.gate import gate_verdict, prepare_gate
from bitdraft.eval.isolation13 import snapshot
from bitdraft.eval.live import run_live
from bitdraft.eval.suite13_candidate import checked_histories, prepare_candidate
from bitdraft.eval.suite13_report import report
from bitdraft.eval.suite13_run import STAGES, prepare_suite, runtime_scope, stage_rows
from bitdraft.eval.verifier import verify_greedy, verify_sampler
from bitdraft.io import Record
from bitdraft.model.shortlist import build_shortlist
from bitdraft.runtime.build import build_helpers, local_runtime
from bitdraft.train.diagnostics import evaluate_dev, replay_agreement
from bitdraft.train.fusing import fuse_corpus
from bitdraft.train.trainer import run_training
from bitdraft.wsp.export import export_wsp_gguf, verify_wsp_gguf
from bitdraft.wsp.polish import polish_package


def _emit(payload: Record) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _path(args: dict[str, object], key: str) -> Path:
    val = args[key]
    if not isinstance(val, Path):
        raise ValueError(f"expected path for {key}")
    return val


def _opt_path(args: dict[str, object], key: str) -> Path | None:
    val = args[key]
    if val is None:
        return None
    if not isinstance(val, Path):
        raise ValueError(f"expected path for {key}")
    return val


def _paths(args: dict[str, object], key: str) -> list[Path]:
    val = args[key]
    if not isinstance(val, list) or not all(isinstance(p, Path) for p in val):
        raise ValueError(f"expected path list for {key}")
    return cast(list[Path], val)


def _str(args: dict[str, object], key: str) -> str:
    val = args[key]
    if not isinstance(val, str):
        raise ValueError(f"expected string for {key}")
    return val


def _int(args: dict[str, object], key: str) -> int:
    val = args[key]
    if type(val) is not int:
        raise ValueError(f"expected int for {key}")
    return val


def _float(args: dict[str, object], key: str) -> float:
    val = args[key]
    if not isinstance(val, (int, float)):
        raise ValueError(f"expected float for {key}")
    return float(val)


def _bool(args: dict[str, object], key: str) -> bool:
    val = args[key]
    if type(val) is not bool:
        raise ValueError(f"expected bool for {key}")
    return val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bitdraft")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train")
    train_p.add_argument("config", type=Path)
    train_p.add_argument("output", type=Path, nargs="?")

    fuse_p = sub.add_parser("fuse")
    fuse_p.add_argument("corpus", type=Path)
    fuse_p.add_argument("baseline", type=Path)
    fuse_p.add_argument("output", type=Path)
    fuse_p.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    fuse_p.add_argument("--rows", type=int, default=1024)
    fuse_p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")

    rf_p = sub.add_parser("replay-fuse")
    rf_p.add_argument("spec", type=Path)
    rf_p.add_argument("baseline", type=Path)
    rf_p.add_argument("output", type=Path)
    rf_p.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    rf_p.add_argument("--rows", type=int, default=1024)
    rf_p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    rf_p.add_argument("--keep-raw", action="store_true")

    short_p = sub.add_parser("shortlist")
    short_p.add_argument("export", type=Path)
    short_p.add_argument("corpus", type=Path)
    short_p.add_argument("output", type=Path)
    short_p.add_argument("--size", type=int, default=65536)
    short_p.add_argument("--derived", action="store_true")

    eval_p = sub.add_parser("eval-dev")
    eval_p.add_argument("config", type=Path)
    eval_p.add_argument("dev_corpus", type=Path)
    eval_p.add_argument("--slots", type=int, default=16)

    agree_p = sub.add_parser("replay-agreement")
    agree_p.add_argument("reference", type=Path)
    agree_p.add_argument("replay", type=Path)

    wsp_exp = sub.add_parser("wsp-export")
    wsp_exp.add_argument("base_gguf", type=Path)
    wsp_exp.add_argument("package_dir", type=Path)
    wsp_exp.add_argument("output_gguf", type=Path)
    wsp_exp.add_argument("--expand-f32", type=Path, default=None)
    wsp_exp.add_argument("--shortlist-i32", type=Path, default=None)

    wsp_ver = sub.add_parser("wsp-verify")
    wsp_ver.add_argument("compact_gguf", type=Path)
    wsp_ver.add_argument("base_gguf", type=Path)
    wsp_ver.add_argument("package_dir", type=Path)
    wsp_ver.add_argument("--expand-binary", type=Path, default=None)

    wsp_pol = sub.add_parser("wsp-polish")
    wsp_pol.add_argument("init_pkg", type=Path)
    wsp_pol.add_argument("out_pkg", type=Path)
    wsp_pol.add_argument("drafter_gguf", type=Path)
    wsp_pol.add_argument("captures", type=Path, nargs="+")
    wsp_pol.add_argument("--steps", type=int, default=80)
    wsp_pol.add_argument("--lr", type=float, default=3e-5)
    wsp_pol.add_argument("--grad-accum", type=int, default=4)
    wsp_pol.add_argument("--seed", type=int, default=2026)
    wsp_pol.add_argument("--device", choices=("cpu", "cuda"), default="cuda")

    rt_p = sub.add_parser("local-runtime")
    rt_p.add_argument("checkout", type=Path)
    rt_p.add_argument("build_dir", type=Path)
    rt_p.add_argument("output", type=Path)

    hlp_p = sub.add_parser("build-helpers")
    hlp_p.add_argument("runtime_dir", type=Path)
    hlp_p.add_argument("output", type=Path)

    for name in (
        "select-retrain",
        "write-bank",
        "capture",
        "replay-tokens",
        "compare",
        "live",
        "calibrate-depth",
        "verify-sampler",
        "verify-greedy",
        "prepare-gate",
        "gate-verdict",
    ):
        cmd_p = sub.add_parser(name)
        cmd_p.add_argument("spec", type=Path)
        cmd_p.add_argument("output", type=Path)

    freeze = sub.add_parser("freeze-isolation")
    freeze.add_argument("artifacts", type=Path)
    freeze.add_argument("output", type=Path)
    scan = sub.add_parser("audit-isolation")
    scan.add_argument("spec", type=Path)
    scan.add_argument("output", type=Path)
    scan.add_argument("--review", type=Path)
    scan.add_argument("--activate", action="store_true")
    for name, choices in (
        ("suite13", ("prepare", "candidate", "report", *STAGES)),
        ("suite13-v2", ("histories", "public", "repeat", "reference", "batch", "report")),
    ):
        suite = sub.add_parser(name)
        suite.add_argument("action", choices=choices)
        suite.add_argument("artifacts", type=Path)
        suite.add_argument("prepared", type=Path)
        suite.add_argument("--run", type=Path, required=name == "suite13-v2")
        suite.add_argument("--release", type=Path)
        if name == "suite13":
            suite.add_argument("--histories", type=Path)
        else:
            suite.add_argument("--runtime", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    args = cast(dict[str, object], vars(ns))
    cmd = _str(args, "command")
    if cmd == "freeze-isolation":
        return _emit(snapshot(_path(args, "artifacts"), _path(args, "output")))
    if cmd == "audit-isolation":
        result = audit(
            _path(args, "spec"),
            _path(args, "output"),
            _opt_path(args, "review"),
            _bool(args, "activate"),
        )
        _emit(result)
        return 2 if result["status"] == "quarantined" else 0
    if cmd in {"suite13", "suite13-v2"}:
        v2 = cmd == "suite13-v2"
        root = _path(args, "artifacts").resolve()
        out = _path(args, "prepared").resolve()
        action = _str(args, "action")
        raw_spec = _opt_path(args, "release")
        spec = None if raw_spec is None else raw_spec.resolve()
        raw_runtime = _opt_path(args, "runtime") if v2 else None
        runtime = None if raw_runtime is None else raw_runtime.resolve()
        run = _opt_path(args, "run")
        histories = None if v2 else _opt_path(args, "histories")
        if histories and action != "candidate":
            raise ValueError("sealed history import is candidate-only")
        if action in {"prepare", "candidate"}:
            if spec or run:
                raise ValueError(f"{action} uses only the artifact and output directories")
            if action == "candidate":
                return _emit(prepare_candidate(root, out, histories))
            return _emit(prepare_suite(root, out))
        if run is None:
            raise ValueError("measurement and report require --run")
        if action == "histories":
            if spec:
                raise ValueError("histories require target only")
            if runtime:
                raise ValueError("histories use the pinned suite13 runtime, not --runtime")
            answers = checked_histories(root, out, run.resolve(), measure=True)
            return _emit(
                dict(stage=action, requests=len(answers), cap_hits=sum(r["hit"] for r in answers))
            )
        if action == "report":
            with runtime_scope(runtime):
                return _emit(report(root, out, run.resolve(), spec, v2=v2))
        rows = stage_rows(root, out, run.resolve(), action, spec, True, v2=v2, runtime=runtime)
        return _emit(dict(stage=action, requests=len(rows)))
    if cmd == "train":
        cfg = TrainConfig.from_file(_path(args, "config"), _opt_path(args, "output"))
        result = run_training(cfg)
        _emit(result)
        return 0 if result["outcome"] == "budget-reached" else 75
    if cmd == "fuse":
        return _emit(
            fuse_corpus(
                _path(args, "corpus"),
                _path(args, "baseline"),
                _path(args, "output"),
                dtype=_str(args, "dtype"),
                rows=_int(args, "rows"),
                device=_str(args, "device"),
            )
        )
    if cmd == "replay-fuse":
        return _emit(
            replay_and_fuse(
                _path(args, "spec"),
                _path(args, "baseline"),
                _path(args, "output"),
                dtype=_str(args, "dtype"),
                rows=_int(args, "rows"),
                device=_str(args, "device"),
                discard_raw=not _bool(args, "keep_raw"),
            )
        )
    if cmd == "shortlist":
        return _emit(
            build_shortlist(
                _path(args, "export"),
                _path(args, "corpus"),
                _path(args, "output"),
                size=_int(args, "size"),
                rows_only=True,
                derived=_bool(args, "derived"),
            )
        )
    if cmd == "eval-dev":
        from bitdraft.model.w1m import Geometry
        from bitdraft.model.weights import load_w1m

        cfg = TrainConfig.from_file(_path(args, "config"))
        geom = Geometry.from_dict(cfg.geometry) if cfg.geometry is not None else Geometry()
        model = load_w1m(
            cfg.source,
            cfg.baseline,
            cfg.vocabulary,
            geometry=geom,
            plain=cfg.plain,
            features=cfg.features,
            latent_multiple=cfg.optimization.latent_multiple,
        )
        return _emit(
            evaluate_dev(
                model, _path(args, "dev_corpus"), slots=_int(args, "slots"), device=cfg.device
            )
        )
    if cmd == "replay-agreement":
        return _emit(replay_agreement(_path(args, "reference"), _path(args, "replay")))
    if cmd == "wsp-export":
        return _emit(
            export_wsp_gguf(
                _path(args, "base_gguf"),
                _path(args, "package_dir"),
                _path(args, "output_gguf"),
                expand_f32=_opt_path(args, "expand_f32"),
                shortlist_i32=_opt_path(args, "shortlist_i32"),
            )
        )
    if cmd == "wsp-verify":
        return _emit(
            verify_wsp_gguf(
                _path(args, "compact_gguf"),
                _path(args, "base_gguf"),
                _path(args, "package_dir"),
                expand_binary=_opt_path(args, "expand_binary"),
            )
        )
    if cmd == "wsp-polish":
        return _emit(
            polish_package(
                _path(args, "init_pkg"),
                _path(args, "out_pkg"),
                _path(args, "drafter_gguf"),
                _paths(args, "captures"),
                steps=_int(args, "steps"),
                lr=_float(args, "lr"),
                grad_accum=_int(args, "grad_accum"),
                seed=_int(args, "seed"),
                device=_str(args, "device"),
            )
        )
    if cmd == "local-runtime":
        return _emit(
            local_runtime(_path(args, "checkout"), _path(args, "build_dir"), _path(args, "output"))
        )
    if cmd == "build-helpers":
        return _emit(build_helpers(_path(args, "runtime_dir"), _path(args, "output")))
    spec = _path(args, "spec")
    output = _path(args, "output")
    if cmd == "select-retrain":
        return _emit(select_retrain(spec, output))
    if cmd == "write-bank":
        return _emit(write_bank(spec, output))
    if cmd == "capture":
        return _emit(capture(spec, output))
    if cmd == "replay-tokens":
        return _emit(replay_tokens(spec, output))
    if cmd == "compare":
        return _emit(run_comparison(spec, output))
    if cmd == "live":
        return _emit(run_live(spec, output))
    if cmd == "calibrate-depth":
        return _emit(calibrate_depth(spec, output))
    if cmd == "verify-sampler":
        return _emit(verify_sampler(spec, output))
    if cmd == "verify-greedy":
        return _emit(verify_greedy(spec, output))
    if cmd == "prepare-gate":
        return _emit(prepare_gate(spec, output))
    if cmd == "gate-verdict":
        return _emit(gate_verdict(spec, output))
    raise ValueError(f"unknown command: {cmd}")
