import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from bitdraft.config import TrainConfig
from bitdraft.data.audit import audit_bank, audit_streams, export_option_a_dataset
from bitdraft.data.bank import select_retrain
from bitdraft.data.isolation import audit, carry_forward_review, derive_worker_clearance
from bitdraft.data.replay import (
    assemble_fused_mixture,
    capture,
    plan_replay_chunks,
    replay_and_fuse,
    replay_tokens,
)
from bitdraft.data.writer import write_bank
from bitdraft.eval.calibrate import calibrate_depth
from bitdraft.eval.compare import run_comparison
from bitdraft.eval.gate import gate_verdict, prepare_gate
from bitdraft.eval.isolation13 import snapshot
from bitdraft.eval.live import run_live
from bitdraft.eval.suite13_candidate import checked_histories, prepare_candidate
from bitdraft.eval.suite13_report import report
from bitdraft.eval.suite13_run import STAGES, prepare_suite, runtime_scope, stage_rows
from bitdraft.eval.suite13_verdict import verdict_v2
from bitdraft.eval.verifier import verify_greedy, verify_sampler
from bitdraft.io import Record
from bitdraft.model.a8 import export_a8_gguf, verify_a8_gguf
from bitdraft.model.shortlist import build_shortlist, verify_shortlist_gguf
from bitdraft.runtime.build import build_helpers, local_runtime
from bitdraft.train.diagnostics import evaluate_dev_checkpoint, replay_agreement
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


def _opt_int(args: dict[str, object], key: str) -> int | None:
    val = args[key]
    if val is None:
        return None
    if type(val) is not int:
        raise ValueError(f"expected int for {key}")
    return val


def _opt_str(args: dict[str, object], key: str) -> str | None:
    val = args[key]
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"expected string for {key}")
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

    from bitdraft.glimmer.cli import configure

    configure(sub.add_parser("glimmer", help="Glimmer development, data, training and replay"))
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
    rf_p.add_argument("--clearance-bundle", type=Path, default=None)
    rf_p.add_argument("--clearance-bundle-sha256", type=str, default=None)

    short_p = sub.add_parser("shortlist")
    short_p.add_argument("export", type=Path)
    short_p.add_argument("corpus", type=Path, nargs="?")
    short_p.add_argument("output", type=Path, nargs="?")
    short_p.add_argument("--size", type=int, default=None)
    short_p.add_argument("--derived", action="store_true")
    short_p.add_argument("--min-labels", type=int, default=None)
    short_p.add_argument("--slots", type=int, default=None)
    short_p.add_argument("--shortlist-i32", type=Path, default=None)
    short_p.add_argument("--no-full", action="store_true")
    short_p.add_argument("--no-rows-only", action="store_true")
    short_p.add_argument("--target", type=Path, default=None)
    short_p.add_argument("--quantizer", type=Path, default=None)

    short_ver = sub.add_parser("shortlist-verify")
    short_ver.add_argument("compact_gguf", type=Path)
    short_ver.add_argument("--source", type=Path, default=None)
    short_ver.add_argument("--shortlist-i32", type=Path, default=None)
    short_ver.add_argument("--target", type=Path, default=None)
    short_ver.add_argument("--quantizer", type=Path, default=None)
    short_ver.add_argument("--require-target-table", action="store_true")

    a8_exp = sub.add_parser("a8-export")
    a8_exp.add_argument("source_gguf", type=Path)
    a8_exp.add_argument("output_gguf", type=Path)
    a8_exp.add_argument("--expand-binary", type=Path, default=None)
    a8_exp.add_argument("--overwrite", action="store_true")

    a8_ver = sub.add_parser("a8-verify")
    a8_ver.add_argument("candidate_gguf", type=Path)
    a8_ver.add_argument("--source", type=Path, default=None)
    a8_ver.add_argument("--expand-binary", type=Path, default=None)

    eval_p = sub.add_parser("eval-dev")
    eval_p.add_argument("config", type=Path)
    eval_p.add_argument("dev_corpus", type=Path)
    eval_p.add_argument("--checkpoint", type=Path, default=None)
    eval_p.add_argument("--slots", type=int, default=None)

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
    wsp_ver.add_argument("--target-vocab-size", type=int, default=None)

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
        if name in ("write-bank", "replay-tokens"):
            cmd_p.add_argument("--clearance-bundle", type=Path, default=None)
            cmd_p.add_argument("--clearance-bundle-sha256", type=str, default=None)

    ba_p = sub.add_parser("bank-audit")
    ba_p.add_argument("bank", type=Path)
    ba_p.add_argument("output", type=Path, nargs="?", default=None)

    sq_p = sub.add_parser("stream-quality")
    sq_p.add_argument("writer_dir", type=Path)
    sq_p.add_argument("vocab_gguf", type=Path)
    sq_p.add_argument("output", type=Path, nargs="?", default=None)
    sq_p.add_argument("--reserve-bank", type=Path, default=None)
    sq_p.add_argument("--replacement-output", type=Path, default=None)

    ed_p = sub.add_parser("export-dataset")
    ed_p.add_argument("--banks", type=Path, nargs="+", required=True)
    ed_p.add_argument("--writers", type=Path, nargs="+", required=True)
    ed_p.add_argument("--replays", type=Path, nargs="+", required=True)
    ed_p.add_argument("--vocab", type=Path, required=True)
    ed_p.add_argument("--output", type=Path, required=True)
    ed_p.add_argument("--format", choices=("jsonl", "parquet"), default=None)

    wc_p = sub.add_parser("worker-clearance")
    wc_p.add_argument("receipt", type=Path)
    wc_p.add_argument("output", type=Path)
    wc_p.add_argument("--phase", required=True)
    wc_p.add_argument("--target", required=True)
    wc_p.add_argument("--purpose", required=True)
    wc_p.add_argument("--bank", type=Path, action="append", default=[])
    wc_p.add_argument("--stream", type=Path, action="append", default=[])

    cf_p = sub.add_parser("carry-forward-review")
    cf_p.add_argument("prior_report", type=Path)
    cf_p.add_argument("prior_review", type=Path)
    cf_p.add_argument("new_report", type=Path)
    cf_p.add_argument("output", type=Path)
    cf_p.add_argument("--reviewer", required=True)
    cf_p.add_argument("--prior-spec", type=Path, default=None)

    prc_p = sub.add_parser("plan-replay-chunks")
    prc_p.add_argument("writer_dir", type=Path)
    prc_p.add_argument("output", type=Path)
    prc_p.add_argument("--binary", type=Path, required=True)
    prc_p.add_argument("--target", type=Path, required=True)
    prc_p.add_argument("--chunk-size", type=int, default=1000)
    prc_p.add_argument("--dtype", choices=("f16", "f32"), default="f16")
    prc_p.add_argument("--rows", type=int, default=1024)
    prc_p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    prc_p.add_argument("--keep-raw", action="store_true")
    prc_p.add_argument("--soft-top-k", type=int, default=0)

    afm_p = sub.add_parser("assemble-fused-mixture")
    afm_p.add_argument("output", type=Path)
    afm_p.add_argument("inputs", type=Path, nargs="+")
    afm_p.add_argument("--plan", type=Path, default=None)
    afm_p.add_argument("--clearance-bundle", type=Path, default=None)
    afm_p.add_argument("--clearance-bundle-sha256", type=str, default=None)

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
        (
            "suite13-v2",
            ("histories", "public", "repeat", "reference", "batch", "report", "verdict"),
        ),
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
            suite.add_argument("--policy", type=Path)
            suite.add_argument("--out", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens[:2] == ["glimmer", "data"]:
        from bitdraft.glimmer.data.cli import main as data_main

        return data_main(tokens[2:])
    ns = build_parser().parse_args(tokens)
    args = cast(dict[str, object], vars(ns))
    cmd = _str(args, "command")
    if cmd == "glimmer":
        from bitdraft.glimmer.cli import run as glimmer_run

        return glimmer_run(ns)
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
        if action == "verdict":
            raw_policy = _opt_path(args, "policy")
            raw_out = _opt_path(args, "out")
            if spec is None or raw_policy is None or raw_out is None:
                raise ValueError("suite13-v2 verdict requires --release, --policy, and --out")
            with runtime_scope(runtime):
                verdict = verdict_v2(
                    root,
                    out,
                    run.resolve(),
                    spec,
                    raw_policy.resolve(),
                    raw_out.resolve(),
                    runtime=runtime,
                )
            _emit(verdict)
            return 0 if verdict["passed"] is True else 1
        rows = stage_rows(root, out, run.resolve(), action, spec, True, v2=v2, runtime=runtime)
        return _emit(dict(stage=action, requests=len(rows)))
    if cmd == "bank-audit":
        bank_report = audit_bank(_path(args, "bank"), _opt_path(args, "output"), strict_13=False)
        _emit(bank_report)
        return 0 if bank_report.get("status") == "passed" else 2
    if cmd == "stream-quality":
        stream_report = audit_streams(
            _path(args, "writer_dir"),
            _path(args, "vocab_gguf"),
            _opt_path(args, "output"),
            reserve_bank=_opt_path(args, "reserve_bank"),
            replacement_output=_opt_path(args, "replacement_output"),
        )
        _emit(stream_report)
        return 0 if stream_report.get("status") == "passed" else 2
    if cmd == "export-dataset":
        return _emit(
            export_option_a_dataset(
                _paths(args, "banks"),
                _paths(args, "writers"),
                _paths(args, "replays"),
                _path(args, "vocab"),
                _path(args, "output"),
                format=_opt_str(args, "format"),
            )
        )
    if cmd == "worker-clearance":
        return _emit(
            derive_worker_clearance(
                _path(args, "receipt"),
                _path(args, "output"),
                phase=_str(args, "phase"),
                target=_str(args, "target"),
                purpose=_str(args, "purpose"),
                banks=_paths(args, "bank"),
                streams=_paths(args, "stream"),
            )
        )
    if cmd == "carry-forward-review":
        return _emit(
            carry_forward_review(
                _path(args, "prior_report"),
                _path(args, "prior_review"),
                _path(args, "new_report"),
                _path(args, "output"),
                reviewer=_str(args, "reviewer"),
                prior_spec=_opt_path(args, "prior_spec"),
            )
        )
    if cmd == "plan-replay-chunks":
        return _emit(
            plan_replay_chunks(
                _path(args, "writer_dir"),
                _path(args, "output"),
                binary=_path(args, "binary"),
                target=_path(args, "target"),
                chunk_size=_int(args, "chunk_size"),
                dtype=_str(args, "dtype"),
                rows=_int(args, "rows"),
                device=_str(args, "device"),
                keep_raw=_bool(args, "keep_raw"),
                soft_top_k=_int(args, "soft_top_k"),
            )
        )
    if cmd == "assemble-fused-mixture":
        inputs = _paths(args, "inputs")
        plan_or_dirs: Path | Sequence[Path] = inputs[0] if len(inputs) == 1 else inputs
        return _emit(
            assemble_fused_mixture(
                plan_or_dirs,
                _path(args, "output"),
                plan=_opt_path(args, "plan"),
                clearance_bundle=_opt_path(args, "clearance_bundle"),
                clearance_bundle_sha256=_opt_str(args, "clearance_bundle_sha256"),
            )
        )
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
                clearance_bundle=_opt_path(args, "clearance_bundle"),
                clearance_bundle_sha256=_opt_str(args, "clearance_bundle_sha256"),
            )
        )
    if cmd == "shortlist":
        frozen_i32 = _opt_path(args, "shortlist_i32")
        pos_corpus = _opt_path(args, "corpus")
        pos_output = _opt_path(args, "output")
        if frozen_i32 is not None:
            if pos_corpus is not None and pos_output is not None:
                raise ValueError("cannot combine corpus ranking with --shortlist-i32")
            if pos_corpus is None:
                raise ValueError("shortlist with --shortlist-i32 requires EXPORT OUTPUT")
            corpus_arg: Path | None = None
            output_arg = pos_corpus
            raw_size = args["size"]
            size_arg: int | None = None if raw_size is None else _int(args, "size")
        else:
            if pos_corpus is None or pos_output is None:
                raise ValueError("shortlist requires EXPORT CORPUS OUTPUT (or --shortlist-i32)")
            corpus_arg = pos_corpus
            output_arg = pos_output
            raw_size = args["size"]
            size_arg = 65536 if raw_size is None else _int(args, "size")
        return _emit(
            build_shortlist(
                _path(args, "export"),
                corpus_arg,
                output_arg,
                size=size_arg,
                rows_only=not _bool(args, "no_rows_only"),
                derived=_bool(args, "derived"),
                min_labels=_opt_int(args, "min_labels"),
                slots=_opt_int(args, "slots"),
                shortlist_i32=frozen_i32,
                full=not _bool(args, "no_full"),
                target_path=_opt_path(args, "target"),
                quantizer_path=_opt_path(args, "quantizer"),
            )
        )
    if cmd == "shortlist-verify":
        return _emit(
            verify_shortlist_gguf(
                _path(args, "compact_gguf"),
                source_path=_opt_path(args, "source"),
                shortlist_i32=_opt_path(args, "shortlist_i32"),
                target_path=_opt_path(args, "target"),
                quantizer_path=_opt_path(args, "quantizer"),
                require_target_table=_bool(args, "require_target_table"),
            )
        )
    if cmd == "a8-export":
        return _emit(
            export_a8_gguf(
                _path(args, "source_gguf"),
                _path(args, "output_gguf"),
                expand_binary=_opt_path(args, "expand_binary"),
                overwrite=_bool(args, "overwrite"),
            )
        )
    if cmd == "a8-verify":
        return _emit(
            verify_a8_gguf(
                _path(args, "candidate_gguf"),
                source_gguf=_opt_path(args, "source"),
                expand_binary=_opt_path(args, "expand_binary"),
            )
        )
    if cmd == "eval-dev":
        cfg = TrainConfig.from_file(_path(args, "config"))
        return _emit(
            evaluate_dev_checkpoint(
                cfg,
                _path(args, "dev_corpus"),
                checkpoint=_opt_path(args, "checkpoint"),
                slots=_opt_int(args, "slots"),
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
                target_vocab_size=_opt_int(args, "target_vocab_size"),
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
        return _emit(
            write_bank(
                spec,
                output,
                clearance_bundle=_opt_path(args, "clearance_bundle"),
                clearance_bundle_sha256=_opt_str(args, "clearance_bundle_sha256"),
            )
        )
    if cmd == "capture":
        return _emit(capture(spec, output))
    if cmd == "replay-tokens":
        return _emit(
            replay_tokens(
                spec,
                output,
                clearance_bundle=_opt_path(args, "clearance_bundle"),
                clearance_bundle_sha256=_opt_str(args, "clearance_bundle_sha256"),
            )
        )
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
