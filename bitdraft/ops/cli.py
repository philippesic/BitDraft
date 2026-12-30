from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from bitdraft.io import Record, integer, read_json, record, sequence, string
from bitdraft.ops.backup import BackupStore
from bitdraft.ops.cloud import validate_cloud_spec_file
from bitdraft.ops.manifest import (
    OpsPlan,
    code_fingerprint,
    stage_workspace,
    verify_workspace,
)
from bitdraft.ops.runner import jobwatch_command, run_workspace, workspace_status


def _emit(payload: Record) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _opt_path(args: dict[str, object], key: str) -> Path | None:
    val = args.get(key)
    if val is None:
        return None
    if not isinstance(val, Path):
        raise ValueError(f"expected path for {key}")
    return val


def _path(args: dict[str, object], key: str) -> Path:
    val = _opt_path(args, key)
    if val is None:
        raise ValueError(f"missing required path: {key}")
    return val


def _opt_str(args: dict[str, object], key: str) -> str | None:
    val = args.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"expected string for {key}")
    return val


def _str(args: dict[str, object], key: str) -> str:
    val = _opt_str(args, key)
    if val is None:
        raise ValueError(f"missing required string: {key}")
    return val


def _bool(args: dict[str, object], key: str) -> bool:
    val = args.get(key, False)
    if type(val) is not bool:
        raise ValueError(f"expected bool for {key}")
    return val


def _parse_bindings(raw: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in raw:
        if "=" not in item:
            raise ValueError(f"expected NAME=PATH for --input, got {item!r}")
        name, path_s = item.split("=", 1)
        if not name or not path_s:
            raise ValueError(f"expected NAME=PATH for --input, got {item!r}")
        if name in out:
            raise ValueError(f"duplicate --input binding: {name!r}")
        out[name] = Path(path_s)
    return out


def _render_human_status(report: Record) -> str:
    lines: list[str] = []
    if "work" in report:
        work = record(report["work"])
        st = record(work["status"]) if work.get("status") is not None else {}
        prog = record(work["progress"])
        shard_part = (
            f" shards={prog['completed_shards']}"
            if prog.get("completed_shards") is not None
            else ""
        )
        lines.append(
            f"Work root: {work['work_root']} | run={st.get('run_id', '?')} "
            f"| state={st.get('state', 'unknown')} "
            f"| steps={prog['completed_steps']} updates={prog['train_updates']}{shard_part} "
            f"| latest_backup={st.get('latest_backup')}"
        )
        if st.get("error"):
            lines.append(f"  error: {st['error']}")
    if "backup" in report:
        bk = record(report["backup"])
        lines.append(
            f"Backup store: {bk['backup_root']} | status={bk['status']} "
            f"| current={bk.get('current')} | previous={bk.get('previous')}"
        )
        for name, error in record(bk.get("pointer_errors", {})).items():
            lines.append(f"  {name}: {error}")
        orphans = sequence(bk.get("orphaned_staging", []))
        if orphans:
            lines.append(f"  orphaned_staging: {', '.join(str(x) for x in orphans)}")
        for raw_g in sequence(bk.get("generations", [])):
            g = record(raw_g)
            tag = "OK" if g.get("verified") else f"CORRUPT ({g.get('error')})"
            lines.append(f"  - {g['gen_id']}: {tag}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bitdraft.ops")
    sub = parser.add_subparsers(dest="command", required=True)

    fp_p = sub.add_parser("fingerprint")
    fp_p.add_argument("--repo", type=Path, default=None)

    stage_p = sub.add_parser("stage")
    stage_p.add_argument("plan", type=Path)
    stage_p.add_argument("work_root", type=Path)
    stage_p.add_argument("--repo", type=Path, default=None)

    ver_p = sub.add_parser("verify")
    ver_p.add_argument("--work", type=Path, default=None)
    ver_p.add_argument("--backup", type=Path, default=None)
    ver_p.add_argument("--generation", type=str, default=None)
    ver_p.add_argument("--repo", type=Path, default=None)
    ver_p.add_argument("--allow-code-change", action="store_true")

    run_p = sub.add_parser("run")
    run_p.add_argument("work_root", type=Path)
    run_p.add_argument("--backup", type=Path, default=None)
    run_p.add_argument("--repo", type=Path, default=None)
    run_p.add_argument("--allow-code-change", action="store_true")

    bk_p = sub.add_parser("backup")
    bk_p.add_argument("work_root", type=Path)
    bk_p.add_argument("backup_root", type=Path)
    bk_p.add_argument("--reason", type=str, default="manual")
    bk_p.add_argument("--keep", type=int, default=None)

    res_p = sub.add_parser("restore")
    res_p.add_argument("backup_root", type=Path)
    res_p.add_argument("dest_work_root", type=Path)
    res_p.add_argument("--generation", type=str, default=None)
    res_p.add_argument("--input", dest="inputs", action="append", default=[])
    res_p.add_argument("--repo", type=Path, default=None)
    res_p.add_argument("--allow-code-change", action="store_true")

    st_p = sub.add_parser("status")
    st_p.add_argument("--work", type=Path, default=None)
    st_p.add_argument("--backup", type=Path, default=None)
    st_p.add_argument("--human", action="store_true")

    jw_p = sub.add_parser("jobwatch-cmd")
    jw_p.add_argument("work_root", type=Path)
    jw_p.add_argument("--backup", type=Path, default=None)
    jw_p.add_argument("--repo", type=Path, default=None)
    jw_p.add_argument("--jobwatch", type=str, default="$JW")
    jw_p.add_argument("--project", type=str, default="bitdraft")
    jw_p.add_argument("--group", type=str, default="gpu")
    jw_p.add_argument("--stall", type=str, default="30m")
    jw_p.add_argument("--deadline", type=str, default=None)
    jw_p.add_argument("--thread", type=str, default="$THREAD")

    vc_p = sub.add_parser("validate-cloud")
    vc_p.add_argument("spec", type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    args = cast(dict[str, object], vars(ns))
    cmd = _str(args, "command")

    if cmd == "fingerprint":
        return _emit(code_fingerprint(_opt_path(args, "repo")))
    if cmd == "stage":
        return _emit(
            stage_workspace(
                _path(args, "plan"),
                _path(args, "work_root"),
                repo_root=_opt_path(args, "repo"),
            )
        )
    if cmd == "verify":
        work = _opt_path(args, "work")
        backup = _opt_path(args, "backup")
        if work is None and backup is None:
            raise ValueError("verify requires at least one of --work or --backup")
        result: Record = {"status": "verified"}
        if work is not None:
            result["work"] = verify_workspace(
                work,
                repo_root=_opt_path(args, "repo"),
                check_code=True,
                allow_code_change=_bool(args, "allow_code_change"),
            )
        if backup is not None:
            exp_run = string(record(result["work"])["run_id"]) if "work" in result else None
            exp_plan = string(record(result["work"])["plan_sha256"]) if "work" in result else None
            result["backup"] = BackupStore(backup).verify(
                generation=_opt_str(args, "generation"),
                expected_run_id=exp_run,
                expected_plan_sha256=exp_plan,
            )
        return _emit(result)
    if cmd == "run":
        outcome = run_workspace(
            _path(args, "work_root"),
            backup_root=_opt_path(args, "backup"),
            repo_root=_opt_path(args, "repo"),
            allow_code_change=_bool(args, "allow_code_change"),
        )
        _emit(outcome)
        return integer(outcome.get("exit_code", 0))
    if cmd == "backup":
        work = _path(args, "work_root")
        plan = OpsPlan.from_file(work / "ops" / "plan.json", require_source=False)
        keep_raw = args.get("keep")
        keep = plan.backup.keep_generations if keep_raw is None else integer(keep_raw)
        return _emit(
            BackupStore(_path(args, "backup_root")).backup(
                work,
                selection=plan.backup.artifacts,
                reason=_str(args, "reason"),
                keep_generations=keep,
            )
        )
    if cmd == "restore":
        raw_inputs = cast(list[str], args.get("inputs", []))
        return _emit(
            BackupStore(_path(args, "backup_root")).restore(
                _path(args, "dest_work_root"),
                generation=_opt_str(args, "generation"),
                external_bindings=_parse_bindings(raw_inputs),
                repo_root=_opt_path(args, "repo"),
                allow_code_change=_bool(args, "allow_code_change"),
            )
        )
    if cmd == "status":
        work = _opt_path(args, "work")
        backup = _opt_path(args, "backup")
        if work is None and backup is None:
            raise ValueError("status requires at least one of --work or --backup")
        report = workspace_status(work_root=work, backup_root=backup)
        if _bool(args, "human"):
            print(_render_human_status(report))
        else:
            _emit(report)
        return int(backup is not None and record(report["backup"])["status"] != "ok")
    if cmd == "jobwatch-cmd":
        work = _path(args, "work_root")
        if not (work / "ops" / "stage-manifest.json").is_file():
            raise ValueError(f"work root is not staged: {work}")
        read_json(work / "ops" / "stage-manifest.json")
        return _emit(
            jobwatch_command(
                work,
                backup_root=_opt_path(args, "backup"),
                repo_root=_opt_path(args, "repo"),
                jobwatch_script=_str(args, "jobwatch"),
                project=_str(args, "project"),
                group=_str(args, "group"),
                stall=_str(args, "stall"),
                deadline=_opt_str(args, "deadline"),
                thread=_str(args, "thread"),
            )
        )
    if cmd == "validate-cloud":
        return _emit(validate_cloud_spec_file(_path(args, "spec")))
    raise ValueError(f"unknown command: {cmd}")
