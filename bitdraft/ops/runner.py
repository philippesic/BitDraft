from __future__ import annotations

import fcntl
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from bitdraft.clock import now, wait_or_stop
from bitdraft.config import project_root
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    integer,
    parse_json,
    read_json,
    rebase_ref,
    record,
    resolve_ref,
    sequence,
    sha256_file,
    string,
)
from bitdraft.ops.backup import (
    MANDATORY_OPS_INCLUDES,
    BackupStore,
    MissingCompletionReceipt,
    _matches_pattern,
    _MissingArtifact,
    collect_replay_local_refs,
    compute_progress,
    encode_progress,
    progress_tuple,
)
from bitdraft.ops.cloud import PreemptionWatcher
from bitdraft.ops.manifest import (
    CKPT_RE,
    DATAGEN_PROGRESS_COMMANDS,
    TRAIN_PATH_FIELDS,
    ArtifactSelection,
    ConcurrentWriteError,
    Deadline,
    OpsPlan,
    ShutdownDeadline,
    StepSpec,
    check_separate_roots,
    durable_write_bytes,
    durable_write_json,
    latest_checkpoint,
    resolve_within,
    safe_relpath,
    step_shard_progress,
    target_updates_from_config,
    utc_now,
    validate_sha256,
    verify_completion,
    verify_workspace,
)
from bitdraft.ops.remote import RemoteConflictError, RemoteSyncer

TRAIN_INTERRUPTED_EXIT = 75
DEFAULT_SHUTDOWN_BUDGET_SECONDS = 105.0
TEMPLATE_RE = re.compile(r"\{(work_root|step_out|input:[A-Za-z0-9._-]+|step:[A-Za-z0-9._-]+)\}")
LIVE_APPEND_ONLY_SUFFIXES: frozenset[str] = frozenset({".jsonl", ".log"})
LIVE_SHARD_EXTRA_EXCLUDES: tuple[str, ...] = ("**/*.f16", "**/*.f32", "**/*.bin", "**/raw/**")
REPLAY_PROGRESS_COMMANDS: frozenset[str] = frozenset({"replay-tokens", "replay-fuse", "capture"})


def _append_event(work_root: Path, run_id: str, started: float, event: Record) -> None:
    line: Record = {
        "ts_utc": utc_now(),
        "elapsed_s": round(now() - started, 3),
        "run_id": run_id,
        **event,
    }
    path = work_root / "ops" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as sink:
        sink.write(canonical_json(line))
        sink.flush()
        os.fsync(sink.fileno())


def _append_log(work_root: Path, message: str) -> None:
    path = work_root / "ops" / "ops.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as sink:
        sink.write(f"[{utc_now()}] {message}\n")
        sink.flush()
        os.fsync(sink.fileno())


def _write_status(
    work_root: Path,
    *,
    run_id: str,
    plan_sha: str,
    state: str,
    completed_steps: list[str],
    current_step: str | None,
    latest_backup: str | None,
    error: str | None = None,
) -> None:
    durable_write_json(
        work_root / "ops" / "status.json",
        {
            "schema": "bitdraft-ops-status-v1",
            "run_id": run_id,
            "plan_sha256": plan_sha,
            "state": state,
            "updated_utc": utc_now(),
            "completed_steps": completed_steps,
            "current_step": current_step,
            "latest_backup": latest_backup,
            "error": error,
        },
    )


def _resolve_template(
    token: str,
    *,
    work_root: Path,
    step_out: Path,
    staged_inputs: dict[str, Path],
    external_inputs: dict[str, Path],
    step_outputs: dict[str, Path],
) -> str:
    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key == "work_root":
            return str(work_root)
        if key == "step_out":
            return str(step_out)
        if key.startswith("input:"):
            name = key.split(":", 1)[1]
            if name in staged_inputs:
                return str(staged_inputs[name])
            if name in external_inputs:
                return str(external_inputs[name])
            raise ValueError(f"unknown input placeholder: {name}")
        if key.startswith("step:"):
            sid = key.split(":", 1)[1]
            if sid not in step_outputs:
                raise ValueError(f"unknown or future step placeholder: {sid}")
            return str(step_outputs[sid])
        raise ValueError(f"unsupported placeholder: {key}")

    return TEMPLATE_RE.sub(_replace, token)


def _wrap_argv_with_env(argv: list[str], env_overrides: dict[str, str]) -> list[str]:
    if not env_overrides:
        return argv
    env_bin = shutil.which("env") or "/usr/bin/env"
    pairs = [f"{key}={env_overrides[key]}" for key in sorted(env_overrides)]
    return [env_bin, *pairs, *argv]


def _step_env(plan: OpsPlan, step: StepSpec) -> dict[str, str]:
    merged: dict[str, str] = {}
    if plan.policy.threads is not None:
        t = str(plan.policy.threads)
        merged["OMP_NUM_THREADS"] = t
        merged["MKL_NUM_THREADS"] = t
        merged["OPENBLAS_NUM_THREADS"] = t
        merged["NUMEXPR_NUM_THREADS"] = t
    if step.env:
        merged.update(step.env)
    return merged


def _build_verified_pins(
    work_root: Path,
    manifest: Record,
    external_inputs: dict[str, Path],
) -> dict[Path, tuple[str, int]]:
    pins: dict[Path, tuple[str, int]] = {}
    external_pins = record(manifest.get("external_pins", {}))
    for name, target in external_inputs.items():
        if name in external_pins:
            pin = record(external_pins[name])
            pins[target.resolve()] = (
                validate_sha256(pin["sha256"]),
                integer(pin["bytes"]),
            )
    for raw in sequence(manifest.get("staged_inputs", [])):
        entry = record(raw)
        if entry.get("kind") == "tree":
            for fraw in sequence(entry.get("files", [])):
                fpin = record(fraw)
                resolved = resolve_within(work_root, string(fpin["path"]))
                pins[resolved] = (validate_sha256(fpin["sha256"]), integer(fpin["bytes"]))
        else:
            resolved = resolve_within(work_root, string(entry["dest"]))
            pins[resolved] = (validate_sha256(entry["sha256"]), integer(entry["bytes"]))
    return pins


def _resolve_ref_cached(
    raw: object,
    source_dir: Path,
    *,
    verified_pins: dict[Path, tuple[str, int]] | None = None,
) -> Path:
    resolved = resolve_ref(raw, source_dir, verify=False)
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError(f"missing referenced file: {resolved}")
    if verified_pins is not None and resolved in verified_pins:
        digest, expected_size = verified_pins[resolved]
        if resolved.stat().st_size == expected_size:
            if isinstance(raw, dict):
                ref = record(raw)
                if "bytes" in ref and integer(ref["bytes"]) != expected_size:
                    raise ValueError(f"size mismatch for {resolved}")
                if "sha256" in ref and string(ref["sha256"]) != digest:
                    raise ValueError(f"sha256 mismatch for {resolved}")
            return resolved
    return resolve_ref(raw, source_dir, verify=True)


def _pin_ref_for_config(
    target: Path,
    config_dir: Path,
    work_root: Path,
    *,
    verified_pins: dict[Path, tuple[str, int]] | None = None,
) -> Record:
    resolved = target.resolve()
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError(f"missing training config input: {resolved}")
    base = config_dir if resolved.is_relative_to(work_root) else None
    if verified_pins is not None and resolved in verified_pins:
        digest, expected_size = verified_pins[resolved]
        if resolved.stat().st_size == expected_size:
            display = str(resolved) if base is None else os.path.relpath(resolved, base.resolve())
            return {"path": display, "sha256": digest, "bytes": expected_size}
    ref = file_ref(resolved, base=base)
    if verified_pins is not None:
        verified_pins[resolved] = (string(ref["sha256"]), integer(ref["bytes"]))
    return ref


def _get_config_pin_ref(cfg: Record, key: str) -> Record | None:
    if key == "development.corpus":
        dev = cfg.get("development")
        if dev is None or not isinstance(dev, dict):
            return None
        val = record(dev).get("corpus")
        return record(val) if isinstance(val, dict) else None
    val = cfg.get(key)
    return record(val) if isinstance(val, dict) else None


def _rebase_train_config(
    raw_cfg: Record,
    *,
    source_dir: Path,
    dest_dir: Path,
    work_root: Path,
    config_pins: dict[str, str] | None,
    staged_inputs: dict[str, Path],
    external_inputs: dict[str, Path],
    step_outputs: dict[str, Path],
    step_out: Path,
    skip_fields: frozenset[str] = frozenset(),
    verified_pins: dict[Path, tuple[str, int]] | None = None,
) -> Record:
    rebased: Record = dict(raw_cfg)
    pinned_fields = config_pins or {}
    for field in TRAIN_PATH_FIELDS:
        if field in skip_fields:
            continue
        if field in pinned_fields:
            target = Path(
                _resolve_template(
                    pinned_fields[field],
                    work_root=work_root,
                    step_out=step_out,
                    staged_inputs=staged_inputs,
                    external_inputs=external_inputs,
                    step_outputs=step_outputs,
                )
            ).resolve()
            rebased[field] = _pin_ref_for_config(
                target, dest_dir, work_root, verified_pins=verified_pins
            )
        elif field in rebased and rebased[field] is not None:
            if field in {"clearance_bundle", "calibration_clearance_bundle"}:
                cb_raw = record(rebased[field])
                if "sha256" not in cb_raw:
                    raise ValueError(f"{field} must be a pinned file_ref with sha256")
            resolved = _resolve_ref_cached(rebased[field], source_dir, verified_pins=verified_pins)
            rebased[field] = _pin_ref_for_config(
                resolved, dest_dir, work_root, verified_pins=verified_pins
            )

    if "development.corpus" in pinned_fields:
        dev_cfg = (
            dict(record(rebased["development"])) if rebased.get("development") is not None else {}
        )
        target = Path(
            _resolve_template(
                pinned_fields["development.corpus"],
                work_root=work_root,
                step_out=step_out,
                staged_inputs=staged_inputs,
                external_inputs=external_inputs,
                step_outputs=step_outputs,
            )
        ).resolve()
        dev_cfg["corpus"] = _pin_ref_for_config(
            target, dest_dir, work_root, verified_pins=verified_pins
        )
        rebased["development"] = dev_cfg
    elif "development" in rebased and rebased["development"] is not None:
        dev_cfg = dict(record(rebased["development"]))
        if "dev_corpus" in pinned_fields:
            dev_cfg["corpus"] = rebased["dev_corpus"]
        elif "corpus" in dev_cfg and dev_cfg["corpus"] is not None:
            resolved = _resolve_ref_cached(
                dev_cfg["corpus"], source_dir, verified_pins=verified_pins
            )
            dev_cfg["corpus"] = _pin_ref_for_config(
                resolved, dest_dir, work_root, verified_pins=verified_pins
            )
        rebased["development"] = dev_cfg

    rebased.pop("output", None)
    return rebased


def _verify_rebound_pin_digests(
    step: StepSpec,
    base_cfg: Record,
    effective_base: Record,
) -> None:
    for field in step.config_pins or {}:
        old_ref = _get_config_pin_ref(base_cfg, field)
        new_ref = _get_config_pin_ref(effective_base, field)
        if old_ref is not None and new_ref is not None:
            old_sha = validate_sha256(old_ref["sha256"])
            new_sha = validate_sha256(new_ref["sha256"])
            if old_sha != new_sha:
                raise ValueError(f"pinned input {field!r} sha256 changed for step {step.id}")
        if field == "dev_corpus":
            old_dev = _get_config_pin_ref(base_cfg, "development.corpus")
            new_dev = _get_config_pin_ref(effective_base, "development.corpus")
            if old_dev is not None and new_dev is not None:
                if validate_sha256(old_dev["sha256"]) != validate_sha256(new_dev["sha256"]):
                    raise ValueError(
                        f"pinned input 'development.corpus' sha256 changed for step {step.id}"
                    )


def _rebuild_completed_train_effective_config(
    work_root: Path,
    step: StepSpec,
    step_out: Path,
    step_state: Record,
    *,
    staged_inputs: dict[str, Path],
    external_inputs: dict[str, Path],
    step_outputs: dict[str, Path],
    verified_pins: dict[Path, tuple[str, int]] | None = None,
) -> Path:
    assert step.config is not None
    step_ops_dir = work_root / "ops" / "steps" / step.id
    step_ops_dir.mkdir(parents=True, exist_ok=True)
    base_cfg_path = step_ops_dir / "base-config.json"

    if base_cfg_path.is_file():
        expected_base_sha = step_state.get("base_config_sha256")
        if expected_base_sha is not None and sha256_file(base_cfg_path) != validate_sha256(
            expected_base_sha
        ):
            raise ValueError(f"base training config drifted for step {step.id}")
        base_cfg = read_json(base_cfg_path)
        source_dir = step_ops_dir
    else:
        src_cfg_path = resolve_within(work_root, step.config)
        base_cfg = read_json(src_cfg_path)
        source_dir = src_cfg_path.parent

    ckpt_found = latest_checkpoint(step_out)
    skip_parent = (
        ckpt_found is not None
        and base_cfg.get("parent") is not None
        and "parent" not in (step.config_pins or {})
    )
    effective_base = _rebase_train_config(
        base_cfg,
        source_dir=source_dir,
        dest_dir=step_ops_dir,
        work_root=work_root,
        config_pins=step.config_pins,
        staged_inputs=staged_inputs,
        external_inputs=external_inputs,
        step_outputs=step_outputs,
        step_out=step_out,
        skip_fields=frozenset({"parent"}) if skip_parent else frozenset(),
        verified_pins=verified_pins,
    )
    if base_cfg_path.is_file():
        _verify_rebound_pin_digests(step, base_cfg, effective_base)

    run_cfg_path = step_ops_dir / "effective-config.json"
    if skip_parent and ckpt_found is not None:
        _, ckpt_path = ckpt_found
        rebuilt = effective_base | {
            "mode": "resume",
            "parent": _pin_ref_for_config(
                ckpt_path, step_ops_dir, work_root, verified_pins=verified_pins
            ),
        }
    else:
        rebuilt = effective_base
    durable_write_json(run_cfg_path, rebuilt)
    return run_cfg_path


def _prepare_train_config(
    work_root: Path,
    step: StepSpec,
    step_out: Path,
    step_state: Record,
    *,
    staged_inputs: dict[str, Path],
    external_inputs: dict[str, Path],
    step_outputs: dict[str, Path],
    verified_pins: dict[Path, tuple[str, int]] | None = None,
) -> tuple[Path, int, int]:
    assert step.config is not None
    step_ops_dir = work_root / "ops" / "steps" / step.id
    step_ops_dir.mkdir(parents=True, exist_ok=True)
    base_cfg_path = step_ops_dir / "base-config.json"

    ckpt_found = latest_checkpoint(step_out)
    recorded_ckpt = step_state.get("latest_checkpoint")
    if recorded_ckpt is not None:
        crec = record(recorded_ckpt)
        rec_path = resolve_within(work_root, string(crec["path"]))
        if rec_path.is_file():
            if rec_path.stat().st_size != integer(crec["bytes"]) or sha256_file(
                rec_path
            ) != validate_sha256(crec["sha256"]):
                raise ValueError(
                    f"recorded checkpoint corrupted for step {step.id}: {crec['path']}"
                )
        else:
            rec_match = CKPT_RE.fullmatch(rec_path.name)
            rec_step = int(rec_match.group(1)) if rec_match else -1
            if ckpt_found is None or ckpt_found[0] <= rec_step:
                raise ValueError(f"recorded checkpoint missing for step {step.id}: {crec['path']}")

    skip_parent = False
    if base_cfg_path.is_file():
        expected_base_sha = step_state.get("base_config_sha256")
        if expected_base_sha is not None and sha256_file(base_cfg_path) != validate_sha256(
            expected_base_sha
        ):
            raise ValueError(f"base training config drifted for step {step.id}")
        base_cfg = read_json(base_cfg_path)
        skip_parent = (
            ckpt_found is not None
            and base_cfg.get("parent") is not None
            and "parent" not in (step.config_pins or {})
        )
        effective_base = _rebase_train_config(
            base_cfg,
            source_dir=step_ops_dir,
            dest_dir=step_ops_dir,
            work_root=work_root,
            config_pins=step.config_pins,
            staged_inputs=staged_inputs,
            external_inputs=external_inputs,
            step_outputs=step_outputs,
            step_out=step_out,
            skip_fields=frozenset({"parent"}) if skip_parent else frozenset(),
            verified_pins=verified_pins,
        )
        _verify_rebound_pin_digests(step, base_cfg, effective_base)
    else:
        src_cfg_path = resolve_within(work_root, step.config)
        raw_cfg = read_json(src_cfg_path)
        effective_base = _rebase_train_config(
            raw_cfg,
            source_dir=src_cfg_path.parent,
            dest_dir=step_ops_dir,
            work_root=work_root,
            config_pins=step.config_pins,
            staged_inputs=staged_inputs,
            external_inputs=external_inputs,
            step_outputs=step_outputs,
            step_out=step_out,
            verified_pins=verified_pins,
        )
        durable_write_json(base_cfg_path, effective_base)
        step_state["base_config_sha256"] = sha256_file(base_cfg_path)

    target_updates = target_updates_from_config(effective_base)
    run_cfg_path = step_ops_dir / "effective-config.json"
    if ckpt_found is not None:
        step_num, ckpt_path = ckpt_found
        if ckpt_path.stat().st_size == 0:
            raise ValueError(f"empty checkpoint refused for step {step.id}: {ckpt_path.name}")
        if step_num > target_updates:
            raise ValueError(
                f"checkpoint {ckpt_path.name} exceeds target updates {target_updates} "
                f"without completed receipt for step {step.id}; inspect before continuing"
            )
        resume_cfg = effective_base | {
            "mode": "resume",
            "parent": _pin_ref_for_config(
                ckpt_path, step_ops_dir, work_root, verified_pins=verified_pins
            ),
        }
        durable_write_json(run_cfg_path, resume_cfg if skip_parent else effective_base)
        resume_path = step_ops_dir / f"resume-from-{step_num:07d}.json"
        durable_write_json(resume_path, resume_cfg)
        return resume_path, target_updates, step_num

    durable_write_json(run_cfg_path, effective_base)
    return run_cfg_path, target_updates, 0


def _validate_train_result_receipt(
    work_root: Path,
    step: StepSpec,
    step_out: Path,
    *,
    expected_outcome: Literal["budget-reached", "signal-stop"],
    target_updates: int,
) -> tuple[Record, int, Path, Record | None]:
    res_path = step_out / "result.json"
    if res_path.is_symlink() or not res_path.is_file():
        raise ValueError(f"train step {step.id} did not write result.json for {expected_outcome}")
    res = read_json(res_path)
    outcome = res.get("outcome")
    if outcome != expected_outcome:
        if expected_outcome == "budget-reached":
            raise ValueError(
                f"train step {step.id} stopped unexpectedly: "
                f"outcome={outcome!r} updates={res.get('updates')}"
            )
        raise ValueError(
            f"train step {step.id} unexpected result outcome: {outcome!r} != {expected_outcome!r}"
        )
    if "updates" not in res:
        raise ValueError(f"train step {step.id} {expected_outcome} result missing updates")
    updates = integer(res["updates"])
    if expected_outcome == "budget-reached":
        if updates != target_updates:
            raise ValueError(
                f"train step {step.id} stopped unexpectedly: "
                f"updates={updates} != target={target_updates}"
            )
    elif updates < 0 or updates > target_updates:
        raise ValueError(
            f"train step {step.id} signal-stop updates ({updates}) out of range "
            f"[0, {target_updates}]"
        )
    if "checkpoint" not in res or res["checkpoint"] is None:
        raise ValueError(f"train step {step.id} {expected_outcome} result missing checkpoint")
    ckpt_rel = safe_relpath(string(res["checkpoint"]))
    ckpt_path = resolve_within(step_out, ckpt_rel)
    ckpt_dir = (step_out / "checkpoints").resolve()
    match = CKPT_RE.fullmatch(ckpt_path.name)
    if ckpt_path.parent.resolve() != ckpt_dir or match is None:
        raise ValueError(
            f"train step {step.id} invalid checkpoint filename pattern: {ckpt_rel.as_posix()}"
        )
    if ckpt_path.is_symlink() or not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise ValueError(f"train step {step.id} missing or empty checkpoint: {ckpt_rel.as_posix()}")
    ckpt_step = int(match.group(1))
    if ckpt_step != updates:
        raise ValueError(
            f"train step {step.id} result updates ({updates}) disagrees with checkpoint step "
            f"({ckpt_step}) in {ckpt_path.name}"
        )
    export_ref: Record | None = None
    if expected_outcome == "budget-reached":
        if "export" not in res or res["export"] is None:
            raise ValueError(f"train step {step.id} completed result missing export")
        raw_export = res["export"]
        if not isinstance(raw_export, dict):
            raise ValueError(
                f"train step {step.id} completed export must be a pinned file_ref with sha256 and bytes"
            )
        exp_rec = record(raw_export)
        if "path" not in exp_rec or "sha256" not in exp_rec or "bytes" not in exp_rec:
            raise ValueError(
                f"train step {step.id} completed export requires path, sha256, and bytes"
            )
        validate_sha256(exp_rec["sha256"], f"train step {step.id} export sha256")
        exp_bytes = integer(exp_rec["bytes"])
        if exp_bytes < 4:
            raise ValueError(f"train step {step.id} completed export too small: {exp_bytes} bytes")
        raw_exp_path = Path(string(exp_rec["path"]))
        cand_exp_path = raw_exp_path if raw_exp_path.is_absolute() else step_out / raw_exp_path
        if cand_exp_path.is_symlink():
            raise ValueError(f"train step {step.id} export symlink refused: {cand_exp_path}")
        export_path = resolve_ref(exp_rec, step_out, verify=True)
        if export_path.is_symlink() or not export_path.is_file() or export_path.stat().st_size < 4:
            raise ValueError(f"train step {step.id} missing or empty export: {export_path}")
        if not export_path.is_relative_to(work_root.resolve()):
            raise ValueError(f"train step {step.id} export escapes work_root: {export_path}")
        if export_path.resolve() == ckpt_path.resolve():
            raise ValueError(
                f"train step {step.id} export must be distinct from checkpoint: {export_path}"
            )
        if export_path.suffix != ".gguf":
            raise ValueError(
                f"train step {step.id} export must have .gguf suffix: {export_path.name}"
            )
        with export_path.open("rb") as reader:
            magic = reader.read(4)
        if magic != b"GGUF":
            raise ValueError(
                f"train step {step.id} export has invalid GGUF magic header: {export_path.name}"
            )
        export_ref = rebase_ref(exp_rec, work_root, source=step_out)
    elif "export" in res:
        raise ValueError(f"train step {step.id} signal-stop result must not include export")
    return res, updates, ckpt_path, export_ref


def _verify_completed_step(work_root: Path, step: StepSpec, step_state: Record) -> bool:
    if step_state.get("status") != "completed":
        return False
    outputs = sequence(step_state.get("outputs", []))
    verify_completion(work_root, step, step_state)
    for raw in outputs:
        orec = record(raw)
        rel = safe_relpath(string(orec["path"]))
        target = resolve_within(work_root, rel)
        if not target.is_file():
            raise ValueError(f"missing completed output for step {step.id}: {rel}")
        if target.stat().st_size != integer(orec["bytes"]) or sha256_file(
            target
        ) != validate_sha256(orec["sha256"]):
            raise ValueError(f"corrupted completed output for step {step.id}: {rel}")
    if step.kind == "train":
        assert step.config is not None
        step_out = resolve_within(work_root, step.output)
        base_cfg_path = work_root / "ops" / "steps" / step.id / "base-config.json"
        cfg_for_target = (
            base_cfg_path if base_cfg_path.is_file() else resolve_within(work_root, step.config)
        )
        target_updates = target_updates_from_config(read_json(cfg_for_target))
        _validate_train_result_receipt(
            work_root,
            step,
            step_out,
            expected_outcome="budget-reached",
            target_updates=target_updates,
        )
    return True


def _record_output_pin(work_root: Path, path: Path) -> Record:
    resolved = path.resolve()
    if resolved.is_symlink() or not resolved.is_file() or not resolved.is_relative_to(work_root):
        raise ValueError(f"expected regular output inside work_root: {resolved}")
    rel = safe_relpath(resolved.relative_to(work_root).as_posix()).as_posix()
    return {"path": rel, "sha256": sha256_file(resolved), "bytes": resolved.stat().st_size}


def _collect_train_outputs(
    work_root: Path,
    step: StepSpec,
    step_out: Path,
    *,
    target_updates: int,
) -> tuple[list[Record], int, Path, Record]:
    res, updates, ckpt_path, export_ref = _validate_train_result_receipt(
        work_root,
        step,
        step_out,
        expected_outcome="budget-reached",
        target_updates=target_updates,
    )
    assert export_ref is not None
    res_path = step_out / "result.json"
    export_path = resolve_ref(res["export"], step_out, verify=True)
    pins = [
        _record_output_pin(work_root, res_path),
        _record_output_pin(work_root, ckpt_path),
        _record_output_pin(work_root, export_path),
    ]
    seen = {string(p["path"]) for p in pins}
    for extra in step.expected_outputs:
        target = resolve_within(work_root, extra)
        if not target.is_file() or target.stat().st_size == 0:
            raise ValueError(f"missing or empty expected output for step {step.id}: {extra}")
        pin = _record_output_pin(work_root, target)
        if string(pin["path"]) not in seen:
            pins.append(pin)
            seen.add(string(pin["path"]))
    return pins, updates, ckpt_path, export_ref


def _is_deferrable_optional_concurrent_write(
    exc: BaseException,
    work_root: Path,
    selection: ArtifactSelection,
) -> bool:
    if not isinstance(exc, ConcurrentWriteError):
        return False
    try:
        rel_str = exc.path.resolve().relative_to(work_root.resolve()).as_posix()
        rel = safe_relpath(rel_str)
    except ValueError:
        return False
    if any(_matches_pattern(rel, req) for req in selection.required):
        return False
    if any(_matches_pattern(rel, pat) for pat in MANDATORY_OPS_INCLUDES):
        return False
    if rel.suffix.lower() == ".pt":
        return False
    return rel.suffix.lower() in LIVE_APPEND_ONLY_SUFFIXES


def _write_bank_live_selection(base: ArtifactSelection) -> ArtifactSelection:
    extra = tuple(
        pat
        for pat in LIVE_SHARD_EXTRA_EXCLUDES
        if pat not in base.exclude
        and not any(
            req.endswith(pat.removeprefix("**")) or pat.rstrip("/*") in req for req in base.required
        )
    )
    if not extra:
        return base
    return replace(base, exclude=base.exclude + extra)


def _replay_live_selection(
    work_root: Path,
    step: StepSpec,
    step_out: Path,
    base: ArtifactSelection,
) -> tuple[ArtifactSelection, int, dict[str, bytes], dict[str, frozenset[str]]] | None:
    prog_path = step_out / "progress.json"
    if prog_path.is_symlink() or not prog_path.is_file():
        return None
    try:
        prog_bytes = prog_path.read_bytes()
        raw = record(parse_json(prog_bytes.decode("utf-8")))
        rows = sequence(raw["records"]) if "records" in raw else sequence(raw.get("rows", []))
    except (OSError, ValueError):
        return None
    if not rows:
        return None

    root_resolved = work_root.resolve()
    prog_rel = safe_relpath(prog_path.resolve().relative_to(root_resolved).as_posix()).as_posix()
    required_local_paths: list[str] = [prog_rel]
    seen_paths: set[str] = {prog_rel}

    def _add_local(path: Path) -> None:
        rel = safe_relpath(path.resolve().relative_to(root_resolved).as_posix()).as_posix()
        if rel not in seen_paths:
            seen_paths.add(rel)
            required_local_paths.append(rel)

    spec_path = step_out / "specification.json"
    if spec_path.is_symlink() or not spec_path.is_file():
        return None
    try:
        if spec_path.stat().st_size == 0:
            return None
        record(parse_json(spec_path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    _add_local(spec_path)

    if step.command == "replay-fuse":
        fusion_spec_path = step_out / "fusion-specification.json"
        if fusion_spec_path.is_symlink() or not fusion_spec_path.is_file():
            return None
        try:
            if fusion_spec_path.stat().st_size == 0:
                return None
            record(parse_json(fusion_spec_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None
        _add_local(fusion_spec_path)

    try:
        referenced = collect_replay_local_refs(work_root, step_out, rows, include_siblings=True)
    except (OSError, ValueError):
        return None
    for rel_s in referenced:
        if rel_s not in seen_paths:
            seen_paths.add(rel_s)
            required_local_paths.append(rel_s)

    step_prefix = safe_relpath(step.output).as_posix()
    kept_includes: list[str] = [
        pat for pat in base.include if pat != step_prefix and not pat.startswith(step_prefix + "/")
    ]
    for rel_s in required_local_paths:
        if rel_s not in kept_includes:
            kept_includes.append(rel_s)

    outside_required_posix = [
        PurePosixPath(p)
        for p in required_local_paths
        if p != step_prefix and not p.startswith(step_prefix + "/")
    ]
    filtered_excludes = tuple(
        pat
        for pat in base.exclude
        if not any(_matches_pattern(rel, pat) for rel in outside_required_posix)
    )
    merged_required = list(base.required)
    for rel_s in required_local_paths:
        if rel_s not in merged_required:
            merged_required.append(rel_s)

    # Restrict the entire active replay subtree so ancestor globs (e.g. jobs/**) cannot pull in
    # uncommitted/in-flight files under step.output even if created concurrently before walk.
    restricted_subtrees = {step_prefix: frozenset(required_local_paths)}

    return (
        replace(
            base,
            include=tuple(kept_includes),
            exclude=filtered_excludes,
            required=tuple(merged_required),
        ),
        len(rows),
        {prog_rel: prog_bytes},
        restricted_subtrees,
    )


def _interrupted_replay_backup_args(
    work_root: Path,
    step: StepSpec,
    step_out: Path,
    base: ArtifactSelection,
) -> tuple[ArtifactSelection, dict[str, bytes], dict[str, frozenset[str]]]:
    replay_sel = _replay_live_selection(work_root, step, step_out, base)
    if replay_sel is None:
        raise ValueError(
            f"cannot create interrupted backup for replay step {step.id}: "
            f"committed progress cannot be established under {step.output}"
        )
    selection, _backed_count, frozen_snap, restricted_subtrees = replay_sel
    return selection, frozen_snap, restricted_subtrees


def _step_needs_local_backup(
    store: BackupStore,
    step: StepSpec,
    step_state: Record,
    *,
    run_id: str,
    plan_sha: str,
) -> bool:
    store_cur = store.verify_if_committed(expected_run_id=run_id, expected_plan_sha256=plan_sha)
    if store_cur is None:
        return True
    gen_id = string(store_cur["gen_id"])
    backed_state_path = store.generations_dir / gen_id / "files" / "ops" / "state.json"
    if not backed_state_path.is_file():
        return True
    backed_steps = record(read_json(backed_state_path).get("steps", {}))
    backed_step = record(backed_steps.get(step.id, {}))
    if backed_step.get("status") != "completed":
        return True
    backed = {
        string(record(item)["path"]): (
            string(record(item)["sha256"]),
            integer(record(item)["bytes"]),
        )
        for item in sequence(store_cur["files"])
    }
    for pin_raw in sequence(step_state.get("outputs", [])):
        pin = record(pin_raw)
        rel = string(pin["path"])
        expected = (string(pin["sha256"]), integer(pin["bytes"]))
        if backed.get(rel) != expected:
            return True
    return False


def _store_needs_final_sync(
    store: BackupStore,
    work_root: Path,
    plan: OpsPlan,
    state: Record,
    *,
    plan_sha: str,
) -> bool:
    store_cur = store.verify_if_committed(
        expected_run_id=plan.run_id, expected_plan_sha256=plan_sha
    )
    if store_cur is None:
        return True
    if progress_tuple(store_cur["progress"]) < compute_progress(work_root, plan):
        return True
    backed = {
        string(record(item)["path"]): (
            string(record(item)["sha256"]),
            integer(record(item)["bytes"]),
        )
        for item in sequence(store_cur["files"])
    }
    steps_state = record(state["steps"])
    for step in plan.steps:
        st = record(steps_state.get(step.id, {}))
        if st.get("status") != "completed":
            continue
        for pin_raw in sequence(st.get("outputs", [])):
            pin = record(pin_raw)
            rel = string(pin["path"])
            expected = (string(pin["sha256"]), integer(pin["bytes"]))
            if backed.get(rel) != expected:
                return True
    return False


def _ensure_remote_published_or_identical(
    remote_syncer: RemoteSyncer,
    remote_receipt: Record,
    local_gen: str,
    *,
    deadline: Deadline = None,
) -> None:
    status = string(remote_receipt["status"])
    if status in {"synced", "already_synced"}:
        return
    if status != "stale_skipped":
        raise RemoteConflictError(
            f"unexpected remote sync status {status!r} for local generation {local_gen}"
        )
    local_manifest_sha = remote_receipt.get("local_generation_sha256")
    local_content_sha = remote_receipt.get("local_content_sha256")
    remote_manifest_sha = remote_receipt.get("remote_generation_sha256")
    remote_content_sha = remote_receipt.get("remote_content_sha256")
    remote_gen = remote_receipt.get("remote_current")
    if (
        local_manifest_sha is not None
        and remote_manifest_sha == local_manifest_sha
        and local_content_sha is not None
        and remote_content_sha == local_content_sha
    ):
        remote_syncer.verify_remote(
            expected_gen_id=None if remote_gen is None else string(remote_gen),
            expected_generation_sha256=string(local_manifest_sha),
            expected_content_sha256=string(local_content_sha),
            deadline=deadline,
        )
        return
    raise RemoteConflictError(
        f"remote backup conflict: local generation {local_gen} (seq={remote_receipt.get('seq')}) "
        f"was skipped because remote holds divergent generation {remote_gen!r} "
        f"(remote_seq={remote_receipt.get('remote_seq')}); refusing to advance"
    )


def _reconcile_remote_backup(
    remote_syncer: RemoteSyncer,
    work_root: Path,
    plan: OpsPlan,
    *,
    started: float,
    step_id: str | None,
    deadline: Deadline = None,
) -> str | None:
    lag = remote_syncer.remote_lag(deadline=deadline)
    local_cur_raw = lag.get("local_current")
    if local_cur_raw is None:
        return None
    local_gen = string(local_cur_raw)
    if bool(lag["synced"]):
        local_manifest_sha = lag.get("local_generation_sha256")
        local_content_sha = lag.get("local_content_sha256")
        remote_manifest_sha = lag.get("remote_generation_sha256")
        remote_content_sha = lag.get("remote_content_sha256")
        if (
            local_manifest_sha is None
            or local_content_sha is None
            or remote_manifest_sha != local_manifest_sha
            or remote_content_sha != local_content_sha
        ):
            raise RemoteConflictError(
                f"remote generation {local_gen} has divergent digest: "
                f"remote=({remote_manifest_sha}, {remote_content_sha}) != "
                f"local=({local_manifest_sha}, {local_content_sha})"
            )
        return local_gen
    remote_receipt = remote_syncer.sync_generation(local_gen, deadline=deadline)
    _append_event(
        work_root,
        plan.run_id,
        started,
        {"step": step_id, "event": "remote_sync", "receipt": remote_receipt},
    )
    _append_log(
        work_root,
        f"REMOTE_SYNC status={remote_receipt['status']} gen={local_gen} "
        f"uploaded={remote_receipt.get('uploaded_files', 0)}",
    )
    _ensure_remote_published_or_identical(
        remote_syncer, remote_receipt, local_gen, deadline=deadline
    )
    return local_gen


def _maybe_backup(
    store: BackupStore | None,
    work_root: Path,
    plan: OpsPlan,
    *,
    reason: str,
    started: float,
    step_id: str | None,
    live_retry: int = 0,
    selection: ArtifactSelection | None = None,
    frozen_files: dict[str, bytes] | None = None,
    restricted_subtrees: dict[str, frozenset[str]] | None = None,
    remote_syncer: RemoteSyncer | None = None,
    deadline: Deadline = None,
    fault_hook: Callable[[str, Path], None] | None = None,
) -> str | None:
    if store is None:
        return None
    receipt = store.backup(
        work_root,
        selection=selection or plan.backup.artifacts,
        reason=reason,
        keep_generations=plan.backup.keep_generations,
        live_retry=live_retry,
        deadline=deadline,
        frozen_files=frozen_files,
        restricted_subtrees=restricted_subtrees,
        _fault_hook=fault_hook,
    )
    gen_id = string(receipt["gen_id"])
    _append_event(
        work_root,
        plan.run_id,
        started,
        {"step": step_id, "event": "backup", "receipt": receipt},
    )
    _append_log(
        work_root,
        f"BACKUP_OK status={receipt['status']} gen={gen_id} seq={receipt['seq']} "
        f"files={receipt['files']} bytes={receipt['bytes']} reason={reason}",
    )
    if remote_syncer is not None:
        remote_receipt = remote_syncer.sync_generation(gen_id, deadline=deadline)
        _append_event(
            work_root,
            plan.run_id,
            started,
            {"step": step_id, "event": "remote_sync", "receipt": remote_receipt},
        )
        _append_log(
            work_root,
            f"REMOTE_SYNC status={remote_receipt['status']} gen={gen_id} "
            f"uploaded={remote_receipt.get('uploaded_files', 0)}",
        )
        _ensure_remote_published_or_identical(
            remote_syncer, remote_receipt, gen_id, deadline=deadline
        )
    return gen_id


def run_workspace(
    work_root: Path,
    *,
    backup_root: Path | None = None,
    repo_root: Path | None = None,
    allow_code_change: bool = False,
    python_executable: str | None = None,
    preemption_watcher: PreemptionWatcher | None = None,
    remote_syncer: RemoteSyncer | None = None,
    shutdown_budget_seconds: float | None = None,
    _on_checkpoint_hook: Callable[[str, int, Path], None] | None = None,
    _on_shard_hook: Callable[[str, int], None] | None = None,
    _on_step_complete_hook: Callable[[str], None] | None = None,
) -> Record:
    root = work_root.resolve()
    repo = project_root(repo_root).resolve()
    started = now()

    ops_dir = root / "ops"
    if ops_dir.is_symlink() or not ops_dir.is_dir():
        raise ValueError(f"missing required ops directory: {ops_dir}")

    with (ops_dir / ".run.lock").open("ab") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another ops run already holds lock on {root}") from exc

        verified_ws = verify_workspace(
            root, repo_root=repo, check_code=True, allow_code_change=allow_code_change
        )
        plan = OpsPlan.from_file(ops_dir / "plan.json", require_source=False)
        manifest = read_json(ops_dir / "stage-manifest.json")
        plan_sha = string(manifest["plan_sha256"])

        effective_shutdown_budget = (
            shutdown_budget_seconds
            if shutdown_budget_seconds is not None
            else plan.policy.shutdown_budget_seconds
            if plan.policy.shutdown_budget_seconds is not None
            else max(plan.policy.grace_seconds, DEFAULT_SHUTDOWN_BUDGET_SECONDS)
        )
        if effective_shutdown_budget <= 0:
            raise ValueError("shutdown_budget_seconds must be positive")

        store: BackupStore | None = None
        latest_backup: str | None = None
        if backup_root is not None:
            check_separate_roots(root, backup_root)
            store = BackupStore(backup_root)
            verified_cur = store.verify_if_committed(
                expected_run_id=plan.run_id, expected_plan_sha256=plan_sha
            )
            if verified_cur is not None:
                cur_prog = progress_tuple(verified_cur["progress"])
                work_prog = compute_progress(root, plan)
                if work_prog < cur_prog:
                    raise ValueError(
                        f"work root progress {work_prog} is behind backup store {cur_prog}; "
                        "restore from backup instead of running a stale root"
                    )
                latest_backup = string(verified_cur["gen_id"])

        staged_inputs: dict[str, Path] = {}
        for item in sequence(manifest["staged_inputs"]):
            rec = record(item)
            staged_inputs[string(rec["name"])] = resolve_within(root, string(rec["dest"]))
        external_inputs = {
            name: Path(string(path_s))
            for name, path_s in record(verified_ws["external_paths"]).items()
        }
        verified_pins = _build_verified_pins(root, manifest, external_inputs)

        py = python_executable or sys.executable
        state_path = ops_dir / "state.json"
        state = read_json(state_path)
        steps_state = record(state["steps"])

        stop_event = threading.Event()
        stop_signal: list[int] = []
        preemption_reason: list[str] = []
        shutdown_deadline = ShutdownDeadline()
        proc_lock = threading.Lock()
        active_proc: list[subprocess.Popen[bytes] | None] = [None]
        forwarded_flag: list[bool] = [False]

        def _ensure_shutdown_deadline() -> float:
            existing = shutdown_deadline.get()
            if existing is not None:
                return existing
            return shutdown_deadline.tighten(now() + effective_shutdown_budget)

        def _forward_term_immediately(*, use_lock: bool) -> None:
            if use_lock:
                with proc_lock:
                    proc = active_proc[0]
                    if proc is not None and proc.poll() is None and not forwarded_flag[0]:
                        forwarded_flag[0] = True
                        try:
                            proc.send_signal(signal.SIGTERM)
                        except OSError:
                            pass
            else:
                proc = active_proc[0]
                if proc is not None and proc.poll() is None and not forwarded_flag[0]:
                    forwarded_flag[0] = True
                    try:
                        proc.send_signal(signal.SIGTERM)
                    except OSError:
                        pass

        def _handle_sig(signum: int, _frame: object) -> None:
            _ensure_shutdown_deadline()
            if not stop_signal:
                stop_signal.append(signum)
            stop_event.set()
            _forward_term_immediately(use_lock=False)

        def _handle_preemption(reason: str) -> None:
            _ensure_shutdown_deadline()
            if not preemption_reason:
                preemption_reason.append(reason)
            if not stop_signal:
                stop_signal.append(int(signal.SIGTERM))
            stop_event.set()
            # Forward termination to the child immediately even if the main loop is in a backup.
            _forward_term_immediately(use_lock=True)

        prev_term = signal.signal(signal.SIGTERM, _handle_sig)
        prev_int = signal.signal(signal.SIGINT, _handle_sig)
        if preemption_watcher is not None:
            preemption_watcher.start(_handle_preemption)

        completed_list = [
            step.id
            for step in plan.steps
            if step.id in steps_state and record(steps_state[step.id]).get("status") == "completed"
        ]
        step_outputs: dict[str, Path] = {}
        current_step_id: str | None = None
        try:
            _append_event(
                root,
                plan.run_id,
                started,
                {"step": None, "event": "run_start", "steps": len(plan.steps)},
            )
            _append_log(
                root,
                f"START run={plan.run_id} steps={len(plan.steps)} "
                f"code={string(record(manifest['code_fingerprint'])['source_sha256'])[:12]}",
            )
            _write_status(
                root,
                run_id=plan.run_id,
                plan_sha=plan_sha,
                state="running",
                completed_steps=completed_list,
                current_step=None,
                latest_backup=latest_backup,
            )

            for step in plan.steps:
                current_step_id = step.id
                step_out = resolve_within(root, step.output)
                step_state = record(steps_state.get(step.id, {}))

                if _verify_completed_step(root, step, step_state):
                    if step.kind == "train":
                        _rebuild_completed_train_effective_config(
                            root,
                            step,
                            step_out,
                            step_state,
                            staged_inputs=staged_inputs,
                            external_inputs=external_inputs,
                            step_outputs=step_outputs,
                            verified_pins=verified_pins,
                        )
                    step_outputs[step.id] = step_out
                    if step.backup_after and store is not None:
                        if _step_needs_local_backup(
                            store,
                            step,
                            step_state,
                            run_id=plan.run_id,
                            plan_sha=plan_sha,
                        ):
                            latest_backup = _maybe_backup(
                                store,
                                root,
                                plan,
                                reason=f"reconcile-step-complete:{step.id}",
                                started=started,
                                step_id=step.id,
                                remote_syncer=remote_syncer,
                                deadline=shutdown_deadline,
                            )
                        elif remote_syncer is not None:
                            synced_gen = _reconcile_remote_backup(
                                remote_syncer,
                                root,
                                plan,
                                started=started,
                                step_id=step.id,
                                deadline=shutdown_deadline,
                            )
                            if synced_gen is not None:
                                latest_backup = synced_gen
                    _append_event(
                        root,
                        plan.run_id,
                        started,
                        {"step": step.id, "event": "step_skipped"},
                    )
                    _append_log(root, f"STEP_DONE step={step.id} status=skipped elapsed_s=0.0")
                    continue

                if stop_signal:
                    sig_val = stop_signal[0]
                    _ensure_shutdown_deadline()
                    if store is not None:
                        if (
                            step.kind == "bitdraft"
                            and step.command in REPLAY_PROGRESS_COMMANDS
                            and step_out.exists()
                            and any(step_out.iterdir())
                        ):
                            (
                                interrupt_selection,
                                interrupt_frozen,
                                interrupt_restricted,
                            ) = _interrupted_replay_backup_args(
                                root, step, step_out, plan.backup.artifacts
                            )
                            latest_backup = _maybe_backup(
                                store,
                                root,
                                plan,
                                reason=f"interrupted:before-{step.id}:sig-{sig_val}",
                                started=started,
                                step_id=step.id,
                                selection=interrupt_selection,
                                frozen_files=interrupt_frozen,
                                restricted_subtrees=interrupt_restricted,
                                remote_syncer=remote_syncer,
                                deadline=shutdown_deadline,
                            )
                        else:
                            latest_backup = _maybe_backup(
                                store,
                                root,
                                plan,
                                reason=f"interrupted:before-{step.id}:sig-{sig_val}",
                                started=started,
                                step_id=step.id,
                                remote_syncer=remote_syncer,
                                deadline=shutdown_deadline,
                            )
                    if remote_syncer is not None:
                        synced_gen = _reconcile_remote_backup(
                            remote_syncer,
                            root,
                            plan,
                            started=started,
                            step_id=step.id,
                            deadline=shutdown_deadline,
                        )
                        if synced_gen is not None:
                            latest_backup = synced_gen
                        if latest_backup is not None:
                            remote_syncer.require_synced_before_teardown(deadline=shutdown_deadline)
                    _write_status(
                        root,
                        run_id=plan.run_id,
                        plan_sha=plan_sha,
                        state="interrupted",
                        completed_steps=completed_list,
                        current_step=step.id,
                        latest_backup=latest_backup,
                    )
                    _append_event(
                        root,
                        plan.run_id,
                        started,
                        {
                            "step": step.id,
                            "event": "interrupted",
                            "signal": sig_val,
                            "preemption_reason": preemption_reason[0]
                            if preemption_reason
                            else None,
                            "backup": latest_backup,
                        },
                    )
                    _append_log(
                        root,
                        f"INTERRUPTED step={step.id} signal={sig_val} backup={latest_backup}",
                    )
                    return {
                        "status": "interrupted",
                        "run_id": plan.run_id,
                        "step": step.id,
                        "signal": sig_val,
                        "completed_steps": completed_list,
                        "latest_backup": latest_backup,
                        "exit_code": TRAIN_INTERRUPTED_EXIT,
                        **(
                            {"preemption_reason": preemption_reason[0]} if preemption_reason else {}
                        ),
                    }

                attempt = integer(step_state.get("attempts", 0)) + 1
                step_state["attempts"] = attempt
                step_state["status"] = "running"
                step_state.pop("error", None)
                steps_state[step.id] = step_state
                durable_write_json(state_path, state)
                _write_status(
                    root,
                    run_id=plan.run_id,
                    plan_sha=plan_sha,
                    state="running",
                    completed_steps=completed_list,
                    current_step=step.id,
                    latest_backup=latest_backup,
                )

                step_started = now()
                logs_dir = root / "logs"
                logs_dir.mkdir(parents=True, exist_ok=True)
                log_path = root / step.log_path(attempt)
                env_overrides = _step_env(plan, step)

                if step.kind == "train":
                    cfg_path, target_updates, start_updates = _prepare_train_config(
                        root,
                        step,
                        step_out,
                        step_state,
                        staged_inputs=staged_inputs,
                        external_inputs=external_inputs,
                        step_outputs=step_outputs,
                        verified_pins=verified_pins,
                    )
                    prior_result = step_out / "result.json"
                    if prior_result.is_symlink():
                        raise ValueError(f"symlink refused for train result.json: {prior_result}")
                    if prior_result.is_file():
                        archived = logs_dir / f"{step.id}-prior-result-attempt-{attempt:03d}.json"
                        try:
                            os.replace(prior_result, archived)
                        except OSError:
                            prior_result.unlink(missing_ok=True)
                    durable_write_json(state_path, state)
                    raw_argv = [py, "-m", "bitdraft", "train", str(cfg_path), str(step_out)]
                else:
                    assert step.command is not None
                    if step.clean_incomplete_output and step_out.exists():
                        aside = step_out.with_name(f"{step_out.name}.incomplete-{attempt:03d}")
                        os.rename(step_out, aside)
                    resolved_args = [
                        _resolve_template(
                            tok,
                            work_root=root,
                            step_out=step_out,
                            staged_inputs=staged_inputs,
                            external_inputs=external_inputs,
                            step_outputs=step_outputs,
                        )
                        for tok in step.args
                    ]
                    raw_argv = [py, "-m", "bitdraft", step.command, *resolved_args]
                    target_updates = 0
                    start_updates = 0

                argv = _wrap_argv_with_env(raw_argv, env_overrides)
                _append_event(
                    root,
                    plan.run_id,
                    started,
                    {
                        "step": step.id,
                        "event": "step_start",
                        "kind": step.kind,
                        "attempt": attempt,
                        "argv": argv,
                        "log": str(log_path.relative_to(root)),
                    },
                )
                _append_log(
                    root,
                    f"STEP_START step={step.id} kind={step.kind} attempt={attempt} "
                    f"log={log_path.relative_to(root).as_posix()}",
                )

                stdout_dest = (
                    resolve_within(root, step.capture_stdout)
                    if step.capture_stdout is not None
                    else None
                )
                stdout_tmp = (
                    logs_dir / f"{step.id}-attempt-{attempt:03d}.stdout"
                    if stdout_dest is not None
                    else None
                )

                last_seen_ckpt_step = start_updates
                last_hooked_ckpt_step = start_updates
                pending_ckpt_backup: tuple[int, str] | None = None
                is_datagen_step = (
                    step.kind == "bitdraft" and step.command in DATAGEN_PROGRESS_COMMANDS
                )
                last_seen_shards = (
                    max(
                        integer(step_state.get("completed_shards", 0)),
                        step_shard_progress(step_out),
                    )
                    if is_datagen_step
                    else 0
                )
                last_hooked_shards = last_seen_shards
                last_backed_up_shards = last_seen_shards
                pending_shard_backup: int | None = None

                with log_path.open("wb") as err_sink:
                    out_handle = stdout_tmp.open("wb") if stdout_tmp is not None else err_sink
                    proc: subprocess.Popen[bytes] | None = None
                    try:
                        proc = subprocess.Popen(
                            argv,
                            cwd=repo,
                            stdout=out_handle,
                            stderr=err_sink,
                        )
                        with proc_lock:
                            active_proc[0] = proc
                            forwarded_flag[0] = False
                            if stop_signal:
                                forwarded_flag[0] = True
                                try:
                                    proc.send_signal(signal.SIGTERM)
                                except OSError:
                                    pass

                        while proc.poll() is None:
                            if stop_signal:
                                _forward_term_immediately(use_lock=True)
                                dl = _ensure_shutdown_deadline()
                                wait_limit = max(0.0, min(plan.policy.grace_seconds, dl - now()))
                                try:
                                    proc.wait(timeout=wait_limit)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                    proc.wait()
                                break
                            if step.kind == "train":
                                found = latest_checkpoint(step_out)
                                if found is not None and found[0] > last_seen_ckpt_step:
                                    ckpt_step, ckpt_path = found
                                    try:
                                        ckpt_pin = _record_output_pin(root, ckpt_path)
                                    except (FileNotFoundError, ValueError):
                                        ckpt_pin = None
                                    if ckpt_pin is not None and integer(ckpt_pin["bytes"]) > 0:
                                        last_seen_ckpt_step = ckpt_step
                                        step_state["updates"] = ckpt_step
                                        step_state["latest_checkpoint"] = ckpt_pin
                                        durable_write_json(state_path, state)
                                        _append_event(
                                            root,
                                            plan.run_id,
                                            started,
                                            {
                                                "step": step.id,
                                                "event": "checkpoint",
                                                "updates": ckpt_step,
                                                "target_updates": target_updates,
                                                "checkpoint": ckpt_path.name,
                                            },
                                        )
                                        _append_log(
                                            root,
                                            f"PROGRESS step={step.id} updates={ckpt_step} "
                                            f"target={target_updates} checkpoint={ckpt_path.name}",
                                        )
                                        if plan.backup.on_checkpoint and store is not None:
                                            pending_ckpt_backup = (
                                                ckpt_step,
                                                f"checkpoint:{step.id}:step-{ckpt_step}",
                                            )
                                if (
                                    pending_ckpt_backup is not None
                                    and store is not None
                                    and not stop_signal
                                ):
                                    _p_step, p_reason = pending_ckpt_backup
                                    try:
                                        latest_backup = _maybe_backup(
                                            store,
                                            root,
                                            plan,
                                            reason=p_reason,
                                            started=started,
                                            step_id=step.id,
                                            live_retry=3,
                                            remote_syncer=remote_syncer,
                                            deadline=shutdown_deadline,
                                        )
                                        pending_ckpt_backup = None
                                    except MissingCompletionReceipt as exc:
                                        pending_ckpt_backup = None
                                        _append_log(
                                            root,
                                            f"BACKUP_DEFERRED step={step.id} detail={exc}",
                                        )
                                    except ConcurrentWriteError as bk_exc:
                                        if _is_deferrable_optional_concurrent_write(
                                            bk_exc, root, plan.backup.artifacts
                                        ):
                                            if proc.poll() is not None:
                                                pending_ckpt_backup = None
                                            _append_log(
                                                root,
                                                f"BACKUP_DEFERRED step={step.id} "
                                                f"reason=live-log-concurrent-write detail={bk_exc}",
                                            )
                                        else:
                                            raise
                                if (
                                    found is not None
                                    and found[0] == last_seen_ckpt_step
                                    and _on_checkpoint_hook is not None
                                    and last_hooked_ckpt_step < last_seen_ckpt_step
                                ):
                                    last_hooked_ckpt_step = last_seen_ckpt_step
                                    _on_checkpoint_hook(step.id, found[0], found[1])

                            if is_datagen_step:
                                live_shards = step_shard_progress(step_out)
                                if live_shards > last_seen_shards:
                                    last_seen_shards = live_shards
                                    step_state["completed_shards"] = live_shards
                                    durable_write_json(state_path, state)
                                    _append_event(
                                        root,
                                        plan.run_id,
                                        started,
                                        {
                                            "step": step.id,
                                            "event": "shard_progress",
                                            "command": step.command,
                                            "completed_shards": live_shards,
                                        },
                                    )
                                    _append_log(
                                        root,
                                        f"PROGRESS step={step.id} command={step.command} "
                                        f"shards={live_shards}",
                                    )
                                    if (
                                        plan.backup.on_shard
                                        and store is not None
                                        and (live_shards - last_backed_up_shards)
                                        >= plan.backup.shard_backup_every
                                    ):
                                        pending_shard_backup = live_shards
                                if (
                                    pending_shard_backup is not None
                                    and store is not None
                                    and not stop_signal
                                ):
                                    if step.command in REPLAY_PROGRESS_COMMANDS:
                                        for _sel_attempt in range(3):
                                            replay_sel = _replay_live_selection(
                                                root, step, step_out, plan.backup.artifacts
                                            )
                                            if replay_sel is None:
                                                break
                                            (
                                                shard_selection,
                                                backed_count,
                                                frozen_snap,
                                                restricted_subtrees,
                                            ) = replay_sel
                                            if backed_count <= last_backed_up_shards:
                                                break
                                            try:
                                                latest_backup = _maybe_backup(
                                                    store,
                                                    root,
                                                    plan,
                                                    reason=f"shard:{step.id}:count-{backed_count}",
                                                    started=started,
                                                    step_id=step.id,
                                                    live_retry=3,
                                                    selection=shard_selection,
                                                    frozen_files=frozen_snap,
                                                    restricted_subtrees=restricted_subtrees,
                                                    remote_syncer=remote_syncer,
                                                    deadline=shutdown_deadline,
                                                )
                                                last_backed_up_shards = backed_count
                                                pending_shard_backup = None
                                                break
                                            except (
                                                ConcurrentWriteError,
                                                _MissingArtifact,
                                            ) as bk_exc:
                                                if (
                                                    _is_deferrable_optional_concurrent_write(
                                                        bk_exc, root, shard_selection
                                                    )
                                                    or isinstance(bk_exc, _MissingArtifact)
                                                    or (
                                                        isinstance(bk_exc, ConcurrentWriteError)
                                                        and bk_exc.path.name == "progress.json"
                                                    )
                                                ):
                                                    _append_log(
                                                        root,
                                                        f"BACKUP_DEFERRED step={step.id} "
                                                        f"reason=live-replay-concurrent-advance detail={bk_exc}",
                                                    )
                                                    if proc.poll() is not None:
                                                        pending_shard_backup = None
                                                        break
                                                    continue
                                                raise
                                    else:
                                        shard_selection = _write_bank_live_selection(
                                            plan.backup.artifacts
                                        )
                                        backed_count = pending_shard_backup
                                        try:
                                            latest_backup = _maybe_backup(
                                                store,
                                                root,
                                                plan,
                                                reason=f"shard:{step.id}:count-{backed_count}",
                                                started=started,
                                                step_id=step.id,
                                                live_retry=3,
                                                selection=shard_selection,
                                                remote_syncer=remote_syncer,
                                                deadline=shutdown_deadline,
                                            )
                                            last_backed_up_shards = backed_count
                                            pending_shard_backup = None
                                        except ConcurrentWriteError as bk_exc:
                                            if _is_deferrable_optional_concurrent_write(
                                                bk_exc, root, shard_selection
                                            ):
                                                if proc.poll() is not None:
                                                    pending_shard_backup = None
                                                _append_log(
                                                    root,
                                                    f"BACKUP_DEFERRED step={step.id} "
                                                    f"reason=live-shard-concurrent-write detail={bk_exc}",
                                                )
                                            else:
                                                raise
                                if (
                                    _on_shard_hook is not None
                                    and last_hooked_shards < last_seen_shards
                                ):
                                    last_hooked_shards = last_seen_shards
                                    _on_shard_hook(step.id, last_seen_shards)

                            wait_or_stop(plan.backup.poll_seconds, stop_event)
                        rc = proc.wait()
                    finally:
                        with proc_lock:
                            active_proc[0] = None
                        if proc is not None and proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=min(5.0, plan.policy.grace_seconds))
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                        if stdout_tmp is not None:
                            out_handle.close()

                # Check if a newer checkpoint or completed shard landed right before child exit.
                if step.kind == "train":
                    found = latest_checkpoint(step_out)
                    if found is not None and found[0] > last_seen_ckpt_step:
                        ckpt_step, ckpt_path = found
                        if ckpt_path.stat().st_size > 0:
                            last_seen_ckpt_step = ckpt_step
                            step_state["updates"] = ckpt_step
                            step_state["latest_checkpoint"] = _record_output_pin(root, ckpt_path)
                            durable_write_json(state_path, state)
                if is_datagen_step:
                    final_shards = step_shard_progress(step_out)
                    if final_shards > last_seen_shards:
                        last_seen_shards = final_shards
                        step_state["completed_shards"] = final_shards
                        durable_write_json(state_path, state)

                train_finished_cleanly = False
                if step.kind == "train" and rc == 0 and (step_out / "result.json").is_file():
                    try:
                        _validate_train_result_receipt(
                            root,
                            step,
                            step_out,
                            expected_outcome="budget-reached",
                            target_updates=target_updates,
                        )
                        train_finished_cleanly = True
                    except ValueError:
                        train_finished_cleanly = False

                spontaneous_signal_stop = (
                    step.kind == "train" and not stop_signal and rc == TRAIN_INTERRUPTED_EXIT
                )
                if (stop_signal and not train_finished_cleanly) or spontaneous_signal_stop:
                    if step.kind == "train" and (
                        spontaneous_signal_stop or (step_out / "result.json").is_file()
                    ):
                        _, sig_updates, sig_ckpt_path, _ = _validate_train_result_receipt(
                            root,
                            step,
                            step_out,
                            expected_outcome="signal-stop",
                            target_updates=target_updates,
                        )
                        if sig_updates >= last_seen_ckpt_step:
                            last_seen_ckpt_step = sig_updates
                            step_state["updates"] = sig_updates
                            step_state["latest_checkpoint"] = _record_output_pin(
                                root, sig_ckpt_path
                            )
                    sig_val = stop_signal[0] if stop_signal else int(signal.SIGTERM)
                    if stop_signal:
                        _ensure_shutdown_deadline()
                    step_state["status"] = "interrupted"
                    durable_write_json(state_path, state)
                    _append_log(
                        root,
                        f"INTERRUPTED step={step.id} signal={sig_val} updates={last_seen_ckpt_step}",
                    )
                    _append_event(
                        root,
                        plan.run_id,
                        started,
                        {
                            "step": step.id,
                            "event": "interrupted",
                            "signal": sig_val,
                            "preemption_reason": preemption_reason[0]
                            if preemption_reason
                            else None,
                            "updates": last_seen_ckpt_step,
                        },
                    )
                    if store is not None:
                        if step.kind == "bitdraft" and step.command in REPLAY_PROGRESS_COMMANDS:
                            (
                                interrupt_selection,
                                interrupt_frozen,
                                interrupt_restricted,
                            ) = _interrupted_replay_backup_args(
                                root, step, step_out, plan.backup.artifacts
                            )
                            latest_backup = _maybe_backup(
                                store,
                                root,
                                plan,
                                reason=f"interrupted:{step.id}:sig-{sig_val}",
                                started=started,
                                step_id=step.id,
                                selection=interrupt_selection,
                                frozen_files=interrupt_frozen,
                                restricted_subtrees=interrupt_restricted,
                                remote_syncer=remote_syncer,
                                deadline=shutdown_deadline,
                            )
                        else:
                            latest_backup = _maybe_backup(
                                store,
                                root,
                                plan,
                                reason=f"interrupted:{step.id}:sig-{sig_val}",
                                started=started,
                                step_id=step.id,
                                remote_syncer=remote_syncer,
                                deadline=shutdown_deadline,
                            )
                    if remote_syncer is not None:
                        synced_gen = _reconcile_remote_backup(
                            remote_syncer,
                            root,
                            plan,
                            started=started,
                            step_id=step.id,
                            deadline=shutdown_deadline,
                        )
                        if synced_gen is not None:
                            latest_backup = synced_gen
                        if latest_backup is not None:
                            remote_syncer.require_synced_before_teardown(deadline=shutdown_deadline)
                    _write_status(
                        root,
                        run_id=plan.run_id,
                        plan_sha=plan_sha,
                        state="interrupted",
                        completed_steps=completed_list,
                        current_step=step.id,
                        latest_backup=latest_backup,
                    )
                    return {
                        "status": "interrupted",
                        "run_id": plan.run_id,
                        "step": step.id,
                        "signal": sig_val,
                        "completed_steps": completed_list,
                        "latest_backup": latest_backup,
                        "exit_code": TRAIN_INTERRUPTED_EXIT,
                        **(
                            {"preemption_reason": preemption_reason[0]} if preemption_reason else {}
                        ),
                    }

                if rc != 0:
                    raise ValueError(
                        f"step {step.id} failed with exit code {rc}; inspect {log_path}"
                    )

                if stdout_dest is not None and stdout_tmp is not None:
                    raw_out = stdout_tmp.read_bytes()
                    if stdout_dest.suffix == ".json":
                        parsed = parse_json(raw_out.decode("utf-8"))
                        durable_write_json(stdout_dest, parsed)
                    else:
                        durable_write_bytes(stdout_dest, raw_out)
                    stdout_tmp.unlink(missing_ok=True)

                if step.kind == "train":
                    pins, final_updates, ckpt_final, export_ref = _collect_train_outputs(
                        root, step, step_out, target_updates=target_updates
                    )
                    step_state["updates"] = final_updates
                    step_state["latest_checkpoint"] = _record_output_pin(root, ckpt_final)
                    step_state["export"] = export_ref
                else:
                    pins = []
                    seen: set[str] = set()
                    candidates = list(step.expected_outputs)
                    if step.capture_stdout is not None and step.capture_stdout not in candidates:
                        candidates.append(step.capture_stdout)
                    for rel in candidates:
                        target = resolve_within(root, rel)
                        if not target.is_file() or target.stat().st_size == 0:
                            raise ValueError(
                                f"missing or empty expected output for step {step.id}: {rel}"
                            )
                        pin = _record_output_pin(root, target)
                        if string(pin["path"]) not in seen:
                            pins.append(pin)
                            seen.add(string(pin["path"]))
                    if not pins:
                        pins.append(_record_output_pin(root, log_path))

                step_state["status"] = "completed"
                step_state["outputs"] = cast(list[object], pins)
                verify_completion(root, step, step_state)
                step_state["elapsed_s"] = round(now() - step_started, 3)
                durable_write_json(state_path, state)
                completed_list.append(step.id)
                step_outputs[step.id] = step_out

                if step.backup_after and store is not None:
                    latest_backup = _maybe_backup(
                        store,
                        root,
                        plan,
                        reason=f"step-complete:{step.id}",
                        started=started,
                        step_id=step.id,
                        remote_syncer=remote_syncer,
                        deadline=shutdown_deadline,
                    )

                _append_event(
                    root,
                    plan.run_id,
                    started,
                    {
                        "step": step.id,
                        "event": "step_complete",
                        "elapsed_s": step_state["elapsed_s"],
                        "outputs": len(pins),
                        "backup": latest_backup,
                    },
                )
                _append_log(
                    root,
                    f"STEP_DONE step={step.id} status=completed elapsed_s={step_state['elapsed_s']}",
                )
                if _on_step_complete_hook is not None:
                    _on_step_complete_hook(step.id)

            if store is not None and _store_needs_final_sync(
                store, root, plan, state, plan_sha=plan_sha
            ):
                latest_backup = _maybe_backup(
                    store,
                    root,
                    plan,
                    reason="run-complete-sync",
                    started=started,
                    step_id=None,
                    remote_syncer=remote_syncer,
                    deadline=shutdown_deadline,
                )
            if remote_syncer is not None:
                synced_gen = _reconcile_remote_backup(
                    remote_syncer,
                    root,
                    plan,
                    started=started,
                    step_id=None,
                    deadline=shutdown_deadline,
                )
                if synced_gen is not None:
                    latest_backup = synced_gen
                if latest_backup is not None:
                    remote_syncer.require_synced_before_teardown(deadline=shutdown_deadline)

            _write_status(
                root,
                run_id=plan.run_id,
                plan_sha=plan_sha,
                state="completed",
                completed_steps=completed_list,
                current_step=None,
                latest_backup=latest_backup,
            )
            _append_event(
                root,
                plan.run_id,
                started,
                {"step": None, "event": "run_complete", "backup": latest_backup},
            )
            _append_log(
                root,
                f"RUN_COMPLETE run={plan.run_id} steps={len(completed_list)}/{len(plan.steps)} "
                f"backup={latest_backup}",
            )
            return {
                "status": "completed",
                "run_id": plan.run_id,
                "plan_sha256": plan_sha,
                "completed_steps": completed_list,
                "latest_backup": latest_backup,
                "exit_code": 0,
            }
        except BaseException as exc:
            if current_step_id is not None and current_step_id in steps_state:
                cur_st = record(steps_state[current_step_id])
                if cur_st.get("status") == "running":
                    cur_st["status"] = "failed"
                    cur_st["error"] = str(exc)
                    try:
                        durable_write_json(state_path, state)
                    except OSError:
                        pass
            try:
                _write_status(
                    root,
                    run_id=plan.run_id,
                    plan_sha=plan_sha,
                    state="failed",
                    completed_steps=completed_list,
                    current_step=current_step_id,
                    latest_backup=latest_backup,
                    error=str(exc),
                )
            except OSError:
                pass
            try:
                _append_event(
                    root,
                    plan.run_id,
                    started,
                    {"step": current_step_id, "event": "run_failed", "error": str(exc)},
                )
            except OSError:
                pass
            try:
                _append_log(
                    root,
                    f"RUN_FAILED run={plan.run_id} step={current_step_id} error={exc}",
                )
            except OSError:
                pass
            raise
        finally:
            if preemption_watcher is not None:
                preemption_watcher.stop()
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)


def workspace_status(
    *,
    work_root: Path | None = None,
    backup_root: Path | None = None,
) -> Record:
    out: Record = {"schema": "bitdraft-ops-report-v1"}
    if work_root is not None:
        work = work_root.resolve()
        status_path = work / "ops" / "status.json"
        state_path = work / "ops" / "state.json"
        progress = compute_progress(work)
        out["work"] = {
            "work_root": str(work),
            "status": read_json(status_path) if status_path.is_file() else None,
            "progress": encode_progress(progress),
            "state": read_json(state_path) if state_path.is_file() else None,
        }
    if backup_root is not None:
        out["backup"] = BackupStore(backup_root).inspect()
    return out


def jobwatch_command(
    work_root: Path,
    *,
    backup_root: Path | None = None,
    repo_root: Path | None = None,
    jobwatch_script: str = "$JW",
    project: str = "bitdraft",
    group: str = "gpu",
    stall: str = "30m",
    deadline: str | None = None,
    thread: str = "$THREAD",
) -> Record:
    work = work_root.resolve()
    repo = project_root(repo_root).resolve()
    manifest = read_json(work / "ops" / "stage-manifest.json")
    run_id = string(manifest["run_id"])
    py = str(repo / ".venv" / "bin" / "python")
    inner_parts = [py, "-u", "-m", "bitdraft.ops", "run", str(work)]
    if backup_root is not None:
        check_separate_roots(work, backup_root)
        inner_parts.extend(["--backup", str(backup_root.resolve())])
    inner_cmd = shlex.join(inner_parts)
    argv = [
        "python3",
        jobwatch_script,
        "start",
        "--job",
        run_id,
        "--project",
        project,
        "--thread",
        thread,
        "--group",
        group,
        "--cwd",
        str(repo),
        "--cmd",
        inner_cmd,
        "--log",
        str(work / "ops" / "ops.log"),
        "--metric",
        "updates=updates=([0-9]+)",
        "--stall",
        stall,
        "--done",
        "RUN_COMPLETE",
        "--fail",
        "RUN_FAILED|Traceback",
        "--inbox-only",
    ]
    if deadline is not None:
        argv.extend(["--deadline", deadline])
    return {
        "schema": "bitdraft-ops-jobwatch-v1",
        "run_id": run_id,
        "argv": argv,
        "shell": " ".join(part if part.startswith("$") else shlex.quote(part) for part in argv),
    }
