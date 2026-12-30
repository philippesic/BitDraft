from __future__ import annotations

import fcntl
import fnmatch
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import cast

from bitdraft.clock import now
from bitdraft.io import (
    Record,
    canonical_json,
    integer,
    parse_json,
    read_json,
    rebase_ref,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
)
from bitdraft.ops.manifest import (
    CKPT_RE,
    DATAGEN_PROGRESS_COMMANDS,
    HOST_BINDINGS_SCHEMA,
    STAGE_SCHEMA,
    STATE_SCHEMA,
    ArtifactSelection,
    ConcurrentWriteError,
    Deadline,
    OpsPlan,
    StepSpec,
    check_not_sensitive,
    check_separate_roots,
    code_fingerprint,
    copy_file_durable,
    durable_write_bytes,
    durable_write_json,
    fsync_dir,
    latest_checkpoint,
    resolve_deadline,
    resolve_within,
    safe_relpath,
    step_shard_progress,
    target_updates_from_config,
    utc_now,
    validate_id,
    validate_sha256,
    verify_completion,
    verify_staged_inputs,
)

STORE_SCHEMA = "bitdraft-ops-store-v1"
GENERATION_SCHEMA = "bitdraft-ops-generation-v1"
POINTER_SCHEMA = "bitdraft-ops-pointer-v1"

MANDATORY_OPS_INCLUDES: tuple[str, ...] = (
    "ops/plan.json",
    "ops/stage-manifest.json",
    "ops/state.json",
    "ops/status.json",
    "ops/events.jsonl",
    "ops/ops.log",
    "ops/steps/**",
)
TEMP_EXCLUDES: tuple[str, ...] = (".tmp-*", ".pending-*", "*.lock")


def _matches_pattern(rel: PurePosixPath, pattern: str) -> bool:
    rel_s = rel.as_posix()
    if "**" not in pattern:
        return fnmatch.fnmatchcase(rel_s, pattern)
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        return rel_s == prefix or rel_s.startswith(prefix + "/")
    if pattern.startswith("**/"):
        tail = pattern[3:]
        return fnmatch.fnmatchcase(rel.name, tail) or fnmatch.fnmatchcase(rel_s, tail)
    return fnmatch.fnmatchcase(rel_s, pattern)


def _is_temp_excluded(rel: PurePosixPath) -> bool:
    return any(fnmatch.fnmatchcase(part, pat) for part in rel.parts for pat in TEMP_EXCLUDES)


def _walk_regular_files(root: Path) -> list[PurePosixPath]:
    base = root.resolve()
    found: list[PurePosixPath] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = current / dname
            if dpath.is_symlink():
                continue
            if any(fnmatch.fnmatchcase(dname, pat) for pat in TEMP_EXCLUDES):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            fpath = current / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            rel = PurePosixPath(fpath.relative_to(base).as_posix())
            if _is_temp_excluded(rel):
                continue
            found.append(rel)
    return sorted(found)


def _pattern_has_magic(pattern: str) -> bool:
    return any(ch in pattern for ch in "*?[")


def select_artifacts(
    work_root: Path,
    selection: ArtifactSelection,
    *,
    include_ops_metadata: bool = True,
    restricted_subtrees: dict[str, frozenset[str]] | None = None,
) -> list[PurePosixPath]:
    base = work_root.resolve()
    all_files = _walk_regular_files(base)
    normalized_restricted: dict[str, frozenset[str]] = {
        safe_relpath(prefix).as_posix(): frozenset(safe_relpath(p).as_posix() for p in allowed)
        for prefix, allowed in (restricted_subtrees or {}).items()
    }

    # Explicit non-glob paths must not silently point at symlinks or escape root.
    for raw_pat in selection.include:
        if not _pattern_has_magic(raw_pat):
            candidate = base / Path(*safe_relpath(raw_pat).parts)
            if candidate.exists() or candidate.is_symlink():
                resolve_within(base, raw_pat)

    selected_set: set[PurePosixPath] = set()
    for rel in all_files:
        rel_s = rel.as_posix()
        in_restricted = False
        allowed_in_restricted = False
        for prefix, allowed in normalized_restricted.items():
            if rel_s == prefix or rel_s.startswith(prefix + "/"):
                in_restricted = True
                if rel_s in allowed:
                    allowed_in_restricted = True
                break
        if in_restricted:
            if allowed_in_restricted:
                selected_set.add(rel)
            continue
        if any(_matches_pattern(rel, pat) for pat in selection.include):
            if any(_matches_pattern(rel, pat) for pat in selection.exclude):
                continue
            selected_set.add(rel)

    if include_ops_metadata:
        for rel in all_files:
            if any(_matches_pattern(rel, pat) for pat in MANDATORY_OPS_INCLUDES):
                if rel.as_posix() == "ops/host-bindings.json":
                    continue
                selected_set.add(rel)

    if selection.latest_only:
        for pat, limit in selection.latest_only.items():
            matched = sorted(rel for rel in selected_set if _matches_pattern(rel, pat))
            if len(matched) > limit:
                for drop in matched[:-limit]:
                    selected_set.discard(drop)

    selected = sorted(selected_set)

    for req_pat in selection.required:
        matches = [rel for rel in selected if _matches_pattern(rel, req_pat)]
        if not matches:
            raise _MissingArtifact(f"required backup artifact missing: {req_pat}")
        for rel in matches:
            resolved = resolve_within(base, rel)
            if resolved.stat().st_size == 0:
                raise ValueError(f"required backup artifact is empty: {rel.as_posix()}")

    total_bytes = 0
    for rel in selected:
        resolved = resolve_within(base, rel)
        check_not_sensitive(rel, resolved)
        total_bytes += resolved.stat().st_size

    if selection.max_bytes is not None and total_bytes > selection.max_bytes:
        raise ValueError(
            f"selected artifacts ({total_bytes} bytes) exceed max_bytes ({selection.max_bytes})"
        )
    return selected


class MissingCompletionReceipt(ValueError):
    pass


class _MissingArtifact(ValueError):
    pass


def _check_pin(pin: Record, files: dict[str, Record]) -> str:
    path = safe_relpath(string(pin.get("path"))).as_posix()
    if path not in files:
        raise ValueError(f"missing pinned backup artifact: {path}")
    actual = files[path]
    if (
        integer(pin.get("bytes")) != actual["bytes"]
        or validate_sha256(pin.get("sha256")) != actual["sha256"]
    ):
        raise ValueError(f"corrupted pinned backup artifact: {path}")
    return path


def _check_train_receipt(
    root: Path, step: StepSpec, state: Record, files: dict[str, Record], target: int
) -> None:
    outputs = {_check_pin(record(pin), files) for pin in sequence(state.get("outputs", []))}
    result_path = f"{step.output}/result.json"
    if result_path not in outputs:
        raise ValueError(f"incomplete outputs receipt for step {step.id}")
    result = read_json(resolve_within(root, result_path))
    if result.get("outcome") != "budget-reached" or integer(result.get("updates")) != target:
        raise ValueError(f"invalid completed result for step {step.id}")
    checkpoint = f"{step.output}/{safe_relpath(string(result.get('checkpoint')))}"
    raw_export = result.get("export")
    if not isinstance(raw_export, dict) or "sha256" not in raw_export or "bytes" not in raw_export:
        raise ValueError(f"invalid completed checkpoint or export for step {step.id}")
    export = rebase_ref(raw_export, root, source=root / step.output)
    path = safe_relpath(string(export["path"])).as_posix()
    export_file = resolve_within(root, path)
    with export_file.open("rb") as reader:
        magic = reader.read(4)
    if (
        checkpoint != record(state["latest_checkpoint"])["path"]
        or checkpoint not in outputs
        or path not in outputs
        or path == checkpoint
        or not path.endswith(".gguf")
        or magic != b"GGUF"
        or record(state.get("export")) != export
        or validate_sha256(export.get("sha256")) != files[path]["sha256"]
        or integer(export.get("bytes")) != files[path]["bytes"]
    ):
        raise ValueError(f"invalid completed checkpoint or export for step {step.id}")


def _check_interrupted_train_receipt(
    root: Path, step: StepSpec, state: Record, files: dict[str, Record], target: int
) -> None:
    result_path = f"{step.output}/result.json"
    if result_path not in files:
        return
    result = read_json(resolve_within(root, result_path))
    is_interrupted_state = state.get("status") == "interrupted"
    is_interrupted_result = (
        result.get("outcome") == "signal-stop" or result.get("event") == "interrupted"
    )
    if not (is_interrupted_state or is_interrupted_result):
        return
    if not is_interrupted_result:
        raise ValueError(
            f"invalid interrupted result outcome for step {step.id}: {result.get('outcome')!r}"
        )
    if "export" in result:
        raise ValueError(f"train step {step.id} interrupted result must not include export")
    if "updates" not in result:
        raise ValueError(f"train step {step.id} interrupted result missing updates")
    res_updates = integer(result["updates"])
    if res_updates < 0 or res_updates > target:
        raise ValueError(
            f"train step {step.id} interrupted result updates ({res_updates}) out of range "
            f"[0, {target}]"
        )
    if "checkpoint" not in result or result["checkpoint"] is None:
        raise ValueError(f"train step {step.id} interrupted result missing checkpoint")
    ckpt_rel = safe_relpath(string(result["checkpoint"]))
    step_out = resolve_within(root, step.output)
    ckpt_path = resolve_within(step_out, ckpt_rel)
    ckpt_dir = (step_out / "checkpoints").resolve()
    match = CKPT_RE.fullmatch(ckpt_path.name)
    if ckpt_path.parent.resolve() != ckpt_dir or match is None:
        raise ValueError(
            f"train step {step.id} invalid interrupted checkpoint filename: {ckpt_rel.as_posix()}"
        )
    ckpt_root_rel = safe_relpath(ckpt_path.relative_to(root.resolve()).as_posix()).as_posix()
    if (
        ckpt_root_rel not in files
        or ckpt_path.is_symlink()
        or not ckpt_path.is_file()
        or files[ckpt_root_rel]["bytes"] == 0
        or ckpt_path.stat().st_size == 0
    ):
        raise ValueError(
            f"train step {step.id} missing or empty interrupted checkpoint: {ckpt_rel.as_posix()}"
        )
    ckpt_step = int(match.group(1))
    if ckpt_step != res_updates:
        raise ValueError(
            f"train step {step.id} interrupted result updates ({res_updates}) disagrees with "
            f"checkpoint step ({ckpt_step}) in {ckpt_path.name}"
        )
    pin = state.get("latest_checkpoint")
    state_updates = integer(state.get("updates", 0))
    recorded_step = state_updates
    if "latest_checkpoint_updates" in state and state["latest_checkpoint_updates"] is not None:
        recorded_step = max(recorded_step, integer(state["latest_checkpoint_updates"]))
    if pin is not None:
        pin_rel = safe_relpath(string(record(pin).get("path")))
        pin_match = CKPT_RE.fullmatch(pin_rel.name)
        if pin_match is not None:
            recorded_step = max(recorded_step, int(pin_match.group(1)))
    if res_updates < recorded_step:
        raise ValueError(
            f"train step {step.id} stale interrupted result updates ({res_updates}) "
            f"is behind recorded checkpoint step ({recorded_step})"
        )
    if is_interrupted_state and (
        state_updates != res_updates or pin is None or record(pin).get("path") != ckpt_root_rel
    ):
        raise ValueError(
            f"train step {step.id} interrupted result disagrees with recorded state checkpoint"
        )


def _check_train_snapshot(
    root: Path,
    step: StepSpec,
    progress: Record,
    selected: list[PurePosixPath],
    files: dict[str, Record] | None,
) -> None:
    completed = progress.get("status") == "completed"
    directory = PurePosixPath(step.output) / "checkpoints"
    checkpoints = {
        rel: int(match.group(1))
        for rel in selected
        if rel.parent == directory and (match := CKPT_RE.fullmatch(rel.name))
    }
    latest = max(checkpoints.values(), default=-1)
    updates = integer(progress.get("updates", 0))
    pin = progress.get("latest_checkpoint")
    has_result = (PurePosixPath(step.output) / "result.json") in selected
    if not completed and not updates and pin is None and not checkpoints and not has_result:
        return
    assert step.config is not None
    config = resolve_within(root, step.config)
    if "base_config_sha256" in progress:
        base = f"ops/steps/{step.id}/base-config.json"
        config = resolve_within(root, base)
        digest = sha256_file(config) if files is None else files.get(base, {}).get("sha256")
        if digest != validate_sha256(progress["base_config_sha256"]):
            raise ValueError(f"base training config drifted for step {step.id}")
    target = target_updates_from_config(read_json(config))
    if not completed and max(updates, latest) > target:
        raise MissingCompletionReceipt(
            f"checkpoint at update {max(updates, latest)} exceeds target updates {target} "
            f"without completed receipt for step {step.id}"
        )
    if pin is not None:
        rel = safe_relpath(string(record(pin).get("path")))
        match = CKPT_RE.fullmatch(rel.name)
        if rel.parent != directory or not match or int(match.group(1)) != updates:
            raise ValueError(f"inconsistent recorded checkpoint for step {step.id}")
        if rel not in checkpoints and (completed or latest <= updates):
            raise _MissingArtifact(f"missing recorded checkpoint for step {step.id}: {rel}")
        if files is not None and rel in checkpoints:
            _check_pin(record(pin), files)
    elif updates or completed:
        raise ValueError(f"missing checkpoint pin for step {step.id}")
    if files is not None:
        for rel in checkpoints:
            if not files[rel.as_posix()]["bytes"]:
                raise ValueError(f"empty checkpoint refused: {rel}")
        if completed:
            if updates != target or latest != target:
                raise ValueError(f"inconsistent completed updates for step {step.id}")
            _check_train_receipt(root, step, progress, files, target)
        else:
            _check_interrupted_train_receipt(root, step, progress, files, target)


def _snapshot_metadata(root: Path, manifest: Record) -> tuple[OpsPlan, Record]:
    raw = read_json(root / "ops" / "plan.json")
    if (
        sha256_bytes(canonical_json(raw)) != manifest["plan_sha256"]
        or raw.get("run_id") != manifest["run_id"]
    ):
        raise ValueError("ops/plan.json disagrees with stage-manifest.json")
    plan = OpsPlan.parse(raw, require_source=False)
    state = read_json(root / "ops" / "state.json")
    if (
        state.get("schema") != STATE_SCHEMA
        or state.get("run_id") != manifest["run_id"]
        or state.get("plan_sha256") != manifest["plan_sha256"]
    ):
        raise ValueError("work_root state.json identity mismatch")
    steps = record(state["steps"])
    if set(steps).difference(step.id for step in plan.steps):
        raise ValueError("unknown step in ops/state.json")
    return plan, state


RAW_CELL_SIBLINGS: tuple[str, ...] = (
    "metadata.json",
    "capture.json",
    "soft.bin",
    "source.json",
    "token-stream.json",
)


def _iter_nested_replay_refs(obj: Record, base_dir: Path) -> list[tuple[object, Path, bool]]:
    found: list[tuple[object, Path, bool]] = []
    if obj.get("raw_capture") is not None:
        found.append((obj["raw_capture"], base_dir, True))
    raw_fs = obj.get("fused_source")
    if isinstance(raw_fs, dict):
        fs = record(raw_fs)
        if not bool(fs.get("discarded_raw", False)):
            if fs.get("metadata") is not None:
                found.append((fs["metadata"], base_dir, True))
            for feat in sequence(fs.get("features", [])):
                found.append((feat, base_dir, True))
    raw_tr = obj.get("token_replay")
    if isinstance(raw_tr, dict):
        tr = record(raw_tr)
        if tr.get("source_metadata") is not None:
            found.append((tr["source_metadata"], base_dir, False))
    raw_origin = obj.get("origin")
    if isinstance(raw_origin, dict):
        orig = record(raw_origin)
        if orig.get("source_metadata") is not None:
            found.append((orig["source_metadata"], base_dir, False))
    raw_conv = obj.get("converted")
    if isinstance(raw_conv, dict) and "path" in raw_conv:
        found.append((raw_conv, base_dir, False))
    return found


def _check_not_uncommitted_replay_path(parts: Sequence[str], *, context: str) -> None:
    for idx, part in enumerate(parts[:-1]):
        if part == "raw" and any(p.startswith("in-flight") for p in parts[idx + 1 :]):
            raise ValueError(
                f"uncommitted replay artifact path refused ({context}): {'/'.join(parts)}"
            )


def _validate_pinned_replay_ref(raw: object, *, label: str) -> Record:
    if not isinstance(raw, dict):
        raise ValueError(f"unpinned {label}: expected digest-bearing file_ref")
    ref = record(raw)
    path_s = string(ref.get("path"))
    if not path_s:
        raise ValueError(f"invalid {label}: empty path")
    validate_sha256(ref.get("sha256"), f"{label} sha256")
    if "bytes" in ref:
        size = integer(ref["bytes"])
        if size <= 0:
            raise ValueError(f"invalid {label}: non-positive bytes")
    _check_not_uncommitted_replay_path(PurePosixPath(path_s).parts, context=label)
    return ref


def _extract_pinned_progress_row_refs(rows: Sequence[object]) -> list[Record]:
    refs: list[Record] = []
    for idx, item in enumerate(rows):
        row = record(item)
        if "metadata" not in row:
            raise ValueError(f"replay progress row {idx} missing pinned metadata file_ref")
        refs.append(
            _validate_pinned_replay_ref(row["metadata"], label=f"progress row {idx} metadata")
        )
        if "files" not in row:
            raise ValueError(f"replay progress row {idx} missing pinned files payload refs")
        raw_files = sequence(row["files"])
        if not raw_files:
            raise ValueError(f"replay progress row {idx} has empty files payload refs")
        for f_idx, fref in enumerate(raw_files):
            refs.append(
                _validate_pinned_replay_ref(fref, label=f"progress row {idx} file[{f_idx}]")
            )
    return refs


def collect_replay_local_refs(
    work_root: Path,
    step_out: Path,
    rows: Sequence[object],
    *,
    include_siblings: bool = True,
) -> list[str]:
    root_resolved = work_root.resolve()
    step_resolved = step_out.resolve()
    local_paths: list[str] = []
    seen_paths: set[str] = set()
    visited_json: set[Path] = set()
    queue: list[tuple[object, Path, bool, bool]] = []

    def _add_local(path: Path) -> None:
        rel_path = safe_relpath(path.resolve().relative_to(root_resolved).as_posix())
        _check_not_uncommitted_replay_path(rel_path.parts, context="replay artifact")
        rel = rel_path.as_posix()
        if rel not in seen_paths:
            seen_paths.add(rel)
            local_paths.append(rel)

    def _enqueue_raw_siblings(raw_dir: Path) -> None:
        if (
            not include_siblings
            or raw_dir == step_resolved
            or not raw_dir.is_relative_to(step_resolved)
            or not raw_dir.is_dir()
            or raw_dir.is_symlink()
        ):
            return
        for name in RAW_CELL_SIBLINGS:
            cand = raw_dir / name
            if not cand.is_symlink() and cand.is_file() and cand.stat().st_size > 0:
                _add_local(cand)
                if cand.suffix == ".json" and cand.resolve() not in visited_json:
                    queue.append((str(cand.resolve()), cand.parent, False, False))

    for ref in _extract_pinned_progress_row_refs(rows):
        queue.append((ref, step_out, False, True))

    while queue:
        ref_obj, base_dir, inspect_raw_dir, require_pinned = queue.pop(0)
        if require_pinned:
            ref_obj = _validate_pinned_replay_ref(ref_obj, label="replay artifact ref")
        resolved = resolve_ref(ref_obj, base_dir, verify=True)
        if resolved.is_symlink() or not resolved.is_file() or resolved.stat().st_size == 0:
            raise ValueError(f"missing or empty replay artifact: {resolved}")
        if resolved.is_relative_to(root_resolved):
            _add_local(resolved)
            if inspect_raw_dir:
                _enqueue_raw_siblings(resolved.parent)
            if resolved.suffix == ".json" and resolved not in visited_json:
                visited_json.add(resolved)
                raw_json = parse_json(resolved.read_text(encoding="utf-8"))
                if isinstance(raw_json, dict):
                    obj = record(raw_json)
                    for nested_ref, nested_base, nested_raw in _iter_nested_replay_refs(
                        obj, resolved.parent
                    ):
                        queue.append((nested_ref, nested_base, nested_raw, True))
                if include_siblings and resolved.name in {"fused-metadata.json", "metadata.json"}:
                    meas = resolved.parent / "fusion-measurement.json"
                    if not meas.is_symlink() and meas.is_file() and meas.stat().st_size > 0:
                        _add_local(meas)
                        if meas.resolve() not in visited_json:
                            queue.append((str(meas.resolve()), meas.parent, False, False))
        else:
            _check_not_uncommitted_replay_path(resolved.parts, context="external replay artifact")
            if not isinstance(ref_obj, dict) or "sha256" not in record(ref_obj):
                raise ValueError(f"unpinned external replay reference: {resolved}")
    return local_paths


def _check_replay_progress_snapshot(
    root: Path,
    step: StepSpec,
    selected: list[PurePosixPath],
    files: dict[str, Record] | None,
    *,
    frozen_files: dict[str, bytes] | None = None,
) -> None:
    if step.kind != "bitdraft" or step.command not in {"replay-tokens", "replay-fuse", "capture"}:
        return
    selected_set = {p.as_posix() for p in selected}
    spec_names = ["specification.json"]
    if step.command == "replay-fuse":
        spec_names.append("fusion-specification.json")
    for spec_name in spec_names:
        spec_rel = PurePosixPath(step.output) / spec_name
        spec_rel_s = spec_rel.as_posix()
        if spec_rel_s not in selected_set:
            continue
        if files is not None:
            if spec_rel_s not in files or not integer(files[spec_rel_s].get("bytes", 0)):
                raise ValueError(
                    f"{step.command} snapshot for step {step.id} missing copied "
                    f"{spec_name}: {spec_rel_s}"
                )
        spec_path = resolve_within(root, spec_rel)
        if spec_path.is_symlink() or not spec_path.is_file() or spec_path.stat().st_size == 0:
            raise _MissingArtifact(
                f"{step.command} snapshot for step {step.id} invalid {spec_name}: {spec_rel_s}"
            )
        record(parse_json(spec_path.read_text(encoding="utf-8")))

    prog_rel = PurePosixPath(step.output) / "progress.json"
    if prog_rel not in selected:
        return
    step_out = resolve_within(root, step.output)
    prog_rel_s = prog_rel.as_posix()
    if files is None and frozen_files is not None and prog_rel_s in frozen_files:
        raw = record(parse_json(frozen_files[prog_rel_s].decode("utf-8")))
    else:
        prog_path = resolve_within(root, prog_rel)
        if not prog_path.is_file():
            return
        raw = read_json(prog_path)
    rows = sequence(raw["records"]) if "records" in raw else sequence(raw.get("rows", []))
    if rows:
        for spec_name in spec_names:
            spec_rel = PurePosixPath(step.output) / spec_name
            spec_rel_s = spec_rel.as_posix()
            if spec_rel_s not in selected_set:
                raise _MissingArtifact(
                    f"{step.command} progress.json for step {step.id} missing {spec_name}: "
                    f"{spec_rel_s}"
                )

    pinned_refs = _extract_pinned_progress_row_refs(rows)
    root_resolved = root.resolve()
    visited_json: set[Path] = set()
    queue: list[tuple[object, Path]] = [(ref, step_out) for ref in pinned_refs]

    while queue:
        raw_ref, base_dir = queue.pop(0)
        ref = _validate_pinned_replay_ref(raw_ref, label=f"replay step {step.id} artifact ref")
        resolved = resolve_ref(ref, base_dir, verify=False)
        if resolved.is_relative_to(root_resolved):
            rel_path = safe_relpath(resolved.relative_to(root_resolved).as_posix())
            _check_not_uncommitted_replay_path(rel_path.parts, context=f"replay step {step.id}")
            rel_s = rel_path.as_posix()
            if rel_s not in selected_set:
                raise _MissingArtifact(
                    f"replay progress.json for step {step.id} references un-backed-up file: {rel_s}"
                )
            if files is not None:
                if rel_s not in files:
                    raise ValueError(
                        f"replay progress.json for step {step.id} missing copied file: {rel_s}"
                    )
                if "bytes" in ref and integer(ref["bytes"]) != files[rel_s]["bytes"]:
                    raise ValueError(f"replay payload size mismatch for step {step.id}: {rel_s}")
                if validate_sha256(ref["sha256"]) != files[rel_s]["sha256"]:
                    raise ValueError(f"replay payload sha256 mismatch for step {step.id}: {rel_s}")
            elif not resolved.is_file() or resolved.is_symlink():
                raise _MissingArtifact(
                    f"replay progress.json for step {step.id} references missing file: {rel_s}"
                )
            if resolved.suffix == ".json" and resolved not in visited_json and resolved.is_file():
                visited_json.add(resolved)
                raw_json = parse_json(resolved.read_text(encoding="utf-8"))
                if isinstance(raw_json, dict):
                    obj = record(raw_json)
                    for nested_ref, nested_base, _ in _iter_nested_replay_refs(
                        obj, resolved.parent
                    ):
                        queue.append((nested_ref, nested_base))
        else:
            _check_not_uncommitted_replay_path(
                resolved.parts, context=f"replay step {step.id} external artifact"
            )
            resolve_ref(ref, base_dir, verify=True)


def _check_snapshot(
    root: Path,
    plan: OpsPlan,
    state: Record,
    selected: list[PurePosixPath],
    files: dict[str, Record] | None = None,
    *,
    frozen_files: dict[str, bytes] | None = None,
) -> None:
    steps = record(state["steps"])
    for step in plan.steps:
        progress = record(steps.get(step.id, {}))
        if step.kind == "train":
            _check_train_snapshot(root, step, progress, selected, files)
        _check_replay_progress_snapshot(root, step, selected, files, frozen_files=frozen_files)
        if files is not None and progress.get("status") == "completed":
            if step.kind != "train":
                for output in sequence(progress.get("outputs", [])):
                    _check_pin(record(output), files)
            verify_completion(root, step, progress)


def compute_progress(work_root: Path, plan: OpsPlan | None = None) -> tuple[int, int, int]:
    state_path = work_root.resolve() / "ops" / "state.json"
    if not state_path.is_file():
        return (0, 0, 0)
    if plan is None:
        plan = OpsPlan.from_file(state_path.with_name("plan.json"), require_source=False)
    return _state_progress(work_root, plan, read_json(state_path))


def _state_progress(root: Path, plan: OpsPlan, state: Record) -> tuple[int, int, int]:
    steps = record(state["steps"])
    completed = 0
    total_updates = 0
    total_shards = 0
    for step in plan.steps:
        progress = record(steps.get(step.id, {}))
        updates = integer(progress.get("updates", 0))
        shards = integer(progress.get("completed_shards", 0))
        if progress.get("status") == "completed":
            completed += 1
        elif step.kind == "train":
            # A newly published file can be ahead of the runner's last observed pin.
            latest = latest_checkpoint(resolve_within(root, step.output))
            if latest is not None:
                updates = max(updates, latest[0])
        if step.kind == "bitdraft" and step.command in DATAGEN_PROGRESS_COMMANDS:
            live_shards = step_shard_progress(resolve_within(root, step.output))
            shards = max(shards, live_shards)
        total_updates += max(0, updates)
        total_shards += max(0, shards)
    return (completed, total_updates, total_shards)


def encode_progress(progress: tuple[int, int, int]) -> Record:
    out: Record = {
        "completed_steps": progress[0],
        "train_updates": progress[1],
    }
    if progress[2] > 0:
        out["completed_shards"] = progress[2]
    return out


def progress_tuple(raw: object) -> tuple[int, int, int]:
    obj = record(raw)
    return (
        integer(obj.get("completed_steps")),
        integer(obj.get("train_updates")),
        integer(obj.get("completed_shards", 0)),
    )


def _sweep_store_staging(generations_dir: Path) -> None:
    swept_gen = False
    if generations_dir.is_dir() and not generations_dir.is_symlink():
        for entry in list(generations_dir.iterdir()):
            if entry.is_dir() and not entry.is_symlink() and entry.name.startswith(".staging-"):
                shutil.rmtree(entry, ignore_errors=True)
                swept_gen = True
    if swept_gen:
        fsync_dir(generations_dir)


def _sweep_work_snapshots(work: Path) -> None:
    ops_dir = work / "ops"
    swept_snap = False
    if ops_dir.is_dir() and not ops_dir.is_symlink():
        for entry in list(ops_dir.iterdir()):
            if entry.is_dir() and not entry.is_symlink() and entry.name.startswith(".tmp-snap-"):
                shutil.rmtree(entry, ignore_errors=True)
                swept_snap = True
    if swept_snap:
        fsync_dir(ops_dir)


def _verify_generation_dir(
    gen_dir: Path,
    *,
    expected_run_id: str,
    expected_plan_sha256: str,
    pointer: Record | None = None,
) -> Record:
    if gen_dir.is_symlink() or not gen_dir.is_dir():
        raise ValueError(f"missing generation directory: {gen_dir}")
    manifest_path = gen_dir / "generation.json"
    sentinel_path = gen_dir / "COMMITTED"
    files_root = gen_dir / "files"
    for req in (manifest_path, sentinel_path):
        if req.is_symlink() or not req.is_file():
            raise ValueError(f"incomplete or torn generation (missing {req.name}): {gen_dir.name}")
    if files_root.is_symlink() or not files_root.is_dir():
        raise ValueError(f"missing files payload in generation: {gen_dir.name}")

    actual_manifest_sha = sha256_file(manifest_path)
    sentinel_sha = sentinel_path.read_text(encoding="utf-8").strip()
    if sentinel_sha != actual_manifest_sha:
        raise ValueError(f"generation sentinel mismatch in {gen_dir.name}")
    if pointer is not None and actual_manifest_sha != pointer["generation_sha256"]:
        raise ValueError(f"pointer manifest sha256 mismatch for {gen_dir.name}")

    manifest = read_json(manifest_path)
    if manifest.get("schema") != GENERATION_SCHEMA:
        raise ValueError(f"invalid generation schema in {gen_dir.name}")
    if manifest.get("gen_id") != gen_dir.name:
        raise ValueError(f"generation id mismatch: {manifest.get('gen_id')} != {gen_dir.name}")
    if manifest.get("run_id") != expected_run_id:
        raise ValueError(
            f"generation run_id mismatch: {manifest.get('run_id')} != {expected_run_id}"
        )
    if manifest.get("plan_sha256") != expected_plan_sha256:
        raise ValueError("generation plan_sha256 mismatch")

    if pointer is not None and any(
        manifest.get(key) != pointer[key] for key in ("seq", "progress", "content_sha256")
    ):
        raise ValueError(f"pointer metadata mismatch for {gen_dir.name}")

    expected_files: set[str] = set()
    entries: list[Record] = []
    for item in sequence(manifest["files"]):
        frec = record(item)
        rel = safe_relpath(string(frec["path"]))
        rel_s = rel.as_posix()
        if rel_s in expected_files:
            raise ValueError(f"duplicate file entry in generation manifest: {rel_s}")
        expected_files.add(rel_s)
        target = resolve_within(files_root, rel)
        if not target.is_file():
            raise ValueError(f"missing backed-up file in {gen_dir.name}: {rel_s}")
        expected_size = integer(frec["bytes"])
        expected_sha = validate_sha256(frec["sha256"])
        if target.stat().st_size != expected_size:
            raise ValueError(f"size mismatch in {gen_dir.name}: {rel_s}")
        if sha256_file(target) != expected_sha:
            raise ValueError(f"corrupted file in {gen_dir.name}: {rel_s}")
        entries.append({"path": rel_s, "sha256": expected_sha, "bytes": expected_size})

    if sha256_bytes(canonical_json(entries)) != validate_sha256(manifest["content_sha256"]):
        raise ValueError(f"content_sha256 mismatch in {gen_dir.name}")

    actual_on_disk = {rel.as_posix() for rel in _walk_regular_files(files_root)}
    extras = sorted(actual_on_disk - expected_files)
    if extras:
        raise ValueError(f"unmanifested files in {gen_dir.name}: {extras[0]}")
    for path in files_root.rglob("*"):
        if path.is_symlink():
            raise ValueError(
                f"symlink refused inside backup generation {gen_dir.name}: {path.name}"
            )

    plan_file = files_root / "ops" / "plan.json"
    if "ops/plan.json" not in expected_files or plan_file.is_symlink() or not plan_file.is_file():
        raise ValueError(f"missing ops/plan.json in backup generation {gen_dir.name}")
    raw_plan = read_json(plan_file)
    if sha256_bytes(canonical_json(raw_plan)) != expected_plan_sha256:
        raise ValueError(f"plan_sha256 mismatch in backup generation {gen_dir.name}")
    gen_plan = OpsPlan.from_file(plan_file, require_source=False)
    if gen_plan.run_id != expected_run_id:
        raise ValueError(
            f"plan run_id mismatch in backup generation {gen_dir.name}: "
            f"{gen_plan.run_id} != {expected_run_id}"
        )
    if gen_plan.plan_sha256() != expected_plan_sha256:
        raise ValueError(f"plan_sha256 mismatch in backup generation {gen_dir.name}")
    selected_posix = [PurePosixPath(p) for p in sorted(expected_files)]
    copied_map = {str(e["path"]): e for e in entries}
    for step in gen_plan.steps:
        _check_replay_progress_snapshot(files_root, step, selected_posix, files=copied_map)

    return manifest | {"generation_sha256": actual_manifest_sha}


class BackupStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.generations_dir = self.root / "generations"

    def _read_store_identity(self) -> Record:
        path = self.root / "store.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"backup store not initialized: {self.root}")
        raw = read_json(path)
        if raw.get("schema") != STORE_SCHEMA:
            raise ValueError("invalid backup store schema")
        validate_id(string(raw["run_id"]), "store run_id")
        validate_sha256(raw["plan_sha256"], "store plan_sha256")
        return raw

    def _read_pointer(self, name: str, store: Record) -> Record | None:
        path = self.root / name
        if not path.exists() and not path.is_symlink():
            return None
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"corrupted pointer {name} in backup store")
        ptr = read_json(path)
        if ptr.get("schema") != POINTER_SCHEMA:
            raise ValueError(f"invalid pointer schema in {name}")
        if ptr.get("run_id") != store["run_id"] or ptr.get("plan_sha256") != store["plan_sha256"]:
            raise ValueError(f"pointer identity mismatch in {name}")
        validate_sha256(ptr.get("generation_sha256"), f"{name} generation_sha256")
        validate_sha256(ptr.get("content_sha256"), f"{name} content_sha256")
        integer(ptr.get("seq"))
        progress_tuple(ptr.get("progress"))
        validate_id(string(ptr.get("gen_id")), "generation")
        return ptr

    def _protected_path(self) -> Path:
        return self.root / ".protected-generations.json"

    def _read_leases_unlocked(self) -> dict[str, list[str]]:
        path = self._protected_path()
        if path.is_symlink() or not path.is_file():
            return {}
        raw = read_json(path)
        leases: dict[str, list[str]] = {}
        if "leases" in raw:
            raw_leases = record(raw["leases"])
            for gen_id, raw_ids in raw_leases.items():
                ids = [string(item) for item in sequence(raw_ids)]
                if ids:
                    leases[validate_id(gen_id, "generation")] = ids
        elif "generations" in raw:
            for item in sequence(raw.get("generations", [])):
                gen_id = validate_id(string(item), "generation")
                leases[gen_id] = ["legacy"]
        return leases

    def _write_leases_unlocked(self, leases: dict[str, list[str]]) -> None:
        cleaned = {gen_id: list(ids) for gen_id, ids in sorted(leases.items()) if ids}
        durable_write_json(self._protected_path(), {"leases": cleaned})

    def _read_protected_unlocked(self) -> set[str]:
        return set(self._read_leases_unlocked())

    def protected_generations(self) -> set[str]:
        if not self.root.is_dir():
            return set()
        with (self.root / ".lock").open("ab") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            return self._read_protected_unlocked()

    def protect_generation(self, gen_id: str, *, lease_id: str | None = None) -> str:
        validate_id(gen_id, "generation")
        token = uuid.uuid4().hex if lease_id is None else string(lease_id)
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("ab") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            leases = self._read_leases_unlocked()
            gen_leases = leases.setdefault(gen_id, [])
            if token not in gen_leases:
                gen_leases.append(token)
            self._write_leases_unlocked(leases)
        return token

    def unprotect_generation(self, gen_id: str, lease_id: str | None = None) -> None:
        validate_id(gen_id, "generation")
        if not self.root.is_dir():
            return
        with (self.root / ".lock").open("ab") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            leases = self._read_leases_unlocked()
            gen_leases = leases.get(gen_id)
            if not gen_leases:
                return
            changed = False
            if lease_id is not None:
                token = string(lease_id)
                if token in gen_leases:
                    gen_leases.remove(token)
                    changed = True
            else:
                gen_leases.pop()
                changed = True
            if changed:
                if not gen_leases:
                    leases.pop(gen_id, None)
                self._write_leases_unlocked(leases)

    def verify_if_committed(
        self,
        *,
        expected_run_id: str | None = None,
        expected_plan_sha256: str | None = None,
    ) -> Record | None:
        store_path = self.root / "store.json"
        if not store_path.exists() and not store_path.is_symlink():
            return None
        store = self._read_store_identity()
        run_id = string(store["run_id"])
        plan_sha = string(store["plan_sha256"])
        if expected_run_id is not None and run_id != expected_run_id:
            raise ValueError(f"store run_id mismatch: {run_id} != {expected_run_id}")
        if expected_plan_sha256 is not None and plan_sha != expected_plan_sha256:
            raise ValueError("store plan_sha256 mismatch")
        cur_path = self.root / "current.json"
        prev_path = self.root / "previous.json"
        if (
            not cur_path.exists()
            and not cur_path.is_symlink()
            and not prev_path.exists()
            and not prev_path.is_symlink()
        ):
            return None
        return self.verify(
            expected_run_id=expected_run_id,
            expected_plan_sha256=expected_plan_sha256,
        )

    def backup(
        self,
        work_root: Path,
        *,
        selection: ArtifactSelection,
        reason: str = "manual",
        keep_generations: int = 2,
        live_retry: int = 0,
        deadline: Deadline = None,
        frozen_files: dict[str, bytes] | None = None,
        restricted_subtrees: dict[str, frozenset[str]] | None = None,
        _fault_hook: Callable[[str, Path], None] | None = None,
    ) -> Record:
        if type(live_retry) is not int or live_retry < 0:
            raise ValueError("live_retry must be a nonnegative integer")
        attempts = live_retry + 1
        for attempt in range(attempts):
            dl = resolve_deadline(deadline)
            if dl is not None and now() >= dl:
                raise TimeoutError("shutdown deadline exceeded during backup")
            try:
                return self._backup_once(
                    work_root,
                    selection=selection,
                    reason=reason,
                    keep_generations=keep_generations,
                    deadline=deadline,
                    frozen_files=frozen_files,
                    restricted_subtrees=restricted_subtrees,
                    _fault_hook=_fault_hook,
                )
            except (FileNotFoundError, ValueError) as exc:
                is_transient = isinstance(
                    exc, (FileNotFoundError, _MissingArtifact, ConcurrentWriteError)
                ) or ("source file changed during copy" in str(exc))
                if not is_transient or attempt + 1 >= attempts:
                    raise
        raise ValueError("backup failed after retries")

    def _backup_once(
        self,
        work_root: Path,
        *,
        selection: ArtifactSelection,
        reason: str = "manual",
        keep_generations: int = 2,
        deadline: Deadline = None,
        frozen_files: dict[str, bytes] | None = None,
        restricted_subtrees: dict[str, frozenset[str]] | None = None,
        _fault_hook: Callable[[str, Path], None] | None = None,
    ) -> Record:
        if type(keep_generations) is not int or keep_generations < 2:
            raise ValueError("keep_generations must be >= 2 to preserve previous known-good")
        dl = resolve_deadline(deadline)
        if dl is not None and now() >= dl:
            raise TimeoutError("shutdown deadline exceeded during backup")
        normalized_frozen: dict[str, bytes] | None = None
        if frozen_files is not None:
            normalized_frozen = {
                safe_relpath(k).as_posix(): bytes(v) for k, v in frozen_files.items()
            }
        work = work_root.resolve()
        check_separate_roots(work, self.root)

        stage_manifest = read_json(work / "ops" / "stage-manifest.json")
        if stage_manifest.get("schema") != STAGE_SCHEMA:
            raise ValueError("invalid work_root stage-manifest schema")
        run_id = validate_id(string(stage_manifest["run_id"]), "run_id")
        plan_sha = validate_sha256(stage_manifest["plan_sha256"], "plan_sha256")
        plan, state = _snapshot_metadata(work, stage_manifest)
        steps = record(state["steps"])
        logs = tuple(
            step.log_path(integer(receipt.get("attempts")))
            for step in plan.steps
            if step.implicit_log
            and (receipt := record(steps.get(step.id, {}))).get("status") == "completed"
        )
        if logs:
            selection = replace(selection, include=selection.include + logs)
        selected = select_artifacts(
            work,
            selection,
            include_ops_metadata=True,
            restricted_subtrees=restricted_subtrees,
        )
        # Defer a known final checkpoint before paying for a large copy. Only staged progress commits.
        _check_snapshot(work, plan, state, selected, frozen_files=normalized_frozen)

        self.root.mkdir(parents=True, exist_ok=True)
        self.generations_dir.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("ab") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            _sweep_store_staging(self.generations_dir)
            store_path = self.root / "store.json"
            initialized = store_path.exists() or store_path.is_symlink()
            if initialized:
                store = self._read_store_identity()
                if store["run_id"] != run_id or store["plan_sha256"] != plan_sha:
                    raise ValueError(
                        f"backup store identity mismatch: store=({store['run_id']}, "
                        f"{store['plan_sha256']}) != work=({run_id}, {plan_sha})"
                    )
            else:
                store = {
                    "schema": STORE_SCHEMA,
                    "run_id": run_id,
                    "plan_sha256": plan_sha,
                    "created_utc": utc_now(),
                }

            current_ptr = self._read_pointer("current.json", store)
            if current_ptr is None and self._read_pointer("previous.json", store) is not None:
                raise ValueError("missing current backup pointer, preserve previous for recovery")
            existing_seqs = [
                int(parts[1])
                for p in self.generations_dir.iterdir()
                if p.is_dir()
                and p.name.startswith("gen-")
                and len(parts := p.name.split("-")) >= 3
                and parts[1].isdigit()
            ]
            next_seq = max(existing_seqs, default=0) + 1
            if current_ptr is not None:
                _verify_generation_dir(
                    self.generations_dir / string(current_ptr["gen_id"]),
                    expected_run_id=run_id,
                    expected_plan_sha256=plan_sha,
                    pointer=current_ptr,
                )
                next_seq = max(next_seq, integer(current_ptr["seq"]) + 1)

            staging = Path(
                tempfile.mkdtemp(prefix=f".staging-{next_seq:06d}-", dir=self.generations_dir)
            )
            files_dir = staging / "files"
            files_dir.mkdir(parents=True, exist_ok=True)
            copied_entries: list[Record] = []
            total_bytes = 0
            try:
                # Hold a workspace-level snapshot lock across sweep, hardlink creation, copy, and cleanup.
                with (work / ".ops-snapshot.lock").open("ab") as snap_lock:
                    fcntl.flock(snap_lock.fileno(), fcntl.LOCK_EX)
                    _sweep_work_snapshots(work)
                    snap_dir = Path(tempfile.mkdtemp(prefix=".tmp-snap-", dir=work / "ops"))
                    try:
                        # Pin rotating checkpoint files via same-FS hardlink before slow cross-FS copy/fsync.
                        pinned_sources: dict[PurePosixPath, Path] = {}
                        for idx, rel in enumerate(selected):
                            if rel.suffix == ".pt":
                                src = resolve_within(work, rel)
                                snap_target = snap_dir / f"{idx:06d}-{rel.name}"
                                try:
                                    os.link(src, snap_target)
                                    pinned_sources[rel] = snap_target
                                except OSError:
                                    pass

                        copy_order = sorted(
                            selected,
                            key=lambda rel: (
                                0
                                if rel.suffix == ".pt"
                                else 1
                                if not rel.as_posix().startswith("inputs/")
                                else 2,
                                rel,
                            ),
                        )
                        for idx, rel in enumerate(copy_order):
                            dl = resolve_deadline(deadline)
                            if dl is not None and now() >= dl:
                                raise TimeoutError("shutdown deadline exceeded during backup copy")
                            rel_s = rel.as_posix()
                            dst = files_dir / Path(*rel.parts)
                            if normalized_frozen is not None and rel_s in normalized_frozen:
                                payload = normalized_frozen[rel_s]
                                durable_write_bytes(dst, payload)
                                digest, size = sha256_bytes(payload), len(payload)
                            else:
                                src = pinned_sources.get(rel) or resolve_within(work, rel)
                                digest, size = copy_file_durable(src, dst, deadline=deadline)
                            copied_entries.append({"path": rel_s, "sha256": digest, "bytes": size})
                            total_bytes += size
                            if _fault_hook is not None and idx == 0:
                                _fault_hook("mid_copy", staging)
                    finally:
                        shutil.rmtree(snap_dir, ignore_errors=True)

                copied_entries.sort(key=lambda item: string(item["path"]))

                if _fault_hook is not None:
                    _fault_hook("after_copy_before_manifest", staging)

                if read_json(files_dir / "ops" / "stage-manifest.json") != stage_manifest:
                    raise ValueError("stage manifest changed during backup")
                files = {string(item["path"]): item for item in copied_entries}
                plan, state = _snapshot_metadata(files_dir, stage_manifest)
                verify_staged_inputs(files_dir, stage_manifest, files)
                _check_snapshot(files_dir, plan, state, selected, files)
                progress = _state_progress(files_dir, plan, state)
                if current_ptr is not None and progress < progress_tuple(current_ptr["progress"]):
                    raise ValueError(
                        f"backup progress regression: staged progress {progress} is behind store current"
                    )

                if not initialized:
                    durable_write_json(store_path, store)
                content_sha = sha256_bytes(canonical_json(copied_entries))
                if (
                    current_ptr is not None
                    and current_ptr["content_sha256"] == content_sha
                    and progress_tuple(current_ptr["progress"]) == progress
                ):
                    shutil.rmtree(staging)
                    return {
                        "status": "unchanged",
                        "gen_id": current_ptr["gen_id"],
                        "seq": current_ptr["seq"],
                        "run_id": run_id,
                        "content_sha256": content_sha,
                        "files": len(copied_entries),
                        "bytes": total_bytes,
                    }

                gen_id = f"gen-{next_seq:06d}-{content_sha[:12]}"
                created = utc_now()
                encoded_progress = encode_progress(progress)
                gen_manifest: Record = {
                    "schema": GENERATION_SCHEMA,
                    "gen_id": gen_id,
                    "seq": next_seq,
                    "run_id": run_id,
                    "plan_sha256": plan_sha,
                    "code_fingerprint": stage_manifest["code_fingerprint"],
                    "external_pins": stage_manifest.get("external_pins", {}),
                    "progress": encoded_progress,
                    "reason": reason,
                    "created_utc": created,
                    "content_sha256": content_sha,
                    "total_bytes": total_bytes,
                    "files": copied_entries,
                }
                manifest_path = durable_write_json(staging / "generation.json", gen_manifest)

                # Read-back verification before committing.
                for frec in copied_entries:
                    dl = resolve_deadline(deadline)
                    if dl is not None and now() >= dl:
                        raise TimeoutError("shutdown deadline exceeded during backup verification")
                    rel = safe_relpath(string(frec["path"]))
                    target = resolve_within(files_dir, rel)
                    if target.stat().st_size != integer(frec["bytes"]):
                        raise ValueError(f"staged backup size verification failed: {rel}")
                    if sha256_file(target) != string(frec["sha256"]):
                        raise ValueError(f"staged backup sha256 verification failed: {rel}")

                manifest_sha = sha256_file(manifest_path)
                durable_write_bytes(staging / "COMMITTED", (manifest_sha + "\n").encode("utf-8"))

                if _fault_hook is not None:
                    _fault_hook("after_manifest_before_rename", staging)

                final_dir = self.generations_dir / gen_id
                if final_dir.exists():
                    raise ValueError(f"target generation already exists: {gen_id}")
                os.rename(staging, final_dir)
                fsync_dir(self.generations_dir)

                if _fault_hook is not None:
                    _fault_hook("after_rename_before_pointer", final_dir)

                new_ptr: Record = {
                    "schema": POINTER_SCHEMA,
                    "gen_id": gen_id,
                    "seq": next_seq,
                    "run_id": run_id,
                    "plan_sha256": plan_sha,
                    "progress": encoded_progress,
                    "generation_sha256": manifest_sha,
                    "content_sha256": content_sha,
                    "created_utc": created,
                }
                if current_ptr is not None:
                    durable_write_json(self.root / "previous.json", current_ptr)
                durable_write_json(self.root / "current.json", new_ptr)

                self._prune(
                    keep_generations,
                    new_ptr,
                    current_ptr,
                    extra_protected=self._read_protected_unlocked(),
                )
                return {
                    "status": "backed_up",
                    "gen_id": gen_id,
                    "seq": next_seq,
                    "run_id": run_id,
                    "plan_sha256": plan_sha,
                    "progress": encoded_progress,
                    "content_sha256": content_sha,
                    "files": len(copied_entries),
                    "bytes": total_bytes,
                    "reason": reason,
                }
            except BaseException:
                if _fault_hook is None:
                    shutil.rmtree(staging, ignore_errors=True)
                raise

    def _prune(
        self,
        keep_generations: int,
        current_ptr: Record,
        previous_ptr: Record | None,
        extra_protected: set[str] | None = None,
    ) -> None:
        protected = {string(current_ptr["gen_id"])}
        if previous_ptr is not None:
            protected.add(string(previous_ptr["gen_id"]))
        if extra_protected:
            protected.update(extra_protected)
        committed = sorted(
            p.name
            for p in self.generations_dir.iterdir()
            if p.is_dir() and not p.is_symlink() and p.name.startswith("gen-")
        )
        removable = [name for name in committed if name not in protected]
        kept_protected = len(protected.intersection(committed))
        allowed_unprotected = max(0, keep_generations - kept_protected)
        excess = len(removable) - allowed_unprotected
        for name in removable[: max(0, excess)]:
            shutil.rmtree(self.generations_dir / name)
        fsync_dir(self.generations_dir)

    def verify(
        self,
        *,
        generation: str | None = None,
        expected_run_id: str | None = None,
        expected_plan_sha256: str | None = None,
    ) -> Record:
        store = self._read_store_identity()
        run_id = string(store["run_id"])
        plan_sha = string(store["plan_sha256"])
        if expected_run_id is not None and run_id != expected_run_id:
            raise ValueError(f"store run_id mismatch: {run_id} != {expected_run_id}")
        if expected_plan_sha256 is not None and plan_sha != expected_plan_sha256:
            raise ValueError("store plan_sha256 mismatch")

        pointer: Record | None = None
        if generation is None:
            ptr = self._read_pointer("current.json", store)
            if ptr is None:
                raise ValueError(f"backup store has no committed generation: {self.root}")
            gen_id = string(ptr["gen_id"])
            pointer = ptr
        else:
            gen_id = validate_id(generation, "generation")
            for ptr_name in ("current.json", "previous.json"):
                try:
                    ptr = self._read_pointer(ptr_name, store)
                except ValueError:
                    continue
                if ptr is not None and ptr["gen_id"] == gen_id:
                    pointer = ptr
                    break

        return _verify_generation_dir(
            self.generations_dir / gen_id,
            expected_run_id=run_id,
            expected_plan_sha256=plan_sha,
            pointer=pointer,
        )

    def inspect(self) -> Record:
        if not (self.root / "store.json").exists():
            return {"status": "uninitialized", "backup_root": str(self.root), "generations": []}
        store = self._read_store_identity()
        run_id = string(store["run_id"])
        plan_sha = string(store["plan_sha256"])
        current_id: str | None = None
        previous_id: str | None = None
        pointers: dict[str, Record] = {}
        pointer_errors: dict[str, str] = {}
        for name in ("current.json", "previous.json"):
            try:
                ptr = self._read_pointer(name, store)
                if ptr is not None:
                    gen = string(ptr["gen_id"])
                    if gen in pointers:
                        pointer_errors[name] = "current and previous point to the same generation"
                        continue
                    pointers[gen] = ptr
                    if name == "current.json":
                        current_id = string(ptr["gen_id"])
                    else:
                        previous_id = string(ptr["gen_id"])
            except ValueError as exc:
                pointer_errors[name] = str(exc)

        if current_id is None:
            pointer_errors.setdefault("current.json", "missing current backup pointer")
        gens: list[Record] = []
        orphaned_staging: list[str] = []
        if self.generations_dir.is_dir():
            for entry in sorted(self.generations_dir.iterdir()):
                if entry.name.startswith(".staging-"):
                    orphaned_staging.append(entry.name)
                    continue
                if not entry.is_dir() or not entry.name.startswith("gen-"):
                    continue
                try:
                    verified = _verify_generation_dir(
                        entry,
                        expected_run_id=run_id,
                        expected_plan_sha256=plan_sha,
                        pointer=pointers.get(entry.name),
                    )
                    gens.append(
                        {
                            "gen_id": entry.name,
                            "verified": True,
                            "seq": verified["seq"],
                            "progress": verified["progress"],
                            "reason": verified["reason"],
                            "created_utc": verified["created_utc"],
                            "files": len(sequence(verified["files"])),
                            "total_bytes": verified["total_bytes"],
                        }
                    )
                except (ValueError, OSError, KeyError) as exc:
                    gens.append({"gen_id": entry.name, "verified": False, "error": str(exc)})
        for name, gen_id in (("current.json", current_id), ("previous.json", previous_id)):
            if gen_id is not None and not any(g["gen_id"] == gen_id for g in gens):
                pointer_errors[name] = f"missing generation {gen_id}"
        healthy = not pointer_errors and all(g["verified"] for g in gens)
        return {
            "status": "ok" if healthy else "degraded",
            "backup_root": str(self.root),
            "run_id": run_id,
            "plan_sha256": plan_sha,
            "current": current_id,
            "previous": previous_id,
            "pointer_errors": cast(Record, pointer_errors),
            "orphaned_staging": orphaned_staging,
            "generations": gens,
        }

    def restore(
        self,
        dest_work_root: Path,
        *,
        generation: str | None = None,
        expected_run_id: str | None = None,
        expected_plan_sha256: str | None = None,
        external_bindings: dict[str, Path] | None = None,
        repo_root: Path | None = None,
        allow_code_change: bool = False,
    ) -> Record:
        dest = dest_work_root.resolve()
        check_separate_roots(dest, self.root)
        if dest.exists() and any(dest.iterdir()):
            raise ValueError(f"refusing to restore into non-empty work root: {dest}")

        try:
            verified = self.verify(
                generation=generation,
                expected_run_id=expected_run_id,
                expected_plan_sha256=expected_plan_sha256,
            )
        except ValueError as exc:
            if generation is None:
                info = self.inspect()
                prev = info.get("previous")
                good_prev = [
                    string(record(g)["gen_id"])
                    for g in sequence(info.get("generations", []))
                    if record(g).get("verified") is True and record(g).get("gen_id") == prev
                ]
                if good_prev:
                    raise ValueError(
                        f"{exc}; previous known-good generation {good_prev[0]!r} is intact "
                        f"(restore explicitly with --generation {good_prev[0]})"
                    ) from exc
            raise

        gen_id = string(verified["gen_id"])
        run_id = string(verified["run_id"])
        plan_sha = string(verified["plan_sha256"])

        gen_fp = record(verified["code_fingerprint"])
        live_fp = code_fingerprint(repo_root)
        if not allow_code_change:
            if live_fp["source_sha256"] != gen_fp["source_sha256"]:
                raise ValueError(
                    "code fingerprint mismatch on restore: backup source_sha256 "
                    f"{gen_fp['source_sha256']} != live {live_fp['source_sha256']}"
                )
            if live_fp["uv_lock_sha256"] != gen_fp["uv_lock_sha256"]:
                raise ValueError("uv.lock mismatch on restore")

        external_pins = record(verified.get("external_pins", {}))
        resolved_bindings: dict[str, Record] = {}
        supplied = external_bindings or {}
        for name, pin_raw in external_pins.items():
            pin = record(pin_raw)
            if name not in supplied:
                raise ValueError(
                    f"restore requires explicit --input {name}=<path> for external pinned input"
                )
            candidate = supplied[name].resolve()
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError(f"missing external input {name!r}: {candidate}")
            expected_size = integer(pin["bytes"])
            expected_sha = validate_sha256(pin["sha256"])
            if candidate.stat().st_size != expected_size:
                raise ValueError(f"size mismatch for rebound external input {name!r}: {candidate}")
            if sha256_file(candidate) != expected_sha:
                raise ValueError(
                    f"sha256 mismatch for rebound external input {name!r}: {candidate}"
                )
            resolved_bindings[name] = {
                "path": str(candidate),
                "sha256": expected_sha,
                "bytes": expected_size,
            }

        gen_files = self.generations_dir / gen_id / "files"
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp_dest = Path(tempfile.mkdtemp(prefix=f".restore-{dest.name}-", dir=dest.parent))
        try:
            restored_count = 0
            for item in sequence(verified["files"]):
                frec = record(item)
                rel = safe_relpath(string(frec["path"]))
                src = resolve_within(gen_files, rel)
                dst = temp_dest / Path(*rel.parts)
                digest, size = copy_file_durable(src, dst)
                if size != integer(frec["bytes"]) or digest != string(frec["sha256"]):
                    raise ValueError(f"restore verification failed for {rel.as_posix()}")
                restored_count += 1

            durable_write_json(
                temp_dest / "ops" / "host-bindings.json",
                {
                    "schema": HOST_BINDINGS_SCHEMA,
                    "run_id": run_id,
                    "bindings": cast(Record, resolved_bindings),
                },
            )
            durable_write_json(
                temp_dest / "ops" / "status.json",
                {
                    "schema": "bitdraft-ops-status-v1",
                    "run_id": run_id,
                    "plan_sha256": plan_sha,
                    "state": "restored",
                    "updated_utc": utc_now(),
                    "restored_from": gen_id,
                    "completed_steps": [
                        sid
                        for sid, sraw in record(
                            read_json(temp_dest / "ops" / "state.json")["steps"]
                        ).items()
                        if record(sraw).get("status") == "completed"
                    ],
                    "current_step": None,
                    "latest_backup": gen_id,
                    "error": None,
                },
            )
            if dest.exists():
                dest.rmdir()
            os.rename(temp_dest, dest)
            fsync_dir(dest.parent)
            return {
                "status": "restored",
                "work_root": str(dest),
                "backup_root": str(self.root),
                "gen_id": gen_id,
                "seq": verified["seq"],
                "run_id": run_id,
                "plan_sha256": plan_sha,
                "progress": verified["progress"],
                "restored_files": restored_count,
                "external_bindings": len(resolved_bindings),
            }
        except BaseException:
            shutil.rmtree(temp_dest, ignore_errors=True)
            raise
