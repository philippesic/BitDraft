from __future__ import annotations

import errno
import hashlib
import os
import platform
import re
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from bitdraft.clock import now
from bitdraft.config import project_root
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    boolean,
    canonical_json,
    integer,
    number,
    parse_json,
    read_json,
    record,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)

PLAN_SCHEMA = "bitdraft-ops-plan-v1"
STAGE_SCHEMA = "bitdraft-ops-stage-v1"
HOST_BINDINGS_SCHEMA = "bitdraft-ops-bindings-v1"
STATE_SCHEMA = "bitdraft-ops-state-v1"

ALLOWED_COMMANDS: frozenset[str] = frozenset(
    {
        "select-retrain",
        "write-bank",
        "capture",
        "replay-tokens",
        "replay-fuse",
        "fuse",
        "train",
        "eval-dev",
        "shortlist",
        "shortlist-verify",
        "a8-export",
        "a8-verify",
        "replay-agreement",
        "wsp-polish",
        "wsp-export",
        "wsp-verify",
        "compare",
        "live",
        "calibrate-depth",
        "verify-sampler",
        "verify-greedy",
        "prepare-gate",
        "gate-verdict",
        "freeze-isolation",
        "audit-isolation",
        "suite13",
        "suite13-v2",
        "local-runtime",
        "build-helpers",
    }
)

CKPT_RE = re.compile(r"^step-(\d+)\.pt$")
SHARD_RE = re.compile(r"^streams-(\d+)\.json$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
TRAIN_PATH_FIELDS: tuple[str, ...] = (
    "source",
    "baseline",
    "frozen_baseline",
    "vocabulary",
    "corpus",
    "dev_corpus",
    "calibration_corpus",
    "table_quantizer",
    "parent",
    "clearance_bundle",
    "calibration_clearance_bundle",
)
ALLOWED_CONFIG_PIN_KEYS: frozenset[str] = frozenset((*TRAIN_PATH_FIELDS, "development.corpus"))
DATAGEN_PROGRESS_COMMANDS: frozenset[str] = frozenset(
    {"write-bank", "replay-tokens", "replay-fuse", "capture"}
)
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SECRET_ENV_RE = re.compile(
    r"(?i)(?:SECRET|PASSWORD|PASSWD|PRIVATE_KEY|API_KEY|ACCESS_KEY|CREDENTIAL|AUTH|TOKEN)"
)
SENSITIVE_NAME_RE = re.compile(
    r"(?i)(?:^\.env(?:\..+)?$|^credentials.*\.json$|^service[-_]account.*\.json$"
    r"|^id_(?:rsa|ed25519|ecdsa)(?:\.pub)?$|^\.netrc$|\.pem$|\.key$|\.p12$|\.pfx$|secret)"
)
SECRET_CONTENT_RE = re.compile(
    rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"
    rb"|\bgh[pousr]_[A-Za-z0-9]{30,}"
    rb"|\bsk-[A-Za-z0-9]{32,}"
    rb"|\bAKIA[A-Z0-9]{16}\b"
)
CONTENT_SCAN_MAX_BYTES = 1_048_576
COPY_CHUNK_BYTES = 1_048_576

PLAN_KEYS = frozenset({"schema", "run_id", "description", "inputs", "steps", "backup", "policy"})
INPUT_KEYS = frozenset({"name", "source", "mode", "dest", "sha256", "bytes", "kind"})
STEP_KEYS = frozenset(
    {
        "id",
        "kind",
        "command",
        "args",
        "config",
        "config_pins",
        "output",
        "expected_outputs",
        "completion_check",
        "capture_stdout",
        "env",
        "backup_after",
        "clean_incomplete_output",
    }
)
BACKUP_KEYS = frozenset(
    {
        "artifacts",
        "keep_generations",
        "on_checkpoint",
        "on_shard",
        "shard_backup_every",
        "poll_seconds",
    }
)
ARTIFACT_KEYS = frozenset({"include", "exclude", "required", "latest_only", "max_bytes"})
POLICY_KEYS = frozenset(
    {
        "require_clean_git",
        "allow_code_change_on_resume",
        "threads",
        "grace_seconds",
        "shutdown_budget_seconds",
    }
)


def latest_checkpoint(step_out: Path) -> tuple[int, Path] | None:
    ckpt_dir = step_out / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for path in sorted(ckpt_dir.iterdir()):
        if path.is_symlink() or not path.is_file():
            continue
        match = CKPT_RE.fullmatch(path.name)
        if match is None:
            continue
        step_num = int(match.group(1))
        if best is None or step_num > best[0]:
            best = (step_num, path)
    return best


def _replay_progress_record_complete(step_out: Path, row: Record) -> bool:
    has_payload_refs = "metadata" in row or "files" in row
    if not has_payload_refs:
        return True
    base = step_out.resolve()
    if "metadata" in row:
        raw_meta = row["metadata"]
        meta_path_raw = (
            string(raw_meta) if isinstance(raw_meta, str) else string(record(raw_meta)["path"])
        )
        candidate = Path(meta_path_raw)
        resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
        if resolved.is_symlink() or not resolved.is_file() or resolved.stat().st_size == 0:
            return False
    for item in sequence(row.get("files", [])):
        raw_path = string(item) if isinstance(item, str) else string(record(item)["path"])
        candidate = Path(raw_path)
        resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
        if resolved.is_symlink() or not resolved.is_file() or resolved.stat().st_size == 0:
            return False
    return True


def step_shard_progress(step_out: Path) -> int:
    if step_out.is_symlink() or not step_out.is_dir():
        return 0
    shard_count = 0
    shards_dir = step_out / "shards"
    if shards_dir.is_dir() and not shards_dir.is_symlink():
        for entry in shards_dir.iterdir():
            if (
                not entry.is_symlink()
                and entry.is_file()
                and SHARD_RE.fullmatch(entry.name) is not None
                and entry.stat().st_size > 0
            ):
                shard_count += 1
    progress_json_count = 0
    prog_json = step_out / "progress.json"
    if prog_json.is_file() and not prog_json.is_symlink():
        try:
            raw = read_json(prog_json)
            rows = (
                sequence(raw["records"])
                if "records" in raw
                else sequence(raw["rows"])
                if "rows" in raw
                else []
            )
            for item in rows:
                if not _replay_progress_record_complete(step_out, record(item)):
                    break
                progress_json_count += 1
        except (OSError, ValueError):
            progress_json_count = 0
    progress_jsonl_count = 0
    prog_jsonl = step_out / "progress.jsonl"
    if prog_jsonl.is_file() and not prog_jsonl.is_symlink():
        try:
            for line in prog_jsonl.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    parsed_row = record(parse_json(stripped))
                except ValueError:
                    continue
                if not _replay_progress_record_complete(step_out, parsed_row):
                    break
                progress_jsonl_count += 1
        except OSError:
            progress_jsonl_count = 0
    return max(shard_count, progress_json_count, progress_jsonl_count)


class ConcurrentWriteError(ValueError):
    def __init__(self, path: Path, message: str) -> None:
        super().__init__(message)
        self.path = path


Deadline = float | Callable[[], float | None] | None


class ShutdownDeadline:
    def __init__(self, deadline: float | None = None) -> None:
        self._deadline: float | None = deadline

    def get(self) -> float | None:
        return self._deadline

    def tighten(self, deadline: float) -> float:
        cur = self._deadline
        if cur is None or deadline < cur:
            self._deadline = deadline
            return deadline
        return cur

    def __call__(self) -> float | None:
        return self._deadline


def resolve_deadline(deadline: Deadline) -> float | None:
    if deadline is None:
        return None
    if callable(deadline):
        return deadline()
    return deadline


def target_updates_from_config(cfg: Record) -> int:
    if "budget" in cfg:
        return integer(record(cfg["budget"])["updates"])
    return integer(cfg.get("updates", 1000))


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
    finally:
        os.close(fd)


def durable_write_json(path: Path, value: object, indent: int | None = 2) -> Path:
    written = write_json(path, value, indent=indent)
    fsync_dir(written.parent)
    return written


def durable_write_bytes(path: Path, payload: bytes) -> Path:
    written = atomic_write_bytes(path, payload)
    fsync_dir(written.parent)
    return written


def validate_id(value: str, label: str) -> str:
    if not SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def validate_sha256(value: object, label: str = "sha256") -> str:
    digest = string(value)
    if not HEX64_RE.fullmatch(digest):
        raise ValueError(f"invalid {label}: expected 64 lowercase hex chars")
    return digest


def safe_relpath(raw: str) -> PurePosixPath:
    if not isinstance(raw, str) or not raw or "\x00" in raw or "\\" in raw:
        raise ValueError(f"invalid relative path: {raw!r}")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError(f"absolute path refused: {raw!r}")
    rel = PurePosixPath(raw)
    if not rel.parts or any(part in {"", ".", ".."} for part in rel.parts):
        raise ValueError(f"unsafe relative path: {raw!r}")
    return rel


def resolve_within(root: Path, rel: str | PurePosixPath) -> Path:
    base = root.resolve()
    posix = safe_relpath(rel) if isinstance(rel, str) else safe_relpath(rel.as_posix())
    current = base
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlink refused inside managed root: {current}")
    resolved = current.resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"path escaped managed root: {rel}")
    return resolved


def check_separate_roots(work_root: Path, backup_root: Path) -> None:
    work = work_root.resolve()
    backup = backup_root.resolve()
    if work == backup or work.is_relative_to(backup) or backup.is_relative_to(work):
        raise ValueError(
            f"backup root ({backup}) must be strictly separate from work root ({work})"
        )


def check_not_sensitive(rel: PurePosixPath, path: Path) -> None:
    if any(SENSITIVE_NAME_RE.search(part) for part in rel.parts):
        raise ValueError(f"refused sensitive filename: {rel.as_posix()}")
    if path.is_file():
        size = path.stat().st_size
        if size <= CONTENT_SCAN_MAX_BYTES:
            data = path.read_bytes()
            if SECRET_CONTENT_RE.search(data):
                raise ValueError(f"refused file containing secret material: {rel.as_posix()}")


def validate_env_overrides(raw: object) -> dict[str, str]:
    obj = record(raw)
    cleaned: dict[str, str] = {}
    for key, val in obj.items():
        if not ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"invalid environment variable name: {key!r}")
        if SECRET_ENV_RE.search(key):
            raise ValueError(f"refused secret-like environment variable in plan: {key!r}")
        if not isinstance(val, str) or "\n" in val or "\r" in val or "\x00" in val:
            raise ValueError(f"invalid environment variable value for {key!r}")
        cleaned[key] = val
    return cleaned


def copy_file_durable(src: Path, dst: Path, *, deadline: Deadline = None) -> tuple[str, int]:
    dl = resolve_deadline(deadline)
    if dl is not None and now() >= dl:
        raise TimeoutError(f"shutdown deadline exceeded before copying {src}")
    if src.is_symlink():
        raise ValueError(f"symlink refused: {src}")
    if not src.exists():
        raise FileNotFoundError(src)
    if not src.is_file():
        raise ValueError(f"expected regular file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    written = 0
    tmp = dst.parent / f".tmp-{os.getpid()}-{dst.name}"
    try:
        with src.open("rb") as reader:
            before = os.fstat(reader.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"expected regular file: {src}")
            with tmp.open("wb") as writer:
                while True:
                    dl = resolve_deadline(deadline)
                    if dl is not None and now() >= dl:
                        raise TimeoutError(f"shutdown deadline exceeded while copying {src}")
                    chunk = reader.read(COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    writer.write(chunk)
                    written += len(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            after = os.fstat(reader.fileno())
        if (
            written != before.st_size
            or after.st_size != before.st_size
            or after.st_mtime_ns != before.st_mtime_ns
        ):
            raise ConcurrentWriteError(src, f"source file changed during copy: {src}")
        os.chmod(tmp, stat.S_IMODE(before.st_mode))
        os.replace(tmp, dst)
        fsync_dir(dst.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return hasher.hexdigest(), written


def code_fingerprint(repo_root: Path | None = None) -> Record:
    root = project_root(repo_root).resolve()
    entries: list[str] = []
    targets: list[Path] = []
    for folder, suffixes in (
        ("bitdraft", (".py", ".json", ".jinja")),
        ("native", (".cpp", ".h", ".hpp", ".c", ".txt")),
    ):
        base = root / folder
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or "__pycache__" in path.parts
                    or path.suffix not in suffixes
                ):
                    continue
                targets.append(path)
    for folder in ("native/glimmer", "glimmer/workflows"):
        targets.extend(
            path
            for path in (root / folder).rglob("*")
            if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
        )
    for top in ("pyproject.toml", "uv.lock", "glimmer/workflows.sha256"):
        candidate = root / top
        if candidate.is_file() and not candidate.is_symlink():
            targets.append(candidate)

    for path in sorted(set(targets), key=lambda p: p.relative_to(root).as_posix()):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        digest = sha256_file(path)
        entries.append(f"{rel}\0{size}\0{digest}\n")
    source_sha = sha256_bytes("".join(entries).encode("utf-8"))

    uv_lock = root / "uv.lock"
    uv_lock_sha = sha256_file(uv_lock) if uv_lock.is_file() and not uv_lock.is_symlink() else None

    git_commit: str | None = None
    git_dirty: bool | None = None
    if (root / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode == 0 and head.stdout.strip():
            git_commit = head.stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        )
        if status.returncode == 0:
            git_dirty = bool(status.stdout.strip())

    py_ver = platform.python_version()
    plat = f"{sys.platform}-{platform.machine()}"
    core = {
        "source_sha256": source_sha,
        "uv_lock_sha256": uv_lock_sha,
        "python_version": py_ver,
    }
    return {
        "schema": "bitdraft-ops-code-v1",
        "digest": sha256_bytes(canonical_json(core)),
        "source_sha256": source_sha,
        "uv_lock_sha256": uv_lock_sha,
        "file_count": len(entries),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python_version": py_ver,
        "platform": plat,
    }


@dataclass(frozen=True)
class InputSpec:
    name: str
    source: str | None = None
    mode: Literal["copy", "hardlink", "external"] = "copy"
    dest: str | None = None
    sha256: str | None = None
    bytes: int | None = None
    kind: Literal["file", "tree"] = "file"

    @classmethod
    def parse(cls, raw: object, *, require_source: bool = True) -> InputSpec:
        obj = record(raw)
        unknown = set(obj) - INPUT_KEYS
        if unknown:
            raise ValueError(f"unknown input keys: {sorted(unknown)}")
        name = validate_id(string(obj["name"]), "input name")
        source_val = obj.get("source")
        source: str | None
        if source_val is None:
            if require_source:
                raise ValueError(f"input {name!r} requires source path")
            source = None
        else:
            source = string(source_val)
        mode_raw = string(obj.get("mode", "copy"))
        if mode_raw not in ("copy", "hardlink", "external"):
            raise ValueError(f"unsupported input mode: {mode_raw}")
        mode: Literal["copy", "hardlink", "external"] = (
            "copy" if mode_raw == "copy" else "hardlink" if mode_raw == "hardlink" else "external"
        )
        kind_raw = string(obj.get("kind", "file"))
        if kind_raw not in ("file", "tree"):
            raise ValueError(f"unsupported input kind: {kind_raw}")
        kind: Literal["file", "tree"] = "file" if kind_raw == "file" else "tree"
        if kind == "tree" and mode != "copy":
            raise ValueError(f"tree input {name!r} only supports mode='copy'")
        dest_val = obj.get("dest")
        dest: str | None = None
        if mode == "external":
            if dest_val is not None:
                raise ValueError(f"external input {name!r} must not set dest")
        else:
            if dest_val is None:
                raise ValueError(f"staged input {name!r} requires dest")
            dest = safe_relpath(string(dest_val)).as_posix()
        sha = None if obj.get("sha256") is None else validate_sha256(obj["sha256"])
        size = None if obj.get("bytes") is None else integer(obj["bytes"])
        if size is not None and size < 0:
            raise ValueError(f"negative byte size for input {name!r}")
        return cls(
            name=name, source=source, mode=mode, dest=dest, sha256=sha, bytes=size, kind=kind
        )

    def portable_encode(self) -> Record:
        return {
            "name": self.name,
            "mode": self.mode,
            "dest": self.dest,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class StepSpec:
    id: str
    kind: Literal["bitdraft", "train"]
    output: str
    command: str | None = None
    args: tuple[str, ...] = ()
    config: str | None = None
    config_pins: dict[str, str] | None = None
    expected_outputs: tuple[str, ...] = ()
    completion_check: Record | None = None
    capture_stdout: str | None = None
    env: dict[str, str] | None = None
    backup_after: bool = True
    clean_incomplete_output: bool = False

    def log_path(self, attempt: int) -> str:
        return f"logs/{self.id}-attempt-{attempt:03d}.log"

    @property
    def implicit_log(self) -> bool:
        return self.kind == "bitdraft" and not self.expected_outputs and self.capture_stdout is None

    @classmethod
    def parse(cls, raw: object) -> StepSpec:
        obj = record(raw)
        unknown = set(obj) - STEP_KEYS
        if unknown:
            raise ValueError(f"unknown step keys: {sorted(unknown)}")
        step_id = validate_id(string(obj["id"]), "step id")
        kind_raw = string(obj["kind"])
        if kind_raw not in ("bitdraft", "train"):
            raise ValueError(f"unsupported step kind: {kind_raw}")
        kind: Literal["bitdraft", "train"] = "train" if kind_raw == "train" else "bitdraft"
        output = safe_relpath(string(obj["output"])).as_posix()

        command: str | None = None
        args: tuple[str, ...] = ()
        config: str | None = None
        config_pins: dict[str, str] | None = None
        if kind == "bitdraft":
            command = string(obj["command"])
            if command not in ALLOWED_COMMANDS:
                raise ValueError(f"disallowed bitdraft command: {command}")
            args = tuple(string(item) for item in sequence(obj.get("args", [])))
            if obj.get("config") is not None or obj.get("config_pins") is not None:
                raise ValueError(f"bitdraft step {step_id!r} does not accept config/config_pins")
        else:
            if obj.get("command") is not None or obj.get("args") is not None:
                raise ValueError(f"train step {step_id!r} does not accept command/args")
            config = safe_relpath(string(obj["config"])).as_posix()
            if obj.get("config_pins") is not None:
                pins_raw = record(obj["config_pins"])
                config_pins = {string(k): string(v) for k, v in pins_raw.items()}
                unknown_pins = set(config_pins) - ALLOWED_CONFIG_PIN_KEYS
                if unknown_pins:
                    raise ValueError(
                        f"unsupported config_pins keys for step {step_id!r}: {sorted(unknown_pins)}"
                    )

        expected = tuple(
            safe_relpath(string(item)).as_posix()
            for item in sequence(obj.get("expected_outputs", []))
        )
        completion_check: Record | None = None
        if obj.get("completion_check") is not None:
            chk = record(obj["completion_check"])
            if set(chk) != {"file", "field", "equals"}:
                raise ValueError("completion_check requires exact keys: file, field, equals")
            completion_check = {
                "file": safe_relpath(string(chk["file"])).as_posix(),
                "field": string(chk["field"]),
                "equals": chk["equals"],
            }
        capture_stdout = (
            None
            if obj.get("capture_stdout") is None
            else safe_relpath(string(obj["capture_stdout"])).as_posix()
        )
        env = None if obj.get("env") is None else validate_env_overrides(obj["env"])
        backup_after = boolean(obj["backup_after"]) if "backup_after" in obj else True
        clean_inc = (
            boolean(obj["clean_incomplete_output"]) if "clean_incomplete_output" in obj else False
        )
        return cls(
            id=step_id,
            kind=kind,
            output=output,
            command=command,
            args=args,
            config=config,
            config_pins=config_pins,
            expected_outputs=expected,
            completion_check=completion_check,
            capture_stdout=capture_stdout,
            env=env,
            backup_after=backup_after,
            clean_incomplete_output=clean_inc,
        )

    def encode(self) -> Record:
        out: Record = {
            "id": self.id,
            "kind": self.kind,
            "output": self.output,
            "expected_outputs": list(self.expected_outputs),
            "backup_after": self.backup_after,
            "clean_incomplete_output": self.clean_incomplete_output,
        }
        if self.command is not None:
            out["command"] = self.command
        if self.args:
            out["args"] = list(self.args)
        if self.config is not None:
            out["config"] = self.config
        if self.config_pins is not None:
            out["config_pins"] = cast(Record, dict(self.config_pins))
        if self.completion_check is not None:
            out["completion_check"] = dict(self.completion_check)
        if self.capture_stdout is not None:
            out["capture_stdout"] = self.capture_stdout
        if self.env is not None:
            out["env"] = cast(Record, dict(self.env))
        return out


@dataclass(frozen=True)
class ArtifactSelection:
    include: tuple[str, ...]
    exclude: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    latest_only: dict[str, int] | None = None
    max_bytes: int | None = None

    def __post_init__(self) -> None:
        if not self.include:
            raise ValueError("artifact selection requires at least one explicit include pattern")
        for group in (self.include, self.exclude, self.required):
            for pat in group:
                safe_relpath(pat)
        if self.latest_only is not None:
            for pat, count in self.latest_only.items():
                safe_relpath(pat)
                if type(count) is not int or count < 1:
                    raise ValueError(f"latest_only count must be >= 1 for {pat!r}")
        if self.max_bytes is not None and (type(self.max_bytes) is not int or self.max_bytes < 1):
            raise ValueError("max_bytes must be a positive integer")

    @classmethod
    def parse(cls, raw: object) -> ArtifactSelection:
        obj = record(raw)
        unknown = set(obj) - ARTIFACT_KEYS
        if unknown:
            raise ValueError(f"unknown artifact selection keys: {sorted(unknown)}")
        include = tuple(safe_relpath(string(p)).as_posix() for p in sequence(obj["include"]))
        exclude = tuple(
            safe_relpath(string(p)).as_posix() for p in sequence(obj.get("exclude", []))
        )
        required = tuple(
            safe_relpath(string(p)).as_posix() for p in sequence(obj.get("required", []))
        )
        latest_only: dict[str, int] | None = None
        if obj.get("latest_only") is not None:
            latest_only = {
                safe_relpath(string(k)).as_posix(): integer(v)
                for k, v in record(obj["latest_only"]).items()
            }
        max_bytes = None if obj.get("max_bytes") is None else integer(obj["max_bytes"])
        return cls(
            include=include,
            exclude=exclude,
            required=required,
            latest_only=latest_only,
            max_bytes=max_bytes,
        )

    def encode(self) -> Record:
        out: Record = {
            "include": list(self.include),
            "exclude": list(self.exclude),
            "required": list(self.required),
        }
        if self.latest_only is not None:
            out["latest_only"] = cast(Record, dict(self.latest_only))
        if self.max_bytes is not None:
            out["max_bytes"] = self.max_bytes
        return out


@dataclass(frozen=True)
class BackupPolicy:
    artifacts: ArtifactSelection
    keep_generations: int = 2
    on_checkpoint: bool = True
    poll_seconds: float = 2.0
    on_shard: bool = False
    shard_backup_every: int = 1

    def __post_init__(self) -> None:
        if type(self.keep_generations) is not int or self.keep_generations < 2:
            raise ValueError("keep_generations must be >= 2 to preserve previous known-good")
        if self.poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        if type(self.shard_backup_every) is not int or self.shard_backup_every < 1:
            raise ValueError("shard_backup_every must be >= 1")

    @classmethod
    def parse(cls, raw: object) -> BackupPolicy:
        obj = record(raw)
        unknown = set(obj) - BACKUP_KEYS
        if unknown:
            raise ValueError(f"unknown backup policy keys: {sorted(unknown)}")
        artifacts = ArtifactSelection.parse(obj["artifacts"])
        keep = integer(obj.get("keep_generations", 2))
        on_ckpt = boolean(obj["on_checkpoint"]) if "on_checkpoint" in obj else True
        poll = number(obj.get("poll_seconds", 2.0))
        on_shard = boolean(obj["on_shard"]) if "on_shard" in obj else False
        shard_every = integer(obj.get("shard_backup_every", 1))
        return cls(
            artifacts=artifacts,
            keep_generations=keep,
            on_checkpoint=on_ckpt,
            poll_seconds=poll,
            on_shard=on_shard,
            shard_backup_every=shard_every,
        )

    def encode(self) -> Record:
        out: Record = {
            "artifacts": self.artifacts.encode(),
            "keep_generations": self.keep_generations,
            "on_checkpoint": self.on_checkpoint,
            "poll_seconds": self.poll_seconds,
        }
        if self.on_shard:
            out["on_shard"] = True
        if self.shard_backup_every != 1:
            out["shard_backup_every"] = self.shard_backup_every
        return out


@dataclass(frozen=True)
class PolicySpec:
    require_clean_git: bool = False
    allow_code_change_on_resume: bool = False
    threads: int | None = None
    grace_seconds: float = 30.0
    shutdown_budget_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.threads is not None and (type(self.threads) is not int or self.threads < 1):
            raise ValueError("threads must be a positive integer")
        if self.grace_seconds <= 0:
            raise ValueError("grace_seconds must be positive")
        if self.shutdown_budget_seconds is not None and self.shutdown_budget_seconds <= 0:
            raise ValueError("shutdown_budget_seconds must be positive")

    @classmethod
    def parse(cls, raw: object) -> PolicySpec:
        obj = record(raw)
        unknown = set(obj) - POLICY_KEYS
        if unknown:
            raise ValueError(f"unknown policy keys: {sorted(unknown)}")
        return cls(
            require_clean_git=boolean(obj["require_clean_git"])
            if "require_clean_git" in obj
            else False,
            allow_code_change_on_resume=boolean(obj["allow_code_change_on_resume"])
            if "allow_code_change_on_resume" in obj
            else False,
            threads=None if obj.get("threads") is None else integer(obj["threads"]),
            grace_seconds=number(obj.get("grace_seconds", 30.0)),
            shutdown_budget_seconds=None
            if obj.get("shutdown_budget_seconds") is None
            else number(obj["shutdown_budget_seconds"]),
        )

    def encode(self) -> Record:
        out: Record = {
            "require_clean_git": self.require_clean_git,
            "allow_code_change_on_resume": self.allow_code_change_on_resume,
            "threads": self.threads,
            "grace_seconds": self.grace_seconds,
        }
        if self.shutdown_budget_seconds is not None:
            out["shutdown_budget_seconds"] = self.shutdown_budget_seconds
        return out


@dataclass(frozen=True)
class OpsPlan:
    run_id: str
    inputs: tuple[InputSpec, ...]
    steps: tuple[StepSpec, ...]
    backup: BackupPolicy
    policy: PolicySpec = PolicySpec()
    description: str | None = None

    @classmethod
    def parse(cls, raw: object, *, require_source: bool = True) -> OpsPlan:
        obj = record(raw)
        unknown = set(obj) - PLAN_KEYS
        if unknown:
            raise ValueError(f"unknown ops plan keys: {sorted(unknown)}")
        if obj.get("schema") != PLAN_SCHEMA:
            raise ValueError(f"expected ops plan schema {PLAN_SCHEMA!r}")
        run_id = validate_id(string(obj["run_id"]), "run_id")
        description = None if obj.get("description") is None else string(obj["description"])
        inputs = tuple(
            InputSpec.parse(item, require_source=require_source)
            for item in sequence(obj.get("inputs", []))
        )
        input_names = [item.name for item in inputs]
        if len(set(input_names)) != len(input_names):
            raise ValueError("duplicate input names in ops plan")
        dests = [item.dest for item in inputs if item.dest is not None]
        if len(set(dests)) != len(dests):
            raise ValueError("duplicate staged input destinations in ops plan")
        steps = tuple(StepSpec.parse(item) for item in sequence(obj["steps"]))
        if not steps:
            raise ValueError("ops plan requires at least one step")
        step_ids = [item.id for item in steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError("duplicate step ids in ops plan")
        backup = BackupPolicy.parse(obj["backup"])
        policy = PolicySpec.parse(obj["policy"]) if "policy" in obj else PolicySpec()
        return cls(
            run_id=run_id,
            inputs=inputs,
            steps=steps,
            backup=backup,
            policy=policy,
            description=description,
        )

    @classmethod
    def from_file(cls, path: Path, *, require_source: bool = True) -> OpsPlan:
        return cls.parse(read_json(path), require_source=require_source)

    def portable_record(self) -> Record:
        return {
            "schema": PLAN_SCHEMA,
            "run_id": self.run_id,
            "description": self.description,
            "inputs": [item.portable_encode() for item in self.inputs],
            "steps": [step.encode() for step in self.steps],
            "backup": self.backup.encode(),
            "policy": self.policy.encode(),
        }

    def plan_sha256(self) -> str:
        return sha256_bytes(canonical_json(self.portable_record()))


def _stage_tree(src_dir: Path, dst_dir: Path, dest_prefix: str) -> tuple[list[Record], str, int]:
    if src_dir.is_symlink() or not src_dir.is_dir():
        raise ValueError(f"expected regular directory for tree input: {src_dir}")
    entries: list[Record] = []
    total_bytes = 0
    for path in sorted(src_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink refused inside tree input: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"special file refused inside tree input: {path}")
        rel_inside = safe_relpath(path.relative_to(src_dir).as_posix())
        full_rel = safe_relpath(f"{dest_prefix}/{rel_inside.as_posix()}")
        check_not_sensitive(full_rel, path)
        target = dst_dir / Path(*rel_inside.parts)
        digest, size = copy_file_durable(path, target)
        entries.append({"path": full_rel.as_posix(), "sha256": digest, "bytes": size})
        total_bytes += size
    if not entries:
        raise ValueError(f"tree input directory is empty: {src_dir}")
    tree_sha = sha256_bytes(canonical_json(entries))
    return entries, tree_sha, total_bytes


def stage_workspace(
    plan_path: Path,
    work_root: Path,
    *,
    repo_root: Path | None = None,
) -> Record:
    plan_file = plan_path.resolve()
    plan_base = plan_file.parent
    plan = OpsPlan.from_file(plan_file)
    fp = code_fingerprint(repo_root)
    if plan.policy.require_clean_git and fp["git_dirty"] is not False:
        raise ValueError("require_clean_git is enabled but repository is dirty or not a git repo")

    root = work_root.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"refusing to stage into non-empty work root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    ops_dir = root / "ops"
    ops_dir.mkdir(parents=True, exist_ok=True)

    staged_inputs: list[Record] = []
    external_pins: dict[str, Record] = {}
    host_bindings: dict[str, Record] = {}

    for inp in plan.inputs:
        if inp.source is None:
            raise ValueError(f"input {inp.name!r} missing source path during staging")
        raw_src = Path(inp.source)
        src = (raw_src if raw_src.is_absolute() else plan_base / raw_src).resolve()
        if inp.kind == "tree":
            assert inp.dest is not None
            dst_dir = resolve_within(root, inp.dest)
            files, tree_sha, total_bytes = _stage_tree(src, dst_dir, inp.dest)
            if inp.sha256 is not None and tree_sha != inp.sha256:
                raise ValueError(f"tree sha256 mismatch for input {inp.name!r}")
            if inp.bytes is not None and total_bytes != inp.bytes:
                raise ValueError(f"tree size mismatch for input {inp.name!r}")
            staged_inputs.append(
                {
                    "name": inp.name,
                    "kind": "tree",
                    "mode": inp.mode,
                    "dest": inp.dest,
                    "tree_sha256": tree_sha,
                    "bytes": total_bytes,
                    "files": files,
                }
            )
            continue

        if src.is_symlink() or not src.is_file():
            raise ValueError(f"missing or non-regular input file for {inp.name!r}: {src}")
        check_not_sensitive(PurePosixPath(src.name), src)

        if inp.mode == "external":
            digest = sha256_file(src)
            size = src.stat().st_size
            if inp.sha256 is not None and digest != inp.sha256:
                raise ValueError(f"sha256 mismatch for external input {inp.name!r}")
            if inp.bytes is not None and size != inp.bytes:
                raise ValueError(f"size mismatch for external input {inp.name!r}")
            external_pins[inp.name] = {"name": inp.name, "sha256": digest, "bytes": size}
            host_bindings[inp.name] = {"path": str(src), "sha256": digest, "bytes": size}
            continue

        assert inp.dest is not None
        dst = resolve_within(root, inp.dest)
        check_not_sensitive(safe_relpath(inp.dest), src)
        if inp.mode == "hardlink":
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)
                fsync_dir(dst.parent)
                digest = sha256_file(dst)
                size = dst.stat().st_size
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                digest, size = copy_file_durable(src, dst)
        else:
            digest, size = copy_file_durable(src, dst)
        if inp.sha256 is not None and digest != inp.sha256:
            raise ValueError(f"sha256 mismatch for input {inp.name!r}")
        if inp.bytes is not None and size != inp.bytes:
            raise ValueError(f"size mismatch for input {inp.name!r}")
        staged_inputs.append(
            {
                "name": inp.name,
                "kind": "file",
                "mode": inp.mode,
                "dest": inp.dest,
                "sha256": digest,
                "bytes": size,
            }
        )

    portable_plan = plan.portable_record()
    plan_sha = plan.plan_sha256()
    durable_write_json(ops_dir / "plan.json", portable_plan)
    manifest: Record = {
        "schema": STAGE_SCHEMA,
        "run_id": plan.run_id,
        "plan_sha256": plan_sha,
        "code_fingerprint": fp,
        "staged_inputs": staged_inputs,
        "external_pins": cast(Record, external_pins),
        "created_utc": utc_now(),
    }
    durable_write_json(ops_dir / "stage-manifest.json", manifest)
    durable_write_json(
        ops_dir / "host-bindings.json",
        {
            "schema": HOST_BINDINGS_SCHEMA,
            "run_id": plan.run_id,
            "bindings": cast(Record, host_bindings),
        },
    )
    durable_write_json(
        ops_dir / "state.json",
        {
            "schema": STATE_SCHEMA,
            "run_id": plan.run_id,
            "plan_sha256": plan_sha,
            "steps": {},
        },
    )
    durable_write_json(
        ops_dir / "status.json",
        {
            "schema": "bitdraft-ops-status-v1",
            "run_id": plan.run_id,
            "plan_sha256": plan_sha,
            "state": "staged",
            "updated_utc": utc_now(),
            "completed_steps": [],
            "current_step": None,
            "latest_backup": None,
            "error": None,
        },
    )
    return {
        "status": "staged",
        "work_root": str(root),
        "run_id": plan.run_id,
        "plan_sha256": plan_sha,
        "code_digest": fp["digest"],
        "staged_inputs": len(staged_inputs),
        "external_pins": len(external_pins),
    }


def load_host_bindings(work_root: Path, external_pins: Record) -> dict[str, Path]:
    root = work_root.resolve()
    bindings_path = root / "ops" / "host-bindings.json"
    if not external_pins:
        return {}
    if not bindings_path.is_file():
        raise ValueError(f"missing external host bindings: {bindings_path}")
    raw = read_json(bindings_path)
    if raw.get("schema") != HOST_BINDINGS_SCHEMA:
        raise ValueError("invalid host-bindings schema")
    bindings = record(raw["bindings"])
    resolved: dict[str, Path] = {}
    for name, pin_raw in external_pins.items():
        pin = record(pin_raw)
        if name not in bindings:
            raise ValueError(f"missing host binding for external input {name!r}")
        entry = record(bindings[name])
        target = Path(string(entry["path"])).resolve()
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"missing external input {name!r}: {target}")
        expected_size = integer(pin["bytes"])
        expected_sha = validate_sha256(pin["sha256"], f"external {name} sha256")
        if target.stat().st_size != expected_size:
            raise ValueError(f"size mismatch for external input {name!r}: {target}")
        if sha256_file(target) != expected_sha:
            raise ValueError(f"sha256 mismatch for external input {name!r}: {target}")
        resolved[name] = target
    return resolved


def verify_completion(root: Path, step: StepSpec, state: Record) -> None:
    pins = [record(pin) for pin in sequence(state.get("outputs", []))]
    paths = {string(pin["path"]): integer(pin["bytes"]) for pin in pins}
    required = set(step.expected_outputs)
    if step.kind == "bitdraft" and step.capture_stdout is not None:
        required.add(step.capture_stdout)
    if step.implicit_log:
        required.add(step.log_path(integer(state.get("attempts"))))
    if (
        not paths
        or not required.issubset(paths)
        or (not step.implicit_log and any(paths[path] <= 0 for path in required))
    ):
        raise ValueError(f"incomplete outputs receipt for step {step.id}")
    check = step.completion_check
    if check is not None:
        data = read_json(resolve_within(root, string(check["file"])))
        field = string(check["field"])
        if field not in data or data[field] != check["equals"]:
            raise ValueError(f"completion_check failed for step {step.id}")


def verify_staged_inputs(
    root: Path, manifest: Record, copied: dict[str, Record] | None = None
) -> int:
    count = 0
    for raw in sequence(manifest["staged_inputs"]):
        entry = record(raw)
        tree = entry["kind"] == "tree"
        pins = sequence(entry["files"]) if tree else [entry]
        rebuilt: list[Record] = []
        for item in pins:
            pin = record(item)
            rel = safe_relpath(string(pin["path" if tree else "dest"])).as_posix()
            if copied is None:
                target = resolve_within(root, rel)
                if not target.is_file():
                    raise ValueError(f"missing staged input file: {rel}")
                size = target.stat().st_size
                sha = sha256_file(target)
            else:
                if rel not in copied:
                    raise ValueError(f"missing staged input file: {rel}")
                size = integer(copied[rel]["bytes"])
                sha = string(copied[rel]["sha256"])
            if size != integer(pin["bytes"]):
                raise ValueError(f"size mismatch for staged input: {rel}")
            if sha != validate_sha256(pin["sha256"]):
                raise ValueError(f"sha256 mismatch for staged input: {rel}")
            rebuilt.append({"path": rel, "sha256": sha, "bytes": size})
            count += 1
        if tree and (
            sha256_bytes(canonical_json(rebuilt)) != validate_sha256(entry["tree_sha256"])
            or sum(integer(f["bytes"]) for f in rebuilt) != integer(entry["bytes"])
        ):
            raise ValueError(f"tree digest or size mismatch for staged input {entry['name']!r}")
    return count


def verify_workspace(
    work_root: Path,
    *,
    repo_root: Path | None = None,
    check_code: bool = True,
    allow_code_change: bool = False,
) -> Record:
    root = work_root.resolve()
    ops_dir = root / "ops"
    manifest_path = ops_dir / "stage-manifest.json"
    plan_path = ops_dir / "plan.json"
    state_path = ops_dir / "state.json"
    for req in (manifest_path, plan_path, state_path):
        if req.is_symlink() or not req.is_file():
            raise ValueError(f"missing required ops file: {req}")

    manifest = read_json(manifest_path)
    if manifest.get("schema") != STAGE_SCHEMA:
        raise ValueError("invalid stage-manifest schema")
    run_id = validate_id(string(manifest["run_id"]), "run_id")
    expected_plan_sha = validate_sha256(manifest["plan_sha256"], "plan_sha256")

    plan_raw = read_json(plan_path)
    actual_plan_sha = sha256_bytes(canonical_json(plan_raw))
    if actual_plan_sha != expected_plan_sha:
        raise ValueError("ops/plan.json digest disagrees with stage-manifest.json")
    if plan_raw.get("run_id") != run_id:
        raise ValueError("ops/plan.json run_id disagrees with stage-manifest.json")

    state = read_json(state_path)
    if (
        state.get("schema") != STATE_SCHEMA
        or state.get("run_id") != run_id
        or state.get("plan_sha256") != expected_plan_sha
    ):
        raise ValueError("ops/state.json identity disagrees with stage-manifest.json")

    policy = PolicySpec.parse(plan_raw["policy"]) if "policy" in plan_raw else PolicySpec()
    manifest_fp = record(manifest["code_fingerprint"])
    live_fp = code_fingerprint(repo_root)
    if check_code and not (allow_code_change or policy.allow_code_change_on_resume):
        if live_fp["source_sha256"] != manifest_fp["source_sha256"]:
            raise ValueError(
                "code fingerprint mismatch: staged source_sha256 "
                f"{manifest_fp['source_sha256']} != live {live_fp['source_sha256']}"
            )
        if live_fp["uv_lock_sha256"] != manifest_fp["uv_lock_sha256"]:
            raise ValueError(
                "uv.lock digest mismatch between staged workspace and current checkout"
            )

    verified_files = verify_staged_inputs(root, manifest)
    external_pins = record(manifest.get("external_pins", {}))
    external_paths = load_host_bindings(root, external_pins)

    steps_state = record(state["steps"])
    completed_steps = 0
    for step_id, sraw in steps_state.items():
        srec = record(sraw)
        if srec.get("status") == "completed":
            completed_steps += 1
            for out_raw in sequence(srec.get("outputs", [])):
                orec = record(out_raw)
                rel = safe_relpath(string(orec["path"]))
                target = resolve_within(root, rel)
                if not target.is_file():
                    raise ValueError(f"missing completed output for step {step_id}: {rel}")
                if target.stat().st_size != integer(orec["bytes"]):
                    raise ValueError(f"size mismatch for step {step_id} output: {rel}")
                if sha256_file(target) != validate_sha256(orec["sha256"]):
                    raise ValueError(f"sha256 mismatch for step {step_id} output: {rel}")
                verified_files += 1
        ckpt = srec.get("latest_checkpoint")
        if ckpt is not None:
            crec = record(ckpt)
            rel = safe_relpath(string(crec["path"]))
            target = resolve_within(root, rel)
            if target.is_file():
                if target.stat().st_size != integer(crec["bytes"]):
                    raise ValueError(f"size mismatch for checkpoint: {rel}")
                if sha256_file(target) != validate_sha256(crec["sha256"]):
                    raise ValueError(f"sha256 mismatch for checkpoint: {rel}")
                verified_files += 1
            elif srec.get("status") == "completed":
                raise ValueError(f"missing completed checkpoint for step {step_id}: {rel}")
            else:
                # Allow keep-last-K rotation only if a strictly newer checkpoint exists.
                rec_match = CKPT_RE.fullmatch(target.name)
                rec_step = int(rec_match.group(1)) if rec_match else -1
                newer = [
                    p
                    for p in (target.parent.iterdir() if target.parent.is_dir() else [])
                    if p.is_file()
                    and not p.is_symlink()
                    and (m := CKPT_RE.fullmatch(p.name)) is not None
                    and int(m.group(1)) > rec_step
                ]
                if not newer:
                    raise ValueError(f"missing recorded checkpoint for step {step_id}: {rel}")

    return {
        "status": "verified",
        "work_root": str(root),
        "run_id": run_id,
        "plan_sha256": expected_plan_sha,
        "code_source_sha256": manifest_fp["source_sha256"],
        "verified_files": verified_files,
        "external_inputs": len(external_paths),
        "external_paths": cast(Record, {name: str(path) for name, path in external_paths.items()}),
        "completed_steps": completed_steps,
    }
