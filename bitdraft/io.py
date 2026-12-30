import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import TypeAlias, cast

Record: TypeAlias = dict[str, object]


def record(value: object) -> Record:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError("expected JSON object")
    return cast(Record, value)


def sequence(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected JSON array")
    return cast(list[object], value)


def integer(value: object) -> int:
    if type(value) is not int:
        raise ValueError("expected integer")
    return value


def number(value: object) -> float:
    if type(value) not in (float, int):
        raise ValueError("expected finite number")
    result = float(cast(float, value))
    if not math.isfinite(result):
        raise ValueError("expected finite number")
    return result


def string(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty string")
    return value


def boolean(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("expected boolean")
    return value


def _unique_pairs(pairs: list[tuple[str, object]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> object:
    raise ValueError(f"nonstandard JSON constant: {token}")


def parse_json(text: str) -> object:
    return cast(
        object,
        json.loads(
            text,
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
        ),
    )


def read_json(path: Path) -> Record:
    return record(parse_json(path.read_text(encoding="utf-8")))


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as sink:
            sink.write(payload)
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def atomic_write_jsonl(path: Path, rows: Iterable[Record]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as sink:
            for row in rows:
                sink.write(canonical_json(row))
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp, path)
        fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def write_json(path: Path, value: object, indent: int | None = 2) -> Path:
    text = (
        json.dumps(value, sort_keys=True, indent=indent, allow_nan=False) + "\n"
        if indent is not None
        else json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return atomic_write_bytes(path, text.encode("utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_ref(path: Path, base: Path | None = None) -> Record:
    resolved = path.resolve()
    display = str(resolved) if base is None else os.path.relpath(resolved, base.resolve())
    return {
        "path": display,
        "sha256": sha256_file(resolved),
        "bytes": resolved.stat().st_size,
    }


def resolve_ref(raw: object, base: Path, verify: bool = False) -> Path:
    if isinstance(raw, str):
        candidate = Path(raw)
        return (candidate if candidate.is_absolute() else base / candidate).resolve()
    ref = record(raw)
    candidate = Path(string(ref["path"]))
    resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
    if not resolved.is_file():
        raise ValueError(f"missing referenced file: {resolved}")
    if verify:
        if "bytes" in ref and resolved.stat().st_size != integer(ref["bytes"]):
            raise ValueError(f"size mismatch for {resolved}")
        if "sha256" in ref and sha256_file(resolved) != string(ref["sha256"]):
            raise ValueError(f"sha256 mismatch for {resolved}")
    return resolved


def rebase_ref(raw: object, base: Path, *, source: Path | None = None) -> Record:
    ref: Record = {"path": raw} if isinstance(raw, str) else record(raw)
    path = Path(string(ref["path"]))
    if not path.is_absolute():
        if source is None:
            raise ValueError("relative file reference requires a source directory")
        path = source.resolve() / path
    return ref | {"path": os.path.relpath(path, base.resolve())}
