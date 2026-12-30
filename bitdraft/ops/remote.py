from __future__ import annotations

import hashlib
import inspect
import selectors
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from bitdraft.clock import now
from bitdraft.io import (
    Record,
    canonical_json,
    integer,
    parse_json,
    read_json,
    record,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
)
from bitdraft.ops.backup import (
    GENERATION_SCHEMA,
    POINTER_SCHEMA,
    STORE_SCHEMA,
    BackupStore,
    progress_tuple,
)
from bitdraft.ops.manifest import (
    Deadline,
    resolve_deadline,
    safe_relpath,
    utc_now,
    validate_id,
    validate_sha256,
)

REMOTE_POINTER_KEY = "pointer.json"
REMOTE_POINTER_SCHEMA = "bitdraft-ops-remote-pointer-v1"
STREAM_CHUNK_BYTES = 1_048_576
SUBPROC_POLL_SECONDS = 0.05
SUBPROC_TERM_GRACE_SECONDS = 0.2


def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=SUBPROC_TERM_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        proc.wait()


class PreconditionFailedError(ValueError):
    pass


class RemoteSyncError(ValueError):
    pass


class RemoteConflictError(RemoteSyncError):
    pass


class RemoteSyncTimeoutError(RemoteSyncError, TimeoutError):
    pass


@dataclass(frozen=True)
class RemoteObject:
    key: str
    generation: str
    size: int
    sha256: str | None = None


class RemoteTransport(Protocol):
    def stat(self, key: str) -> RemoteObject | None: ...

    def read_bytes(self, key: str) -> tuple[bytes, str]: ...

    def put_file(
        self,
        local_path: Path,
        key: str,
        *,
        if_generation_match: str | None = None,
    ) -> RemoteObject: ...

    def put_bytes(
        self,
        payload: bytes,
        key: str,
        *,
        if_generation_match: str | None = None,
    ) -> RemoteObject: ...

    def list_prefix(self, prefix: str) -> list[str]: ...


def _is_gcs_not_found(stderr: str) -> bool:
    lower = stderr.lower()
    return any(
        token in lower
        for token in (
            "not found",
            "matched no objects",
            "no urls matched",
            "404",
            "does not exist",
        )
    )


def _is_gcs_precondition_failed(stderr: str) -> bool:
    lower = stderr.lower()
    return any(
        token in lower
        for token in (
            "preconditionfailed",
            "precondition failed",
            "conditionnotmet",
            "status=412",
            "412",
        )
    )


def _check_deadline(deadline: Deadline, context: str) -> float | None:
    dl = resolve_deadline(deadline)
    if dl is None:
        return None
    remaining = dl - now()
    if remaining <= 0:
        raise RemoteSyncTimeoutError(f"shutdown deadline exceeded during {context}")
    return remaining


def _supports_kwarg(fn: object, name: str) -> bool:
    try:
        sig = inspect.signature(cast(Callable[..., object], fn))
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class GcsCliTransport:
    def __init__(
        self,
        bucket_uri: str,
        *,
        gcloud_bin: str = "gcloud",
        timeout_seconds: float = 300.0,
    ) -> None:
        cleaned = bucket_uri.rstrip("/")
        if (
            not cleaned.startswith("gs://")
            or len(cleaned) <= 5
            or any(c.isspace() for c in cleaned)
        ):
            raise ValueError(f"invalid GCS bucket URI: {bucket_uri!r}")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.bucket_uri = cleaned
        self.gcloud_bin = gcloud_bin
        self.timeout_seconds = timeout_seconds

    def _uri(self, key: str) -> str:
        rel = safe_relpath(key).as_posix()
        return f"{self.bucket_uri}/{rel}"

    def _timeout_for(self, deadline: Deadline, context: str) -> float:
        remaining = _check_deadline(deadline, context)
        if remaining is None:
            return self.timeout_seconds
        return min(self.timeout_seconds, remaining)

    def _run_cmd(
        self, argv: list[str], *, deadline: Deadline = None
    ) -> subprocess.CompletedProcess[bytes]:
        context = " ".join(argv[:3])
        initial_timeout = self._timeout_for(deadline, context)
        hard_deadline = now() + initial_timeout
        with tempfile.TemporaryFile() as out_sink, tempfile.TemporaryFile() as err_sink:
            proc = subprocess.Popen(argv, stdout=out_sink, stderr=err_sink)
            try:
                while proc.poll() is None:
                    dyn_dl = resolve_deadline(deadline)
                    eff_dl = min(hard_deadline, dyn_dl) if dyn_dl is not None else hard_deadline
                    remaining = eff_dl - now()
                    if remaining <= 0:
                        _terminate_proc(proc)
                        raise RemoteSyncTimeoutError(f"gcloud command timed out: {context}")
                    wait_s = min(remaining, SUBPROC_POLL_SECONDS)
                    try:
                        proc.wait(timeout=wait_s)
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.wait()
            finally:
                if proc.poll() is None:
                    _terminate_proc(proc)
            out_sink.seek(0)
            err_sink.seek(0)
            return subprocess.CompletedProcess(
                argv, rc, stdout=out_sink.read(), stderr=err_sink.read()
            )

    def _run_text(
        self, argv: list[str], *, deadline: Deadline = None
    ) -> subprocess.CompletedProcess[str]:
        proc = self._run_cmd(argv, deadline=deadline)
        return subprocess.CompletedProcess(
            proc.args,
            proc.returncode,
            stdout=proc.stdout.decode("utf-8", errors="replace"),
            stderr=proc.stderr.decode("utf-8", errors="replace"),
        )

    def _run_bytes(
        self, argv: list[str], *, deadline: Deadline = None
    ) -> subprocess.CompletedProcess[bytes]:
        return self._run_cmd(argv, deadline=deadline)

    def stat(self, key: str, *, deadline: Deadline = None) -> RemoteObject | None:
        rel = safe_relpath(key).as_posix()
        uri = self._uri(rel)
        proc = self._run_text(
            [self.gcloud_bin, "storage", "objects", "describe", uri, "--format=json"],
            deadline=deadline,
        )
        if proc.returncode != 0:
            if _is_gcs_not_found(proc.stderr):
                return None
            raise RemoteSyncError(f"gcloud describe failed for {uri}: {proc.stderr.strip()}")
        raw = record(parse_json(proc.stdout))
        generation = str(raw["generation"])
        size_val = raw["size"]
        size = int(size_val) if isinstance(size_val, str) else integer(size_val)
        metadata = record(raw.get("custom_metadata", raw.get("metadata", {})))
        sha = None
        if "sha256" in metadata and metadata["sha256"] is not None:
            sha = validate_sha256(metadata["sha256"])
        return RemoteObject(key=rel, generation=generation, size=size, sha256=sha)

    def read_bytes(self, key: str, *, deadline: Deadline = None) -> tuple[bytes, str]:
        rel = safe_relpath(key).as_posix()
        meta = self.stat(rel, deadline=deadline)
        if meta is None:
            raise FileNotFoundError(rel)
        uri = self._uri(rel)
        proc = self._run_bytes([self.gcloud_bin, "storage", "cat", uri], deadline=deadline)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            if _is_gcs_not_found(err):
                raise FileNotFoundError(rel)
            raise RemoteSyncError(f"gcloud cat failed for {uri}: {err}")
        return proc.stdout, meta.generation

    def iter_chunks(
        self,
        key: str,
        *,
        chunk_size: int = STREAM_CHUNK_BYTES,
        deadline: Deadline = None,
    ) -> Iterator[bytes]:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        rel = safe_relpath(key).as_posix()
        uri = self._uri(rel)
        hard_deadline = now() + self._timeout_for(deadline, f"gcloud cat {rel}")
        with tempfile.TemporaryFile() as err_sink:
            proc = subprocess.Popen(
                [self.gcloud_bin, "storage", "cat", uri],
                stdout=subprocess.PIPE,
                stderr=err_sink,
            )
            assert proc.stdout is not None
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(proc.stdout, selectors.EVENT_READ)
                    while True:
                        dyn_dl = resolve_deadline(deadline)
                        eff_dl = min(hard_deadline, dyn_dl) if dyn_dl is not None else hard_deadline
                        remaining = eff_dl - now()
                        if remaining <= 0:
                            _terminate_proc(proc)
                            raise RemoteSyncTimeoutError(f"gcloud cat stream timed out for {uri}")
                        wait_s = min(remaining, SUBPROC_POLL_SECONDS)
                        ready = sel.select(timeout=wait_s)
                        if not ready:
                            continue
                        chunk = proc.stdout.read1(chunk_size)  # type: ignore[attr-defined]
                        if not chunk:
                            break
                        yield chunk
                while proc.poll() is None:
                    dyn_dl = resolve_deadline(deadline)
                    eff_dl = min(hard_deadline, dyn_dl) if dyn_dl is not None else hard_deadline
                    remaining = eff_dl - now()
                    if remaining <= 0:
                        _terminate_proc(proc)
                        raise RemoteSyncTimeoutError(f"gcloud cat timed out closing for {uri}")
                    try:
                        proc.wait(timeout=min(remaining, SUBPROC_POLL_SECONDS))
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.wait()
                err_sink.seek(0)
                err = err_sink.read().decode("utf-8", errors="replace").strip()
                if rc != 0:
                    if _is_gcs_not_found(err):
                        raise FileNotFoundError(rel)
                    raise RemoteSyncError(f"gcloud cat failed for {uri}: {err}")
            finally:
                if proc.poll() is None:
                    _terminate_proc(proc)
                proc.stdout.close()

    def put_file(
        self,
        local_path: Path,
        key: str,
        *,
        if_generation_match: str | None = None,
        deadline: Deadline = None,
    ) -> RemoteObject:
        rel = safe_relpath(key).as_posix()
        uri = self._uri(rel)
        argv = [self.gcloud_bin, "storage", "cp"]
        if if_generation_match is not None:
            argv.append(f"--if-generation-match={if_generation_match}")
        argv.extend([str(local_path), uri])
        proc = self._run_text(argv, deadline=deadline)
        if proc.returncode != 0:
            if _is_gcs_precondition_failed(proc.stderr):
                raise PreconditionFailedError(
                    f"precondition failed for {uri} (if_generation_match={if_generation_match})"
                )
            raise RemoteSyncError(f"gcloud cp failed for {uri}: {proc.stderr.strip()}")
        meta = self.stat(rel, deadline=deadline)
        if meta is None:
            raise RemoteSyncError(f"uploaded object not found after gcloud cp: {uri}")
        return meta

    def put_bytes(
        self,
        payload: bytes,
        key: str,
        *,
        if_generation_match: str | None = None,
        deadline: Deadline = None,
    ) -> RemoteObject:
        with tempfile.NamedTemporaryFile(prefix="bitdraft-gcs-", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
            tmp.flush()
        try:
            return self.put_file(
                tmp_path,
                key,
                if_generation_match=if_generation_match,
                deadline=deadline,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    def list_prefix(self, prefix: str, *, deadline: Deadline = None) -> list[str]:
        cleaned = safe_relpath(prefix.rstrip("/")).as_posix() if prefix.strip("/") else ""
        uri = f"{self.bucket_uri}/{cleaned}/**" if cleaned else f"{self.bucket_uri}/**"
        proc = self._run_text([self.gcloud_bin, "storage", "ls", uri], deadline=deadline)
        if proc.returncode != 0:
            if _is_gcs_not_found(proc.stderr):
                return []
            raise RemoteSyncError(f"gcloud ls failed for {uri}: {proc.stderr.strip()}")
        base = self.bucket_uri + "/"
        keys: list[str] = []
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped or stripped.endswith(":") or stripped.endswith("/"):
                continue
            if stripped.startswith(base):
                keys.append(stripped[len(base) :])
        return sorted(keys)


def _transport_stat(
    transport: RemoteTransport, key: str, *, deadline: Deadline = None
) -> RemoteObject | None:
    _check_deadline(deadline, f"stat {key}")
    if deadline is not None and _supports_kwarg(transport.stat, "deadline"):
        return cast(Callable[..., RemoteObject | None], transport.stat)(key, deadline=deadline)
    return transport.stat(key)


def _transport_read_bytes(
    transport: RemoteTransport, key: str, *, deadline: Deadline = None
) -> tuple[bytes, str]:
    _check_deadline(deadline, f"read_bytes {key}")
    if deadline is not None and _supports_kwarg(transport.read_bytes, "deadline"):
        return cast(Callable[..., tuple[bytes, str]], transport.read_bytes)(key, deadline=deadline)
    return transport.read_bytes(key)


def _transport_put_file(
    transport: RemoteTransport,
    local_path: Path,
    key: str,
    *,
    if_generation_match: str | None = None,
    deadline: Deadline = None,
) -> RemoteObject:
    _check_deadline(deadline, f"put_file {key}")
    if deadline is not None and _supports_kwarg(transport.put_file, "deadline"):
        return cast(Callable[..., RemoteObject], transport.put_file)(
            local_path,
            key,
            if_generation_match=if_generation_match,
            deadline=deadline,
        )
    return transport.put_file(local_path, key, if_generation_match=if_generation_match)


def _transport_put_bytes(
    transport: RemoteTransport,
    payload: bytes,
    key: str,
    *,
    if_generation_match: str | None = None,
    deadline: Deadline = None,
) -> RemoteObject:
    _check_deadline(deadline, f"put_bytes {key}")
    if deadline is not None and _supports_kwarg(transport.put_bytes, "deadline"):
        return cast(Callable[..., RemoteObject], transport.put_bytes)(
            payload,
            key,
            if_generation_match=if_generation_match,
            deadline=deadline,
        )
    return transport.put_bytes(payload, key, if_generation_match=if_generation_match)


def _stream_sha256_and_size(
    transport: RemoteTransport,
    key: str,
    *,
    deadline: Deadline = None,
) -> tuple[str, int]:
    _check_deadline(deadline, f"stream verify {key}")
    iter_chunks = getattr(transport, "iter_chunks", None)
    if callable(iter_chunks):
        hasher = hashlib.sha256()
        total = 0
        if deadline is not None and _supports_kwarg(iter_chunks, "deadline"):
            chunks = cast(
                Iterator[bytes],
                iter_chunks(key, chunk_size=STREAM_CHUNK_BYTES, deadline=deadline),
            )
        else:
            chunks = cast(Iterator[bytes], iter_chunks(key, chunk_size=STREAM_CHUNK_BYTES))
        for chunk in chunks:
            _check_deadline(deadline, f"stream verify {key}")
            hasher.update(chunk)
            total += len(chunk)
        return hasher.hexdigest(), total
    data, _gen = _transport_read_bytes(transport, key, deadline=deadline)
    return sha256_bytes(data), len(data)


def _verify_immutable_match(
    obj: RemoteObject,
    *,
    key: str,
    expected_size: int,
    expected_sha256: str,
    transport: RemoteTransport,
    deadline: Deadline = None,
) -> None:
    if obj.size != expected_size:
        raise RemoteSyncError(
            f"remote immutable object size mismatch for {key}: {obj.size} != {expected_size}"
        )
    if obj.sha256 is not None:
        if obj.sha256 != expected_sha256:
            raise RemoteSyncError(
                f"remote immutable object sha256 mismatch for {key}: "
                f"{obj.sha256} != {expected_sha256}"
            )
        return
    actual_sha, actual_size = _stream_sha256_and_size(transport, key, deadline=deadline)
    if actual_size != expected_size or actual_sha != expected_sha256:
        raise RemoteSyncError(
            f"remote immutable object content mismatch for {key}: "
            f"size={actual_size} (expected {expected_size}) sha256={actual_sha}"
        )


def _validate_pointer_entry(
    raw: object,
    *,
    run_id: str,
    plan_sha: str,
    label: str,
) -> Record:
    ptr = record(raw)
    if (
        ptr.get("schema") != POINTER_SCHEMA
        or ptr.get("run_id") != run_id
        or ptr.get("plan_sha256") != plan_sha
    ):
        raise RemoteSyncError(f"remote {label} pointer identity mismatch")
    validate_id(string(ptr.get("gen_id")), f"remote {label} generation")
    integer(ptr.get("seq"))
    progress_tuple(ptr.get("progress"))
    validate_sha256(ptr.get("generation_sha256"), f"remote {label} generation_sha256")
    validate_sha256(ptr.get("content_sha256"), f"remote {label} content_sha256")
    return ptr


def _parse_remote_pointer_doc(
    raw_bytes: bytes,
    *,
    run_id: str,
    plan_sha: str,
) -> tuple[Record, Record | None]:
    doc = record(parse_json(raw_bytes.decode("utf-8")))
    if (
        doc.get("schema") != REMOTE_POINTER_SCHEMA
        or doc.get("run_id") != run_id
        or doc.get("plan_sha256") != plan_sha
    ):
        raise RemoteSyncError("remote pointer.json identity mismatch")
    current = _validate_pointer_entry(
        doc.get("current"), run_id=run_id, plan_sha=plan_sha, label="current"
    )
    prev_raw = doc.get("previous")
    previous: Record | None = None
    if prev_raw is not None:
        previous = _validate_pointer_entry(
            prev_raw, run_id=run_id, plan_sha=plan_sha, label="previous"
        )
        if previous["gen_id"] == current["gen_id"]:
            raise RemoteSyncError("remote pointer.json current and previous point to same gen")
    return current, previous


class RemoteSyncer:
    def __init__(self, store: BackupStore, transport: RemoteTransport) -> None:
        self.store = store
        self.transport = transport

    def _put_immutable_file(
        self,
        local_path: Path,
        key: str,
        *,
        expected_size: int,
        expected_sha256: str,
        deadline: Deadline = None,
    ) -> bool:
        existing = _transport_stat(self.transport, key, deadline=deadline)
        if existing is not None:
            _verify_immutable_match(
                existing,
                key=key,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                transport=self.transport,
                deadline=deadline,
            )
            return False
        try:
            uploaded = _transport_put_file(
                self.transport,
                local_path,
                key,
                if_generation_match="0",
                deadline=deadline,
            )
            _verify_immutable_match(
                uploaded,
                key=key,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                transport=self.transport,
                deadline=deadline,
            )
            return True
        except PreconditionFailedError:
            raced = _transport_stat(self.transport, key, deadline=deadline)
            if raced is None:
                raise RemoteSyncError(
                    f"precondition failed on {key} but object absent on re-stat"
                ) from None
            _verify_immutable_match(
                raced,
                key=key,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                transport=self.transport,
                deadline=deadline,
            )
            return False

    def _publish_store_identity(
        self,
        local_store_path: Path,
        run_id: str,
        plan_sha: str,
        *,
        deadline: Deadline = None,
    ) -> None:
        local_bytes = local_store_path.read_bytes()
        expected_size = len(local_bytes)
        expected_sha = sha256_bytes(local_bytes)
        existing = _transport_stat(self.transport, "store.json", deadline=deadline)
        if existing is None:
            try:
                uploaded = _transport_put_bytes(
                    self.transport,
                    local_bytes,
                    "store.json",
                    if_generation_match="0",
                    deadline=deadline,
                )
                _verify_immutable_match(
                    uploaded,
                    key="store.json",
                    expected_size=expected_size,
                    expected_sha256=expected_sha,
                    transport=self.transport,
                    deadline=deadline,
                )
                return
            except PreconditionFailedError:
                pass
        raw_bytes, _gen = _transport_read_bytes(self.transport, "store.json", deadline=deadline)
        remote_store = record(parse_json(raw_bytes.decode("utf-8")))
        if (
            remote_store.get("schema") != STORE_SCHEMA
            or remote_store.get("run_id") != run_id
            or remote_store.get("plan_sha256") != plan_sha
        ):
            raise RemoteSyncError(
                f"remote store.json identity mismatch: remote=({remote_store.get('run_id')}, "
                f"{remote_store.get('plan_sha256')}) != local=({run_id}, {plan_sha})"
            )

    def sync_generation(
        self,
        gen_id: str | None = None,
        *,
        deadline: Deadline = None,
        _fault_hook: Callable[[str, str], None] | None = None,
    ) -> Record:
        _check_deadline(deadline, "sync_generation start")
        verified = self.store.verify(generation=gen_id)
        target_gen_id = string(verified["gen_id"])
        run_id = string(verified["run_id"])
        plan_sha = string(verified["plan_sha256"])
        seq = integer(verified["seq"])
        progress = progress_tuple(verified["progress"])
        manifest_sha = validate_sha256(verified["generation_sha256"])
        content_sha = validate_sha256(verified["content_sha256"])
        created = string(verified["created_utc"])

        lease_id = self.store.protect_generation(target_gen_id)
        try:
            # Re-verify after acquiring prune protection lease so files cannot vanish mid-sync.
            verified = self.store.verify(generation=target_gen_id)
            gen_dir = self.store.generations_dir / target_gen_id
            files_dir = gen_dir / "files"

            uploaded_files = 0
            skipped_files = 0
            total_bytes = 0

            # 1) Upload immutable generation payloads first.
            for item in sequence(verified["files"]):
                frec = record(item)
                rel = safe_relpath(string(frec["path"])).as_posix()
                key = f"generations/{target_gen_id}/files/{rel}"
                local_file = files_dir / Path(*safe_relpath(rel).parts)
                expected_size = integer(frec["bytes"])
                expected_sha = validate_sha256(frec["sha256"])
                if _fault_hook is not None:
                    _fault_hook("before_payload", key)
                did_upload = self._put_immutable_file(
                    local_file,
                    key,
                    expected_size=expected_size,
                    expected_sha256=expected_sha,
                    deadline=deadline,
                )
                if did_upload:
                    uploaded_files += 1
                else:
                    skipped_files += 1
                total_bytes += expected_size
                if _fault_hook is not None:
                    _fault_hook("after_payload", key)

            # 2) Upload immutable generation.json.
            manifest_path = gen_dir / "generation.json"
            manifest_key = f"generations/{target_gen_id}/generation.json"
            if _fault_hook is not None:
                _fault_hook("before_manifest", manifest_key)
            self._put_immutable_file(
                manifest_path,
                manifest_key,
                expected_size=manifest_path.stat().st_size,
                expected_sha256=manifest_sha,
                deadline=deadline,
            )

            # 3) Upload immutable COMMITTED sentinel strictly after payloads and manifest.
            committed_path = gen_dir / "COMMITTED"
            committed_key = f"generations/{target_gen_id}/COMMITTED"
            if _fault_hook is not None:
                _fault_hook("before_committed", committed_key)
            self._put_immutable_file(
                committed_path,
                committed_key,
                expected_size=committed_path.stat().st_size,
                expected_sha256=sha256_file(committed_path),
                deadline=deadline,
            )

            # 4) Conditionally publish store.json.
            if _fault_hook is not None:
                _fault_hook("before_store", "store.json")
            self._publish_store_identity(
                self.store.root / "store.json", run_id, plan_sha, deadline=deadline
            )

            # 5) Read single atomic pointer.json for monotonic / out-of-order CAS safety.
            remote_cur: Record | None = None
            ptr_remote_gen: str | None = None
            try:
                ptr_bytes, ptr_remote_gen = _transport_read_bytes(
                    self.transport, REMOTE_POINTER_KEY, deadline=deadline
                )
                remote_cur, _remote_prev = _parse_remote_pointer_doc(
                    ptr_bytes, run_id=run_id, plan_sha=plan_sha
                )
            except FileNotFoundError:
                remote_cur = None
                ptr_remote_gen = None

            if remote_cur is not None:
                remote_gen_id = string(remote_cur["gen_id"])
                remote_seq = integer(remote_cur["seq"])
                remote_prog = progress_tuple(remote_cur["progress"])
                remote_manifest_sha = validate_sha256(remote_cur["generation_sha256"])
                remote_content_sha = validate_sha256(remote_cur["content_sha256"])
                if remote_gen_id == target_gen_id:
                    if remote_manifest_sha != manifest_sha or remote_content_sha != content_sha:
                        raise RemoteConflictError(
                            f"remote generation {remote_gen_id} has divergent digest: "
                            f"remote=({remote_manifest_sha}, {remote_content_sha}) != "
                            f"local=({manifest_sha}, {content_sha})"
                        )
                    return {
                        "status": "already_synced",
                        "gen_id": target_gen_id,
                        "seq": seq,
                        "uploaded_files": uploaded_files,
                        "skipped_files": skipped_files,
                        "bytes": total_bytes,
                    }
                if seq == remote_seq:
                    raise RemoteConflictError(
                        f"divergent remote generation at same seq={seq}: "
                        f"local={target_gen_id} ({manifest_sha[:12]}) != "
                        f"remote={remote_gen_id} ({remote_manifest_sha[:12]})"
                    )
                if seq < remote_seq or progress < remote_prog:
                    return {
                        "status": "stale_skipped",
                        "gen_id": target_gen_id,
                        "seq": seq,
                        "remote_current": remote_gen_id,
                        "remote_seq": remote_seq,
                        "local_generation_sha256": manifest_sha,
                        "local_content_sha256": content_sha,
                        "remote_generation_sha256": remote_manifest_sha,
                        "remote_content_sha256": remote_content_sha,
                        "uploaded_files": uploaded_files,
                        "skipped_files": skipped_files,
                        "bytes": total_bytes,
                    }

            # 6) Atomically publish current AND previous together in ONE pointer.json under ONE CAS!
            new_ptr: Record = {
                "schema": POINTER_SCHEMA,
                "gen_id": target_gen_id,
                "seq": seq,
                "run_id": run_id,
                "plan_sha256": plan_sha,
                "progress": verified["progress"],
                "generation_sha256": manifest_sha,
                "content_sha256": content_sha,
                "created_utc": created,
            }
            pointer_doc: Record = {
                "schema": REMOTE_POINTER_SCHEMA,
                "run_id": run_id,
                "plan_sha256": plan_sha,
                "current": new_ptr,
                "previous": remote_cur,
                "updated_at": utc_now(),
            }
            pointer_payload = canonical_json(pointer_doc)
            if _fault_hook is not None:
                _fault_hook("before_pointer", REMOTE_POINTER_KEY)
            ptr_match = ptr_remote_gen if ptr_remote_gen is not None else "0"
            uploaded_ptr = _transport_put_bytes(
                self.transport,
                pointer_payload,
                REMOTE_POINTER_KEY,
                if_generation_match=ptr_match,
                deadline=deadline,
            )
            if uploaded_ptr.size != len(pointer_payload) or (
                uploaded_ptr.sha256 is not None
                and uploaded_ptr.sha256 != sha256_bytes(pointer_payload)
            ):
                raise RemoteSyncError(
                    f"remote pointer.json upload verification failed: "
                    f"size={uploaded_ptr.size} (expected {len(pointer_payload)})"
                )

            return {
                "status": "synced",
                "gen_id": target_gen_id,
                "seq": seq,
                "uploaded_files": uploaded_files,
                "skipped_files": skipped_files,
                "bytes": total_bytes,
            }
        finally:
            self.store.unprotect_generation(target_gen_id, lease_id)

    def verify_remote(
        self,
        *,
        expected_gen_id: str | None = None,
        expected_run_id: str | None = None,
        expected_plan_sha256: str | None = None,
        expected_generation_sha256: str | None = None,
        expected_content_sha256: str | None = None,
        deadline: Deadline = None,
    ) -> Record:
        _check_deadline(deadline, "verify_remote start")
        try:
            store_bytes, _ = _transport_read_bytes(self.transport, "store.json", deadline=deadline)
        except FileNotFoundError as exc:
            raise RemoteSyncError(
                "remote backup store not initialized (missing store.json)"
            ) from exc
        remote_store = record(parse_json(store_bytes.decode("utf-8")))
        if remote_store.get("schema") != STORE_SCHEMA:
            raise RemoteSyncError("invalid remote store.json schema")
        run_id = validate_id(string(remote_store["run_id"]), "remote run_id")
        plan_sha = validate_sha256(remote_store["plan_sha256"], "remote plan_sha256")
        if expected_run_id is not None and run_id != expected_run_id:
            raise RemoteSyncError(f"remote run_id mismatch: {run_id} != {expected_run_id}")
        if expected_plan_sha256 is not None and plan_sha != expected_plan_sha256:
            raise RemoteSyncError("remote plan_sha256 mismatch")

        try:
            ptr_bytes, _ = _transport_read_bytes(
                self.transport, REMOTE_POINTER_KEY, deadline=deadline
            )
        except FileNotFoundError as exc:
            raise RemoteSyncError("remote backup has no committed pointer.json") from exc
        ptr, prev_ptr = _parse_remote_pointer_doc(ptr_bytes, run_id=run_id, plan_sha=plan_sha)
        gen_id = validate_id(string(ptr["gen_id"]), "remote generation")
        if expected_gen_id is not None and gen_id != expected_gen_id:
            raise RemoteSyncError(
                f"remote current generation mismatch: remote={gen_id} != expected={expected_gen_id}"
            )

        ptr_manifest_sha = validate_sha256(ptr["generation_sha256"])
        ptr_content_sha = validate_sha256(ptr["content_sha256"])
        if expected_generation_sha256 is not None and ptr_manifest_sha != validate_sha256(
            expected_generation_sha256
        ):
            raise RemoteConflictError(
                f"remote generation {gen_id} has divergent generation_sha256: "
                f"remote={ptr_manifest_sha} != expected={expected_generation_sha256}"
            )
        if expected_content_sha256 is not None and ptr_content_sha != validate_sha256(
            expected_content_sha256
        ):
            raise RemoteConflictError(
                f"remote generation {gen_id} has divergent content_sha256: "
                f"remote={ptr_content_sha} != expected={expected_content_sha256}"
            )
        local_gen: Record | None = None
        local_gen_dir = self.store.generations_dir / gen_id
        if local_gen_dir.is_symlink():
            raise RemoteSyncError(f"local generation symlink refused: {local_gen_dir}")
        if local_gen_dir.exists():
            local_gen = self.store.verify(
                generation=gen_id,
                expected_run_id=run_id,
                expected_plan_sha256=plan_sha,
            )
        else:
            local_cur = self.store.verify_if_committed()
            if local_cur is not None and string(local_cur["gen_id"]) == gen_id:
                local_gen = local_cur
        if local_gen is not None:
            local_manifest_sha = validate_sha256(local_gen["generation_sha256"])
            local_content_sha = validate_sha256(local_gen["content_sha256"])
            if ptr_manifest_sha != local_manifest_sha or ptr_content_sha != local_content_sha:
                raise RemoteConflictError(
                    f"remote generation {gen_id} has divergent digest: "
                    f"remote=({ptr_manifest_sha}, {ptr_content_sha}) != "
                    f"local=({local_manifest_sha}, {local_content_sha})"
                )

        manifest_key = f"generations/{gen_id}/generation.json"
        committed_key = f"generations/{gen_id}/COMMITTED"
        try:
            manifest_bytes, _ = _transport_read_bytes(
                self.transport, manifest_key, deadline=deadline
            )
            committed_bytes, _ = _transport_read_bytes(
                self.transport, committed_key, deadline=deadline
            )
        except FileNotFoundError as exc:
            raise RemoteSyncError(f"incomplete remote generation {gen_id}: {exc}") from exc

        actual_manifest_sha = sha256_bytes(manifest_bytes)
        if committed_bytes.decode("utf-8").strip() != actual_manifest_sha:
            raise RemoteSyncError(f"remote COMMITTED sentinel mismatch for {gen_id}")
        if actual_manifest_sha != ptr_manifest_sha:
            raise RemoteSyncError(f"remote pointer.json generation_sha256 mismatch for {gen_id}")

        manifest = record(parse_json(manifest_bytes.decode("utf-8")))
        if (
            manifest.get("schema") != GENERATION_SCHEMA
            or manifest.get("gen_id") != gen_id
            or manifest.get("run_id") != run_id
            or manifest.get("plan_sha256") != plan_sha
        ):
            raise RemoteSyncError(f"remote generation.json identity mismatch for {gen_id}")
        if any(manifest.get(k) != ptr[k] for k in ("seq", "progress", "content_sha256")):
            raise RemoteSyncError(
                f"remote pointer metadata disagrees with generation.json: {gen_id}"
            )

        checked_files = 0
        for item in sequence(manifest["files"]):
            frec = record(item)
            rel = safe_relpath(string(frec["path"])).as_posix()
            key = f"generations/{gen_id}/files/{rel}"
            meta = _transport_stat(self.transport, key, deadline=deadline)
            if meta is None:
                raise RemoteSyncError(f"missing remote payload file: {key}")
            expected_size = integer(frec["bytes"])
            expected_sha = validate_sha256(frec["sha256"])
            _verify_immutable_match(
                meta,
                key=key,
                expected_size=expected_size,
                expected_sha256=expected_sha,
                transport=self.transport,
                deadline=deadline,
            )
            checked_files += 1

        return {
            "status": "verified",
            "gen_id": gen_id,
            "previous_gen_id": None if prev_ptr is None else string(prev_ptr["gen_id"]),
            "seq": integer(manifest["seq"]),
            "run_id": run_id,
            "plan_sha256": plan_sha,
            "generation_sha256": actual_manifest_sha,
            "content_sha256": ptr_content_sha,
            "progress": manifest["progress"],
            "verified_files": checked_files,
        }

    def remote_lag(self, *, deadline: Deadline = None) -> Record:
        local_cur = self.store.verify_if_committed()
        local_gen = None if local_cur is None else string(local_cur["gen_id"])
        local_seq = 0 if local_cur is None else integer(local_cur["seq"])
        local_prog = (0, 0, 0) if local_cur is None else progress_tuple(local_cur["progress"])
        local_manifest_sha = (
            None if local_cur is None else validate_sha256(local_cur["generation_sha256"])
        )
        local_content_sha = (
            None if local_cur is None else validate_sha256(local_cur["content_sha256"])
        )

        remote_gen: str | None = None
        remote_seq: int | None = None
        remote_prog: tuple[int, int, int] | None = None
        remote_progress_raw: Record | None = None
        remote_manifest_sha: str | None = None
        remote_content_sha: str | None = None
        try:
            ptr_bytes, _ = _transport_read_bytes(
                self.transport, REMOTE_POINTER_KEY, deadline=deadline
            )
            doc = record(parse_json(ptr_bytes.decode("utf-8")))
            if doc.get("schema") == REMOTE_POINTER_SCHEMA:
                ptr = record(doc["current"])
                parsed_gen = string(ptr["gen_id"])
                parsed_seq = integer(ptr["seq"])
                parsed_progress_raw = record(ptr["progress"])
                parsed_prog = progress_tuple(parsed_progress_raw)
                parsed_manifest_sha = validate_sha256(ptr["generation_sha256"])
                parsed_content_sha = validate_sha256(ptr["content_sha256"])
                remote_gen = parsed_gen
                remote_seq = parsed_seq
                remote_progress_raw = parsed_progress_raw
                remote_prog = parsed_prog
                remote_manifest_sha = parsed_manifest_sha
                remote_content_sha = parsed_content_sha
        except (FileNotFoundError, ValueError):
            pass

        if local_gen is not None and local_gen == remote_gen:
            if remote_manifest_sha != local_manifest_sha or remote_content_sha != local_content_sha:
                raise RemoteConflictError(
                    f"remote generation {remote_gen} has divergent digest: "
                    f"remote=({remote_manifest_sha}, {remote_content_sha}) != "
                    f"local=({local_manifest_sha}, {local_content_sha})"
                )

        r_seq = remote_seq or 0
        r_upd = remote_prog[1] if remote_prog is not None else 0
        r_shards = remote_prog[2] if remote_prog is not None else 0
        return {
            "local_current": local_gen,
            "local_seq": local_seq,
            "local_progress": None if local_cur is None else local_cur["progress"],
            "local_generation_sha256": local_manifest_sha,
            "local_content_sha256": local_content_sha,
            "remote_current": remote_gen,
            "remote_seq": remote_seq,
            "remote_progress": remote_progress_raw,
            "remote_generation_sha256": remote_manifest_sha,
            "remote_content_sha256": remote_content_sha,
            "seq_lag": max(0, local_seq - r_seq),
            "update_lag": max(0, local_prog[1] - r_upd),
            "shard_lag": max(0, local_prog[2] - r_shards),
            "synced": (
                local_gen is not None
                and local_gen == remote_gen
                and remote_manifest_sha == local_manifest_sha
                and remote_content_sha == local_content_sha
            ),
        }

    def require_synced_before_teardown(self, *, deadline: Deadline = None) -> Record:
        local_cur = self.store.verify()
        local_gen = string(local_cur["gen_id"])
        run_id = string(local_cur["run_id"])
        plan_sha = string(local_cur["plan_sha256"])
        local_manifest_sha = validate_sha256(local_cur["generation_sha256"])
        local_content_sha = validate_sha256(local_cur["content_sha256"])
        verified = self.verify_remote(
            expected_gen_id=local_gen,
            expected_run_id=run_id,
            expected_plan_sha256=plan_sha,
            expected_generation_sha256=local_manifest_sha,
            expected_content_sha256=local_content_sha,
            deadline=deadline,
        )
        lag = self.remote_lag(deadline=deadline)
        if not bool(lag["synced"]):
            raise RemoteSyncError(
                f"teardown blocked: local generation {local_gen} not synced to remote "
                f"(remote_current={lag['remote_current']})"
            )
        return cast(Record, {"status": "teardown_safe", "remote": verified, "lag": lag})


def read_local_store_identity(store: BackupStore) -> Record:
    return read_json(store.root / "store.json")
