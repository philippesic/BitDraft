from __future__ import annotations

import base64
import fcntl
import functools
import json
import logging
import os
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Protocol, TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    import functions_framework as _functions_framework  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local test environments without functions-framework
    _functions_framework = None

LOG = logging.getLogger("bitdraft.billing_killswitch")
if not LOG.handlers:
    logging.basicConfig(level=logging.INFO)

T = TypeVar("T")

COMPUTE_BASE = "https://compute.googleapis.com/compute/v1"
BILLING_BASE = "https://cloudbilling.googleapis.com/v1"
STORAGE_BASE = "https://storage.googleapis.com/storage/v1"
STORAGE_UPLOAD_BASE = "https://storage.googleapis.com/upload/storage/v1"
METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
)

DISPOSABLE_DISK_LABEL_KEY = "bitdraft-disposable"
DISPOSABLE_DISK_LABEL_VALUE = "true"
VM_MANAGED_LABEL_KEY = "bitdraft-managed"
VM_MANAGED_LABEL_VALUE = "true"
DEFAULT_VM_NAME_PREFIXES: tuple[str, ...] = ("bitdraft-",)
TARGET_VM_STATUSES = frozenset(
    {
        "PROVISIONING",
        "STAGING",
        "RUNNING",
        "STOPPING",
        "SUSPENDING",
        "SUSPENDED",
        "TERMINATED",
    }
)
TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _billing_timezone() -> tzinfo:
    try:
        return ZoneInfo("America/Los_Angeles")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=-8))


BILLING_TZ = _billing_timezone()


class TransientGcpError(RuntimeError):
    pass


class NotFoundGcpError(RuntimeError):
    pass


class PermanentGcpError(RuntimeError):
    pass


class KillswitchPartialFailureError(RuntimeError):
    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class BudgetRule:
    name: str
    cost_threshold: float
    ratio_threshold: float
    budget_id: str | None = None


@dataclass(frozen=True)
class BudgetNotification:
    payload: dict[str, Any]
    attributes: dict[str, str] = field(default_factory=dict)
    publish_time: str | None = None
    message_id: str | None = None


@dataclass(frozen=True)
class BudgetWatermark:
    budget_key: str
    cost_interval_start: str | None
    publish_time: str | None
    cost_amount: float
    message_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_key": self.budget_key,
            "cost_interval_start": self.cost_interval_start,
            "publish_time": self.publish_time,
            "cost_amount": self.cost_amount,
            "message_id": self.message_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BudgetWatermark:
        return cls(
            budget_key=str(raw["budget_key"]),
            cost_interval_start=(
                None if raw.get("cost_interval_start") is None else str(raw["cost_interval_start"])
            ),
            publish_time=None if raw.get("publish_time") is None else str(raw["publish_time"]),
            cost_amount=float(raw.get("cost_amount", 0.0)),
            message_id=None if raw.get("message_id") is None else str(raw["message_id"]),
        )


def _evaluate_watermark_ordering(
    prev: BudgetWatermark, candidate: BudgetWatermark
) -> tuple[bool, str]:
    if candidate.cost_interval_start is not None and prev.cost_interval_start is not None:
        try:
            cur_int = _parse_utc_timestamp(candidate.cost_interval_start)
            prev_int = _parse_utc_timestamp(prev.cost_interval_start)
        except ValueError:
            return False, "invalid_billing_period"
        if cur_int < prev_int:
            return False, "stale_notification"
        if cur_int > prev_int:
            return True, "newer_billing_period"
    elif candidate.cost_interval_start is None and prev.cost_interval_start is not None:
        return False, "stale_notification"

    if candidate.publish_time is not None and prev.publish_time is not None:
        try:
            cur_pub = _parse_utc_timestamp(candidate.publish_time)
            prev_pub = _parse_utc_timestamp(prev.publish_time)
        except ValueError:
            return False, "invalid_publish_time"
        if cur_pub < prev_pub:
            return False, "stale_notification"
        if cur_pub > prev_pub:
            return True, "ok"
        if candidate.message_id is not None and prev.message_id is not None:
            if candidate.message_id == prev.message_id:
                return False, "duplicate_notification"
            if candidate.cost_amount != prev.cost_amount:
                return (
                    (True, "ok")
                    if candidate.cost_amount > prev.cost_amount
                    else (False, "stale_notification")
                )
            return (
                (True, "ok")
                if candidate.message_id > prev.message_id
                else (False, "stale_notification")
            )
        return (
            (True, "ok")
            if candidate.cost_amount > prev.cost_amount
            else (False, "stale_notification")
        )
    if candidate.publish_time is None and prev.publish_time is not None:
        return False, "stale_notification"
    if candidate.publish_time is not None and prev.publish_time is None:
        return True, "ok"
    return (
        (True, "ok") if candidate.cost_amount > prev.cost_amount else (False, "stale_notification")
    )


def _should_advance_watermark(prev: BudgetWatermark, candidate: BudgetWatermark) -> bool:
    allowed, _reason = _evaluate_watermark_ordering(prev, candidate)
    return allowed


class WatermarkStore(Protocol):
    def get(self, budget_key: str) -> BudgetWatermark | None: ...

    def set(self, watermark: BudgetWatermark) -> None: ...


class InMemoryWatermarkStore:
    def __init__(self) -> None:
        self._store: dict[str, BudgetWatermark] = {}
        self._lock = threading.Lock()

    def get(self, budget_key: str) -> BudgetWatermark | None:
        with self._lock:
            return self._store.get(budget_key)

    def compare_and_set(self, watermark: BudgetWatermark) -> bool:
        with self._lock:
            prev = self._store.get(watermark.budget_key)
            if prev is not None and not _should_advance_watermark(prev, watermark):
                return False
            self._store[watermark.budget_key] = watermark
            return True

    def set(self, watermark: BudgetWatermark) -> None:
        self.compare_and_set(watermark)


class FileWatermarkStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _lock_path(self) -> Path:
        return self.path.with_name(f"{self.path.name}.lock")

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}

    def get(self, budget_key: str) -> BudgetWatermark | None:
        with self._lock:
            data = self._load()
            entry = data.get(budget_key)
            return None if entry is None else BudgetWatermark.from_dict(entry)

    def compare_and_set(self, watermark: BudgetWatermark) -> bool:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock_path().open("ab") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                data = self._load()
                existing_raw = data.get(watermark.budget_key)
                if existing_raw is not None:
                    prev = BudgetWatermark.from_dict(existing_raw)
                    if not _should_advance_watermark(prev, watermark):
                        return False
                data[watermark.budget_key] = watermark.to_dict()
                payload = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("utf-8")
                fd, tmp_name = tempfile.mkstemp(prefix=".tmp-wm-", dir=self.path.parent)
                tmp = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as sink:
                        sink.write(payload)
                        sink.flush()
                        os.fsync(sink.fileno())
                    os.replace(tmp, self.path)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
                return True

    def set(self, watermark: BudgetWatermark) -> None:
        self.compare_and_set(watermark)


class GcsWatermarkStore:
    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "killswitch-watermarks",
        timeout_seconds: float = 15.0,
        max_cas_attempts: int = 8,
    ) -> None:
        self.bucket = bucket.strip().removeprefix("gs://").strip("/")
        if not self.bucket:
            raise ValueError("GCS watermark bucket must be non-empty")
        if max_cas_attempts < 1:
            raise ValueError("max_cas_attempts must be >= 1")
        self.prefix = prefix.strip("/")
        self.timeout_seconds = timeout_seconds
        self.max_cas_attempts = max_cas_attempts
        self._locks_guard = threading.Lock()
        self._budget_locks: dict[str, threading.Lock] = {}

    def _budget_lock(self, budget_key: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._budget_locks.get(budget_key)
            if lock is None:
                lock = threading.Lock()
                self._budget_locks[budget_key] = lock
            return lock

    def _access_token(self) -> str:
        req = urllib.request.Request(
            METADATA_TOKEN_URL,
            headers={"Metadata-Flavor": "Google"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            exc.close()
            raise TransientGcpError(f"failed to fetch GCE metadata token: {exc}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransientGcpError(f"failed to fetch GCE metadata token: {exc}") from exc
        token = str(data.get("access_token", ""))
        if not token:
            raise TransientGcpError("empty access_token from metadata server")
        return token

    def _object_name(self, budget_key: str) -> str:
        safe = urllib.parse.quote(budget_key, safe="._-")
        return f"{self.prefix}/{safe}.json" if self.prefix else f"{safe}.json"

    def _get_object_generation(self, obj: str, token: str) -> str | None:
        url = f"{STORAGE_BASE}/b/{self.bucket}/o/{obj}?alt=json"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
                gen = meta.get("generation") if isinstance(meta, dict) else None
                cleaned = "" if gen is None else str(gen).strip()
                if not cleaned:
                    raise TransientGcpError("missing generation metadata for GCS watermark object")
                return cleaned
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code == 404:
                return None
            if exc.code in TRANSIENT_HTTP_CODES:
                raise TransientGcpError(
                    f"HTTP {exc.code} reading watermark metadata: {exc}"
                ) from exc
            raise PermanentGcpError(f"HTTP {exc.code} reading watermark metadata: {exc}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransientGcpError(f"network error reading watermark metadata: {exc}") from exc

    def _get_with_generation(self, budget_key: str) -> tuple[BudgetWatermark | None, str]:
        obj = urllib.parse.quote(self._object_name(budget_key), safe="")
        for _attempt in range(self.max_cas_attempts):
            token = self._access_token()
            # Fetch metadata first so media read is strictly pinned to the exact generation.
            generation = self._get_object_generation(obj, token)
            if generation is None:
                return None, "0"
            url = (
                f"{STORAGE_BASE}/b/{self.bucket}/o/{obj}"
                f"?alt=media&generation={urllib.parse.quote(generation, safe='')}"
            )
            req = urllib.request.Request(
                url,
                headers={"Authorization": f"Bearer {token}"},
                method="GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    gen_hdr = resp.headers.get("x-goog-generation")
                    if gen_hdr is not None and str(gen_hdr).strip() != generation:
                        continue
                    raw = json.loads(resp.read().decode("utf-8"))
                    wm = BudgetWatermark.from_dict(raw) if isinstance(raw, dict) else None
                    return wm, generation
            except urllib.error.HTTPError as exc:
                exc.close()
                if exc.code == 404:
                    continue
                if exc.code in TRANSIENT_HTTP_CODES:
                    raise TransientGcpError(f"HTTP {exc.code} reading watermark: {exc}") from exc
                raise PermanentGcpError(f"HTTP {exc.code} reading watermark: {exc}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise TransientGcpError(f"network error reading watermark: {exc}") from exc
        raise TransientGcpError(
            f"GCS watermark pinned read failed after {self.max_cas_attempts} attempts "
            f"for {budget_key!r}"
        )

    def get(self, budget_key: str) -> BudgetWatermark | None:
        wm, _gen = self._get_with_generation(budget_key)
        return wm

    def compare_and_set(self, watermark: BudgetWatermark) -> bool:
        obj = urllib.parse.quote(self._object_name(watermark.budget_key), safe="")
        payload = json.dumps(watermark.to_dict(), sort_keys=True).encode("utf-8")
        with self._budget_lock(watermark.budget_key):
            for _attempt in range(self.max_cas_attempts):
                prev, generation = self._get_with_generation(watermark.budget_key)
                if prev is not None and not _should_advance_watermark(prev, watermark):
                    return False
                token = self._access_token()
                url = (
                    f"{STORAGE_UPLOAD_BASE}/b/{self.bucket}/o"
                    f"?uploadType=media&name={obj}&ifGenerationMatch={urllib.parse.quote(generation, safe='')}"
                )
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                        resp.read()
                    return True
                except urllib.error.HTTPError as exc:
                    exc.close()
                    if exc.code in {409, 412}:
                        continue
                    if exc.code in TRANSIENT_HTTP_CODES:
                        raise TransientGcpError(
                            f"HTTP {exc.code} writing watermark: {exc}"
                        ) from exc
                    raise PermanentGcpError(f"HTTP {exc.code} writing watermark: {exc}") from exc
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    raise TransientGcpError(f"network error writing watermark: {exc}") from exc
        raise TransientGcpError(
            f"GCS watermark CAS failed after {self.max_cas_attempts} concurrent attempts "
            f"for {watermark.budget_key!r}"
        )

    def set(self, watermark: BudgetWatermark) -> None:
        self.compare_and_set(watermark)


@dataclass(frozen=True)
class KillswitchConfig:
    project_id: str
    budget_rules: tuple[BudgetRule, ...]
    authorized_budget_ids: frozenset[str] = frozenset()
    require_billing_period: bool = False
    vm_name_prefixes: tuple[str, ...] = DEFAULT_VM_NAME_PREFIXES
    vm_required_label_key: str = VM_MANAGED_LABEL_KEY
    vm_required_label_value: str = VM_MANAGED_LABEL_VALUE
    watermark_gcs_bucket: str | None = None
    watermark_gcs_prefix: str = "killswitch-watermarks"
    watermark_file_path: str | None = None
    enable_billing_unlink: bool = False
    archive_project_ids: frozenset[str] = frozenset()
    dry_run: bool = False
    max_retries: int = 3
    retry_base_seconds: float = 0.5
    op_poll_seconds: float = 1.0
    op_timeout_seconds: float = 120.0

    @classmethod
    def from_env(cls) -> KillswitchConfig:
        project_id = os.environ.get("GCP_PROJECT_ID", "bitdraft").strip()
        if not project_id:
            raise ValueError("GCP_PROJECT_ID must be non-empty")
        credit_name = os.environ.get("CREDIT_BUDGET_NAME", "bitdraft-credit-400").strip()
        uncovered_name = os.environ.get("UNCOVERED_BUDGET_NAME", "bitdraft-uncovered-1").strip()
        credit_id = (
            os.environ.get("CREDIT_BUDGET_ID", "").strip()
            or os.environ.get("GROSS_BUDGET_ID", "").strip()
            or None
        )
        uncovered_id = os.environ.get("UNCOVERED_BUDGET_ID", "").strip() or None
        rules_json = os.environ.get("AUTHORIZED_BUDGET_RULES", "").strip()
        if rules_json:
            raw_rules = json.loads(rules_json)
            if not isinstance(raw_rules, list):
                raise ValueError("AUTHORIZED_BUDGET_RULES must be a JSON list")
            rules = tuple(
                BudgetRule(
                    name=str(item["name"]),
                    cost_threshold=float(item["cost_threshold"]),
                    ratio_threshold=float(item["ratio_threshold"]),
                    budget_id=(
                        None
                        if item.get("budget_id") is None or not str(item.get("budget_id")).strip()
                        else str(item["budget_id"]).strip()
                    ),
                )
                for item in raw_rules
            )
        else:
            rules = (
                BudgetRule(
                    name=credit_name,
                    cost_threshold=390.0,
                    ratio_threshold=0.975,
                    budget_id=credit_id,
                ),
                BudgetRule(
                    name=uncovered_name,
                    cost_threshold=0.50,
                    ratio_threshold=0.50,
                    budget_id=uncovered_id,
                ),
            )
        auth_ids_raw = os.environ.get("AUTHORIZED_BUDGET_IDS", "")
        authorized_budget_ids = frozenset(p.strip() for p in auth_ids_raw.split(",") if p.strip())
        require_period = os.environ.get("REQUIRE_BILLING_PERIOD", "true").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        prefixes_raw = os.environ.get("AUTHORIZED_VM_PREFIXES", "").strip()
        vm_prefixes = (
            tuple(p.strip() for p in prefixes_raw.split(",") if p.strip())
            if prefixes_raw
            else DEFAULT_VM_NAME_PREFIXES
        )
        archive_raw = os.environ.get("ARCHIVE_PROJECT_IDS", "")
        archive_ids = frozenset(p.strip() for p in archive_raw.split(",") if p.strip())
        enable_unlink = os.environ.get("ENABLE_BILLING_UNLINK", "false").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        dry_run = os.environ.get("DRY_RUN", "false").strip().lower() in {"1", "true", "yes"}
        wm_bucket = os.environ.get("WATERMARK_GCS_BUCKET", "").strip() or None
        wm_prefix = (
            os.environ.get("WATERMARK_GCS_PREFIX", "killswitch-watermarks").strip()
            or "killswitch-watermarks"
        )
        wm_file = os.environ.get("WATERMARK_FILE_PATH", "").strip() or None
        return cls(
            project_id=project_id,
            budget_rules=rules,
            authorized_budget_ids=authorized_budget_ids,
            require_billing_period=require_period,
            vm_name_prefixes=vm_prefixes,
            watermark_gcs_bucket=wm_bucket,
            watermark_gcs_prefix=wm_prefix,
            watermark_file_path=wm_file,
            enable_billing_unlink=enable_unlink,
            archive_project_ids=archive_ids,
            dry_run=dry_run,
        )


@dataclass(frozen=True)
class VmInfo:
    name: str
    zone: str
    status: str
    provisioning_model: str = ""
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DiskInfo:
    name: str
    zone: str
    users: tuple[str, ...]
    labels: dict[str, str]


class GcpClient(Protocol):
    def list_instances(self, project_id: str) -> list[VmInfo]: ...

    def delete_instance(self, project_id: str, zone: str, name: str) -> str: ...

    def stop_instance(self, project_id: str, zone: str, name: str) -> str: ...

    def list_disks(self, project_id: str) -> list[DiskInfo]: ...

    def delete_disk(self, project_id: str, zone: str, name: str) -> str: ...

    def get_zone_operation(self, project_id: str, zone: str, op_name: str) -> dict[str, Any]: ...

    def unlink_billing(self, project_id: str) -> dict[str, Any]: ...


def _extract_zone_name(zone_ref: str) -> str:
    return zone_ref.rsplit("/", 1)[-1]


class RestGcpClient:
    def __init__(self, *, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = timeout_seconds

    def _access_token(self) -> str:
        req = urllib.request.Request(
            METADATA_TOKEN_URL,
            headers={"Metadata-Flavor": "Google"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            exc.close()
            raise TransientGcpError(f"failed to fetch GCE metadata token: {exc}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransientGcpError(f"failed to fetch GCE metadata token: {exc}") from exc
        token = str(data.get("access_token", ""))
        if not token:
            raise TransientGcpError("empty access_token from metadata server")
        return token

    def _request(
        self,
        method: str,
        url: str,
        *,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        token = self._access_token()
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Authorization": f"Bearer {token}"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=payload, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                parsed: Any = json.loads(raw) if raw.strip() else {}
                return parsed if isinstance(parsed, dict) else {}
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            finally:
                exc.close()
            if exc.code == 404:
                raise NotFoundGcpError(f"HTTP 404 for {method} {url}: {detail}") from exc
            if exc.code in TRANSIENT_HTTP_CODES:
                raise TransientGcpError(f"HTTP {exc.code} for {method} {url}: {detail}") from exc
            raise PermanentGcpError(f"HTTP {exc.code} for {method} {url}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransientGcpError(f"network error for {method} {url}: {exc}") from exc

    def list_instances(self, project_id: str) -> list[VmInfo]:
        vms: list[VmInfo] = []
        page_token: str | None = None
        while True:
            qs = f"?pageToken={urllib.parse.quote(page_token)}" if page_token else ""
            url = f"{COMPUTE_BASE}/projects/{project_id}/aggregated/instances{qs}"
            data = self._request("GET", url)
            items = data.get("items", {})
            if isinstance(items, dict):
                for zone_key, scoped in items.items():
                    if not isinstance(scoped, dict):
                        continue
                    for inst in scoped.get("instances", []) or []:
                        if not isinstance(inst, dict):
                            continue
                        zone_str = _extract_zone_name(str(inst.get("zone") or zone_key))
                        scheduling = inst.get("scheduling")
                        prov_model = (
                            str(scheduling.get("provisioningModel", "")).upper()
                            if isinstance(scheduling, dict)
                            else ""
                        )
                        raw_labels = inst.get("labels")
                        labels = (
                            {str(k): str(v) for k, v in raw_labels.items()}
                            if isinstance(raw_labels, dict)
                            else {}
                        )
                        vms.append(
                            VmInfo(
                                name=str(inst["name"]),
                                zone=zone_str,
                                status=str(inst.get("status", "UNKNOWN")),
                                provisioning_model=prov_model,
                                labels=labels,
                            )
                        )
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return vms

    def get_instance(self, project_id: str, zone: str, name: str) -> VmInfo | None:
        url = f"{COMPUTE_BASE}/projects/{project_id}/zones/{zone}/instances/{name}"
        try:
            inst = self._request("GET", url)
        except NotFoundGcpError:
            return None
        scheduling = inst.get("scheduling")
        prov_model = (
            str(scheduling.get("provisioningModel", "")).upper()
            if isinstance(scheduling, dict)
            else ""
        )
        raw_labels = inst.get("labels")
        labels = (
            {str(k): str(v) for k, v in raw_labels.items()} if isinstance(raw_labels, dict) else {}
        )
        return VmInfo(
            name=str(inst.get("name", name)),
            zone=_extract_zone_name(str(inst.get("zone") or zone)),
            status=str(inst.get("status", "UNKNOWN")),
            provisioning_model=prov_model,
            labels=labels,
        )

    def delete_instance(self, project_id: str, zone: str, name: str) -> str:
        url = f"{COMPUTE_BASE}/projects/{project_id}/zones/{zone}/instances/{name}"
        op = self._request("DELETE", url)
        return str(op.get("name", ""))

    def stop_instance(self, project_id: str, zone: str, name: str) -> str:
        url = f"{COMPUTE_BASE}/projects/{project_id}/zones/{zone}/instances/{name}/stop"
        op = self._request("POST", url)
        return str(op.get("name", ""))

    def get_disk(self, project_id: str, zone: str, name: str) -> DiskInfo | None:
        url = f"{COMPUTE_BASE}/projects/{project_id}/zones/{zone}/disks/{name}"
        try:
            disk = self._request("GET", url)
        except NotFoundGcpError:
            return None
        raw_users = disk.get("users") or []
        raw_labels = disk.get("labels") or {}
        return DiskInfo(
            name=str(disk.get("name", name)),
            zone=_extract_zone_name(str(disk.get("zone") or zone)),
            users=tuple(str(u) for u in raw_users),
            labels={str(k): str(v) for k, v in raw_labels.items()},
        )

    def list_disks(self, project_id: str) -> list[DiskInfo]:
        disks: list[DiskInfo] = []
        page_token: str | None = None
        while True:
            qs = f"?pageToken={urllib.parse.quote(page_token)}" if page_token else ""
            url = f"{COMPUTE_BASE}/projects/{project_id}/aggregated/disks{qs}"
            data = self._request("GET", url)
            items = data.get("items", {})
            if isinstance(items, dict):
                for zone_key, scoped in items.items():
                    if not isinstance(scoped, dict):
                        continue
                    for disk in scoped.get("disks", []) or []:
                        if not isinstance(disk, dict):
                            continue
                        zone_str = _extract_zone_name(str(disk.get("zone") or zone_key))
                        raw_users = disk.get("users") or []
                        raw_labels = disk.get("labels") or {}
                        disks.append(
                            DiskInfo(
                                name=str(disk["name"]),
                                zone=zone_str,
                                users=tuple(str(u) for u in raw_users),
                                labels={str(k): str(v) for k, v in raw_labels.items()},
                            )
                        )
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return disks

    def delete_disk(self, project_id: str, zone: str, name: str) -> str:
        url = f"{COMPUTE_BASE}/projects/{project_id}/zones/{zone}/disks/{name}"
        op = self._request("DELETE", url)
        return str(op.get("name", ""))

    def get_zone_operation(self, project_id: str, zone: str, op_name: str) -> dict[str, Any]:
        url = f"{COMPUTE_BASE}/projects/{project_id}/zones/{zone}/operations/{op_name}"
        return self._request("GET", url)

    def unlink_billing(self, project_id: str) -> dict[str, Any]:
        url = f"{BILLING_BASE}/projects/{project_id}/billingInfo"
        return self._request("PUT", url, body={"billingAccountName": ""})


def retry_transient(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    last_exc: TransientGcpError | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except TransientGcpError as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                break
            sleep_fn(base_delay * (2**attempt))
    assert last_exc is not None
    raise last_exc


def poll_zone_operation(
    client: GcpClient,
    project_id: str,
    zone: str,
    op_name: str,
    *,
    poll_seconds: float = 1.0,
    timeout_seconds: float = 120.0,
    max_retries: int = 3,
    retry_base_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    if not op_name:
        return {"status": "DONE"}
    deadline = clock_fn() + timeout_seconds
    while True:
        op = retry_transient(
            lambda: client.get_zone_operation(project_id, zone, op_name),
            max_attempts=max_retries,
            base_delay=retry_base_seconds,
            sleep_fn=sleep_fn,
        )
        if str(op.get("status", "")).upper() == "DONE":
            if op.get("error"):
                raise PermanentGcpError(f"zone operation {zone}/{op_name} failed: {op['error']}")
            return op
        if clock_fn() >= deadline:
            raise TransientGcpError(
                f"timed out waiting for zone operation {zone}/{op_name} to finish"
            )
        sleep_fn(poll_seconds)


def _opt_str(value: object) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _event_meta(event: object, key: str) -> str | None:
    if isinstance(event, Mapping):
        val = event.get(key)
        if val is not None:
            return _opt_str(val)
    return _opt_str(getattr(event, key, None))


def _decode_b64_json(encoded: object) -> dict[str, Any]:
    if isinstance(encoded, str):
        decoded = base64.b64decode(encoded).decode("utf-8")
        parsed = json.loads(decoded)
    elif isinstance(encoded, (bytes, bytearray)):
        parsed = json.loads(encoded.decode("utf-8"))
    else:
        raise ValueError("unsupported message.data type")
    if not isinstance(parsed, dict):
        raise ValueError("decoded budget payload must be a JSON object")
    return parsed


def decode_budget_envelope(event: object, context: object = None) -> BudgetNotification:
    raw_data: Any = getattr(event, "data", event)

    if isinstance(raw_data, dict) and "message" in raw_data:
        msg = raw_data["message"]
        if not isinstance(msg, dict) or "data" not in msg:
            raise ValueError("CloudEvent Pub/Sub envelope missing message.data")
        parsed = _decode_b64_json(msg["data"])
        raw_attrs = msg.get("attributes")
        attrs = (
            {str(k): str(v) for k, v in raw_attrs.items()} if isinstance(raw_attrs, dict) else {}
        )
        publish_time = (
            _opt_str(msg.get("publishTime"))
            or _opt_str(msg.get("publish_time"))
            or _opt_str(raw_data.get("time"))
            or _event_meta(event, "time")
            or _opt_str(getattr(context, "timestamp", None))
        )
        message_id = (
            _opt_str(msg.get("messageId"))
            or _opt_str(msg.get("message_id"))
            or _opt_str(raw_data.get("id"))
            or _event_meta(event, "id")
            or _opt_str(getattr(context, "event_id", None))
        )
        return BudgetNotification(
            payload=parsed,
            attributes=attrs,
            publish_time=publish_time,
            message_id=message_id,
        )

    if (
        isinstance(raw_data, dict)
        and "data" in raw_data
        and isinstance(raw_data["data"], (str, bytes, bytearray))
    ):
        parsed = _decode_b64_json(raw_data["data"])
        raw_attrs = raw_data.get("attributes")
        attrs = (
            {str(k): str(v) for k, v in raw_attrs.items()} if isinstance(raw_attrs, dict) else {}
        )
        publish_time = (
            _opt_str(raw_data.get("publishTime"))
            or _opt_str(raw_data.get("publish_time"))
            or _opt_str(getattr(context, "timestamp", None))
            or _event_meta(event, "time")
        )
        message_id = (
            _opt_str(raw_data.get("messageId"))
            or _opt_str(raw_data.get("message_id"))
            or _opt_str(getattr(context, "event_id", None))
            or _event_meta(event, "id")
        )
        return BudgetNotification(
            payload=parsed,
            attributes=attrs,
            publish_time=publish_time,
            message_id=message_id,
        )

    if isinstance(raw_data, dict):
        raw_attrs = raw_data.get("attributes")
        attrs = (
            {str(k): str(v) for k, v in raw_attrs.items()} if isinstance(raw_attrs, dict) else {}
        )
        publish_time = (
            _opt_str(raw_data.get("publishTime"))
            or _event_meta(event, "time")
            or _opt_str(getattr(context, "timestamp", None))
        )
        message_id = (
            _opt_str(raw_data.get("messageId"))
            or _event_meta(event, "id")
            or _opt_str(getattr(context, "event_id", None))
        )
        return BudgetNotification(
            payload=dict(raw_data),
            attributes=attrs,
            publish_time=publish_time,
            message_id=message_id,
        )

    raise ValueError(f"unsupported CloudEvent payload type: {type(raw_data).__name__}")


def decode_budget_payload(event: object) -> dict[str, Any]:
    return decode_budget_envelope(event).payload


def _parse_utc_timestamp(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _is_current_billing_period(cost_interval_start: str, now_utc: datetime) -> tuple[bool, str]:
    try:
        start_utc = _parse_utc_timestamp(cost_interval_start)
    except ValueError:
        return False, "invalid_billing_period"
    if start_utc > now_utc + timedelta(hours=24):
        return False, "future_billing_period"
    start_pt = start_utc.astimezone(BILLING_TZ)
    now_pt = now_utc.astimezone(BILLING_TZ)
    matches_pt = (start_pt.year, start_pt.month) == (now_pt.year, now_pt.month)
    matches_utc = (start_utc.year, start_utc.month) == (now_utc.year, now_utc.month)
    if not (matches_pt or matches_utc):
        return False, "stale_billing_period"
    return True, "ok"


def _check_watermark_ordering(
    prev: BudgetWatermark,
    *,
    cost_interval_start: str | None,
    publish_time: str | None,
    cost_amount: float,
    message_id: str | None,
) -> tuple[bool, str]:
    candidate = BudgetWatermark(
        budget_key=prev.budget_key,
        cost_interval_start=cost_interval_start,
        publish_time=publish_time,
        cost_amount=cost_amount,
        message_id=message_id,
    )
    return _evaluate_watermark_ordering(prev, candidate)


def _is_authorized_target_vm(vm: VmInfo, config: KillswitchConfig) -> tuple[bool, str]:
    if vm.status.upper() not in TARGET_VM_STATUSES:
        return False, "ignored_status"
    if vm.provisioning_model.upper() != "SPOT":
        return False, "non_spot"
    label_val = vm.labels.get(config.vm_required_label_key)
    if label_val == "false":
        return False, "explicit_opt_out"
    has_managed_label = label_val == config.vm_required_label_value
    has_authorized_prefix = any(vm.name.startswith(prefix) for prefix in config.vm_name_prefixes)
    if not (has_managed_label or has_authorized_prefix):
        return False, "unauthorized_vm"
    return True, "authorized"


def _match_budget_rule(budget_name: str, rules: tuple[BudgetRule, ...]) -> BudgetRule | None:
    for rule in rules:
        if rule.name == budget_name:
            return rule
    return None


def _should_fire(payload: dict[str, Any], rule: BudgetRule) -> tuple[bool, str]:
    cost_raw = payload.get("costAmount")
    budget_raw = payload.get("budgetAmount")
    alert_raw = payload.get("alertThresholdExceeded")

    cost = float(cost_raw) if cost_raw is not None else 0.0
    budget = float(budget_raw) if budget_raw is not None else 0.0
    alert_ratio = float(alert_raw) if alert_raw is not None else None
    computed_ratio = (cost / budget) if budget > 0 else 0.0

    if cost >= rule.cost_threshold:
        return True, f"costAmount ${cost:.2f} >= threshold ${rule.cost_threshold:.2f}"
    if alert_ratio is not None and alert_ratio >= rule.ratio_threshold:
        return True, f"alertThresholdExceeded {alert_ratio:.4f} >= {rule.ratio_threshold:.4f}"
    if computed_ratio >= rule.ratio_threshold:
        return True, f"cost/budget ratio {computed_ratio:.4f} >= {rule.ratio_threshold:.4f}"
    return (
        False,
        f"costAmount ${cost:.2f} (< ${rule.cost_threshold:.2f}) and ratio "
        f"{computed_ratio:.4f} (< {rule.ratio_threshold:.4f})",
    )


def _vm_exists(
    client: GcpClient,
    project_id: str,
    zone: str,
    name: str,
    *,
    config: KillswitchConfig,
    sleep_fn: Callable[[float], None],
) -> bool:
    get_inst = getattr(client, "get_instance", None)
    if callable(get_inst):
        try:
            found = retry_transient(
                functools.partial(get_inst, project_id, zone, name),
                max_attempts=config.max_retries,
                base_delay=config.retry_base_seconds,
                sleep_fn=sleep_fn,
            )
            return found is not None
        except NotFoundGcpError:
            return False
    vms = retry_transient(
        lambda: client.list_instances(project_id),
        max_attempts=config.max_retries,
        base_delay=config.retry_base_seconds,
        sleep_fn=sleep_fn,
    )
    return any(v.zone == zone and v.name == name for v in vms)


def _disk_exists(
    client: GcpClient,
    project_id: str,
    zone: str,
    name: str,
    *,
    config: KillswitchConfig,
    sleep_fn: Callable[[float], None],
) -> bool:
    get_disk = getattr(client, "get_disk", None)
    if callable(get_disk):
        try:
            found = retry_transient(
                functools.partial(get_disk, project_id, zone, name),
                max_attempts=config.max_retries,
                base_delay=config.retry_base_seconds,
                sleep_fn=sleep_fn,
            )
            return found is not None
        except NotFoundGcpError:
            return False
    disks = retry_transient(
        lambda: client.list_disks(project_id),
        max_attempts=config.max_retries,
        base_delay=config.retry_base_seconds,
        sleep_fn=sleep_fn,
    )
    return any(d.zone == zone and d.name == name for d in disks)


def _watermark_store_from_config(config: KillswitchConfig) -> WatermarkStore | None:
    if config.watermark_gcs_bucket:
        return GcsWatermarkStore(
            config.watermark_gcs_bucket,
            prefix=config.watermark_gcs_prefix,
        )
    if config.watermark_file_path:
        return FileWatermarkStore(Path(config.watermark_file_path))
    return None


def handle_budget_alert(
    payload: dict[str, Any] | BudgetNotification,
    *,
    config: KillswitchConfig,
    client: GcpClient,
    attributes: dict[str, str] | None = None,
    publish_time: str | None = None,
    message_id: str | None = None,
    watermark_store: WatermarkStore | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    now_utc_fn: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    if isinstance(payload, BudgetNotification):
        raw_payload = payload.payload
        eff_attrs = dict(payload.attributes)
        if attributes:
            eff_attrs.update(attributes)
        eff_publish_time = publish_time if publish_time is not None else payload.publish_time
        eff_message_id = message_id if message_id is not None else payload.message_id
    else:
        raw_payload = payload
        eff_attrs = dict(attributes) if attributes else {}
        eff_publish_time = publish_time
        eff_message_id = message_id

    budget_name = str(raw_payload.get("budgetDisplayName", "")).strip()
    budget_id = _opt_str(eff_attrs.get("budgetId")) or _opt_str(raw_payload.get("budgetId"))
    cost_interval_start = _opt_str(raw_payload.get("costIntervalStart"))

    rule = _match_budget_rule(budget_name, config.budget_rules)
    if rule is None:
        LOG.info("Ignoring unauthorized budget notification: %r", budget_name)
        return {
            "action": "ignored",
            "reason": "unauthorized_budget",
            "budgetDisplayName": budget_name,
            "budgetId": budget_id,
            "project_id": config.project_id,
        }

    if rule.budget_id is not None and budget_id != rule.budget_id:
        LOG.warning(
            "Ignoring budget notification %r with unauthorized budgetId=%r (expected %r)",
            budget_name,
            budget_id,
            rule.budget_id,
        )
        return {
            "action": "ignored",
            "reason": "unauthorized_budget_id",
            "budgetDisplayName": budget_name,
            "budgetId": budget_id,
            "project_id": config.project_id,
        }
    if config.authorized_budget_ids and (
        budget_id is None or budget_id not in config.authorized_budget_ids
    ):
        LOG.warning(
            "Ignoring budget notification %r with missing/unauthorized budgetId=%r",
            budget_name,
            budget_id,
        )
        return {
            "action": "ignored",
            "reason": "unauthorized_budget_id",
            "budgetDisplayName": budget_name,
            "budgetId": budget_id,
            "project_id": config.project_id,
        }

    current_utc = now_utc_fn() if now_utc_fn is not None else datetime.now(UTC)
    if cost_interval_start is not None:
        period_ok, period_reason = _is_current_billing_period(cost_interval_start, current_utc)
        if not period_ok:
            LOG.info(
                "Ignoring budget notification %r due to %s (costIntervalStart=%r)",
                budget_name,
                period_reason,
                cost_interval_start,
            )
            return {
                "action": "ignored",
                "reason": period_reason,
                "budgetDisplayName": budget_name,
                "budgetId": budget_id,
                "costIntervalStart": cost_interval_start,
                "project_id": config.project_id,
            }
    elif config.require_billing_period:
        LOG.warning("Ignoring budget notification %r missing costIntervalStart", budget_name)
        return {
            "action": "ignored",
            "reason": "missing_billing_period",
            "budgetDisplayName": budget_name,
            "budgetId": budget_id,
            "project_id": config.project_id,
        }

    cost_raw = raw_payload.get("costAmount")
    cost_amount = float(cost_raw) if cost_raw is not None else 0.0
    budget_key = budget_id or budget_name
    new_watermark = BudgetWatermark(
        budget_key=budget_key,
        cost_interval_start=cost_interval_start,
        publish_time=eff_publish_time,
        cost_amount=cost_amount,
        message_id=eff_message_id,
    )

    if watermark_store is not None:
        prev_wm = watermark_store.get(budget_key)
        if prev_wm is not None:
            order_ok, order_reason = _check_watermark_ordering(
                prev_wm,
                cost_interval_start=cost_interval_start,
                publish_time=eff_publish_time,
                cost_amount=cost_amount,
                message_id=eff_message_id,
            )
            if not order_ok:
                LOG.info(
                    "Ignoring out-of-order/duplicate notification for %r: %s",
                    budget_key,
                    order_reason,
                )
                return {
                    "action": "ignored",
                    "reason": order_reason,
                    "budgetDisplayName": budget_name,
                    "budgetId": budget_id,
                    "publishTime": eff_publish_time,
                    "messageId": eff_message_id,
                    "project_id": config.project_id,
                }

    dry_run = bool(raw_payload.get("dryRun", False)) or config.dry_run
    should_fire, detail = _should_fire(raw_payload, rule)
    if not should_fire:
        LOG.info("NOOP for budget %r: %s", budget_name, detail)
        if watermark_store is not None and not dry_run:
            watermark_store.set(new_watermark)
        return {
            "action": "noop",
            "reason": detail,
            "budgetDisplayName": budget_name,
            "budgetId": budget_id,
            "publishTime": eff_publish_time,
            "messageId": eff_message_id,
            "project_id": config.project_id,
            "dry_run": dry_run,
        }

    LOG.warning(
        "FIRE kill-switch for project=%s budget=%r budgetId=%r (%s) dry_run=%s",
        config.project_id,
        budget_name,
        budget_id,
        detail,
        dry_run,
    )

    instances = retry_transient(
        lambda: client.list_instances(config.project_id),
        max_attempts=config.max_retries,
        base_delay=config.retry_base_seconds,
        sleep_fn=sleep_fn,
    )
    target_vms: list[VmInfo] = []
    skipped_vms: list[dict[str, Any]] = []
    for vm in instances:
        allowed, skip_reason = _is_authorized_target_vm(vm, config)
        if allowed:
            target_vms.append(vm)
        else:
            LOG.info(
                "Skipping VM %s/%s (status=%s provisioningModel=%r): %s",
                vm.zone,
                vm.name,
                vm.status,
                vm.provisioning_model,
                skip_reason,
            )
            skipped_vms.append(
                {
                    "name": vm.name,
                    "zone": vm.zone,
                    "status": vm.status,
                    "provisioning_model": vm.provisioning_model,
                    "reason": skip_reason,
                }
            )

    vm_results: list[dict[str, Any]] = []
    errors: list[str] = []

    for vm in target_vms:
        if dry_run:
            vm_results.append(
                {
                    "name": vm.name,
                    "zone": vm.zone,
                    "status": vm.status,
                    "action": "would_delete",
                }
            )
            continue
        try:
            try:
                op_name = retry_transient(
                    functools.partial(client.delete_instance, config.project_id, vm.zone, vm.name),
                    max_attempts=config.max_retries,
                    base_delay=config.retry_base_seconds,
                    sleep_fn=sleep_fn,
                )
            except NotFoundGcpError:
                vm_results.append(
                    {
                        "name": vm.name,
                        "zone": vm.zone,
                        "status": vm.status,
                        "action": "already_gone",
                    }
                )
                continue
            try:
                poll_zone_operation(
                    client,
                    config.project_id,
                    vm.zone,
                    op_name,
                    poll_seconds=config.op_poll_seconds,
                    timeout_seconds=config.op_timeout_seconds,
                    max_retries=config.max_retries,
                    retry_base_seconds=config.retry_base_seconds,
                    sleep_fn=sleep_fn,
                    clock_fn=clock_fn,
                )
            except NotFoundGcpError as op_nf:
                if not _vm_exists(
                    client,
                    config.project_id,
                    vm.zone,
                    vm.name,
                    config=config,
                    sleep_fn=sleep_fn,
                ):
                    vm_results.append(
                        {
                            "name": vm.name,
                            "zone": vm.zone,
                            "status": vm.status,
                            "action": "already_gone",
                        }
                    )
                    continue
                raise PermanentGcpError(
                    f"delete operation {vm.zone}/{op_name} returned 404 while VM still exists"
                ) from op_nf
            vm_results.append(
                {"name": vm.name, "zone": vm.zone, "status": vm.status, "action": "deleted"}
            )
        except Exception as del_exc:
            LOG.error(
                "Delete failed for VM %s/%s (status=%s): %s",
                vm.zone,
                vm.name,
                vm.status,
                del_exc,
            )
            if vm.status.upper() in {"TERMINATED", "STOPPING"}:
                errors.append(f"vm {vm.zone}/{vm.name} delete failed: {del_exc}")
                vm_results.append(
                    {
                        "name": vm.name,
                        "zone": vm.zone,
                        "status": vm.status,
                        "action": "delete_failed",
                        "error": str(del_exc),
                    }
                )
                continue
            try:
                try:
                    stop_op = retry_transient(
                        functools.partial(
                            client.stop_instance, config.project_id, vm.zone, vm.name
                        ),
                        max_attempts=config.max_retries,
                        base_delay=config.retry_base_seconds,
                        sleep_fn=sleep_fn,
                    )
                except NotFoundGcpError:
                    vm_results.append(
                        {
                            "name": vm.name,
                            "zone": vm.zone,
                            "status": vm.status,
                            "action": "already_gone",
                        }
                    )
                    continue
                try:
                    poll_zone_operation(
                        client,
                        config.project_id,
                        vm.zone,
                        stop_op,
                        poll_seconds=config.op_poll_seconds,
                        timeout_seconds=config.op_timeout_seconds,
                        max_retries=config.max_retries,
                        retry_base_seconds=config.retry_base_seconds,
                        sleep_fn=sleep_fn,
                        clock_fn=clock_fn,
                    )
                except NotFoundGcpError as stop_op_nf:
                    if not _vm_exists(
                        client,
                        config.project_id,
                        vm.zone,
                        vm.name,
                        config=config,
                        sleep_fn=sleep_fn,
                    ):
                        vm_results.append(
                            {
                                "name": vm.name,
                                "zone": vm.zone,
                                "status": vm.status,
                                "action": "already_gone",
                            }
                        )
                        continue
                    raise PermanentGcpError(
                        f"stop operation {vm.zone}/{stop_op} returned 404 while VM still exists"
                    ) from stop_op_nf
                # Fallback stop mitigates compute burn but deletion is still incomplete.
                errors.append(
                    f"vm {vm.zone}/{vm.name} delete failed ({del_exc}); "
                    "stopped as fallback but VM still exists"
                )
                vm_results.append(
                    {
                        "name": vm.name,
                        "zone": vm.zone,
                        "status": vm.status,
                        "action": "stopped_fallback",
                        "delete_error": str(del_exc),
                    }
                )
            except Exception as stop_exc:
                err_msg = (
                    f"vm {vm.zone}/{vm.name} delete failed ({del_exc}) and stop fallback failed "
                    f"({stop_exc})"
                )
                errors.append(err_msg)
                vm_results.append(
                    {
                        "name": vm.name,
                        "zone": vm.zone,
                        "status": vm.status,
                        "action": "failed",
                        "delete_error": str(del_exc),
                        "stop_error": str(stop_exc),
                    }
                )

    disks = retry_transient(
        lambda: client.list_disks(config.project_id),
        max_attempts=config.max_retries,
        base_delay=config.retry_base_seconds,
        sleep_fn=sleep_fn,
    )
    disposable_detached_disks = [
        d
        for d in disks
        if not d.users and d.labels.get(DISPOSABLE_DISK_LABEL_KEY) == DISPOSABLE_DISK_LABEL_VALUE
    ]

    disk_results: list[dict[str, Any]] = []
    for disk in disposable_detached_disks:
        if dry_run:
            disk_results.append(
                {"name": disk.name, "zone": disk.zone, "action": "would_delete_disk"}
            )
            continue
        try:
            try:
                op_name = retry_transient(
                    functools.partial(client.delete_disk, config.project_id, disk.zone, disk.name),
                    max_attempts=config.max_retries,
                    base_delay=config.retry_base_seconds,
                    sleep_fn=sleep_fn,
                )
            except NotFoundGcpError:
                disk_results.append(
                    {"name": disk.name, "zone": disk.zone, "action": "already_gone"}
                )
                continue
            try:
                poll_zone_operation(
                    client,
                    config.project_id,
                    disk.zone,
                    op_name,
                    poll_seconds=config.op_poll_seconds,
                    timeout_seconds=config.op_timeout_seconds,
                    max_retries=config.max_retries,
                    retry_base_seconds=config.retry_base_seconds,
                    sleep_fn=sleep_fn,
                    clock_fn=clock_fn,
                )
            except NotFoundGcpError as disk_op_nf:
                if not _disk_exists(
                    client,
                    config.project_id,
                    disk.zone,
                    disk.name,
                    config=config,
                    sleep_fn=sleep_fn,
                ):
                    disk_results.append(
                        {"name": disk.name, "zone": disk.zone, "action": "already_gone"}
                    )
                    continue
                raise PermanentGcpError(
                    f"disk delete operation {disk.zone}/{op_name} returned 404 while disk still exists"
                ) from disk_op_nf
            disk_results.append({"name": disk.name, "zone": disk.zone, "action": "deleted"})
        except Exception as disk_exc:
            errors.append(f"disk {disk.zone}/{disk.name} delete failed: {disk_exc}")
            disk_results.append(
                {
                    "name": disk.name,
                    "zone": disk.zone,
                    "action": "failed",
                    "error": str(disk_exc),
                }
            )

    billing_status: str
    if errors:
        # Gate billing unlink strictly on complete compute + disk cleanup success.
        billing_status = "deferred_pending_cleanup_errors"
    elif dry_run:
        billing_status = "skipped_dry_run"
    elif config.project_id in config.archive_project_ids:
        LOG.warning(
            "REFUSED billing unlink for protected checkpoint-archive project %r",
            config.project_id,
        )
        billing_status = "blocked_archive_project"
    elif not config.enable_billing_unlink:
        LOG.warning(
            "Billing unlink skipped (ENABLE_BILLING_UNLINK=false). "
            "Never enable billing unlink on a project hosting GCS checkpoint archives."
        )
        billing_status = "disabled_by_config"
    else:
        try:
            retry_transient(
                lambda: client.unlink_billing(config.project_id),
                max_attempts=config.max_retries,
                base_delay=config.retry_base_seconds,
                sleep_fn=sleep_fn,
            )
            billing_status = "unlinked"
        except Exception as bill_exc:
            errors.append(f"billing unlink failed: {bill_exc}")
            billing_status = f"failed: {bill_exc}"

    report: dict[str, Any] = {
        "action": "dry_run_fire" if dry_run else "fired",
        "reason": detail,
        "budgetDisplayName": budget_name,
        "budgetId": budget_id,
        "costIntervalStart": cost_interval_start,
        "publishTime": eff_publish_time,
        "messageId": eff_message_id,
        "project_id": config.project_id,
        "dry_run": dry_run,
        "vms": vm_results,
        "skipped_vms": skipped_vms,
        "disposable_disks": disk_results,
        "billing_unlink": billing_status,
        "errors": errors,
    }
    if errors:
        raise KillswitchPartialFailureError(
            f"kill-switch finished with {len(errors)} error(s): {'; '.join(errors)}",
            report,
        )
    if watermark_store is not None and not dry_run:
        watermark_store.set(new_watermark)
    return report


def _billing_killswitch_impl(cloud_event: object, context: object = None) -> dict[str, Any]:
    config = KillswitchConfig.from_env()
    envelope = decode_budget_envelope(cloud_event, context=context)
    client = RestGcpClient()
    watermark_store = _watermark_store_from_config(config)
    return handle_budget_alert(
        envelope,
        config=config,
        client=client,
        watermark_store=watermark_store,
    )


def billing_killswitch(cloud_event: object, context: object = None) -> dict[str, Any]:
    return _billing_killswitch_impl(cloud_event, context=context)


if _functions_framework is not None:
    billing_killswitch = _functions_framework.cloud_event(billing_killswitch)
