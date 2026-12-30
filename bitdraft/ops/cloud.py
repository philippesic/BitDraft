from __future__ import annotations

import posixpath
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

from bitdraft.clock import wait_or_stop
from bitdraft.io import Record, boolean, integer, number, read_json, record, sequence, string
from bitdraft.ops.manifest import validate_id

GCP_PREEMPTED_METADATA_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/preempted?wait_for_change=true"
)
GCP_LAUNCH_SCHEMA = "bitdraft-cloud-gcp-v1"
COLAB_CHUNK_SCHEMA = "bitdraft-cloud-colab-v1"
MANAGED_VM_LABEL_KEY = "bitdraft-managed"
MANAGED_VM_LABEL_VALUE = "true"
DISPOSABLE_DISK_LABEL_KEY = "bitdraft-disposable"
DISPOSABLE_DISK_LABEL_VALUE = "true"
GCP_LABEL_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")
GCP_LABEL_VAL_RE = re.compile(r"^[a-z0-9_-]{0,63}$")

HARD_CREDIT_CEILING_USD = 390.0
DEFAULT_QUOTA_CPUS_ALL_REGIONS = 64
DEFAULT_QUOTA_PREEMPTIBLE_RTX_PRO_6000_GPUS = 1
DEFAULT_QUOTA_HDB_TOTAL_GB = 8000
HDB_BASELINE_IOPS = 3000
HDB_BASELINE_THROUGHPUT_MBPS = 140
DEFAULT_HDB_IOPS_USD_PER_MONTH = 0.005
DEFAULT_HDB_THROUGHPUT_USD_PER_MBPS_MONTH = 0.04

GCP_G4_CATALOG: dict[str, dict[str, object]] = {
    "g4-standard-48": {
        "vcpus": 48,
        "gpu_count": 1,
        "vram_gb": 96,
        "allowed_zones": frozenset({"us-central1-b", "us-central1-c", "us-central1-f"}),
        "fractional": False,
    },
    "g4-standard-24": {
        "vcpus": 24,
        "gpu_count": 1,
        "vram_gb": 48,
        "allowed_zones": frozenset({"us-central1-b"}),
        "fractional": True,
    },
}

GCP_LAUNCH_KEYS = frozenset(
    {
        "schema",
        "name",
        "machine_type",
        "zone",
        "instance_count",
        "provisioning_model",
        "max_run_duration_seconds",
        "instance_termination_action",
        "preemption_notice_duration_seconds",
        "disks",
        "quotas",
        "budget",
        "labels",
        "remote_backup_uri",
    }
)
GCP_DISK_KEYS = frozenset(
    {
        "name",
        "disk_type",
        "size_gb",
        "provisioned_iops",
        "provisioned_throughput_mbps",
        "auto_delete",
        "labels",
    }
)
GCP_QUOTA_KEYS = frozenset(
    {
        "cpus_all_regions",
        "preemptible_rtx_pro_6000_gpus",
        "hdb_total_gb",
    }
)
GCP_BUDGET_KEYS = frozenset(
    {
        "spot_usd_per_hr",
        "disk_usd_per_gb_month",
        "iops_usd_per_month",
        "throughput_usd_per_mbps_month",
        "max_spend_usd",
        "hard_ceiling_usd",
        "safety_margin",
    }
)
COLAB_CHUNK_KEYS = frozenset(
    {
        "schema",
        "chunk_id",
        "max_scratch_gb",
        "estimated_chunk_bytes",
        "max_runtime_minutes",
        "remote_durability_target",
        "checkpoint_every_minutes",
    }
)


class PreemptionWatcher(Protocol):
    def start(self, on_preempt: Callable[[str], None]) -> None: ...

    def stop(self) -> None: ...


class GcpPreemptionWatcher:
    def __init__(
        self,
        *,
        metadata_url: str = GCP_PREEMPTED_METADATA_URL,
        timeout_seconds: float = 65.0,
        retry_seconds: float = 1.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if retry_seconds <= 0:
            raise ValueError("retry_seconds must be positive")
        self.metadata_url = metadata_url
        self.timeout_seconds = timeout_seconds
        self.retry_seconds = retry_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, on_preempt: Callable[[str], None]) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _watch() -> None:
            while not self._stop_event.is_set():
                req = urllib.request.Request(
                    self.metadata_url,
                    headers={"Metadata-Flavor": "Google"},
                    method="GET",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                        body = resp.read().decode("utf-8", errors="replace").strip().upper()
                    if body == "TRUE":
                        on_preempt("gcp-metadata-preempted")
                        return
                except urllib.error.HTTPError as exc:
                    exc.close()
                except (urllib.error.URLError, TimeoutError, OSError):
                    pass
                wait_or_stop(self.retry_seconds, self._stop_event)

        self._thread = threading.Thread(
            target=_watch,
            name="bitdraft-gcp-preemption-watcher",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def validate_gcp_launch_spec(raw: object) -> Record:
    obj = record(raw)
    unknown = set(obj) - GCP_LAUNCH_KEYS
    if unknown:
        raise ValueError(f"unknown GCP launch spec keys: {sorted(unknown)}")
    if obj.get("schema") != GCP_LAUNCH_SCHEMA:
        raise ValueError(f"expected schema {GCP_LAUNCH_SCHEMA!r}")

    name = validate_id(string(obj.get("name", "bitdraft-spot")), "instance name")
    machine_type = string(obj["machine_type"])
    if machine_type not in GCP_G4_CATALOG:
        raise ValueError(
            f"unsupported GCP machine_type {machine_type!r}; allowed: {sorted(GCP_G4_CATALOG)}"
        )
    spec = GCP_G4_CATALOG[machine_type]
    allowed_zones = cast(frozenset[str], spec["allowed_zones"])
    zone = string(obj["zone"])
    if zone not in allowed_zones:
        raise ValueError(
            f"zone {zone!r} is not allowed for {machine_type}; allowed zones: {sorted(allowed_zones)}"
        )

    instance_count = integer(obj.get("instance_count", 1))
    if instance_count < 1:
        raise ValueError("instance_count must be >= 1")

    provisioning = string(obj.get("provisioning_model", ""))
    if provisioning != "SPOT":
        raise ValueError(
            f"mandatory Spot provisioning required (got provisioning_model={provisioning!r})"
        )

    max_run_s = integer(obj["max_run_duration_seconds"])
    if not (60 <= max_run_s <= 86400):
        raise ValueError(f"max_run_duration_seconds must be between 60 and 86400 (got {max_run_s})")

    termination = string(obj.get("instance_termination_action", ""))
    if termination != "DELETE":
        raise ValueError(
            f"mandatory instance_termination_action='DELETE' required with --max-run-duration "
            f"(got {termination!r})"
        )

    notice_s = integer(obj["preemption_notice_duration_seconds"])
    if notice_s != 120:
        raise ValueError(f"mandatory --preemption-notice-duration=120s required (got {notice_s}s)")

    raw_disks = sequence(obj["disks"])
    if not raw_disks:
        raise ValueError("at least one hyperdisk-balanced disk is required")
    per_instance_disk_gb = 0
    per_instance_extra_iops = 0
    per_instance_extra_throughput = 0
    validated_disks: list[Record] = []
    for raw_disk in raw_disks:
        d = record(raw_disk)
        unknown_d = set(d) - GCP_DISK_KEYS
        if unknown_d:
            raise ValueError(f"unknown disk keys: {sorted(unknown_d)}")
        disk_name = validate_id(string(d["name"]), "disk name")
        disk_type = string(d["disk_type"])
        if disk_type != "hyperdisk-balanced":
            raise ValueError(
                f"disk {disk_name!r} must use disk_type='hyperdisk-balanced' (got {disk_type!r})"
            )
        size_gb = integer(d["size_gb"])
        if not (50 <= size_gb <= DEFAULT_QUOTA_HDB_TOTAL_GB):
            raise ValueError(f"disk {disk_name!r} size_gb out of range: {size_gb}")
        if "provisioned_iops" not in d or "provisioned_throughput_mbps" not in d:
            raise ValueError(
                f"disk {disk_name!r} requires explicit provisioned_iops and provisioned_throughput_mbps"
            )
        iops = integer(d["provisioned_iops"])
        throughput = integer(d["provisioned_throughput_mbps"])
        if not (3000 <= iops <= 160000):
            raise ValueError(
                f"disk {disk_name!r} provisioned_iops must be in [3000, 160000] (got {iops})"
            )
        if not (140 <= throughput <= 2400):
            raise ValueError(
                f"disk {disk_name!r} provisioned_throughput_mbps must be in [140, 2400] "
                f"(got {throughput})"
            )
        auto_delete = boolean(d["auto_delete"]) if "auto_delete" in d else True
        labels = {string(k): string(v) for k, v in record(d.get("labels", {})).items()}
        if not auto_delete and labels.get("bitdraft-disposable") != "true":
            raise ValueError(
                f"non-auto-delete disk {disk_name!r} must carry label bitdraft-disposable=true "
                "for billing kill-switch cleanup"
            )
        per_instance_disk_gb += size_gb
        per_instance_extra_iops += max(0, iops - HDB_BASELINE_IOPS)
        per_instance_extra_throughput += max(0, throughput - HDB_BASELINE_THROUGHPUT_MBPS)
        validated_disks.append(
            {
                "name": disk_name,
                "disk_type": disk_type,
                "size_gb": size_gb,
                "provisioned_iops": iops,
                "provisioned_throughput_mbps": throughput,
                "auto_delete": auto_delete,
                "labels": cast(Record, labels),
            }
        )

    quotas_raw = record(obj.get("quotas", {}))
    unknown_q = set(quotas_raw) - GCP_QUOTA_KEYS
    if unknown_q:
        raise ValueError(f"unknown quota keys: {sorted(unknown_q)}")
    quota_cpus = integer(quotas_raw.get("cpus_all_regions", DEFAULT_QUOTA_CPUS_ALL_REGIONS))
    quota_gpus = integer(
        quotas_raw.get("preemptible_rtx_pro_6000_gpus", DEFAULT_QUOTA_PREEMPTIBLE_RTX_PRO_6000_GPUS)
    )
    quota_hdb_gb = integer(quotas_raw.get("hdb_total_gb", DEFAULT_QUOTA_HDB_TOTAL_GB))
    if not (1 <= quota_cpus <= DEFAULT_QUOTA_CPUS_ALL_REGIONS):
        raise ValueError(
            f"cpus_all_regions override ({quota_cpus}) must be within approved live quota "
            f"[1, {DEFAULT_QUOTA_CPUS_ALL_REGIONS}]"
        )
    if not (1 <= quota_gpus <= DEFAULT_QUOTA_PREEMPTIBLE_RTX_PRO_6000_GPUS):
        raise ValueError(
            f"preemptible_rtx_pro_6000_gpus override ({quota_gpus}) must be within approved live "
            f"quota [1, {DEFAULT_QUOTA_PREEMPTIBLE_RTX_PRO_6000_GPUS}]"
        )
    if not (1 <= quota_hdb_gb <= DEFAULT_QUOTA_HDB_TOTAL_GB):
        raise ValueError(
            f"hdb_total_gb override ({quota_hdb_gb}) must be within approved live quota "
            f"[1, {DEFAULT_QUOTA_HDB_TOTAL_GB}]"
        )

    agg_vcpus = instance_count * integer(spec["vcpus"])
    agg_gpus = instance_count * integer(spec["gpu_count"])
    agg_disk_gb = instance_count * per_instance_disk_gb
    agg_extra_iops = instance_count * per_instance_extra_iops
    agg_extra_throughput = instance_count * per_instance_extra_throughput
    if agg_vcpus > quota_cpus:
        raise ValueError(
            f"aggregate vCPUs ({agg_vcpus}) exceed CPUS_ALL_REGIONS quota ({quota_cpus})"
        )
    if agg_gpus > quota_gpus:
        raise ValueError(
            f"aggregate GPUs ({agg_gpus}) exceed PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS quota ({quota_gpus})"
        )
    if agg_disk_gb > quota_hdb_gb:
        raise ValueError(
            f"aggregate Hyperdisk GiB ({agg_disk_gb}) exceed HDB-TOTAL-GB quota ({quota_hdb_gb})"
        )

    budget_raw = record(obj["budget"])
    unknown_b = set(budget_raw) - GCP_BUDGET_KEYS
    if unknown_b:
        raise ValueError(f"unknown budget keys: {sorted(unknown_b)}")
    spot_usd_per_hr = number(budget_raw["spot_usd_per_hr"])
    disk_usd_per_gb_month = number(budget_raw.get("disk_usd_per_gb_month", 0.08))
    iops_usd_per_month = number(
        budget_raw.get("iops_usd_per_month", DEFAULT_HDB_IOPS_USD_PER_MONTH)
    )
    throughput_usd_per_mbps_month = number(
        budget_raw.get("throughput_usd_per_mbps_month", DEFAULT_HDB_THROUGHPUT_USD_PER_MBPS_MONTH)
    )
    max_spend_usd = number(budget_raw["max_spend_usd"])
    hard_ceiling_usd = number(budget_raw.get("hard_ceiling_usd", HARD_CREDIT_CEILING_USD))
    safety_margin = number(budget_raw.get("safety_margin", 1.15))

    if (
        spot_usd_per_hr <= 0
        or disk_usd_per_gb_month < 0
        or iops_usd_per_month < 0
        or throughput_usd_per_mbps_month < 0
    ):
        raise ValueError(
            "spot_usd_per_hr must be positive and disk/iops/throughput unit prices >= 0"
        )
    if safety_margin < 1.0:
        raise ValueError("safety_margin must be >= 1.0")
    if hard_ceiling_usd <= 0 or hard_ceiling_usd > HARD_CREDIT_CEILING_USD:
        raise ValueError(
            f"hard_ceiling_usd ({hard_ceiling_usd}) exceeds live kill-switch ceiling "
            f"({HARD_CREDIT_CEILING_USD})"
        )
    if max_spend_usd <= 0 or max_spend_usd > hard_ceiling_usd:
        raise ValueError(f"max_spend_usd ({max_spend_usd}) must be in (0, {hard_ceiling_usd}]")

    hours = max_run_s / 3600.0
    month_fraction = hours / 730.0
    vm_cost = instance_count * hours * spot_usd_per_hr
    disk_capacity_cost = agg_disk_gb * disk_usd_per_gb_month * month_fraction
    disk_perf_cost = (
        agg_extra_iops * iops_usd_per_month + agg_extra_throughput * throughput_usd_per_mbps_month
    ) * month_fraction
    disk_cost = disk_capacity_cost + disk_perf_cost
    conservative_spend_usd = round((vm_cost + disk_cost) * safety_margin, 4)
    if conservative_spend_usd > max_spend_usd:
        raise ValueError(
            f"conservative spend envelope (${conservative_spend_usd:.2f}) exceeds "
            f"max_spend_usd (${max_spend_usd:.2f})"
        )

    raw_vm_labels = record(obj.get("labels", {}))
    vm_labels: dict[str, str] = {}
    for raw_k, raw_v in raw_vm_labels.items():
        lk = string(raw_k)
        lv = string(raw_v)
        if not GCP_LABEL_KEY_RE.fullmatch(lk):
            raise ValueError(f"invalid GCP instance label key: {lk!r}")
        if not GCP_LABEL_VAL_RE.fullmatch(lv):
            raise ValueError(f"invalid GCP instance label value for {lk!r}: {lv!r}")
        vm_labels[lk] = lv
    if (
        MANAGED_VM_LABEL_KEY in vm_labels
        and vm_labels[MANAGED_VM_LABEL_KEY] != MANAGED_VM_LABEL_VALUE
    ):
        raise ValueError(
            f"GCP launch spec must set {MANAGED_VM_LABEL_KEY}={MANAGED_VM_LABEL_VALUE} "
            f"(got {vm_labels[MANAGED_VM_LABEL_KEY]!r})"
        )
    vm_labels[MANAGED_VM_LABEL_KEY] = MANAGED_VM_LABEL_VALUE

    remote_backup_uri = obj.get("remote_backup_uri")
    if remote_backup_uri is not None:
        uri_str = string(remote_backup_uri)
        if not uri_str.startswith("gs://") or len(uri_str) <= 5:
            raise ValueError(f"remote_backup_uri must be a gs:// URI (got {uri_str!r})")

    labels_flag = ",".join(f"{k}={v}" for k, v in sorted(vm_labels.items()))
    gcloud_flags = [
        f"--zone={zone}",
        f"--machine-type={machine_type}",
        "--provisioning-model=SPOT",
        f"--max-run-duration={max_run_s}s",
        "--instance-termination-action=DELETE",
        f"--preemption-notice-duration={notice_s}s",
        f"--labels={labels_flag}",
    ]
    return {
        "status": "valid",
        "provider": "gcp",
        "name": name,
        "machine_type": machine_type,
        "zone": zone,
        "fractional": bool(spec["fractional"]),
        "vram_gb": integer(spec["vram_gb"]),
        "instance_count": instance_count,
        "aggregate_vcpus": agg_vcpus,
        "aggregate_gpus": agg_gpus,
        "aggregate_disk_gb": agg_disk_gb,
        "max_run_duration_seconds": max_run_s,
        "preemption_notice_duration_seconds": notice_s,
        "conservative_spend_usd": conservative_spend_usd,
        "max_spend_usd": max_spend_usd,
        "labels": cast(Record, vm_labels),
        "disks": cast(list[object], validated_disks),
        "gcloud_flags": cast(list[object], gcloud_flags),
    }


def validate_colab_chunk_spec(raw: object) -> Record:
    obj = record(raw)
    unknown = set(obj) - COLAB_CHUNK_KEYS
    if unknown:
        raise ValueError(f"unknown Colab chunk spec keys: {sorted(unknown)}")
    if obj.get("schema") != COLAB_CHUNK_SCHEMA:
        raise ValueError(f"expected schema {COLAB_CHUNK_SCHEMA!r}")

    chunk_id = validate_id(string(obj["chunk_id"]), "chunk_id")
    max_scratch_gb = number(obj["max_scratch_gb"])
    if not (1.0 <= max_scratch_gb <= 150.0):
        raise ValueError(
            f"Colab max_scratch_gb must be bounded in [1.0, 150.0] (got {max_scratch_gb})"
        )
    estimated_chunk_bytes = integer(obj["estimated_chunk_bytes"])
    if estimated_chunk_bytes <= 0:
        raise ValueError("estimated_chunk_bytes must be positive")
    scratch_limit_bytes = int(max_scratch_gb * 1024 * 1024 * 1024)
    if estimated_chunk_bytes > scratch_limit_bytes:
        raise ValueError(
            f"estimated_chunk_bytes ({estimated_chunk_bytes}) exceeds bounded scratch "
            f"({scratch_limit_bytes} bytes)"
        )

    max_runtime_minutes = integer(obj["max_runtime_minutes"])
    if not (5 <= max_runtime_minutes <= 720):
        raise ValueError(f"max_runtime_minutes must be in [5, 720] (got {max_runtime_minutes})")

    target = string(obj["remote_durability_target"]).strip()
    if not target or "\x00" in target or "\\" in target:
        raise ValueError("remote_durability_target is required for ephemeral Colab chunks")

    normalized_target = target
    if target.startswith(("gs://", "drive://")):
        scheme, rest = target.split("://", 1)
        if not rest or rest.startswith("/") or ".." in rest.split("/"):
            raise ValueError(f"invalid remote_durability_target URI: {target!r}")
        normalized_target = f"{scheme}://{rest}"
    else:
        if ".." in target.split("/"):
            raise ValueError(f"remote_durability_target path traversal refused: {target!r}")
        normalized_target = posixpath.normpath(target)
        ephemeral_prefixes = ("/tmp", "/var/tmp")
        if (
            normalized_target in ephemeral_prefixes
            or normalized_target.startswith(("/tmp/", "/var/tmp/"))
            or (
                (normalized_target == "/content" or normalized_target.startswith("/content/"))
                and not normalized_target.startswith("/content/drive/")
            )
        ):
            raise ValueError(
                f"remote_durability_target cannot reside on ephemeral local Colab disk: {target!r}"
            )
        if not normalized_target.startswith("/content/drive/") or len(normalized_target) <= len(
            "/content/drive/"
        ):
            raise ValueError(
                f"unsupported remote_durability_target {target!r}; "
                "expected gs://..., drive://..., or /content/drive/..."
            )

    ckpt_min = None
    if obj.get("checkpoint_every_minutes") is not None:
        ckpt_min = number(obj["checkpoint_every_minutes"])
        if ckpt_min <= 0 or ckpt_min > min(60.0, max_runtime_minutes / 2.0):
            raise ValueError(
                f"checkpoint_every_minutes ({ckpt_min}) must be in "
                f"(0, {min(60.0, max_runtime_minutes / 2.0)}]"
            )

    return {
        "status": "valid",
        "provider": "colab",
        "chunk_id": chunk_id,
        "max_scratch_gb": max_scratch_gb,
        "estimated_chunk_bytes": estimated_chunk_bytes,
        "max_runtime_minutes": max_runtime_minutes,
        "remote_durability_target": normalized_target,
        "checkpoint_every_minutes": ckpt_min,
    }


def validate_cloud_spec(raw: object) -> Record:
    obj = record(raw)
    schema = obj.get("schema")
    if schema == GCP_LAUNCH_SCHEMA:
        return validate_gcp_launch_spec(obj)
    if schema == COLAB_CHUNK_SCHEMA:
        return validate_colab_chunk_spec(obj)
    raise ValueError(
        f"unsupported cloud spec schema {schema!r}; expected {GCP_LAUNCH_SCHEMA!r} or "
        f"{COLAB_CHUNK_SCHEMA!r}"
    )


def validate_cloud_spec_file(path: Path) -> Record:
    return validate_cloud_spec(read_json(path))
