from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def _load_killswitch_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "cloud" / "billing_killswitch" / "main.py"
    spec = importlib.util.spec_from_file_location("bitdraft_billing_killswitch_main", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ks: Any = _load_killswitch_module()


@dataclass
class FakeCloudEvent:
    data: dict[str, Any]
    id: str | None = None
    time: str | None = None


@dataclass
class FakeGcpClient:
    vms: list[Any] = field(default_factory=list)
    disks: list[Any] = field(default_factory=list)
    delete_vm_errors: dict[str, list[Exception]] = field(default_factory=dict)
    stop_vm_errors: dict[str, list[Exception]] = field(default_factory=dict)
    delete_disk_errors: dict[str, list[Exception]] = field(default_factory=dict)
    list_vm_errors: list[Exception] = field(default_factory=list)
    op_poll_sequences: dict[str, list[dict[str, Any] | Exception]] = field(default_factory=dict)
    keep_vm_on_delete: set[str] = field(default_factory=set)
    keep_disk_on_delete: set[str] = field(default_factory=set)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    deleted_vms: list[str] = field(default_factory=list)
    stopped_vms: list[str] = field(default_factory=list)
    deleted_disks: list[str] = field(default_factory=list)
    unlinked_projects: list[str] = field(default_factory=list)

    def _pop_error(self, mapping: dict[str, list[Exception]], key: str) -> None:
        errs = mapping.get(key)
        if errs:
            raise errs.pop(0)

    def list_instances(self, project_id: str) -> list[Any]:
        self.calls.append(("list_instances", project_id))
        if self.list_vm_errors:
            raise self.list_vm_errors.pop(0)
        return list(self.vms)

    def get_instance(self, project_id: str, zone: str, name: str) -> Any | None:
        self.calls.append(("get_instance", project_id, zone, name))
        for vm in self.vms:
            if vm.zone == zone and vm.name == name:
                return vm
        return None

    def delete_instance(self, project_id: str, zone: str, name: str) -> str:
        self.calls.append(("delete_instance", project_id, zone, name))
        self._pop_error(self.delete_vm_errors, name)
        if name not in [v.name for v in self.vms]:
            raise ks.NotFoundGcpError(f"vm not found: {name}")
        if name not in self.keep_vm_on_delete:
            self.vms = [v for v in self.vms if v.name != name]
            self.deleted_vms.append(name)
        return f"op-del-vm-{name}"

    def stop_instance(self, project_id: str, zone: str, name: str) -> str:
        self.calls.append(("stop_instance", project_id, zone, name))
        self._pop_error(self.stop_vm_errors, name)
        self.stopped_vms.append(name)
        return f"op-stop-vm-{name}"

    def list_disks(self, project_id: str) -> list[Any]:
        self.calls.append(("list_disks", project_id))
        return list(self.disks)

    def get_disk(self, project_id: str, zone: str, name: str) -> Any | None:
        self.calls.append(("get_disk", project_id, zone, name))
        for disk in self.disks:
            if disk.zone == zone and disk.name == name:
                return disk
        return None

    def delete_disk(self, project_id: str, zone: str, name: str) -> str:
        self.calls.append(("delete_disk", project_id, zone, name))
        self._pop_error(self.delete_disk_errors, name)
        if name not in [d.name for d in self.disks]:
            raise ks.NotFoundGcpError(f"disk not found: {name}")
        if name not in self.keep_disk_on_delete:
            self.disks = [d for d in self.disks if d.name != name]
            self.deleted_disks.append(name)
        return f"op-del-disk-{name}"

    def get_zone_operation(self, project_id: str, zone: str, op_name: str) -> dict[str, Any]:
        self.calls.append(("get_zone_operation", project_id, zone, op_name))
        seq = self.op_poll_sequences.get(op_name)
        if seq:
            nxt = seq.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        return {"name": op_name, "status": "DONE"}

    def unlink_billing(self, project_id: str) -> dict[str, Any]:
        self.calls.append(("unlink_billing", project_id))
        self.unlinked_projects.append(project_id)
        return {"projectId": project_id, "billingAccountName": ""}


def _spot_vm(
    name: str,
    zone: str = "us-central1-b",
    status: str = "RUNNING",
    *,
    labels: dict[str, str] | None = None,
) -> Any:
    return ks.VmInfo(
        name=name,
        zone=zone,
        status=status,
        provisioning_model="SPOT",
        labels={"bitdraft-managed": "true"} if labels is None else labels,
    )


def _default_config(
    *,
    project_id: str = "bitdraft",
    enable_billing_unlink: bool = False,
    archive_project_ids: frozenset[str] = frozenset({"bitdraft-archive"}),
    authorized_budget_ids: frozenset[str] = frozenset(),
    require_billing_period: bool = False,
    dry_run: bool = False,
) -> Any:
    return ks.KillswitchConfig(
        project_id=project_id,
        budget_rules=(
            ks.BudgetRule(name="bitdraft-credit-400", cost_threshold=390.0, ratio_threshold=0.975),
            ks.BudgetRule(name="bitdraft-uncovered-1", cost_threshold=0.50, ratio_threshold=0.50),
        ),
        authorized_budget_ids=authorized_budget_ids,
        require_billing_period=require_billing_period,
        enable_billing_unlink=enable_billing_unlink,
        archive_project_ids=archive_project_ids,
        dry_run=dry_run,
        max_retries=3,
        retry_base_seconds=0.0,
        op_poll_seconds=0.0,
        op_timeout_seconds=10.0,
    )


def _no_sleep(_seconds: float) -> None:
    return None


def test_credit_budget_350_noop_and_390_fire() -> None:
    client = FakeGcpClient(vms=[_spot_vm("bitdraft-g4-1", "us-central1-b", "RUNNING")])
    cfg = _default_config()

    noop = ks.handle_budget_alert(
        {
            "budgetDisplayName": "bitdraft-credit-400",
            "costAmount": 350.0,
            "budgetAmount": 400.0,
            "alertThresholdExceeded": 0.875,
        },
        config=cfg,
        client=client,
        sleep_fn=_no_sleep,
    )
    assert noop["action"] == "noop"
    assert client.calls == []
    assert len(client.vms) == 1

    fired = ks.handle_budget_alert(
        {
            "budgetDisplayName": "bitdraft-credit-400",
            "costAmount": 390.0,
            "budgetAmount": 400.0,
            "alertThresholdExceeded": 0.975,
        },
        config=cfg,
        client=client,
        sleep_fn=_no_sleep,
    )
    assert fired["action"] == "fired"
    assert client.deleted_vms == ["bitdraft-g4-1"]
    assert (
        "get_zone_operation",
        "bitdraft",
        "us-central1-b",
        "op-del-vm-bitdraft-g4-1",
    ) in client.calls
    assert fired["billing_unlink"] == "disabled_by_config"
    assert client.unlinked_projects == []


def test_uncovered_budget_threshold_noop_and_fire() -> None:
    client = FakeGcpClient(vms=[_spot_vm("bitdraft-g4-1", "us-central1-c", "RUNNING")])
    cfg = _default_config()

    noop = ks.handle_budget_alert(
        {
            "budgetDisplayName": "bitdraft-uncovered-1",
            "costAmount": 0.40,
            "budgetAmount": 1.0,
            "alertThresholdExceeded": 0.40,
        },
        config=cfg,
        client=client,
        sleep_fn=_no_sleep,
    )
    assert noop["action"] == "noop"
    assert client.calls == []

    fired = ks.handle_budget_alert(
        {
            "budgetDisplayName": "bitdraft-uncovered-1",
            "costAmount": 0.50,
            "budgetAmount": 1.0,
            "alertThresholdExceeded": 0.50,
        },
        config=cfg,
        client=client,
        sleep_fn=_no_sleep,
    )
    assert fired["action"] == "fired"
    assert client.deleted_vms == ["bitdraft-g4-1"]


def test_unauthorized_budget_name_ignored() -> None:
    client = FakeGcpClient(vms=[_spot_vm("bitdraft-g4-1", "us-central1-b", "RUNNING")])
    res = ks.handle_budget_alert(
        {
            "budgetDisplayName": "random-external-budget",
            "costAmount": 9999.0,
            "budgetAmount": 100.0,
            "alertThresholdExceeded": 1.0,
        },
        config=_default_config(),
        client=client,
        sleep_fn=_no_sleep,
    )
    assert res["action"] == "ignored"
    assert res["reason"] == "unauthorized_budget"
    assert client.calls == []


def test_per_vm_error_isolation_stop_fallback_and_terminated_spot_cleanup() -> None:
    client = FakeGcpClient(
        vms=[
            _spot_vm("bitdraft-protected", "us-central1-b", "RUNNING"),
            _spot_vm("bitdraft-spot-terminated", "us-central1-c", "TERMINATED"),
            _spot_vm("bitdraft-running-2", "us-central1-f", "RUNNING"),
        ],
        delete_vm_errors={
            "bitdraft-protected": [ks.PermanentGcpError("deletionProtection enabled")]
        },
    )
    with pytest.raises(ks.KillswitchPartialFailureError) as exc_partial:
        ks.handle_budget_alert(
            {
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 395.0,
                "budgetAmount": 400.0,
            },
            config=_default_config(enable_billing_unlink=True),
            client=client,
            sleep_fn=_no_sleep,
        )
    res = exc_partial.value.report
    assert res["action"] == "fired"
    assert len(res["errors"]) == 1
    assert res["billing_unlink"] == "deferred_pending_cleanup_errors"
    assert client.unlinked_projects == []
    assert client.stopped_vms == ["bitdraft-protected"]
    assert client.deleted_vms == ["bitdraft-spot-terminated", "bitdraft-running-2"]
    actions = {entry["name"]: entry["action"] for entry in res["vms"]}
    assert actions == {
        "bitdraft-protected": "stopped_fallback",
        "bitdraft-spot-terminated": "deleted",
        "bitdraft-running-2": "deleted",
    }

    # If BOTH delete and stop fail on one VM, other VMs still get cleaned up and partial error raises for retry.
    client2 = FakeGcpClient(
        vms=[
            _spot_vm("bitdraft-stuck", "us-central1-b", "RUNNING"),
            _spot_vm("bitdraft-clean", "us-central1-b", "RUNNING"),
        ],
        delete_vm_errors={"bitdraft-stuck": [ks.PermanentGcpError("delete blocked")]},
        stop_vm_errors={"bitdraft-stuck": [ks.PermanentGcpError("stop blocked")]},
    )
    with pytest.raises(ks.KillswitchPartialFailureError) as exc_info:
        ks.handle_budget_alert(
            {
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 395.0,
                "budgetAmount": 400.0,
            },
            config=_default_config(),
            client=client2,
            sleep_fn=_no_sleep,
        )
    assert client2.deleted_vms == ["bitdraft-clean"]
    assert len(exc_info.value.report["errors"]) == 1


def test_disposable_detached_disk_cleanup_and_preservation() -> None:
    client = FakeGcpClient(
        disks=[
            ks.DiskInfo(
                name="scratch-disposable",
                zone="us-central1-b",
                users=(),
                labels={"bitdraft-disposable": "true"},
            ),
            ks.DiskInfo(
                name="attached-disposable",
                zone="us-central1-b",
                users=("projects/bitdraft/zones/us-central1-b/instances/vm-1",),
                labels={"bitdraft-disposable": "true"},
            ),
            ks.DiskInfo(
                name="unlabeled-detached",
                zone="us-central1-b",
                users=(),
                labels={"env": "prod"},
            ),
            ks.DiskInfo(
                name="false-labeled-detached",
                zone="us-central1-b",
                users=(),
                labels={"bitdraft-disposable": "false"},
            ),
        ]
    )
    res = ks.handle_budget_alert(
        {"budgetDisplayName": "bitdraft-credit-400", "costAmount": 391.0, "budgetAmount": 400.0},
        config=_default_config(),
        client=client,
        sleep_fn=_no_sleep,
    )
    assert client.deleted_disks == ["scratch-disposable"]
    assert [d.name for d in client.disks] == [
        "attached-disposable",
        "unlabeled-detached",
        "false-labeled-detached",
    ]
    assert res["disposable_disks"] == [
        {"name": "scratch-disposable", "zone": "us-central1-b", "action": "deleted"}
    ]


def test_dry_run_and_idempotency_and_transient_retry() -> None:
    client = FakeGcpClient(
        vms=[_spot_vm("bitdraft-spot-1", "us-central1-b", "RUNNING")],
        disks=[
            ks.DiskInfo(
                name="disk-1",
                zone="us-central1-b",
                users=(),
                labels={"bitdraft-disposable": "true"},
            )
        ],
    )
    dry = ks.handle_budget_alert(
        {
            "budgetDisplayName": "bitdraft-credit-400",
            "costAmount": 395.0,
            "budgetAmount": 400.0,
            "dryRun": True,
        },
        config=_default_config(enable_billing_unlink=True),
        client=client,
        sleep_fn=_no_sleep,
    )
    assert dry["action"] == "dry_run_fire"
    assert dry["billing_unlink"] == "skipped_dry_run"
    assert client.deleted_vms == []
    assert client.deleted_disks == []
    assert client.unlinked_projects == []

    # Transient errors on list, delete, and operation polling retry and succeed.
    client.list_vm_errors = [ks.TransientGcpError("503 unavailable")]
    client.delete_vm_errors = {"bitdraft-spot-1": [ks.TransientGcpError("429 rate limited")]}
    client.op_poll_sequences = {
        "op-del-vm-bitdraft-spot-1": [
            {"name": "op-del-vm-bitdraft-spot-1", "status": "RUNNING"},
            ks.TransientGcpError("502 bad gateway"),
            {"name": "op-del-vm-bitdraft-spot-1", "status": "DONE"},
        ]
    }
    first = ks.handle_budget_alert(
        {"budgetDisplayName": "bitdraft-credit-400", "costAmount": 395.0, "budgetAmount": 400.0},
        config=_default_config(),
        client=client,
        sleep_fn=_no_sleep,
    )
    assert first["action"] == "fired"
    assert client.deleted_vms == ["bitdraft-spot-1"]
    assert client.deleted_disks == ["disk-1"]

    # Idempotent re-run when resources are already gone (or return 404).
    second = ks.handle_budget_alert(
        {"budgetDisplayName": "bitdraft-credit-400", "costAmount": 395.0, "budgetAmount": 400.0},
        config=_default_config(),
        client=client,
        sleep_fn=_no_sleep,
    )
    assert second["action"] == "fired"
    assert second["vms"] == []
    assert second["disposable_disks"] == []

    # 404 race during delete treated as already_gone.
    raced = FakeGcpClient(
        vms=[_spot_vm("bitdraft-spot-gone", "us-central1-b", "RUNNING")],
        delete_vm_errors={"bitdraft-spot-gone": [ks.NotFoundGcpError("404 already deleted")]},
    )
    raced_res = ks.handle_budget_alert(
        {"budgetDisplayName": "bitdraft-credit-400", "costAmount": 395.0, "budgetAmount": 400.0},
        config=_default_config(),
        client=raced,
        sleep_fn=_no_sleep,
    )
    assert raced_res["vms"] == [
        {
            "name": "bitdraft-spot-gone",
            "zone": "us-central1-b",
            "status": "RUNNING",
            "action": "already_gone",
        }
    ]


def test_archive_project_billing_unlink_never_allowed() -> None:
    archive_client = FakeGcpClient()
    blocked = ks.handle_budget_alert(
        {"budgetDisplayName": "bitdraft-credit-400", "costAmount": 395.0, "budgetAmount": 400.0},
        config=_default_config(
            project_id="bitdraft-archive",
            enable_billing_unlink=True,
            archive_project_ids=frozenset({"bitdraft-archive"}),
        ),
        client=archive_client,
        sleep_fn=_no_sleep,
    )
    assert blocked["billing_unlink"] == "blocked_archive_project"
    assert archive_client.unlinked_projects == []

    compute_client = FakeGcpClient()
    allowed = ks.handle_budget_alert(
        {"budgetDisplayName": "bitdraft-credit-400", "costAmount": 395.0, "budgetAmount": 400.0},
        config=_default_config(
            project_id="bitdraft",
            enable_billing_unlink=True,
            archive_project_ids=frozenset({"bitdraft-archive"}),
        ),
        client=compute_client,
        sleep_fn=_no_sleep,
    )
    assert allowed["billing_unlink"] == "unlinked"
    assert compute_client.unlinked_projects == ["bitdraft"]


def test_cloudevent_pubsub_decode_and_deploy_script_retry_policy() -> None:
    payload = {
        "budgetDisplayName": "bitdraft-credit-400",
        "costAmount": 390.0,
        "budgetAmount": 400.0,
        "costIntervalStart": "2026-12-01T08:00:00Z",
    }
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    event = FakeCloudEvent(
        data={
            "message": {
                "data": encoded,
                "attributes": {
                    "budgetId": "budget-uuid-400",
                    "billingAccountId": "012345-6789AB-CDEF01",
                },
                "publishTime": "2026-12-30T11:00:00Z",
                "messageId": "msg-1001",
            }
        }
    )
    assert ks.decode_budget_payload(event) == payload
    env = ks.decode_budget_envelope(event)
    assert env.payload == payload
    assert env.attributes["budgetId"] == "budget-uuid-400"
    assert env.publish_time == "2026-12-30T11:00:00Z"
    assert env.message_id == "msg-1001"

    # C04 deploy.sh: --trigger-topic only (never mutually exclusive --trigger-event-filters).
    deploy_sh = Path("cloud/billing_killswitch/deploy.sh").read_text(encoding="utf-8")
    assert "--retry" in deploy_sh
    assert "--trigger-topic=" in deploy_sh
    assert "--trigger-event-filters" not in deploy_sh
    assert "DO_NOT_RETRY" not in deploy_sh


def test_c04_budget_id_and_billing_period_validation() -> None:
    fixed_now = lambda: datetime(2026, 12, 30, 11, 30, 0, tzinfo=UTC)  # noqa: E731
    cfg = _default_config(
        authorized_budget_ids=frozenset({"budget-credit-id-1"}),
        require_billing_period=True,
    )
    client = FakeGcpClient(vms=[_spot_vm("bitdraft-spot-1")])
    base_payload = {
        "budgetDisplayName": "bitdraft-credit-400",
        "costAmount": 395.0,
        "budgetAmount": 400.0,
        "costIntervalStart": "2026-12-01T08:00:00Z",
    }

    # Missing budgetId rejected!
    missing_id = ks.handle_budget_alert(
        base_payload,
        config=cfg,
        client=client,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert missing_id["action"] == "ignored"
    assert missing_id["reason"] == "unauthorized_budget_id"
    assert client.calls == []

    # Wrong budgetId rejected!
    wrong_id = ks.handle_budget_alert(
        base_payload,
        config=cfg,
        client=client,
        attributes={"budgetId": "spoofed-budget-id"},
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert wrong_id["action"] == "ignored"
    assert wrong_id["reason"] == "unauthorized_budget_id"
    assert client.calls == []

    # Stale billing period (Jan 2024) rejected!
    stale_period = ks.handle_budget_alert(
        base_payload | {"costIntervalStart": "2024-01-01T08:00:00Z"},
        config=cfg,
        client=client,
        attributes={"budgetId": "budget-credit-id-1"},
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert stale_period["action"] == "ignored"
    assert stale_period["reason"] == "stale_billing_period"
    assert client.calls == []

    # Missing costIntervalStart rejected when require_billing_period=True!
    missing_period_payload = dict(base_payload)
    missing_period_payload.pop("costIntervalStart")
    missing_period = ks.handle_budget_alert(
        missing_period_payload,
        config=cfg,
        client=client,
        attributes={"budgetId": "budget-credit-id-1"},
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert missing_period["action"] == "ignored"
    assert missing_period["reason"] == "missing_billing_period"
    assert client.calls == []

    # Valid authorized budgetId + current billing period fires!
    fired = ks.handle_budget_alert(
        base_payload,
        config=cfg,
        client=client,
        attributes={"budgetId": "budget-credit-id-1"},
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert fired["action"] == "fired"
    assert client.deleted_vms == ["bitdraft-spot-1"]


def test_c04_watermark_ordering_and_retry_safety(tmp_path: Path) -> None:
    fixed_now = lambda: datetime(2026, 12, 30, 11, 30, 0, tzinfo=UTC)  # noqa: E731
    wm_store = ks.FileWatermarkStore(tmp_path / "watermarks.json")
    cfg = _default_config(authorized_budget_ids=frozenset({"budget-400"}))

    # First fire fails partially -> MUST NOT advance watermark so Pub/Sub retry succeeds!
    client = FakeGcpClient(
        vms=[_spot_vm("bitdraft-spot-1")],
        delete_vm_errors={"bitdraft-spot-1": [ks.PermanentGcpError("temp lock")]},
        stop_vm_errors={"bitdraft-spot-1": [ks.PermanentGcpError("stop lock")]},
    )
    msg_t2 = ks.BudgetNotification(
        payload={
            "budgetDisplayName": "bitdraft-credit-400",
            "costAmount": 395.0,
            "budgetAmount": 400.0,
            "costIntervalStart": "2026-12-01T08:00:00Z",
        },
        attributes={"budgetId": "budget-400"},
        publish_time="2026-12-30T11:20:00Z",
        message_id="msg-2",
    )
    with pytest.raises(ks.KillswitchPartialFailureError):
        ks.handle_budget_alert(
            msg_t2,
            config=cfg,
            client=client,
            watermark_store=wm_store,
            sleep_fn=_no_sleep,
            now_utc_fn=fixed_now,
        )
    assert wm_store.get("budget-400") is None

    # Exact Pub/Sub retry of msg-2 succeeds and advances watermark!
    retried = ks.handle_budget_alert(
        msg_t2,
        config=cfg,
        client=client,
        watermark_store=wm_store,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert retried["action"] == "fired"
    assert client.deleted_vms == ["bitdraft-spot-1"]
    assert wm_store.get("budget-400") is not None
    assert wm_store.get("budget-400").publish_time == "2026-12-30T11:20:00Z"

    # Out-of-order older notification (t1 < t2) is rejected as stale!
    client.vms = [_spot_vm("bitdraft-spot-new")]
    msg_t1_stale = ks.BudgetNotification(
        payload={
            "budgetDisplayName": "bitdraft-credit-400",
            "costAmount": 392.0,
            "budgetAmount": 400.0,
            "costIntervalStart": "2026-12-01T08:00:00Z",
        },
        attributes={"budgetId": "budget-400"},
        publish_time="2026-12-30T11:10:00Z",
        message_id="msg-1",
    )
    stale = ks.handle_budget_alert(
        msg_t1_stale,
        config=cfg,
        client=client,
        watermark_store=wm_store,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert stale["action"] == "ignored"
    assert stale["reason"] == "stale_notification"
    assert [v.name for v in client.vms] == ["bitdraft-spot-new"]

    # Duplicate delivery of already-succeeded msg-2 is ignored as duplicate!
    dup = ks.handle_budget_alert(
        msg_t2,
        config=cfg,
        client=client,
        watermark_store=wm_store,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert dup["action"] == "ignored"
    assert dup["reason"] == "duplicate_notification"
    assert [v.name for v in client.vms] == ["bitdraft-spot-new"]


def test_c04_spot_and_label_prefix_scoping_and_rest_list_instances_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify RestGcpClient.list_instances preserves scheduling.provisioningModel and labels.
    rest_client = ks.RestGcpClient()
    monkeypatch.setattr(
        rest_client,
        "_request",
        lambda _m, _u, **_kw: {
            "items": {
                "zones/us-central1-b": {
                    "instances": [
                        {
                            "name": "bitdraft-spot-1",
                            "zone": "projects/bitdraft/zones/us-central1-b",
                            "status": "RUNNING",
                            "scheduling": {"provisioningModel": "SPOT"},
                            "labels": {"bitdraft-managed": "true"},
                        },
                        {
                            "name": "prod-standard-db",
                            "zone": "projects/bitdraft/zones/us-central1-b",
                            "status": "RUNNING",
                            "scheduling": {"provisioningModel": "STANDARD"},
                            "labels": {"role": "db"},
                        },
                    ]
                }
            }
        },
    )
    parsed_vms = rest_client.list_instances("bitdraft")
    assert len(parsed_vms) == 2
    assert parsed_vms[0].provisioning_model == "SPOT"
    assert parsed_vms[0].labels == {"bitdraft-managed": "true"}
    assert parsed_vms[1].provisioning_model == "STANDARD"
    assert parsed_vms[1].labels == {"role": "db"}

    # Verify kill-switch NEVER deletes/stops STANDARD VMs or unrelated SPOT VMs!
    client = FakeGcpClient(
        vms=[
            ks.VmInfo(
                name="bitdraft-spot-by-prefix",
                zone="us-central1-b",
                status="RUNNING",
                provisioning_model="SPOT",
                labels={},
            ),
            ks.VmInfo(
                name="worker-by-label",
                zone="us-central1-b",
                status="RUNNING",
                provisioning_model="SPOT",
                labels={"bitdraft-managed": "true"},
            ),
            ks.VmInfo(
                name="bitdraft-standard-never-touch",
                zone="us-central1-b",
                status="RUNNING",
                provisioning_model="STANDARD",
                labels={"bitdraft-managed": "true"},
            ),
            ks.VmInfo(
                name="unrelated-standard-vm",
                zone="us-central1-b",
                status="RUNNING",
                provisioning_model="STANDARD",
                labels={},
            ),
            ks.VmInfo(
                name="other-team-spot-vm",
                zone="us-central1-b",
                status="RUNNING",
                provisioning_model="SPOT",
                labels={"team": "other"},
            ),
            ks.VmInfo(
                name="bitdraft-opted-out-spot",
                zone="us-central1-b",
                status="RUNNING",
                provisioning_model="SPOT",
                labels={"bitdraft-managed": "false"},
            ),
        ]
    )
    res = ks.handle_budget_alert(
        {"budgetDisplayName": "bitdraft-credit-400", "costAmount": 395.0, "budgetAmount": 400.0},
        config=_default_config(),
        client=client,
        sleep_fn=_no_sleep,
    )
    assert client.deleted_vms == ["bitdraft-spot-by-prefix", "worker-by-label"]
    assert client.stopped_vms == []
    remaining = {v.name for v in client.vms}
    assert remaining == {
        "bitdraft-standard-never-touch",
        "unrelated-standard-vm",
        "other-team-spot-vm",
        "bitdraft-opted-out-spot",
    }
    skipped = {entry["name"]: entry["reason"] for entry in res["skipped_vms"]}
    assert skipped["bitdraft-standard-never-touch"] == "non_spot"
    assert skipped["unrelated-standard-vm"] == "non_spot"
    assert skipped["other-team-spot-vm"] == "unauthorized_vm"
    assert skipped["bitdraft-opted-out-spot"] == "explicit_opt_out"


def test_c04_billing_unlink_strictly_gated_on_compute_and_disk_cleanup_success() -> None:
    # VM cleanup fails -> MUST raise for retry and MUST NOT unlink billing!
    vm_fail_client = FakeGcpClient(
        vms=[_spot_vm("bitdraft-stuck")],
        delete_vm_errors={"bitdraft-stuck": [ks.PermanentGcpError("delete failed")]},
        stop_vm_errors={"bitdraft-stuck": [ks.PermanentGcpError("stop failed")]},
    )
    with pytest.raises(ks.KillswitchPartialFailureError) as exc_vm:
        ks.handle_budget_alert(
            {
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 395.0,
                "budgetAmount": 400.0,
            },
            config=_default_config(enable_billing_unlink=True),
            client=vm_fail_client,
            sleep_fn=_no_sleep,
        )
    assert vm_fail_client.unlinked_projects == []
    assert exc_vm.value.report["billing_unlink"] == "deferred_pending_cleanup_errors"

    # Disk cleanup fails -> MUST raise for retry and MUST NOT unlink billing!
    disk_fail_client = FakeGcpClient(
        vms=[_spot_vm("bitdraft-ok")],
        disks=[
            ks.DiskInfo(
                name="stuck-disk",
                zone="us-central1-b",
                users=(),
                labels={"bitdraft-disposable": "true"},
            )
        ],
        delete_disk_errors={"stuck-disk": [ks.PermanentGcpError("disk busy")]},
    )
    with pytest.raises(ks.KillswitchPartialFailureError) as exc_disk:
        ks.handle_budget_alert(
            {
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 395.0,
                "budgetAmount": 400.0,
            },
            config=_default_config(enable_billing_unlink=True),
            client=disk_fail_client,
            sleep_fn=_no_sleep,
        )
    assert disk_fail_client.deleted_vms == ["bitdraft-ok"]
    assert disk_fail_client.unlinked_projects == []
    assert exc_disk.value.report["billing_unlink"] == "deferred_pending_cleanup_errors"


def test_w3_c04_deploy_sh_requires_budget_ids_and_watermark_bucket(tmp_path: Path) -> None:
    deploy_sh = Path("cloud/billing_killswitch/deploy.sh").resolve()
    syntax = subprocess.run(["bash", "-n", str(deploy_sh)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_file = tmp_path / "gcloud-args.json"
    fake_gcloud = bin_dir / "gcloud"
    fake_gcloud.write_text(
        f"#!/usr/bin/env python3\n"
        f"import json, sys\n"
        f"from pathlib import Path\n"
        f"Path({str(capture_file)!r}).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IXUSR)

    base_env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}

    # Missing AUTHORIZED_BUDGET_IDS (and GROSS/UNCOVERED) must fail fast!
    missing_ids = subprocess.run(
        ["bash", str(deploy_sh)],
        env=base_env | {"WATERMARK_GCS_BUCKET": "bitdraft-wm-bucket"},
        capture_output=True,
        text=True,
    )
    assert missing_ids.returncode != 0
    assert "AUTHORIZED_BUDGET_IDS" in missing_ids.stderr

    # Missing WATERMARK_GCS_BUCKET must fail fast!
    missing_bucket = subprocess.run(
        ["bash", str(deploy_sh)],
        env=base_env | {"AUTHORIZED_BUDGET_IDS": "budget-1,budget-2"},
        capture_output=True,
        text=True,
    )
    assert missing_bucket.returncode != 0
    assert "WATERMARK_GCS_BUCKET" in missing_bucket.stderr

    # Direct AUTHORIZED_BUDGET_IDS + WATERMARK_GCS_BUCKET forwards both safely!
    ok_direct = subprocess.run(
        ["bash", str(deploy_sh)],
        env=base_env
        | {
            "AUTHORIZED_BUDGET_IDS": "budget-400,budget-1",
            "WATERMARK_GCS_BUCKET": "bitdraft-wm-bucket",
        },
        capture_output=True,
        text=True,
    )
    assert ok_direct.returncode == 0, ok_direct.stderr
    args_direct: list[str] = json.loads(capture_file.read_text(encoding="utf-8"))
    env_flag = next(a for a in args_direct if a.startswith("--set-env-vars="))
    assert env_flag.startswith("--set-env-vars=^@^")
    assert "AUTHORIZED_BUDGET_IDS=budget-400,budget-1" in env_flag
    assert "WATERMARK_GCS_BUCKET=bitdraft-wm-bucket" in env_flag
    assert "REQUIRE_BILLING_PERIOD=true" in env_flag

    # Deriving AUTHORIZED_BUDGET_IDS from GROSS_BUDGET_ID + UNCOVERED_BUDGET_ID works too!
    ok_pair = subprocess.run(
        ["bash", str(deploy_sh)],
        env=base_env
        | {
            "GROSS_BUDGET_ID": "gross-uuid",
            "UNCOVERED_BUDGET_ID": "uncov-uuid",
            "WATERMARK_GCS_BUCKET": "bitdraft-wm-bucket",
        },
        capture_output=True,
        text=True,
    )
    assert ok_pair.returncode == 0, ok_pair.stderr
    args_pair: list[str] = json.loads(capture_file.read_text(encoding="utf-8"))
    env_flag_pair = next(a for a in args_pair if a.startswith("--set-env-vars="))
    assert "AUTHORIZED_BUDGET_IDS=gross-uuid,uncov-uuid" in env_flag_pair
    assert "CREDIT_BUDGET_ID=gross-uuid" in env_flag_pair
    assert "UNCOVERED_BUDGET_ID=uncov-uuid" in env_flag_pair
    assert "WATERMARK_GCS_BUCKET=bitdraft-wm-bucket" in env_flag_pair


def test_w3_c04_concurrent_watermark_cas_prevents_regression_and_rejects_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_now = lambda: datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)  # noqa: E731

    # Simulated GCS backend enforcing real ifGenerationMatch + x-goog-generation!
    gcs_lock = threading.Lock()
    gcs_objects: dict[str, tuple[bytes, int]] = {}
    barrier = threading.Barrier(2)
    initial_reads = 0
    saw_412 = False

    class _FakeResp:
        def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
            self._body = body
            msg = Message()
            for k, v in (headers or {}).items():
                msg[k] = v
            self.headers = msg

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:  # noqa: ARG001
        nonlocal initial_reads, saw_412
        url: str = req.full_url
        if url == ks.METADATA_TOKEN_URL:
            return _FakeResp(b'{"access_token": "tok"}')
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        method = req.get_method()
        if method == "GET" and parsed.path.startswith("/storage/v1/b/"):
            obj_key = urllib.parse.unquote(parsed.path.split("/o/", 1)[1])
            with gcs_lock:
                entry = gcs_objects.get(obj_key)
                is_initial = entry is None and initial_reads < 2
                if is_initial:
                    initial_reads += 1
            if is_initial:
                # Force BOTH concurrent instances to observe gen=0 before either writes!
                barrier.wait(timeout=5.0)
            if entry is None:
                raise urllib.error.HTTPError(url, 404, "Not Found", Message(), io.BytesIO(b""))
            data, gen = entry
            if qs.get("alt") == ["media"]:
                return _FakeResp(data, headers={"x-goog-generation": str(gen)})
            return _FakeResp(json.dumps({"generation": str(gen)}).encode("utf-8"))
        if method == "POST" and parsed.path.startswith("/upload/storage/v1/b/"):
            obj_key = qs["name"][0]
            expected_gen = int(qs["ifGenerationMatch"][0])
            payload = bytes(req.data)
            with gcs_lock:
                entry = gcs_objects.get(obj_key)
                cur_gen = 0 if entry is None else entry[1]
                if cur_gen != expected_gen:
                    saw_412 = True
                    raise urllib.error.HTTPError(
                        url, 412, "Precondition Failed", Message(), io.BytesIO(b"412")
                    )
                gcs_objects[obj_key] = (payload, cur_gen + 1)
                return _FakeResp(json.dumps({"generation": str(cur_gen + 1)}).encode("utf-8"))
        raise AssertionError(f"unexpected URL {method} {url}")

    monkeypatch.setattr(ks.urllib.request, "urlopen", _fake_urlopen)

    # Two independent Cloud Function instances sharing the same GCS bucket:
    wm_store_a = ks.GcsWatermarkStore("bitdraft-wm-bucket")
    wm_store_b = ks.GcsWatermarkStore("bitdraft-wm-bucket")

    wm_1110 = ks.BudgetWatermark(
        budget_key="budget-400",
        cost_interval_start="2026-12-01T08:00:00Z",
        publish_time="2026-12-30T11:10:00Z",
        cost_amount=391.0,
        message_id="msg-1110",
    )
    wm_1130 = ks.BudgetWatermark(
        budget_key="budget-400",
        cost_interval_start="2026-12-01T08:00:00Z",
        publish_time="2026-12-30T11:30:00Z",
        cost_amount=395.0,
        message_id="msg-1130",
    )

    results: dict[str, bool] = {}

    def _run_a() -> None:
        # Yield slightly after barrier so 11:30 commits first, forcing 11:10 to race and hit 412!
        results["a"] = wm_store_a.compare_and_set(wm_1110)

    def _run_b() -> None:
        results["b"] = wm_store_b.compare_and_set(wm_1130)

    # Ensure deterministic race: both read gen=0 at barrier; B writes first, A gets 412 & re-reads!
    orig_urlopen = _fake_urlopen
    b_committed = threading.Event()

    def _ordered_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:
        if req.get_method() == "POST":
            body = json.loads(bytes(req.data).decode("utf-8"))
            if body["message_id"] == "msg-1110":
                assert b_committed.wait(timeout=5.0)
            resp = orig_urlopen(req, timeout=timeout)
            if body["message_id"] == "msg-1130":
                b_committed.set()
            return resp
        return orig_urlopen(req, timeout=timeout)

    monkeypatch.setattr(ks.urllib.request, "urlopen", _ordered_urlopen)
    t_a = threading.Thread(target=_run_a)
    t_b = threading.Thread(target=_run_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)

    assert saw_412, "expected concurrent GCS write to hit HTTP 412 Precondition Failed"
    assert results["b"] is True
    assert results["a"] is False
    final_wm = wm_store_a.get("budget-400")
    assert final_wm is not None
    assert final_wm.publish_time == "2026-12-30T11:30:00Z"
    assert final_wm.message_id == "msg-1130"

    # Stale 11:20 alert MUST be rejected as stale_notification!
    client = FakeGcpClient(vms=[_spot_vm("bitdraft-spot-new")])
    cfg = _default_config(authorized_budget_ids=frozenset({"budget-400"}))
    stale_1120 = ks.handle_budget_alert(
        ks.BudgetNotification(
            payload={
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 392.0,
                "budgetAmount": 400.0,
                "costIntervalStart": "2026-12-01T08:00:00Z",
            },
            attributes={"budgetId": "budget-400"},
            publish_time="2026-12-30T11:20:00Z",
            message_id="msg-1120",
        ),
        config=cfg,
        client=client,
        watermark_store=wm_store_a,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert stale_1120["action"] == "ignored"
    assert stale_1120["reason"] == "stale_notification"
    assert client.deleted_vms == []

    # FileWatermarkStore & InMemoryWatermarkStore also refuse regression from 11:30 to 11:10!
    file_store = ks.FileWatermarkStore(tmp_path / "wm.json")
    assert file_store.compare_and_set(wm_1130) is True
    assert file_store.compare_and_set(wm_1110) is False
    assert file_store.get("budget-400") == wm_1130

    mem_store = ks.InMemoryWatermarkStore()
    assert mem_store.compare_and_set(wm_1130) is True
    assert mem_store.compare_and_set(wm_1110) is False
    assert mem_store.get("budget-400") == wm_1130


def test_w3_c04_fallback_stop_and_op_poll_404_never_unlink_billing() -> None:
    cfg = _default_config(enable_billing_unlink=True)
    alert = {
        "budgetDisplayName": "bitdraft-credit-400",
        "costAmount": 395.0,
        "budgetAmount": 400.0,
    }

    # 1) Operation-poll 404 while VM STILL EXISTS -> cleanup failure, NO billing unlink!
    vm_poll_404_alive = FakeGcpClient(
        vms=[_spot_vm("bitdraft-alive", "us-central1-b", "RUNNING")],
        keep_vm_on_delete={"bitdraft-alive"},
        op_poll_sequences={
            "op-del-vm-bitdraft-alive": [ks.NotFoundGcpError("operation 404")],
        },
    )
    with pytest.raises(ks.KillswitchPartialFailureError) as exc_alive:
        ks.handle_budget_alert(alert, config=cfg, client=vm_poll_404_alive, sleep_fn=_no_sleep)
    assert vm_poll_404_alive.unlinked_projects == []
    assert exc_alive.value.report["billing_unlink"] == "deferred_pending_cleanup_errors"
    assert (
        "get_instance",
        "bitdraft",
        "us-central1-b",
        "bitdraft-alive",
    ) in vm_poll_404_alive.calls

    # 2) Operation-poll 404 when VM ACTUALLY GONE on re-query -> already_gone, unlinks billing!
    vm_poll_404_gone = FakeGcpClient(
        vms=[_spot_vm("bitdraft-gone", "us-central1-b", "RUNNING")],
        op_poll_sequences={
            "op-del-vm-bitdraft-gone": [ks.NotFoundGcpError("operation 404")],
        },
    )
    ok_gone = ks.handle_budget_alert(alert, config=cfg, client=vm_poll_404_gone, sleep_fn=_no_sleep)
    assert ok_gone["vms"][0]["action"] == "already_gone"
    assert ok_gone["billing_unlink"] == "unlinked"

    # 3) Operation-poll 404 on disk delete while disk STILL EXISTS -> cleanup failure, NO billing unlink!
    disk_poll_404_alive = FakeGcpClient(
        disks=[
            ks.DiskInfo(
                name="disk-alive",
                zone="us-central1-b",
                users=(),
                labels={"bitdraft-disposable": "true"},
            )
        ],
        keep_disk_on_delete={"disk-alive"},
        op_poll_sequences={
            "op-del-disk-disk-alive": [ks.NotFoundGcpError("disk op 404")],
        },
    )
    with pytest.raises(ks.KillswitchPartialFailureError) as exc_disk_alive:
        ks.handle_budget_alert(alert, config=cfg, client=disk_poll_404_alive, sleep_fn=_no_sleep)
    assert disk_poll_404_alive.unlinked_projects == []
    assert exc_disk_alive.value.report["billing_unlink"] == "deferred_pending_cleanup_errors"
    assert ("get_disk", "bitdraft", "us-central1-b", "disk-alive") in disk_poll_404_alive.calls

    # 4) Operation-poll 404 on disk delete when disk ACTUALLY GONE -> already_gone, unlinks billing!
    disk_poll_404_gone = FakeGcpClient(
        disks=[
            ks.DiskInfo(
                name="disk-gone",
                zone="us-central1-b",
                users=(),
                labels={"bitdraft-disposable": "true"},
            )
        ],
        op_poll_sequences={
            "op-del-disk-disk-gone": [ks.NotFoundGcpError("disk op 404")],
        },
    )
    ok_disk_gone = ks.handle_budget_alert(
        alert, config=cfg, client=disk_poll_404_gone, sleep_fn=_no_sleep
    )
    assert ok_disk_gone["disposable_disks"][0]["action"] == "already_gone"
    assert ok_disk_gone["billing_unlink"] == "unlinked"


def test_w4_deploy_sh_rejects_empty_normalized_budget_ids_and_whitespace_bucket(
    tmp_path: Path,
) -> None:
    deploy_sh = Path("cloud/billing_killswitch/deploy.sh").resolve()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_file = tmp_path / "gcloud-args.json"
    fake_gcloud = bin_dir / "gcloud"
    fake_gcloud.write_text(
        f"#!/usr/bin/env python3\n"
        f"import json, sys\n"
        f"from pathlib import Path\n"
        f"Path({str(capture_file)!r}).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IXUSR)
    base_env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}

    for bad_ids in (",", " , , ", "   "):
        res = subprocess.run(
            ["bash", str(deploy_sh)],
            env=base_env
            | {
                "AUTHORIZED_BUDGET_IDS": bad_ids,
                "WATERMARK_GCS_BUCKET": "bitdraft-wm-bucket",
            },
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"expected failure for AUTHORIZED_BUDGET_IDS={bad_ids!r}"
        assert "AUTHORIZED_BUDGET_IDS" in res.stderr

    for bad_bucket in ("   ", "\t  ", "gs://", "gs:///"):
        res = subprocess.run(
            ["bash", str(deploy_sh)],
            env=base_env
            | {
                "AUTHORIZED_BUDGET_IDS": "budget-400",
                "WATERMARK_GCS_BUCKET": bad_bucket,
            },
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"expected failure for WATERMARK_GCS_BUCKET={bad_bucket!r}"
        assert "WATERMARK_GCS_BUCKET" in res.stderr

    # Whitespace and stray commas are normalized before forwarding to gcloud.
    ok_norm = subprocess.run(
        ["bash", str(deploy_sh)],
        env=base_env
        | {
            "AUTHORIZED_BUDGET_IDS": "  budget-400 , ,  budget-1  , ",
            "WATERMARK_GCS_BUCKET": "  bitdraft-wm-bucket  ",
        },
        capture_output=True,
        text=True,
    )
    assert ok_norm.returncode == 0, ok_norm.stderr
    args_norm: list[str] = json.loads(capture_file.read_text(encoding="utf-8"))
    env_flag = next(a for a in args_norm if a.startswith("--set-env-vars="))
    assert "AUTHORIZED_BUDGET_IDS=budget-400,budget-1" in env_flag
    assert "WATERMARK_GCS_BUCKET=bitdraft-wm-bucket" in env_flag


def test_w4_gcs_watermark_metadata_first_pinned_read_prevents_missing_generation_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeResp:
        def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
            self._body = body
            msg = Message()
            for k, v in (headers or {}).items():
                msg[k] = v
            self.headers = msg

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    wm_v1 = ks.BudgetWatermark(
        budget_key="budget-400",
        cost_interval_start="2026-12-01T08:00:00Z",
        publish_time="2026-12-30T11:10:00Z",
        cost_amount=391.0,
        message_id="msg-1",
    )
    wm_v2 = ks.BudgetWatermark(
        budget_key="budget-400",
        cost_interval_start="2026-12-01T08:00:00Z",
        publish_time="2026-12-30T11:30:00Z",
        cost_amount=395.0,
        message_id="msg-2",
    )

    # Scenario 1: object advances from gen 1 -> gen 2 between metadata read and pinned media read.
    # Media read MUST always carry generation=<gen>; stale gen 1 returns 404 and retries cleanly!
    seen_urls: list[str] = []
    meta_calls = 0

    def _raced_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:  # noqa: ARG001
        nonlocal meta_calls
        url: str = req.full_url
        if url == ks.METADATA_TOKEN_URL:
            return _FakeResp(b'{"access_token": "tok"}')
        seen_urls.append(url)
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("alt") == ["json"]:
            meta_calls += 1
            gen = "1" if meta_calls == 1 else "2"
            return _FakeResp(json.dumps({"generation": gen}).encode("utf-8"))
        if qs.get("alt") == ["media"]:
            assert "generation" in qs, f"unpinned media read forbidden: {url}"
            req_gen = qs["generation"][0]
            if req_gen == "1":
                raise urllib.error.HTTPError(url, 404, "Not Found", Message(), io.BytesIO(b""))
            assert req_gen == "2"
            # Even if x-goog-generation header is omitted, generation-pinned read is exact.
            return _FakeResp(json.dumps(wm_v2.to_dict()).encode("utf-8"))
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ks.urllib.request, "urlopen", _raced_urlopen)
    store = ks.GcsWatermarkStore("bitdraft-wm-bucket")
    got_wm, got_gen = store._get_with_generation("budget-400")
    assert got_wm == wm_v2
    assert got_gen == "2"
    assert meta_calls == 2
    assert any("alt=json" in u for u in seen_urls)
    assert any("alt=media&generation=1" in u for u in seen_urls)
    assert any("alt=media&generation=2" in u for u in seen_urls)

    # Scenario 2: mismatched x-goog-generation header on pinned media read retries instead of pairing!
    mismatch_calls = 0

    def _mismatch_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:  # noqa: ARG001
        nonlocal mismatch_calls
        url: str = req.full_url
        if url == ks.METADATA_TOKEN_URL:
            return _FakeResp(b'{"access_token": "tok"}')
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("alt") == ["json"]:
            return _FakeResp(json.dumps({"generation": "2"}).encode("utf-8"))
        if qs.get("alt") == ["media"]:
            mismatch_calls += 1
            if mismatch_calls == 1:
                return _FakeResp(
                    json.dumps(wm_v1.to_dict()).encode("utf-8"),
                    headers={"x-goog-generation": "1"},
                )
            return _FakeResp(
                json.dumps(wm_v2.to_dict()).encode("utf-8"),
                headers={"x-goog-generation": "2"},
            )
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ks.urllib.request, "urlopen", _mismatch_urlopen)
    got_wm2, got_gen2 = store._get_with_generation("budget-400")
    assert got_wm2 == wm_v2
    assert got_gen2 == "2"
    assert mismatch_calls == 2

    # Scenario 3: missing/empty generation in metadata MUST fail closed with TransientGcpError!
    def _missing_gen_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:  # noqa: ARG001
        url: str = req.full_url
        if url == ks.METADATA_TOKEN_URL:
            return _FakeResp(b'{"access_token": "tok"}')
        return _FakeResp(b"{}")

    monkeypatch.setattr(ks.urllib.request, "urlopen", _missing_gen_urlopen)
    with pytest.raises(ks.TransientGcpError, match="missing generation metadata"):
        store.get("budget-400")


def test_w4_unified_watermark_ordering_blocks_equal_publish_time_decreasing_cost_alert() -> None:
    fixed_now = lambda: datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)  # noqa: E731
    wm_store = ks.InMemoryWatermarkStore()
    cfg = _default_config(
        authorized_budget_ids=frozenset({"budget-400"}),
        enable_billing_unlink=True,
    )

    # First alert succeeds at publish_time=11:20, cost=395.0, message_id=msg-200.
    client1 = FakeGcpClient(vms=[_spot_vm("bitdraft-spot-1")])
    first = ks.handle_budget_alert(
        ks.BudgetNotification(
            payload={
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 395.0,
                "budgetAmount": 400.0,
                "costIntervalStart": "2026-12-01T08:00:00Z",
            },
            attributes={"budgetId": "budget-400"},
            publish_time="2026-12-30T11:20:00Z",
            message_id="msg-200",
        ),
        config=cfg,
        client=client1,
        watermark_store=wm_store,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert first["action"] == "fired"
    assert client1.deleted_vms == ["bitdraft-spot-1"]
    assert client1.unlinked_projects == ["bitdraft"]

    # Equal publish_time, different message_id, DECREASING cost ($390 < $395):
    # _should_advance_watermark returns False -> MUST NOT fire cleanup or unlink billing!
    client2 = FakeGcpClient(vms=[_spot_vm("bitdraft-spot-2")])
    decreasing = ks.handle_budget_alert(
        ks.BudgetNotification(
            payload={
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 390.0,
                "budgetAmount": 400.0,
                "costIntervalStart": "2026-12-01T08:00:00Z",
            },
            attributes={"budgetId": "budget-400"},
            publish_time="2026-12-30T11:20:00Z",
            message_id="msg-201",
        ),
        config=cfg,
        client=client2,
        watermark_store=wm_store,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert decreasing["action"] == "ignored"
    assert decreasing["reason"] == "stale_notification"
    assert client2.calls == []
    assert client2.deleted_vms == []
    assert client2.unlinked_projects == []

    # Equal publish_time, equal cost, SMALLER message_id -> also ignored!
    smaller_id = ks.handle_budget_alert(
        ks.BudgetNotification(
            payload={
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 395.0,
                "budgetAmount": 400.0,
                "costIntervalStart": "2026-12-01T08:00:00Z",
            },
            attributes={"budgetId": "budget-400"},
            publish_time="2026-12-30T11:20:00Z",
            message_id="msg-100",
        ),
        config=cfg,
        client=client2,
        watermark_store=wm_store,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert smaller_id["action"] == "ignored"
    assert smaller_id["reason"] == "stale_notification"
    assert client2.calls == []

    # Equal publish_time, strictly INCREASING cost ($396 > $395) -> allowed and advances watermark!
    increasing = ks.handle_budget_alert(
        ks.BudgetNotification(
            payload={
                "budgetDisplayName": "bitdraft-credit-400",
                "costAmount": 396.0,
                "budgetAmount": 400.0,
                "costIntervalStart": "2026-12-01T08:00:00Z",
            },
            attributes={"budgetId": "budget-400"},
            publish_time="2026-12-30T11:20:00Z",
            message_id="msg-202",
        ),
        config=cfg,
        client=client2,
        watermark_store=wm_store,
        sleep_fn=_no_sleep,
        now_utc_fn=fixed_now,
    )
    assert increasing["action"] == "fired"
    assert client2.deleted_vms == ["bitdraft-spot-2"]
    stored = wm_store.get("budget-400")
    assert stored is not None and stored.cost_amount == 396.0 and stored.message_id == "msg-202"


def test_w5_deploy_sh_parses_newlines_in_budget_ids_and_rejects_embedded_whitespace_bucket(
    tmp_path: Path,
) -> None:
    deploy_sh = Path("cloud/billing_killswitch/deploy.sh").resolve()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_file = tmp_path / "gcloud-args.json"
    fake_gcloud = bin_dir / "gcloud"
    fake_gcloud.write_text(
        f"#!/usr/bin/env python3\n"
        f"import json, sys\n"
        f"from pathlib import Path\n"
        f"Path({str(capture_file)!r}).write_text(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IXUSR)
    base_env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}

    for multiline_ids in (
        "gross,\n uncovered",
        "gross,\r\n uncovered\n",
        "gross\n  uncovered",
    ):
        res = subprocess.run(
            ["bash", str(deploy_sh)],
            env=base_env
            | {
                "AUTHORIZED_BUDGET_IDS": multiline_ids,
                "WATERMARK_GCS_BUCKET": "bitdraft-wm-bucket",
            },
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"failed for {multiline_ids!r}: {res.stderr}"
        args_out: list[str] = json.loads(capture_file.read_text(encoding="utf-8"))
        env_flag = next(a for a in args_out if a.startswith("--set-env-vars="))
        assert "AUTHORIZED_BUDGET_IDS=gross,uncovered" in env_flag

    for bad_bucket in (
        "bitdraft-wm\nbucket",
        "bitdraft-wm\rbucket",
        "bitdraft-wm bucket",
        "bitdraft-wm\tbucket",
        "gs://my bucket",
        "gs://bucket\nother",
    ):
        res = subprocess.run(
            ["bash", str(deploy_sh)],
            env=base_env
            | {
                "AUTHORIZED_BUDGET_IDS": "gross,uncovered",
                "WATERMARK_GCS_BUCKET": bad_bucket,
            },
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"expected failure for WATERMARK_GCS_BUCKET={bad_bucket!r}"
        assert "WATERMARK_GCS_BUCKET" in res.stderr


def test_decode_cloudevent_mapping_and_legacy_two_arg_envelopes() -> None:
    payload = {
        "budgetDisplayName": "BitDraft gross credit usage",
        "costAmount": 350.0,
        "budgetAmount": 400.0,
        "costIntervalStart": "2026-12-01T08:00:00Z",
    }
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")

    class _FakeCloudEvent(dict[str, Any]):
        def __init__(self, attrs: dict[str, Any], data: dict[str, Any]) -> None:
            super().__init__(attrs)
            self.data = data

    ce = _FakeCloudEvent(
        {"id": "ce-123", "time": "2026-12-30T18:20:00Z"},
        {"message": {"data": encoded, "attributes": {"budgetId": "b-400"}}},
    )
    env_ce = ks.decode_budget_envelope(ce)
    assert env_ce.payload == payload
    assert env_ce.attributes == {"budgetId": "b-400"}
    assert env_ce.publish_time == "2026-12-30T18:20:00Z"
    assert env_ce.message_id == "ce-123"

    class _LegacyContext:
        event_id = "legacy-456"
        timestamp = "2026-12-30T18:21:00Z"

    env_legacy = ks.decode_budget_envelope(
        {"data": encoded, "attributes": {"budgetId": "b-400"}}, _LegacyContext()
    )
    assert env_legacy.payload == payload
    assert env_legacy.attributes == {"budgetId": "b-400"}
    assert env_legacy.publish_time == "2026-12-30T18:21:00Z"
    assert env_legacy.message_id == "legacy-456"
