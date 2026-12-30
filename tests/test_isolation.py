from pathlib import Path

import pytest

import bitdraft.data.isolation as isolation
import bitdraft.eval.isolation13 as isolation13
import bitdraft.eval.suite13_roster as suite13_roster
from bitdraft.cli import main
from bitdraft.data.protection import canonical_identity, source_names
from bitdraft.data.writer import screen_row
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    integer,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)

PROMPT = "Describe winter travel routes through the northern mountain passes"
QUESTION = "Find a suitable geology textbook for a university class"
ANSWER = " ".join("word" + str(i) for i in range(28))


def bank_row(**updates: object) -> Record:
    row: Record = dict(
        id="example",
        role="train",
        group="family",
        aliases=["ancestor"],
        source="source",
        source_key="example-key",
        ancestry="verified",
        category="writing",
        token_sha256="a" * 64,
        messages=[dict(role="user", content=PROMPT)],
    )
    return screen_row(row | updates, isolation.TARGET, "b" * 64, "fit")


def task(text: str = QUESTION, **ancestry: object) -> Record:
    return dict(
        id="probe",
        group="unrelated",
        role="confirmation",
        messages=[dict(role="user", content=text)],
        ancestry=dict(source="import", source_key="import-key", token_sha256="c" * 64) | ancestry,
    )


def plan(
    tmp: Path,
    patch: pytest.MonkeyPatch,
    bank: Record,
    benchmark: Record,
    *,
    future: bool = False,
    prior: Record | None = None,
) -> Path:
    snapshot = tmp / "snapshot.jsonl"
    docs = [
        dict(role="policy", row=dict(vocab=["a"], excluded=["hidden-alias"], suite=["suite-key"]))
    ]
    if not future:
        docs.append(dict(role="suite-dev", row=benchmark))
    if prior:
        docs.append(dict(role="prior-bank", row=prior))
    snapshot.write_bytes(b"".join(canonical_json(r) for r in docs))
    patch.setattr(isolation, "CURRENT", tmp / "active.json")
    patch.setattr(isolation, "SNAPSHOT", sha256_file(snapshot))
    stored = tmp / "bank.jsonl"
    stored.write_bytes(canonical_json(bank))
    workload = write_json(tmp / "panel.json", dict(schema=1, tasks=[benchmark]))
    return write_json(
        tmp / "spec.json",
        dict(
            schema=isolation.POLICY,
            snapshot=file_ref(snapshot),
            banks=[file_ref(stored)],
            workloads=[file_ref(workload)] if future else [],
            dev=[],
            streams=[],
        ),
    )


def activate(tmp: Path, spec: Path, decisions: Record | None = None) -> Path:
    report = tmp / "first" / "report.json"
    assert main(["audit-isolation", str(spec), str(report.parent)]) == 2
    review = write_json(
        tmp / "review.json",
        dict(
            reviewer="test",
            report_sha256=sha256_file(report),
            semantic_review="clear",
            false_positives=decisions or {},
        ),
    )
    assert (
        main(
            [
                "audit-isolation",
                str(spec),
                str(tmp / "second"),
                "--review",
                str(review),
                "--activate",
            ]
        )
        == 0
    )
    return review


@pytest.mark.parametrize(
    ("training", "benchmark", "reason"),
    [
        (bank_row(), task(aliases=["ＡＮＣＥＳＴＯＲ"]), "identity"),
        (bank_row(branch=["root", "child", "leaf"]), task(parent_id="child"), "identity"),
        (bank_row(message_tree_id="tree"), task(tree_id="TREE"), "identity"),
        (bank_row(split="repository:Org/Project"), task(instance_id="org__project-37"), "identity"),
        (bank_row(document_id="paper"), task(doc_id="PAPER"), "identity"),
        (bank_row(), task(token_sha256="a" * 64), "identity"),
        (
            bank_row(),
            task("DESCRIBE  winter travel routes through the northern mountain passes"),
            "exact",
        ),
        (bank_row(), task("Winter mountain passes and northern routes for travel"), "topic"),
        (
            bank_row(context="prefix " + ANSWER + " tail"),
            task(" ".join(["extra"] * 2 + [ANSWER])),
            "near",
        ),
        (
            bank_row(
                messages=[dict(role="user", content=PROMPT), dict(role="assistant", content=ANSWER)]
            ),
            task(ANSWER),
            "exact",
        ),
        (
            bank_row(tools=[dict(function=dict(name="lookup", parameters={"limit": 3}))]),
            task()
            | dict(tools=[dict(name="lookup", parameters={"limit": 3}, description="reworded")]),
            "identity",
        ),
        (bank_row(source="Held_Out-24"), task(), "identity"),
        (bank_row(prior_use="Held_Out-24"), task(), "identity"),
        (bank_row(repository="Held_Out-24", source_sha256="b" * 64), task(), "identity"),
        (bank_row(source_row=dict(ancestry=dict(aliases=["Held_Out-24"]))), task(), "identity"),
        (bank_row(aliases=["hidden-alias"]), task(), "identity"),
        (bank_row(aliases=["suite-key"]), task(), "identity"),
    ],
)
@pytest.mark.parametrize("future", [True, False])
def test_bidirectional(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training: Record,
    benchmark: Record,
    reason: str,
    future: bool,
) -> None:
    spec = plan(tmp_path, monkeypatch, training, benchmark, future=future)
    result = isolation.audit(spec, tmp_path / "scan")
    assert result["status"] == "quarantined"
    report = tmp_path / "scan/report.json"
    assert PROMPT not in report.read_text() and "ancestor" not in report.read_text()
    assert any(
        reason in sequence(record(f)["reasons"]) for f in sequence(read_json(report)["findings"])
    )
    with pytest.raises(ValueError, match="unresolved"):
        activate(tmp_path, spec)
    with pytest.raises(ValueError, match="missing active"):
        isolation.Clearance()


def test_import_provenance_and_free_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for source, hard in (
        ("Held_Out-24", 1),
        ("withheld_out_24h", 0),
        ("sheld_out_240", 0),
        ("withheld_out_24", 0),
        ("held_out_240", 0),
    ):
        row = task("Explain Held_Out-24 and heldout24.", source=source)
        row["tools"] = [dict(name="lookup", description="Discuss Held_Out-24.")]
        spec = plan(tmp_path, monkeypatch, bank_row(), row, future=True)
        result = isolation.audit(spec, tmp_path / source)
        assert result["hard"] == hard


def test_embedded_and_near(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context = " ".join("extra" + str(i) for i in range(200))
    distract = " ".join("other" + str(i) for i in range(200))
    spec = plan(
        tmp_path,
        monkeypatch,
        bank_row(context=context + " " + ANSWER + " " + context),
        task(distract + " " + ANSWER + " " + distract),
        future=True,
    )
    isolation.audit(spec, tmp_path / "scan")
    assert "embedded" in (tmp_path / "scan/report.json").read_text()
    changed = ANSWER.replace("word15", "different")
    spec = plan(tmp_path, monkeypatch, bank_row(context=changed), task(ANSWER), future=True)
    isolation.audit(spec, tmp_path / "near")
    assert "near" in (tmp_path / "near/report.json").read_text()


def test_manifest_and_review_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    greeting = dict(role="assistant", content="Thank you")
    benchmark = task()
    sequence(benchmark["messages"]).append(greeting)
    bank = bank_row(messages=[dict(role="user", content=PROMPT), greeting])
    spec = plan(tmp_path, monkeypatch, bank, benchmark, future=True)
    review = activate(tmp_path, spec)
    panel = tmp_path / "panel.json"
    isolation.Clearance().require("workloads", sha256_file(panel))
    with pytest.raises(ValueError, match="unregistered"):
        isolation.Clearance().require("workloads", "a" * 64)
    original = panel.read_bytes()
    write_json(panel, dict(schema=1, tasks=[task(source="changed")]))
    with pytest.raises(ValueError, match="pin mismatch"):
        isolation.Clearance()
    updated = write_json(tmp_path / "new.json", read_json(spec) | dict(workloads=[file_ref(panel)]))
    with pytest.raises(ValueError, match="stale"):
        isolation.audit(updated, tmp_path / "again", review, True)
    panel.write_bytes(original)
    review.unlink()
    with pytest.raises(ValueError, match="missing"):
        isolation.Clearance()
    with pytest.raises(ValueError, match="missing"):
        isolation.audit(
            write_json(
                updated, read_json(spec) | dict(streams=[{"path": "missing", "sha256": "a" * 64}])
            ),
            tmp_path / "bad",
        )


def test_quarantined_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = plan(tmp_path, monkeypatch, bank_row(), task(), prior=task())
    activate(tmp_path, spec)
    clearance = isolation.Clearance()
    assert clearance.suite("public")
    with pytest.raises(ValueError, match="quarantined"):
        clearance.suite("dev")


def test_semantic_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = plan(
        tmp_path,
        monkeypatch,
        bank_row(),
        task("Winter mountain passes and northern routes for travel"),
        future=True,
    )
    activate(tmp_path, spec, {"1": "shared terms, manually adjudicated independent test inputs"})
    assert isolation.Clearance().digest


LONG_PROMPT = "Analyze archival botanical specimens from northern alpine valleys in detail"
LONG_SOURCE_KEY = "speed-throughput:throughput_8k:ed568d7ccae95f05b5b2b379079515f8"
LONG_GATE_ID = "gate-dd6d334ef7309c097fae5521"
LONG_GROUP = "1" * 64
LONG_TOKEN_SHA = "2" * 64


def frozen_long_gate(
    *,
    prompt: str = LONG_PROMPT,
    source_key: str = LONG_SOURCE_KEY,
    gate_id: str = LONG_GATE_ID,
    category: str = "high_entropy",
    **updates: object,
) -> Record:
    row: Record = dict(
        id=gate_id,
        group=source_key,
        role="confirmation",
        scenario="long-input",
        category=category,
        messages=[dict(role="user", content=prompt)],
        output_cap=512,
        thinking=False,
        ancestry=dict(
            source="speed-bench-throughput",
            source_key=source_key,
            role_origin="release-gate-v1",
            prior_use="public-benchmark",
        ),
    )
    return row | updates


def long_import(
    gate_row: Record,
    *,
    role: str = "public",
    group: str = LONG_GROUP,
    token_sha256: str = LONG_TOKEN_SHA,
    **updates: object,
) -> Record:
    source_key = string(gate_row["group"])
    size = source_key.split(":")[1].split("_")[-1]
    row: Record = dict(
        id=source_key,
        group=group,
        role=role,
        scenario="long",
        category=f"{size}-{string(gate_row['category'])}",
        messages=list(sequence(gate_row["messages"])),
        tools=[],
        output_cap=gate_row["output_cap"],
        thinking=gate_row["thinking"],
        ancestry=record(gate_row["ancestry"]) | dict(token_sha256=token_sha256),
    )
    return row | updates


def v2_fixture(
    tmp: Path,
    patch: pytest.MonkeyPatch,
    *,
    gate_row: Record | None = None,
    import_row: Record | None = None,
    bank: Record | None = None,
    extra_excluded: list[str] | None = None,
    extra_suite: list[str] | None = None,
    extra_snapshot_docs: list[Record] | None = None,
    extra_workloads_rows: list[Record] | None = None,
    dev_rows: list[Record] | None = None,
    forge_link: bool = True,
    link_overrides: Record | None = None,
) -> tuple[Path, Path, Path, Record, Record]:
    gate = frozen_long_gate() if gate_row is None else gate_row
    imp = long_import(gate) if import_row is None else import_row
    train = bank_row() if bank is None else bank
    excluded = sorted(isolation.identity_keys(gate) | set(extra_excluded or []))
    suite = sorted({"suite-key", *(extra_suite or [])})
    docs: list[Record] = [
        dict(role="policy", row=dict(vocab=["a"], excluded=excluded, suite=suite)),
        dict(role="gate", row=gate),
        *(extra_snapshot_docs or []),
    ]
    snapshot = tmp / "snapshot.jsonl"
    snapshot.write_bytes(b"".join(canonical_json(doc) for doc in docs))
    snap_sha = sha256_file(snapshot)
    patch.setattr(isolation, "CURRENT", tmp / "active.json")
    patch.setattr(isolation, "SNAPSHOT", snap_sha)
    patch.setattr(isolation, "PUBLIC_LONG_RECORDS", canonical_identity([canonical_identity(imp)]))
    stored = tmp / "bank.jsonl"
    stored.write_bytes(canonical_json(train))
    tasks = [imp, *(extra_workloads_rows or [])]
    panel = write_json(tmp / "panel.json", dict(schema=1, tasks=tasks))
    wl_sha = sha256_file(panel)
    if forge_link:
        gate_anc = record(gate.get("ancestry", {}))
        imp_anc = record(imp.get("ancestry", {}))
        gate_tools = sequence(gate.get("tools", []))
        link: Record = dict(
            workload_sha256=wl_sha,
            import_id=string(imp["id"]),
            import_group=string(imp["group"]),
            import_role=string(imp["role"]),
            import_scenario=str(imp.get("scenario", "")),
            import_token_sha256=string(imp_anc["token_sha256"]),
            import_record_sha256=canonical_identity(imp),
            gate_workload="long-input",
            gate_workload_sha256=isolation.GATE_ARCHIVE["long-input"],
            gate_id=string(gate["id"]),
            gate_group=string(gate["group"]),
            gate_role=string(gate["role"]),
            gate_scenario=string(gate["scenario"]),
            gate_source=string(gate_anc["source"]),
            gate_source_key=string(gate_anc["source_key"]),
            gate_role_origin=string(gate_anc["role_origin"]),
            gate_prior_use=string(gate_anc["prior_use"]),
            gate_record_sha256=canonical_identity(gate),
            content_sha256=canonical_identity([gate["messages"], gate_tools]),
        )
    else:
        link = isolation.gate_link_entry(wl_sha, imp, gate, "long-input")
    if link_overrides:
        link = link | link_overrides
    links_path = write_json(
        tmp / "gate-links.json",
        dict(schema=isolation.GATE_LINKS_SCHEMA, snapshot=snap_sha, links=[link]),
    )
    dev_files: list[Record] = []
    if dev_rows:
        dev_path = tmp / "dev.jsonl"
        dev_path.write_bytes(b"".join(canonical_json(r) for r in dev_rows))
        dev_files.append(file_ref(dev_path))
    spec = write_json(
        tmp / "spec-v2.json",
        dict(
            schema=isolation.POLICY_V2,
            snapshot=file_ref(snapshot),
            gate_links=file_ref(links_path),
            banks=[file_ref(stored)],
            workloads=[file_ref(panel)],
            dev=dev_files,
            streams=[],
        ),
    )
    return spec, links_path, panel, gate, imp


def test_v1_preserved_rejects_frozen_gate_import_and_gate_links_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_v2, links_path, panel, _, _ = v2_fixture(tmp_path, monkeypatch, forge_link=False)
    raw_v2 = read_json(spec_v2)
    spec_v1 = write_json(
        tmp_path / "spec-v1.json",
        {k: v for k, v in raw_v2.items() if k != "gate_links"} | dict(schema=isolation.POLICY),
    )
    result = isolation.audit(spec_v1, tmp_path / "v1-scan")
    assert result["status"] == "quarantined"
    assert result["hard"] == 1
    assert "linked_gate_tasks" not in result
    report = read_json(tmp_path / "v1-scan/report.json")
    assert report["schema"] == isolation.POLICY
    assert "gate_links" not in report
    assert report["findings"] == [
        dict(train="reserved/0", benchmark="import-public", rows=[1], reasons=["identity"])
    ]
    bad_v1 = write_json(tmp_path / "bad-v1.json", raw_v2 | dict(schema=isolation.POLICY))
    with pytest.raises(ValueError, match="invalid isolation specification"):
        isolation.audit(bad_v1, tmp_path / "bad-v1-out")
    assert links_path.is_file() and panel.is_file()


def test_v2_frozen_gate_link_positive_review_clearance_and_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, links_path, panel, gate, imp = v2_fixture(tmp_path, monkeypatch, forge_link=False)
    assert main(["audit-isolation", str(spec), str(tmp_path / "q")]) == 2
    report_path = tmp_path / "q/report.json"
    report = read_json(report_path)
    assert LONG_PROMPT not in report_path.read_text()
    assert report["schema"] == isolation.POLICY_V2
    assert report["hard_groups"] == []
    assert report["findings"] == []
    assert report["linked_gate_tasks"] == 1
    assert report["gate_links_sha256"] == sha256_file(links_path)
    [entry] = [record(item) for item in sequence(report["gate_links"])]
    assert entry["benchmark"] == "import-public"
    assert entry["row"] == 1 and entry["gate_row"] == 1
    assert entry["gate_id"] == gate["id"] and entry["import_id"] == imp["id"]
    assert entry["gate_record_sha256"] == canonical_identity(gate)
    assert entry["import_record_sha256"] == canonical_identity(imp)
    assert entry["residual_identity_hit"] is False
    # Review must explicitly attest gate_links_sha256 and gate_links_review
    missing_gate_review = write_json(
        tmp_path / "review-missing.json",
        dict(
            reviewer="auditor",
            report_sha256=sha256_file(report_path),
            semantic_review="clear",
            false_positives={},
        ),
    )
    with pytest.raises(ValueError, match="gate links review"):
        isolation.audit(spec, tmp_path / "rev-miss", missing_gate_review, True)
    wrong_gate_hash = write_json(
        tmp_path / "review-wrong.json",
        dict(
            reviewer="auditor",
            report_sha256=sha256_file(report_path),
            semantic_review="clear",
            gate_links_review="clear",
            gate_links_sha256="f" * 64,
            false_positives={},
        ),
    )
    with pytest.raises(ValueError, match="gate links review"):
        isolation.audit(spec, tmp_path / "rev-wrong", wrong_gate_hash, True)
    review = write_json(
        tmp_path / "review.json",
        dict(
            reviewer="auditor",
            report_sha256=sha256_file(report_path),
            semantic_review="clear",
            gate_links_review="clear",
            gate_links_sha256=sha256_file(links_path),
            false_positives={},
        ),
    )
    active = isolation.audit(spec, tmp_path / "active", review, True)
    assert active["status"] == "active" and active["linked_gate_tasks"] == 1
    clearance = isolation.Clearance()
    clearance.require("workloads", sha256_file(panel))
    assert clearance.suite("public") == clearance.digest
    assert isolation.ReviewReceipt(clearance.binding).digest == clearance.digest
    # Downgrading active v2 back to v1 (dropping active gate_links) fails closed
    raw_v2 = read_json(spec)
    # Tampering with gate-links.json after activation invalidates Clearance()
    original_links = links_path.read_bytes()
    links_path.write_bytes(original_links + b" ")
    with pytest.raises(ValueError, match="pin mismatch"):
        isolation.Clearance()
    links_path.write_bytes(original_links)
    assert isolation.Clearance().digest
    # Multi-workload progression (e.g. pending + assembled) linking same frozen gate task succeeds
    panel2 = write_json(tmp_path / "panel2.json", dict(schema=1, tasks=[imp, task()]))
    link1 = isolation.gate_link_entry(sha256_file(panel), imp, gate, "long-input")
    link2 = isolation.gate_link_entry(sha256_file(panel2), imp, gate, "long-input")
    links2 = write_json(
        tmp_path / "gate-links-2.json",
        dict(schema=isolation.GATE_LINKS_SCHEMA, snapshot=isolation.SNAPSHOT, links=[link1, link2]),
    )
    spec2 = write_json(
        tmp_path / "spec-v2-2.json",
        raw_v2 | dict(gate_links=file_ref(links2), workloads=[file_ref(panel), file_ref(panel2)]),
    )
    q2 = isolation.audit(spec2, tmp_path / "q2")
    assert q2["hard"] == 0 and q2["linked_gate_tasks"] == 2
    rev2 = write_json(
        tmp_path / "review2.json",
        dict(
            reviewer="auditor",
            report_sha256=q2["report"],
            semantic_review="clear",
            gate_links_review="clear",
            gate_links_sha256=sha256_file(links2),
            false_positives={},
        ),
    )
    assert isolation.audit(spec2, tmp_path / "active2", rev2, True)["status"] == "active"
    # Dropping a previously activated gate link on re-activation fails closed
    spec_drop = write_json(
        tmp_path / "spec-drop.json",
        raw_v2 | dict(workloads=[file_ref(panel), file_ref(panel2)]),
    )
    q_drop = isolation.audit(spec_drop, tmp_path / "q-drop")
    assert q_drop["hard"] == 1
    clean_v1 = write_json(
        tmp_path / "clean-v1.json",
        dict(
            schema=isolation.POLICY,
            snapshot=raw_v2["snapshot"],
            banks=raw_v2["banks"],
            workloads=[file_ref(panel), file_ref(panel2)],
            dev=[],
            streams=[],
        ),
    )
    assert isolation.audit(clean_v1, tmp_path / "clean-v1-q")["hard"] == 2
    # Even if an active v2 receipt is followed by a clean v1 spec with all prior files, dropping gate_links fails closed
    current_v2 = read_json(tmp_path / "active.json")
    clean_panel = write_json(tmp_path / "clean-only.json", dict(schema=1, tasks=[task()]))
    write_json(
        tmp_path / "active.json",
        current_v2
        | dict(
            inventory=dict(
                banks=[string(record(sequence(raw_v2["banks"])[0])["sha256"])],
                dev=[],
                workloads=[sha256_file(clean_panel)],
                streams=[],
            )
        ),
    )
    downgrade_v1 = write_json(
        tmp_path / "downgrade-v1.json",
        dict(
            schema=isolation.POLICY,
            snapshot=raw_v2["snapshot"],
            banks=raw_v2["banks"],
            workloads=[file_ref(clean_panel)],
            dev=[],
            streams=[],
        ),
    )
    dq = isolation.audit(downgrade_v1, tmp_path / "dq")
    drev = write_json(
        tmp_path / "drev.json",
        dict(
            reviewer="auditor",
            report_sha256=dq["report"],
            semantic_review="clear",
            false_positives={},
        ),
    )
    with pytest.raises(ValueError, match="cannot drop an active gate link"):
        isolation.audit(downgrade_v1, tmp_path / "dact", drev, True)


def test_v2_does_not_weaken_train_calibration_dev_or_historical_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = frozen_long_gate()
    imp = long_import(gate)
    # 1. TRAIN fit bank carrying frozen gate prompt/ID still collides hard
    fit_dir = tmp_path / "fit"
    fit_dir.mkdir()
    fit_train = bank_row(id=LONG_SOURCE_KEY, messages=[dict(role="user", content=LONG_PROMPT)])
    spec, _, _, _, _ = v2_fixture(
        fit_dir, monkeypatch, gate_row=gate, import_row=imp, bank=fit_train, forge_link=False
    )
    res = isolation.audit(spec, fit_dir / "scan")
    assert integer(res["hard"]) >= 1
    assert any(
        record(f)["train"] == "fit/1" and "identity" in sequence(record(f)["reasons"])
        for f in sequence(read_json(fit_dir / "scan/report.json")["findings"])
    )
    # 2. Calibration bank carrying frozen gate prompt/ID still collides hard
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    cal_row = screen_row(
        dict(
            id=LONG_SOURCE_KEY,
            role="train",
            group="cal-group",
            aliases=[],
            source="source",
            source_key="cal-key",
            ancestry="verified",
            category="writing",
            token_sha256="d" * 64,
            messages=[dict(role="user", content=LONG_PROMPT)],
        ),
        isolation.TARGET,
        "b" * 64,
        "calibration",
    )
    spec, _, _, _, _ = v2_fixture(
        cal_dir, monkeypatch, gate_row=gate, import_row=imp, bank=cal_row, forge_link=False
    )
    res = isolation.audit(spec, cal_dir / "scan")
    assert integer(res["hard"]) >= 1
    assert any(
        record(f)["train"] == "calibration/1" and "identity" in sequence(record(f)["reasons"])
        for f in sequence(read_json(cal_dir / "scan/report.json")["findings"])
    )
    # 3. DEV bank carrying frozen gate task still triggers reserved/0 hard identity finding
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    dev_row: Record = dict(
        id=LONG_SOURCE_KEY,
        role="dev",
        group="dev-group",
        source="speed-bench-throughput",
        source_key=LONG_SOURCE_KEY,
        token_sha256="e" * 64,
        messages=[dict(role="user", content=LONG_PROMPT)],
    )
    spec, _, _, _, _ = v2_fixture(
        dev_dir, monkeypatch, gate_row=gate, import_row=imp, dev_rows=[dev_row], forge_link=False
    )
    res = isolation.audit(spec, dev_dir / "scan")
    assert res["hard"] == 1
    assert read_json(dev_dir / "scan/report.json")["findings"] == [
        dict(train="reserved/0", benchmark="import-dev", rows=[1], reasons=["identity"])
    ]
    # 4. Historical prior-bank identity collision against linked long task still triggers hard finding
    hist_dir = tmp_path / "hist"
    hist_dir.mkdir()
    prior_hit: Record = dict(
        id=LONG_SOURCE_KEY,
        role="train",
        group="prior-group",
        messages=[dict(role="user", content=LONG_PROMPT)],
    )
    spec, _, _, _, _ = v2_fixture(
        hist_dir,
        monkeypatch,
        gate_row=gate,
        import_row=imp,
        extra_snapshot_docs=[dict(role="prior-bank", row=prior_hit)],
        forge_link=False,
    )
    res = isolation.audit(spec, hist_dir / "scan")
    assert integer(res["hard"]) >= 1
    findings = [record(f) for f in sequence(read_json(hist_dir / "scan/report.json")["findings"])]
    assert any(
        f["train"] == "prior-bank/1"
        and f["benchmark"] == "import-public"
        and "identity" in sequence(f["reasons"])
        for f in findings
    )
    # 5. Incidental lexical overlap with prior-bank is still flagged for independent review
    lex_dir = tmp_path / "lex"
    lex_dir.mkdir()
    prefix = " ".join("alpha" + str(i) for i in range(60))
    suffix = " ".join("beta" + str(i) for i in range(60))
    long_gate_lex = frozen_long_gate(prompt=prefix + " " + ANSWER + " " + suffix)
    long_imp_lex = long_import(long_gate_lex)
    prior_lex: Record = dict(
        id="prior-unrelated",
        role="train",
        group="prior-lex",
        messages=[
            dict(
                role="user",
                content=" ".join("gamma" + str(i) for i in range(60))
                + " "
                + ANSWER
                + " "
                + " ".join("delta" + str(i) for i in range(60)),
            )
        ],
    )
    spec, _, _, _, _ = v2_fixture(
        lex_dir,
        monkeypatch,
        gate_row=long_gate_lex,
        import_row=long_imp_lex,
        extra_snapshot_docs=[dict(role="prior-bank", row=prior_lex)],
        forge_link=False,
    )
    res = isolation.audit(spec, lex_dir / "scan")
    assert res["hard"] == 0
    lex_findings = [
        record(f) for f in sequence(read_json(lex_dir / "scan/report.json")["findings"])
    ]
    assert any(
        f["train"] == "prior-bank/1"
        and f["benchmark"] == "import-public"
        and "embedded" in sequence(f["reasons"])
        for f in lex_findings
    )
    # 6. Snapshot review bank rows are still checked against linked long imports
    rev_dir = tmp_path / "rev-snap"
    rev_dir.mkdir()
    review_hit: Record = dict(
        id="review-unrelated",
        role="train",
        group="review-lex",
        messages=[
            dict(
                role="user",
                content=" ".join("eps" + str(i) for i in range(60))
                + " "
                + ANSWER
                + " "
                + " ".join("zeta" + str(i) for i in range(60)),
            )
        ],
    )
    spec, _, _, _, _ = v2_fixture(
        rev_dir,
        monkeypatch,
        gate_row=long_gate_lex,
        import_row=long_imp_lex,
        extra_snapshot_docs=[dict(role="review", row=review_hit)],
        forge_link=False,
    )
    res = isolation.audit(spec, rev_dir / "scan")
    assert res["hard"] == 0
    rev_findings = [
        record(f) for f in sequence(read_json(rev_dir / "scan/report.json")["findings"])
    ]
    assert any(
        f["train"] == "review/1"
        and f["benchmark"] == "import-public"
        and "embedded" in sequence(f["reasons"])
        for f in rev_findings
    )


@pytest.mark.parametrize(
    ("mutate", "expected_error"),
    [
        ("messages", "messages mismatch"),
        ("tools", "tools mismatch"),
        ("thinking", "policy mismatch"),
        ("output_cap", "policy mismatch"),
        ("ancestry_source", "ancestry mismatch"),
        ("ancestry_origin", "ancestry mismatch"),
        ("ancestry_prior_use", "ancestry mismatch"),
        ("ancestry_extra", "ancestry mismatch"),
        ("extra_top_field", "unexpected field"),
        ("role_dev", "evaluation-only role"),
        ("role_reference", "evaluation-only role"),
        ("rebuilt_group", "unrecognized public long-input panel"),
        ("rebuilt_token", "unrecognized public long-input panel"),
        ("scenario_general", "long scenario"),
        ("category_mismatch", "category mismatch"),
        ("import_id_mismatch", "identity mismatch"),
        ("wrong_gate_workload", "unregistered frozen gate workload"),
        ("wrong_gate_workload_sha", "unregistered frozen gate workload"),
        ("non_long_gate", "eligible long-input"),
        ("arbitrary_gate_hash", "unknown frozen gate record"),
        ("non_gate_snapshot_role", "unknown frozen gate record"),
        ("wrong_snapshot_pin", "invalid frozen gate links manifest"),
        ("missing_link_field", "invalid frozen gate link fields"),
        ("extra_link_field", "invalid frozen gate link fields"),
        ("empty_links", "empty frozen gate links manifest"),
        ("unregistered_workload", "unregistered workload"),
        ("unused_link", "unused frozen gate link"),
        ("duplicate_link", "duplicate frozen gate link"),
        ("duplicate_import_row", "duplicate gate-linked import row"),
        ("tampered_proof", "proof mismatch"),
    ],
)
def test_v2_negative_mutations_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutate: str, expected_error: str
) -> None:
    gate = frozen_long_gate()
    imp = long_import(gate)
    link_overrides: Record = {}
    extra_docs: list[Record] = []
    extra_rows: list[Record] = []
    if mutate == "messages":
        imp = imp | dict(messages=[dict(role="user", content=LONG_PROMPT + " mutated")])
    elif mutate == "tools":
        imp = imp | dict(tools=[dict(type="function", function=dict(name="f"))])
    elif mutate == "thinking":
        imp = imp | dict(thinking=True)
    elif mutate == "output_cap":
        imp = imp | dict(output_cap=1024)
    elif mutate == "ancestry_source":
        imp = imp | dict(ancestry=record(imp["ancestry"]) | dict(source="other-source"))
    elif mutate == "ancestry_origin":
        imp = imp | dict(ancestry=record(imp["ancestry"]) | dict(role_origin="other-origin"))
    elif mutate == "ancestry_prior_use":
        imp = imp | dict(ancestry=record(imp["ancestry"]) | dict(prior_use="train"))
    elif mutate == "ancestry_extra":
        imp = imp | dict(ancestry=record(imp["ancestry"]) | dict(parent_id="smuggled"))
    elif mutate == "extra_top_field":
        imp = imp | dict(aliases=["smuggled-alias"])
    elif mutate in {"role_dev", "role_reference"}:
        imp = imp | dict(role=mutate.removeprefix("role_"))
    elif mutate == "rebuilt_group":
        imp = long_import(gate, group="7" * 64)
    elif mutate == "rebuilt_token":
        imp = long_import(gate, token_sha256="7" * 64)
    elif mutate == "scenario_general":
        imp = imp | dict(scenario="general")
    elif mutate == "category_mismatch":
        imp = imp | dict(category="16k-high_entropy")
    elif mutate == "import_id_mismatch":
        imp = imp | dict(id="different-id")
    elif mutate == "wrong_gate_workload":
        link_overrides = dict(gate_workload="general-0")
    elif mutate == "wrong_gate_workload_sha":
        link_overrides = dict(gate_workload_sha256="9" * 64)
    elif mutate == "non_long_gate":
        gate = frozen_long_gate(scenario="general")
        imp = long_import(gate)
    elif mutate == "arbitrary_gate_hash":
        link_overrides = dict(gate_record_sha256="8" * 64)
    elif mutate == "non_gate_snapshot_role":
        other = frozen_long_gate(
            gate_id="gate-aaaaaaaaaaaaaaaaaaaaaaaa",
            source_key="speed-throughput:throughput_8k:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            prompt="Another protected text that is not a gate snapshot row",
        )
        extra_docs.append(dict(role="protected", row=other))
        link_overrides = dict(gate_record_sha256=canonical_identity(other))
    elif mutate == "duplicate_import_row":
        extra_rows.append(imp)
    elif mutate == "tampered_proof":
        link_overrides = dict(content_sha256="7" * 64)

    spec, links_path, _, _, _ = v2_fixture(
        tmp_path,
        monkeypatch,
        gate_row=gate,
        import_row=imp,
        extra_snapshot_docs=extra_docs,
        extra_workloads_rows=extra_rows,
        forge_link=True,
        link_overrides=link_overrides,
    )
    if mutate in {"rebuilt_group", "rebuilt_token"}:
        original = canonical_identity([canonical_identity(long_import(gate))])
        monkeypatch.setattr(isolation, "PUBLIC_LONG_RECORDS", original)
    if mutate in {
        "wrong_snapshot_pin",
        "missing_link_field",
        "extra_link_field",
        "empty_links",
        "unregistered_workload",
        "unused_link",
        "duplicate_link",
    }:
        manifest = read_json(links_path)
        links = [record(item) for item in sequence(manifest["links"])]
        if mutate == "wrong_snapshot_pin":
            manifest["snapshot"] = "0" * 64
        elif mutate == "missing_link_field":
            links[0].pop("content_sha256")
            manifest["links"] = links
        elif mutate == "extra_link_field":
            links[0]["bypass"] = True
            manifest["links"] = links
        elif mutate == "empty_links":
            manifest["links"] = []
        elif mutate == "unregistered_workload":
            links[0]["workload_sha256"] = "5" * 64
            manifest["links"] = links
        elif mutate == "unused_link":
            extra_gate = frozen_long_gate(
                gate_id="gate-bbbbbbbbbbbbbbbbbbbbbbbb",
                source_key="speed-throughput:throughput_16k:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                prompt="Second frozen gate task that never appears in the imported panel",
            )
            snap = tmp_path / "snapshot.jsonl"
            snap.write_bytes(snap.read_bytes() + canonical_json(dict(role="gate", row=extra_gate)))
            monkeypatch.setattr(isolation, "SNAPSHOT", sha256_file(snap))
            manifest["snapshot"] = isolation.SNAPSHOT
            unused_imp = long_import(extra_gate, group="3" * 64, token_sha256="4" * 64)
            links.append(
                isolation.gate_link_entry(
                    string(links[0]["workload_sha256"]), unused_imp, extra_gate, "long-input"
                )
            )
            manifest["links"] = links
            write_json(spec, read_json(spec) | dict(snapshot=file_ref(snap)))
        elif mutate == "duplicate_link":
            links.append(dict(links[0]))
            manifest["links"] = links
        write_json(links_path, manifest)
        write_json(spec, read_json(spec) | dict(gate_links=file_ref(links_path)))

    with pytest.raises(ValueError, match=expected_error):
        isolation.audit(spec, tmp_path / "scan")


@pytest.mark.parametrize(
    "case",
    [
        "excluded_token_sha",
        "excluded_group",
        "suite_exclusion",
        "suite_snapshot",
        "heldout24",
        "Held_Out-24",
        "gate_repository",
        "shared_origin",
    ],
)
def test_v2_residual_contamination_and_reserved_bypass_stay_hard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    gate = frozen_long_gate()
    imp = long_import(gate)
    extra_excluded: list[str] = []
    extra_suite: list[str] = []
    extra_docs: list[Record] = []
    if case == "excluded_token_sha":
        extra_excluded.append(LONG_TOKEN_SHA)
    elif case == "excluded_group":
        extra_excluded.append(LONG_GROUP)
    elif case == "suite_exclusion":
        extra_suite.append(LONG_SOURCE_KEY)
    elif case == "suite_snapshot":
        extra_docs.append(
            dict(
                role="suite-public",
                row=dict(
                    id="existing-suite-long",
                    group="existing-suite-group",
                    messages=list(sequence(gate["messages"])),
                    tools=[],
                ),
            )
        )
    elif case == "gate_repository":
        gate.update(repository="Held_Out-24", source_sha256="e" * 64)
    elif case == "shared_origin":
        record(gate["ancestry"])["repository"] = "Held_Out-24"
        imp = long_import(gate)
    elif case in {"heldout24", "Held_Out-24"}:
        imp = long_import(gate, group=f"{case}-alias")
    spec, links_path, _, _, _ = v2_fixture(
        tmp_path,
        monkeypatch,
        gate_row=gate,
        import_row=imp,
        extra_excluded=extra_excluded,
        extra_suite=extra_suite,
        extra_snapshot_docs=extra_docs,
        forge_link=False,
    )
    res = isolation.audit(spec, tmp_path / "scan")
    assert res["hard"] == 1
    report = read_json(tmp_path / "scan/report.json")
    assert report["findings"] == [
        dict(train="reserved/0", benchmark="import-public", rows=[1], reasons=["identity"])
    ]
    [entry] = [record(item) for item in sequence(report["gate_links"])]
    assert entry["residual_identity_hit"] is True
    bad_review = write_json(
        tmp_path / "review.json",
        dict(
            reviewer="auditor",
            report_sha256=res["report"],
            semantic_review="clear",
            gate_links_review="clear",
            gate_links_sha256=sha256_file(links_path),
            false_positives={"1": "cannot waive hard identity"},
        ),
    )
    with pytest.raises(ValueError, match="hard identity collision"):
        isolation.audit(spec, tmp_path / "waive", bad_review, True)


@pytest.mark.parametrize("protected", [False, True])
def test_isolation13_gate_links_builder_seam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protected: bool
) -> None:
    gate = frozen_long_gate()
    if protected:
        gate.update(prior_use="archive/Held_Out-24")
    imp = long_import(gate)
    other_task = task()
    long_path = tmp_path / "update-gate/frozen/workloads/long-input.json"
    write_json(long_path, dict(schema=1, tasks=[gate]))
    long_sha = sha256_file(long_path)
    monkeypatch.setattr(isolation, "GATE_ARCHIVE", {"long-input": long_sha})
    monkeypatch.setattr(isolation13, "GATE_ARCHIVE", {"long-input": long_sha})
    monkeypatch.setattr(isolation13, "ARCHIVE", isolation13.ARCHIVE | {"long-input": long_sha})
    suite_dir = tmp_path / "suite13"
    write_json(suite_dir / "exclusions.json", dict(schema="bank-protection-v1", identities=["s"]))
    monkeypatch.setattr(isolation13, "roster", lambda _: [dict(content="0" * 64)])
    panel = write_json(tmp_path / "workloads.json", dict(schema=1, tasks=[other_task, imp]))
    out = tmp_path / "links.json"
    if protected:
        with pytest.raises(ValueError, match="overlaps existing suite"):
            isolation13.gate_links(tmp_path, [panel], out)
        assert not out.exists()
        return
    built = isolation13.gate_links(tmp_path, [panel], out)
    assert built["schema"] == isolation.GATE_LINKS_SCHEMA
    assert built["count"] == 1
    assert (out.stat().st_mode & 0o777) == 0o600
    # Refuses suite overlap
    write_json(
        suite_dir / "exclusions.json",
        dict(schema="bank-protection-v1", identities=[LONG_SOURCE_KEY]),
    )
    with pytest.raises(ValueError, match="overlaps existing suite"):
        isolation13.gate_links(tmp_path, [panel], tmp_path / "links-overlap.json")
    write_json(suite_dir / "exclusions.json", dict(schema="bank-protection-v1", identities=["s"]))
    # Refuses tampered frozen gate long-input file
    write_json(long_path, dict(schema=1, tasks=[frozen_long_gate(prompt="tampered")]))
    with pytest.raises(ValueError, match="archived gate long-input changed"):
        isolation13.gate_links(tmp_path, [panel], tmp_path / "links-tampered.json")
    assert suite13_roster.ROSTER_HASH


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "prompt",
        "template",
        "alias",
        "tokens",
        "role",
        "suite",
        "suite-content",
        "frozen-suite-content",
        "frozen-provenance",
        "train",
        "missing-bank",
        "missing-protection",
    ],
)
def test_v2_rebound_dev_requires_frozen_prompt_and_bound_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    frozen: Record = dict(
        id="dev-issue",
        group="issue-7",
        split="project-7",
        role="dev",
        source="issues",
        source_key="issue-key",
        category="agentic",
        subtype="fix",
        token_sha256="c" * 64,
        template_sha256="d" * 64,
        aliases=["issue-alias"],
        messages=[dict(role="user", content=QUESTION)],
        tools=[],
        thinking=False,
        output_cap=768,
    )
    if change == "frozen-provenance":
        frozen["prior_use"] = "Held_Out-24"
    identities = sorted(source_names(frozen) | {"heldout24", "c" * 64})
    ledger = write_json(
        tmp_path / "protection.json",
        dict(
            schema="bank-protection-v1",
            identities=identities if change != "missing-protection" else ["heldout24"],
        ),
    )
    dev = frozen | dict(template_sha256=isolation.DEV_TEMPLATE, protection=file_ref(ledger))
    if change == "template":
        dev["template_sha256"] = "e" * 64
    if change == "tokens":
        dev["token_sha256"] = "f" * 64
    ancestor: Record = {
        k: dev[k]
        for k in ("source", "source_key", "aliases", "subtype", "token_sha256", "template_sha256")
    }
    ancestor["bank_row"] = canonical_identity(dev)
    task_row: Record = {
        k: dev[k] for k in ("id", "category", "messages", "tools", "thinking", "role")
    }
    task_row.update(group=dev["split"], scenario="agentic", output_cap=128, ancestry=ancestor)
    if change == "prompt":
        task_row["messages"] = [dict(role="user", content="Different issue")]
    if change == "alias":
        ancestor["aliases"] = ["unrelated"]
    if change == "role":
        task_row["role"] = "public"
    docs: list[Record] = [dict(role="dev", row=frozen)]
    if change in {"suite-content", "frozen-suite-content"}:
        docs.append(dict(role="suite-dev", row=dict(messages=dev["messages"], tools=[])))
    if change == "frozen-suite-content":
        dev = frozen
    spec, links, panel, _, _ = v2_fixture(
        tmp_path,
        monkeypatch,
        extra_snapshot_docs=docs,
        extra_excluded=["dev-issue"],
        extra_suite=["issue-key"] if change == "suite" else [],
        extra_workloads_rows=[] if change == "frozen-suite-content" else [task_row],
        dev_rows=[] if change == "missing-bank" else [dev],
        bank=bank_row(group="project-7") if change == "train" else None,
    )
    if change == "missing-protection":
        with pytest.raises(ValueError, match="incomplete rebound DEV protection"):
            isolation.audit(spec, tmp_path / "audit")
        return
    result = isolation.audit(spec, tmp_path / "audit")
    if change != "none":
        assert integer(result["hard"]) > 0
        return
    assert result["hard"] == 0
    report = tmp_path / "audit/report.json"
    assert read_json(report)["frozen_dev_links"] == {
        f"import-dev/{i}": canonical_identity(frozen) for i in (1, 2)
    }
    review = write_json(
        tmp_path / "review.json",
        dict(
            reviewer="tester",
            report_sha256=sha256_file(report),
            semantic_review="clear",
            gate_links_review="clear",
            gate_links_sha256=sha256_file(links),
            false_positives={},
        ),
    )
    isolation.audit(spec, tmp_path / "active", review, True)
    isolation.Clearance().require("workloads", sha256_file(panel))
    ledger.write_bytes(ledger.read_bytes() + b" ")
    with pytest.raises(ValueError, match="pin mismatch"):
        isolation.Clearance()


@pytest.mark.parametrize("cap", [128, 512, 1024, 1536])
def test_v2_rebound_dev_binds_extended_output_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cap: int
) -> None:
    frozen: Record = dict(
        id="dev-long-cap",
        group="cap-group",
        split="cap-split",
        role="dev",
        source="issues",
        source_key="cap-key",
        category="reasoning",
        subtype="thinking",
        token_sha256="c" * 64,
        template_sha256="d" * 64,
        aliases=["cap-alias"],
        messages=[dict(role="user", content=QUESTION)],
        tools=[],
        thinking=True,
        output_cap=768,
    )
    identities = sorted(source_names(frozen) | {"heldout24", "c" * 64})
    ledger = write_json(
        tmp_path / "protection.json",
        dict(schema="bank-protection-v1", identities=identities),
    )
    dev = frozen | dict(template_sha256=isolation.DEV_TEMPLATE, protection=file_ref(ledger))
    ancestor: Record = {
        k: dev[k]
        for k in ("source", "source_key", "aliases", "subtype", "token_sha256", "template_sha256")
    }
    ancestor["bank_row"] = canonical_identity(dev)
    task_row: Record = {
        k: dev[k] for k in ("id", "category", "messages", "tools", "thinking", "role")
    }
    task_row.update(group=dev["split"], scenario="general", output_cap=cap, ancestry=ancestor)
    spec, _, _, _, _ = v2_fixture(
        tmp_path,
        monkeypatch,
        extra_snapshot_docs=[dict(role="dev", row=frozen)],
        extra_excluded=["dev-long-cap"],
        extra_workloads_rows=[task_row],
        dev_rows=[dev],
    )
    result = isolation.audit(spec, tmp_path / f"audit-{cap}")
    assert result["hard"] == 0


def test_review_receipt_requires_clear_review_and_nonempty_reviewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = plan(tmp_path, monkeypatch, bank_row(), task(), future=True)
    review = activate(tmp_path, spec)
    assert isolation.Clearance().digest

    # Tamper semantic_review != "clear" (and re-pin receipt/current) must still fail Clearance
    raw_review = read_json(review)
    for bad_review in (
        raw_review | {"semantic_review": "pending"},
        raw_review | {"reviewer": "   "},
    ):
        bad_path = write_json(tmp_path / "bad-review.json", bad_review)
        receipt_path = tmp_path / "second" / "receipt.json"
        rec = read_json(receipt_path) | {"review": file_ref(bad_path, receipt_path.parent)}
        bad_receipt = write_json(tmp_path / "second" / "bad-receipt.json", rec)
        cur = read_json(tmp_path / "active.json") | {"receipt": file_ref(bad_receipt, tmp_path)}
        write_json(tmp_path / "active.json", cur)
        with pytest.raises(ValueError, match="stale isolation receipt"):
            isolation.Clearance()


def test_portable_worker_clearance_and_tamper_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bank = bank_row()
    spec = plan(tmp_path, monkeypatch, bank, task(), future=True)
    activate(tmp_path, spec)

    stored_bank = tmp_path / "bank.jsonl"
    bundle_path = tmp_path / "worker-write.json"
    bundle = isolation.derive_worker_clearance(
        tmp_path / "active.json",
        bundle_path,
        phase="write",
        target=isolation.TARGET,
        purpose="fit",
        banks=[stored_bank],
    )
    bundle_sha = sha256_file(bundle_path)
    # Portable bundle contains ZERO private eval workloads, DEV banks, snapshot, or prompt text
    text = bundle_path.read_text(encoding="utf-8")
    assert PROMPT not in text and QUESTION not in text
    assert "workloads" not in bundle and "dev" not in bundle and "snapshot" not in bundle
    assert bundle["banks"] == [sha256_file(stored_bank)]

    # D02-03: derive_worker_clearance rejects inactive receipts and missing CURRENT
    inactive_receipt = tmp_path / "second" / "receipt.json"
    bank2 = bank_row(id="example-2", group="family-2", token_sha256="d" * 64)
    stored_bank2 = tmp_path / "bank2.jsonl"
    stored_bank2.write_bytes(canonical_json(bank2))
    spec2 = write_json(
        tmp_path / "spec2.json",
        read_json(spec) | {"banks": [*sequence(read_json(spec)["banks"]), file_ref(stored_bank2)]},
    )
    rep2_dir = tmp_path / "scan2"
    res2 = isolation.audit(spec2, rep2_dir)
    rev2 = write_json(
        tmp_path / "review2.json",
        {
            "reviewer": "test",
            "report_sha256": res2["report"],
            "semantic_review": "clear",
            "false_positives": {},
        },
    )
    isolation.audit(spec2, tmp_path / "act2", rev2, True)
    with pytest.raises(ValueError, match="currently active"):
        isolation.derive_worker_clearance(
            inactive_receipt,
            tmp_path / "inactive-bundle.json",
            phase="write",
            target=isolation.TARGET,
            purpose="fit",
            banks=[stored_bank],
        )

    # Portable clearance authorizes registered bank without local CURRENT/snapshot
    monkeypatch.setattr(isolation, "CURRENT", tmp_path / "nonexistent-current.json")
    with pytest.raises(ValueError, match="missing active"):
        isolation.derive_worker_clearance(
            inactive_receipt,
            tmp_path / "no-current.json",
            phase="write",
            target=isolation.TARGET,
            purpose="fit",
            banks=[stored_bank],
        )

    # D02-03: Clearance requires expected_sha256, exact sha256 match, phase, and purpose
    with pytest.raises(ValueError, match="requires expected_sha256"):
        isolation.Clearance(bundle=bundle_path, phase="write")
    with pytest.raises(ValueError, match="requires phase"):
        isolation.Clearance(bundle=bundle_path, expected_sha256=bundle_sha)
    with pytest.raises(ValueError, match="phase mismatch"):
        isolation.Clearance(bundle=bundle_path, expected_sha256=bundle_sha, phase="replay")
    with pytest.raises(ValueError, match="purpose mismatch"):
        isolation.Clearance(
            bundle=bundle_path,
            expected_sha256=bundle_sha,
            phase="write",
            purpose="calibration",
        )

    portable = isolation.Clearance(
        bundle=bundle_path, expected_sha256=bundle_sha, phase="write", purpose="fit"
    )
    portable.require("banks", sha256_file(stored_bank))
    portable.check_screen("fit", "b" * 64)
    with pytest.raises(ValueError, match="purpose mismatch"):
        portable.check_screen("calibration", "b" * 64)
    with pytest.raises(ValueError, match="protection digest mismatch"):
        portable.check_screen("fit", "f" * 64)

    # Refuses unauthorized bank, streams, dev, workloads, and evaluation
    with pytest.raises(ValueError, match="unregistered"):
        portable.require("banks", "0" * 64)
    with pytest.raises(ValueError, match="cannot authorize"):
        portable.require("streams", "0" * 64)
    with pytest.raises(ValueError, match="cannot authorize"):
        portable.require("workloads", "0" * 64)
    with pytest.raises(ValueError, match="cannot authorize evaluation"):
        portable.suite("public")
    with pytest.raises(ValueError, match="unaudited"):
        portable.stream(canonical_identity(bank["screen"]), [1, 2, 3])

    # Any tampering OR fabricated bundle with recomputed internal bundle_sha256 fails expected_sha256
    tampered_body = {k: v for k, v in bundle.items() if k != "bundle_sha256"} | {
        "banks": ["f" * 64]
    }
    fabricated = write_json(
        tmp_path / "fabricated-worker.json",
        tampered_body | {"bundle_sha256": canonical_identity(tampered_body)},
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        isolation.Clearance(bundle=fabricated, expected_sha256=bundle_sha, phase="write")
    tampered = write_json(
        tmp_path / "tampered-worker.json",
        bundle | {"banks": ["f" * 64]},
    )
    with pytest.raises(ValueError, match="tampered"):
        isolation.Clearance(bundle=tampered, expected_sha256=sha256_file(tampered), phase="write")

    # D02-03: Portable Clearance.capture verifies source_metadata shard digest is in streams
    screen_id = canonical_identity(bank["screen"])
    toks = [1, 2, 3, 4]
    adm = canonical_identity([screen_id, canonical_identity({"tokens": toks})])
    auth_shard = write_json(tmp_path / "auth-shard.json", {"ok": True})
    rogue_shard = write_json(tmp_path / "rogue-shard.json", {"ok": False})
    replay_body: Record = {
        "schema": isolation.WORKER_CLEARANCE_SCHEMA,
        "phase": "replay",
        "target_sha256": isolation.TARGET,
        "purpose": "fit",
        "receipt_sha256": string(bundle["receipt_sha256"]),
        "protection_digests": ["b" * 64],
        "banks": [],
        "streams": [sha256_file(auth_shard)],
        "admissions": [adm],
    }
    replay_bundle = write_json(
        tmp_path / "worker-replay.json",
        replay_body | {"bundle_sha256": canonical_identity(replay_body)},
    )
    p_replay = isolation.Clearance(
        bundle=replay_bundle,
        expected_sha256=sha256_file(replay_bundle),
        phase="replay",
        purpose="fit",
    )
    raw_cap = write_json(
        tmp_path / "raw-cap.json",
        {
            "prompt_tokens": 2,
            "input_tokens": toks,
            "logit_positions": [1, 2, 3],
            "greedy_ids": [2, 3, 4],
            "eog_ids": [99],
            "supervised_spans": [[1, 3]],
        },
    )
    cap_meta = read_json(raw_cap) | {
        "target_sha256": isolation.TARGET,
        "screen_sha256": screen_id,
        "raw_capture": file_ref(raw_cap, tmp_path),
        "token_replay": {
            "source_metadata": file_ref(auth_shard, tmp_path),
            "tokens_sha256": canonical_identity({"tokens": toks}),
        },
    }
    p_replay.capture(cap_meta, tmp_path)
    bad_meta = cap_meta | {
        "token_replay": {
            "source_metadata": file_ref(rogue_shard, tmp_path),
            "tokens_sha256": canonical_identity({"tokens": toks}),
        }
    }
    with pytest.raises(ValueError, match="unregistered 1.3 isolation input: streams"):
        p_replay.capture(bad_meta, tmp_path)


def test_batched_stage_carry_forward_false_positives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stage 0 has a non-identity topic overlap that an independent reviewer clears
    overlap_bank_0 = bank_row(
        id="stage0-topic", group="g-s0", source_key="sk-s0", token_sha256="1" * 64
    )
    bench = task("Winter mountain passes and northern routes for travel")
    (tmp_path / "s0").mkdir()
    spec0 = plan(tmp_path / "s0", monkeypatch, overlap_bank_0, bench, future=True)
    res0 = isolation.audit(spec0, tmp_path / "s0" / "scan0")
    assert res0["groups"] == 1 and res0["hard"] == 0
    rep0 = tmp_path / "s0" / "scan0" / "report.json"
    rev0 = write_json(
        tmp_path / "s0" / "review0.json",
        {
            "reviewer": "reviewer-a",
            "report_sha256": sha256_file(rep0),
            "semantic_review": "clear",
            "false_positives": {"1": "Distinct prompt about travel routes"},
        },
    )
    assert isolation.audit(spec0, tmp_path / "s0" / "act0", rev0, True)["status"] == "active"

    # D08: Unchanged inventory preserves semantic_review="clear"
    isolation.audit(spec0, tmp_path / "s0" / "scan0-same")
    rep0_same = tmp_path / "s0" / "scan0-same" / "report.json"
    same_carried_path = tmp_path / "s0" / "review0-same.json"
    same_carried = isolation.carry_forward_review(
        rep0, rev0, rep0_same, same_carried_path, reviewer="reviewer-b"
    )
    assert (
        same_carried["carried"] == 1
        and same_carried["unresolved"] == []
        and same_carried["status"] == "clear"
        and same_carried["requires_fresh_semantic_review"] is False
    )
    assert (
        isolation.audit(spec0, tmp_path / "s0" / "act0-same", same_carried_path, True)["status"]
        == "active"
    )

    # D08: Stage 1 adds a NEW clean bank (0 new retrieval findings!):
    # carry_forward_review MUST NOT auto-clear; must emit pending + requires_fresh_semantic_review=True
    clean_bank_1 = bank_row(
        id="stage1-clean",
        group="g-s1",
        source_key="sk-s1",
        aliases=["clean-alias"],
        token_sha256="2" * 64,
        messages=[{"role": "user", "content": "Explain photosynthesis in coastal seagrass."}],
    )
    bank1_path = tmp_path / "s0" / "bank1.jsonl"
    bank1_path.write_bytes(canonical_json(clean_bank_1))
    spec1_raw = read_json(spec0) | {
        "banks": [*sequence(read_json(spec0)["banks"]), file_ref(bank1_path, spec0.parent)]
    }
    spec1 = write_json(tmp_path / "s0" / "spec1.json", spec1_raw)
    res1 = isolation.audit(spec1, tmp_path / "s0" / "scan1")
    assert res1["groups"] == 1 and res1["hard"] == 0
    rep1 = tmp_path / "s0" / "scan1" / "report.json"
    carried_path = tmp_path / "s0" / "review1-carried.json"
    carried = isolation.carry_forward_review(rep0, rev0, rep1, carried_path, reviewer="reviewer-b")
    assert (
        carried["carried"] == 1
        and carried["unresolved"] == []
        and carried["status"] == "pending"
        and carried["requires_fresh_semantic_review"] is True
    )
    assert read_json(carried_path)["semantic_review"] == "pending"
    assert read_json(carried_path)["requires_fresh_semantic_review"] is True
    # Pending review fails activation until a human explicitly approves semantic_review="clear"
    with pytest.raises(ValueError, match="stale or incomplete semantic review"):
        isolation.audit(spec1, tmp_path / "s0" / "act1-pending", carried_path, True)
    approved_carried = write_json(
        tmp_path / "s0" / "review1-approved.json",
        read_json(carried_path) | {"semantic_review": "clear"},
    )
    assert (
        isolation.audit(spec1, tmp_path / "s0" / "act1", approved_carried, True)["status"]
        == "active"
    )

    # D08: Verified migration of legacy active report lacking finding_keys and inventory
    legacy_dir = tmp_path / "s0" / "legacy-prior"
    legacy_dir.mkdir()
    legacy_rep_data = {
        k: v for k, v in read_json(rep0).items() if k not in {"finding_keys", "inventory"}
    }
    legacy_rep = write_json(legacy_dir / "report.json", legacy_rep_data)
    legacy_rev = write_json(
        legacy_dir / "review.json",
        read_json(rev0) | {"report_sha256": sha256_file(legacy_rep)},
    )
    write_json(
        legacy_dir / "receipt.json",
        {
            "schema": isolation.POLICY,
            "spec": file_ref(spec0, legacy_dir),
            "report": file_ref(legacy_rep, legacy_dir),
            "review": file_ref(legacy_rev, legacy_dir),
            "quarantined": [],
            "admissions": [],
            "dev": [],
            "dependencies": [],
        },
    )
    migrated_path = tmp_path / "s0" / "review1-migrated.json"
    migrated = isolation.carry_forward_review(
        legacy_rep, legacy_rev, rep1, migrated_path, reviewer="reviewer-c"
    )
    assert (
        migrated["carried"] == 1
        and migrated["unresolved"] == []
        and migrated["status"] == "pending"
        and migrated["requires_fresh_semantic_review"] is True
    )
    migrated_approved = write_json(
        tmp_path / "s0" / "review1-migrated-approved.json",
        read_json(migrated_path) | {"semantic_review": "clear"},
    )
    assert (
        isolation.audit(spec1, tmp_path / "s0" / "act1-migrated", migrated_approved, True)["status"]
        == "active"
    )
    # Tampered/mismatched prior_spec for legacy migration fails closed
    with pytest.raises(ValueError, match="disagrees with pinned prior report binding"):
        isolation.carry_forward_review(
            legacy_rep,
            legacy_rev,
            rep1,
            tmp_path / "s0" / "bad-mig.json",
            reviewer="reviewer-c",
            prior_spec=spec1,
        )

    # Unapproved carry-forward must be rejected
    unapproved = write_json(
        tmp_path / "s0" / "review1-unapproved.json",
        read_json(approved_carried) | {"carry_forward_approved": False, "false_positives": {}},
    )
    with pytest.raises(ValueError, match="explicit reviewer approval"):
        isolation.audit(spec1, tmp_path / "s0" / "act1-unapproved", unapproved, False)

    # Hard identity collisions can NEVER be waived by carry-forward
    hard_bank = bank_row(id="hard-id", aliases=["hidden-alias"], token_sha256="3" * 64)
    hard_path = tmp_path / "s0" / "hard.jsonl"
    hard_path.write_bytes(canonical_json(hard_bank))
    spec_hard = write_json(
        tmp_path / "s0" / "spec-hard.json",
        spec1_raw | {"banks": [*sequence(spec1_raw["banks"]), file_ref(hard_path, spec0.parent)]},
    )
    isolation.audit(spec_hard, tmp_path / "s0" / "scan-hard")
    rep_hard = tmp_path / "s0" / "scan-hard" / "report.json"
    hard_carried_path = tmp_path / "s0" / "review-hard.json"
    hard_carried = isolation.carry_forward_review(
        rep0, rev0, rep_hard, hard_carried_path, reviewer="reviewer-b"
    )
    assert len(sequence(hard_carried["unresolved"])) >= 1
    assert hard_carried["status"] == "pending"


def test_audit_excludes_sensitive_generated_answers_from_admissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bitdraft.data.streams import publish_shard, shard_binding, token_stream
    from bitdraft.data.writer import provenance

    vocab = ["prompt", "Ġclean", "Ġanswer", "Ġleak@corp.example"]
    snapshot = tmp_path / "snapshot.jsonl"
    docs = [
        dict(
            role="policy",
            row=dict(vocab=vocab, excluded=["hidden-alias"], suite=["suite-key"]),
        )
    ]
    snapshot.write_bytes(b"".join(canonical_json(r) for r in docs))
    monkeypatch.setattr(isolation, "CURRENT", tmp_path / "active.json")
    monkeypatch.setattr(isolation, "SNAPSHOT", sha256_file(snapshot))

    clean_prompt_sha = canonical_identity({"tokens": [0]})
    dirty_prompt_sha = canonical_identity({"tokens": [0, 1]})
    row_clean = bank_row(
        id="clean-1",
        group="g-clean",
        source_key="sk-clean",
        aliases=["al-clean"],
        token_sha256=clean_prompt_sha,
    )
    row_dirty = bank_row(
        id="dirty-1",
        group="g-dirty",
        source_key="sk-dirty",
        aliases=["al-dirty"],
        token_sha256=dirty_prompt_sha,
        messages=[{"role": "user", "content": "Explain lunar tides briefly."}],
    )
    stored = tmp_path / "bank.jsonl"
    stored.write_bytes(canonical_json(row_clean) + canonical_json(row_dirty))

    writer_spec: Record = {"schema": "bank-writing-v1"}
    write_json(tmp_path / "specification.json", writer_spec)
    shard_path = tmp_path / "shards" / "streams-00000.json"

    def _stream_rec(brow: Record, toks: tuple[int, ...], p_len: int) -> Record:
        src = {
            "input_tokens": p_len,
            "token_sha256": brow["token_sha256"],
            "template_sha256": "e" * 64,
            "bank_row_sha256": canonical_identity(brow),
            "screen_sha256": canonical_identity(brow["screen"]),
            "thinking": False,
        }
        return {
            "screen": brow["screen"],
            "id": brow["id"],
            "source": brow["source"],
            "group": brow["group"],
            "topic": brow["category"],
            "aliases": [brow["source_key"]],
            "role": "train",
            "ancestry": "verified",
            "source_row": src,
            "stream": token_stream(
                string(brow["id"]),
                toks,
                ((p_len - 1, len(toks) - 1),),
                p_len,
                isolation.TARGET,
                src,
                {"route": "bank-writing-v1", "stop_type": "eos", "output_cap": 16},
            ),
        }

    s_clean = _stream_rec(row_clean, (0, 1, 2), 1)
    s_dirty = _stream_rec(row_dirty, (0, 1, 3), 2)
    payload: Record = {
        "schema": "token-stream-bank-v1",
        "target_sha256": isolation.TARGET,
        "protected": ["heldout24"],
        "records": [s_clean, s_dirty],
        "provenance": {
            "clean-1": provenance(row_clean),
            "dirty-1": provenance(row_dirty),
        },
        "skipped": [],
    }
    publish_shard(
        shard_path, canonical_json(payload), shard_binding(writer_spec, ["clean-1", "dirty-1"])
    )

    panel = write_json(tmp_path / "panel.json", dict(schema=1, tasks=[task()]))
    spec = write_json(
        tmp_path / "spec.json",
        dict(
            schema=isolation.POLICY,
            snapshot=file_ref(snapshot),
            banks=[file_ref(stored)],
            workloads=[file_ref(panel)],
            dev=[],
            streams=[file_ref(shard_path)],
        ),
    )

    res = isolation.audit(spec, tmp_path / "scan")
    assert res["sensitive_answer_rejections"] == 1
    rep_path = tmp_path / "scan" / "report.json"
    rep_text = rep_path.read_text(encoding="utf-8")
    assert "leak@corp.example" not in rep_text
    rep = read_json(rep_path)
    assert rep["generated_admissions"] == 1
    assert rep["sensitive_answer_rejection_count"] == 1
    assert [record(r)["reason"] for r in sequence(rep["sensitive_answer_rejections"])] == [
        "sensitive_answer"
    ]

    rev = write_json(
        tmp_path / "review.json",
        {
            "reviewer": "auditor",
            "report_sha256": res["report"],
            "semantic_review": "clear",
            "false_positives": {},
        },
    )
    isolation.audit(spec, tmp_path / "active", rev, True)
    clearance = isolation.Clearance()
    clearance.stream(canonical_identity(row_clean["screen"]), [0, 1, 2])
    with pytest.raises(ValueError, match="unaudited 1.3 answer"):
        clearance.stream(canonical_identity(row_dirty["screen"]), [0, 1, 3])
    with pytest.raises(ValueError, match="missing from verified receipt admissions"):
        isolation.derive_worker_clearance(
            tmp_path / "active.json",
            tmp_path / "worker-replay.json",
            phase="replay",
            target=isolation.TARGET,
            purpose="fit",
            streams=[shard_path],
        )
