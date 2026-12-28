from pathlib import Path

import pytest

import bitdraft.data.isolation as isolation
from bitdraft.cli import main
from bitdraft.data.writer import screen_row
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    read_json,
    record,
    sequence,
    sha256_file,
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
