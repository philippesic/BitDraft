from pathlib import Path

import pytest

from bitdraft.cli import main
from bitdraft.data import isolation
from bitdraft.data.protection import canonical_identity
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.eval import suite13 as native
from bitdraft.eval import suite13_candidate as candidate
from bitdraft.eval import suite13_data as data
from bitdraft.eval import suite13_roster as original
from bitdraft.eval import suite13_v2 as v2
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import INPUT_HASH, MODELS, Row
from bitdraft.eval.suite13_run import models_for, panel
from bitdraft.io import (
    canonical_json,
    file_ref,
    read_json,
    record,
    sequence,
    sha256_file,
    write_json,
)
from tests.test_gate import _qualification


def inventory(root: Path, paths: list[Path], quarantine: list[str]) -> None:
    folder = root / ("inventory-" + str(len(paths)) + "-" + "".join(quarantine))
    raw: Row = dict(
        schema=isolation.POLICY,
        snapshot=file_ref(root / "snapshot"),
        banks=[file_ref(root / "bank")],
        workloads=[file_ref(path) for path in paths],
        streams=[],
        dev=[],
    )
    spec = write_json(folder / "plan.json", raw)
    report = write_json(
        folder / "report.json", dict(binding=canonical_identity([isolation.POLICY, raw]))
    )
    review = write_json(folder / "review.json", dict(report_sha256=sha256_file(report)))
    receipt = write_json(
        folder / "receipt.json",
        dict(
            schema=isolation.POLICY,
            spec=file_ref(spec),
            report=file_ref(report),
            review=file_ref(review),
            quarantined=quarantine,
            dependencies=[],
            dev=[],
            admissions=[],
        ),
    )
    write_json(
        root / "current.json",
        dict(inventory=isolation.inventory_hashes(raw), receipt=file_ref(receipt)),
    )


def fixture_task(i: int, part: str, scenario: str, category: str, key: str, seed: int) -> Row:
    return dict(
        id=key,
        group=f"group-{i}",
        part=part,
        scenario=scenario,
        category=category,
        seed=seed,
        tokens=[i + 100000],
        input=1,
        content=f"content-{i}",
        cap=data.CAPS[scenario],
        family="speed",
        subject="example",
        format="text",
        compress=1.0,
    )


def inputs(root: Path, tokenizer: Path, patch: pytest.MonkeyPatch) -> list[Row]:
    patch.setattr(isolation, "CURRENT", root / "current.json")
    patch.setattr(isolation, "SNAPSHOT", sha256_file(write_json(root / "snapshot", {})))
    write_json(root / "bank", {})
    name = "dataset-review-1227/review/control/train.jsonl"
    (root / name).parent.mkdir(parents=True)
    (root / name).write_bytes(b"")
    patch.setattr(data, "REVIEW_PINS", {"control": sha256_file(root / name)})
    origin = root / "suite13"
    write_json(origin / "audit.json", {})
    (origin / "texts.jsonl").write_bytes(b"")
    write_json(origin / "history.json", [])
    write_json(
        origin / "exclusions.json", dict(schema="bank-protection-v1", identities=["example"])
    )
    tasks = []
    for i, v in enumerate(sequence(read_json(original.ROSTER)["rows"])):
        r: list[object] = sequence(v)
        tasks.append(fixture_task(i, str(r[0]), str(r[1]), str(r[2]), str(r[3]), int(str(r[4]))))
    write_json(origin / "tasks.json", dict(tasks=tasks))
    manifest = write_json(root / "roster.json", original.manifest(tasks, origin))
    patch.setattr(original, "ROSTER", manifest)
    patch.setattr(original, "ROSTER_HASH", sha256_file(manifest))
    files = {}
    for name in [
        *MODELS.values(),
        native.FIXED + "source.patch",
        native.VERIFIER,
        native.TOKENIZER,
    ]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == native.TOKENIZER:
            path.symlink_to(tokenizer)
        else:
            path.write_text(name)
        files[name] = sha256_file(path)
    for kind in data.KINDS:
        name = f"update-gate/inputs/BFCL_v3_{kind}.json"
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            b"".join(
                canonical_json(
                    dict(
                        id=t["id"].removeprefix("bfcl:"),
                        question=[[data.user("question")]],
                        function=[
                            dict(name="tool", description="Example", parameters=dict(type="object"))
                        ],
                    )
                )
                for t in tasks
                if t["scenario"] == "tools" and kind == "simple"
            )
        )
        files[name] = sha256_file(path)
    records = [
        dict(
            id=f"bank-{i}",
            group=f"bank-{i}",
            source="example",
            aliases=[],
            source_row=dict(token_sha256=f"token-{i}"),
        )
        for i in range(2638)
    ]
    name = "datasets/bank.json"
    files[name] = sha256_file(write_json(root / name, dict(records=records)))
    write_json(
        root / "wsp-clean/cache/train_freq_ranking.json", dict(ids=[r["id"] for r in records[:987]])
    )
    for kind in ("raw", "fused"):
        write_json(root / f"wsp-clean/qualified/{kind}_splits.json", dict(probe=[]))
    for group in ("frozen-original", "protection"):
        write_json(root / f"overnight-1226/{group}/identities.json", dict(identities=["heldout24"]))
    manifest = write_json(root / "inputs.json", dict(files=files))
    patch.setattr(native, "INPUTS", manifest)
    patch.setattr(native, "INPUT_HASH", sha256_file(manifest))
    sampler = origin / "sampler"
    receipt = _qualification(
        dict(
            target=file_ref(root / MODELS["target"]),
            source=file_ref(root / native.FIXED / "source.patch"),
        )
    ) | dict(library_sha256={}, verifier_sha256=files[native.VERIFIER])
    for name in ("stdout", "result"):
        write_json(sampler / (name + ".json"), receipt)
    (sampler / "library-maps.txt").write_bytes(b"")
    return tasks


def session(root: Path, path: Path, arm: str, tasks: list[Row], width: int, binding: str) -> None:
    log = [f"n_slots = {width}, n_ctx_slot = {32768 // width}, kv_unified = 'false'"]
    draft = arm != "target"
    if draft:
        log.append("DFlash exec_cropped active")
    if arm in ("w1m", "wsp"):
        log.append("W1_M fused gate+up+swiglu+down_pack launched")
    if arm == "wsp":
        log.append("WSP CUDA packed projections launched")
    write_json(
        path / "launch.json",
        dict(
            arm=arm,
            port=9999,
            argv=native.command(root, arm, MODELS, 9999, width),
            env=native.ENV,
            gpu="fixture",
            consistent=32,
            inputs=native.INPUT_HASH,
            plan=json_sha256(tasks),
            binding=binding,
        ),
    )
    write_json(path / "release.json", dict(returncode=0, reaped=True))
    (path / "library-maps.txt").write_bytes(b"")
    i = 0
    for wave, block in enumerate(native.waves(tasks, width)):
        rows = []
        for slot, t in enumerate(block):
            i += 1
            q = native.query(t, slot)
            settings = q | {
                "speculative.types": "draft-dflash" if draft else "none",
                "ignore_eos": False,
                "grammar": "",
                "repeat_penalty": 1.0,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "dynatemp_range": 0.0,
            }
            timing = dict(
                prompt_n=t["input"] if "input" in t else len(t["tokens"]),
                cache_n=0,
                prompt_ms=1,
                predicted_ms=2,
                predicted_n=2,
            )
            if draft:
                timing.update(draft_n=2, draft_n_accepted=1)
                log.append(
                    f"#calls(b,g,a) = {i} {i} {i}, #gen drafts = {i}, #acc drafts = {i}, #gen tokens = {2 * i}, #acc tokens = {i}"
                )
            response = dict(
                generation_settings=settings,
                id_slot=slot,
                timings=timing,
                tokens=[1, 2],
                content="Example",
                tokens_evaluated=len(t["tokens"]),
                tokens_predicted=2,
                stop=True,
                stop_type="eos",
                truncated=False,
                stopping_word="",
            )
            rows.append(dict(id=t["id"], query=q, response=response, start=wave, end=wave + 0.1))
        write_json(path / f"{wave}.json", dict(rows=rows), indent=None)
    (path / "server.log").write_text("\n".join(log))
    write_json(path / "seal.json", {p.name: sha256_file(p) for p in path.iterdir()})


def prepare(root: Path, out: Path, base: list[Row], patch: pytest.MonkeyPatch) -> dict[str, Row]:
    sources: dict[str, Row] = {}
    with Tokenizer(root / native.TOKENIZER, root / MODELS["target"], root / "tokenize.log") as tok:
        audit = data.Audit(root, tok)
        shield = candidate.reserve(audit, root, base)
        for i, v in enumerate(sequence(read_json(candidate.CANDIDATE)["rows"])):
            s, cat, key, *_ = sequence(v)
            source: Row = dict(
                id=key,
                category=cat,
                group=f"group-{2000 + i}",
                scenario=s,
                family="wildchat" if s == "multi" else "example",
                subject=cat,
                messages=[data.user(f"{i} {key}" + (" x" * 6144 if s == "agentic" else ""))],
                source="example",
                source_key=key,
            )
            if s == "multi":
                source["followup"] = f"Revise {i}"
            assert audit.take(source, "history" if s == "multi" else str(s), "public"), audit.counts
            sources[str(key)] = source
    candidate.write_protection(root, out, audit.tasks, sources, audit, shield)
    write_json(
        out / "history-plan.json",
        dict(
            tasks=[
                {k: t[k] for k in ("id", "tokens", "scenario", "cap", "seed")}
                for t in audit.tasks
                if t["scenario"] == "history"
            ]
        ),
    )
    write_json(
        out / "additions.json",
        dict(tasks=[t for t in audit.tasks if t["scenario"] != "history"]),
        indent=None,
    )
    pin = write_json(
        out / "candidate.json", dict(files={p.name: sha256_file(p) for p in out.iterdir()})
    )
    patch.setattr(candidate, "CANDIDATE", pin)
    patch.setattr(candidate, "CANDIDATE_HASH", sha256_file(pin))
    patch.setattr(v2, "CANDIDATE_HASH", sha256_file(pin))
    return sources


def test_v2_cli_replays_distinct_histories_and_panels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: Path
) -> None:
    root = tmp_path
    out = root / "prepared"
    histories = root / "histories"
    run = root / "run"

    def cli(action: str) -> int:
        return main(
            [
                "suite13-v2",
                action,
                str(root),
                str(out),
                "--run",
                str(histories if action == "histories" else run),
            ]
        )

    base = inputs(root, fake_tokenizer, monkeypatch)
    sources = prepare(root, out, base, monkeypatch)
    plan = candidate.rows(out / "history-plan.json")
    pending = out / "workloads.json"
    final = out / "assembled/workloads.json"
    with pytest.raises(ValueError, match="missing active"):
        cli("histories")
    inventory(root, [], [])
    with pytest.raises(ValueError, match="unregistered"):
        cli("histories")
    inventory(root, [pending], ["suite-public"])
    with pytest.raises(ValueError, match="quarantined"):
        cli("histories")
    assert not histories.exists()
    inventory(root, [pending], [])
    receipt = candidate.history_receipt(root, out, isolation.Clearance())
    write_json(histories / "run.json", receipt)
    session(root, histories / "session", "target", plan, 1, json_sha256(receipt))
    assert cli("histories") == 0
    complete = histories / "complete.json"
    approved = complete.read_bytes()
    write_json(complete, read_json(complete) | dict(answers="substituted"))
    with pytest.raises(ValueError, match="history result changed"):
        candidate.assemble(root, out / "assembled", base, sources, histories)
    complete.write_bytes(approved)
    candidate.assemble(root, out / "assembled", base, sources, histories)
    with pytest.raises(ValueError, match="unregistered"):
        cli("public")
    inventory(root, [pending, final], ["suite-public"])
    with pytest.raises(ValueError, match="quarantined"):
        cli("repeat")
    assert not run.exists()
    inventory(root, [pending, final], ["suite-dev"])
    tasks, proof = v2.expanded_roster(root, out, "public")
    for stage, n in (("public", 428), ("reference", 632), ("batch", 32), ("repeat", 44)):
        selected = panel(tasks, stage)
        assert len(selected) == n
        receipt = (
            dict(
                stage=stage,
                models=models_for(root, None)[1],
                sampler=sha256_file(root / "suite13/sampler/result.json"),
                inputs=INPUT_HASH,
            )
            | proof
        )
        write_json(run / stage / "run.json", receipt)
        for width in (1, 2, 4, 8) if stage == "batch" else (1,):
            for arm in MODELS:
                session(
                    root,
                    run / stage / f"b{width}-{arm}",
                    arm,
                    selected,
                    width,
                    json_sha256(receipt),
                )
        assert cli(stage) == 0
    assert cli("report") == 0
    report: Row = read_json(run / "report-v2.json")
    assert report["schema"] == "bitdraft-1.3-nvfp4-report-v2" and "caps" not in report
    assert not (run / "report.json").exists()
    multi = report["workloads"]["multi"]
    assert multi["comparison"]["without_replacement_p95"] is None
    assert multi["comparison"]["with_replacement_p95"]["stock/acceptance"] == 0
    assert "extension" not in multi and "validation" not in multi
    assert {s: r["arms"]["target"]["requests"] for s, r in multi["sources"].items()} == {
        "speed": 16,
        "wildchat": 32,
    }
    launch = run / "public/b1-target/launch.json"
    seal = launch.parent / "seal.json"
    configuration = read_json(launch)
    configuration.pop("binding")
    write_json(launch, configuration)
    write_json(seal, read_json(seal) | {"launch.json": sha256_file(launch)})
    with pytest.raises(ValueError, match="launch mismatch"):
        cli("report")
    meta = out / "assembled/assembly.json"
    assembly = read_json(meta)
    shield = meta.parent / "exclusions.json"
    original = shield.read_bytes()
    shield.write_bytes((out / "exclusions.json").read_bytes())
    record(assembly["files"])["exclusions.json"] = sha256_file(shield)
    write_json(meta, assembly)
    with pytest.raises(ValueError, match="candidate protection changed"):
        cli("report")
    shield.write_bytes(original)
    record(assembly["files"])["exclusions.json"] = sha256_file(shield)
    changed = out / "assembled/tasks.json"
    corrupt = candidate.rows(changed)
    corrupt[0]["seed"] += 1
    write_json(changed, dict(tasks=corrupt))
    record(assembly["files"])["tasks.json"] = sha256_file(changed)
    write_json(meta, assembly)
    with pytest.raises(ValueError, match="sealed inputs"):
        cli("report")
