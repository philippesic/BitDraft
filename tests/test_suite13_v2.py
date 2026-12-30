import copy
import stat
import sys
import textwrap
from pathlib import Path

import gguf
import numpy as np
import pytest

from bitdraft.cli import main
from bitdraft.config import qualified_runtime_env
from bitdraft.data import isolation
from bitdraft.data.protection import canonical_identity
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.eval import suite13 as native
from bitdraft.eval import suite13_candidate as candidate
from bitdraft.eval import suite13_data as data
from bitdraft.eval import suite13_roster as original
from bitdraft.eval import suite13_run as runner
from bitdraft.eval import suite13_v2 as v2
from bitdraft.eval.compare import code_digest
from bitdraft.eval.metrics import json_sha256
from bitdraft.eval.suite13 import (
    BINS,
    ENV,
    FIXED,
    INPUT_HASH,
    MODELS,
    VERIFIER,
    Row,
    load_runtime_manifest,
    qualification,
    runtime_env_matrix,
)
from bitdraft.eval.suite13_run import (
    RELEASE5_ARMS,
    RELEASE5_SCHEMA,
    models_for,
    panel,
    release_plan,
    schedule_blocks,
)
from bitdraft.eval.suite13_verdict import POLICY_V2_SCHEMA, VERDICT_V2_SCHEMA, verdict_v2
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
    review = write_json(
        folder / "review.json",
        dict(report_sha256=sha256_file(report), semantic_review="clear", reviewer="fixture"),
    )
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
    retained_inputs(root, files, patch)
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


def retained_inputs(root: Path, files: dict[str, str], patch: pytest.MonkeyPatch) -> None:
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


def test_bfcl_source_before_projection(tmp_path: Path) -> None:
    marker = "org/Held_Out-24"
    path = tmp_path / "update-gate/inputs/BFCL_v3_simple.json"
    raw = dict(
        id="standard",
        question=[[data.user("Discuss " + marker)]],
        function=[
            dict(
                name="lookup",
                description=marker,
                parameters=dict(type="object", properties={}, required=[]),
            )
        ],
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(canonical_json(raw))
    assert data.raw_tools(tmp_path, "simple")[0]["id"] == "bfcl:standard"
    for change in (
        dict(source=marker),
        dict(prior_use=marker),
        dict(aliases=[marker]),
        dict(ancestry=dict(src_id=marker)),
    ):
        path.write_bytes(canonical_json(raw | change))
        with pytest.raises(ValueError, match="protected suite source"):
            data.raw_tools(tmp_path, "simple")


def test_suite_identity_selection(
    tmp_path: Path, fake_tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retained_inputs(tmp_path, {}, monkeypatch)
    marker = "Held_Out-24"
    row: Row = dict(
        id="withheld_out_24h",
        group="sheld_out_240",
        family="example",
        subject="example",
        category="code",
        messages=[data.user("Discuss heldout24 and Held_Out-24.")],
    )
    speed = dict(
        question_id="ok",
        source="https://example.org/data",
        src_id="clean",
        turns=[marker],
        category="code",
        sub_category="example",
    )
    assert data.speed_row(speed)["id"] == "ok"
    for field in ("source", "src_id", "question_id"):
        with pytest.raises(ValueError, match="protected suite source"):
            data.speed_row(speed | {field: marker})
    with Tokenizer(fake_tokenizer, tmp_path / "model", tmp_path / "log") as tok:
        audit = data.Audit(tmp_path, tok)
        for change in (
            dict(group=marker),
            dict(ancestry=dict(source=marker)),
            dict(source_row=dict(role_origin=marker)),
            dict(repository=marker, source_sha256="a" * 64),
            dict(family=marker),
        ):
            assert not audit.take(row | change, "general", "public")
        assert audit.take(row, "general", "public")
        with pytest.raises(ValueError, match="protected suite identity"):
            data.materialize(row | dict(prior_use=marker), tok, "multi")
        write_json(
            tmp_path / "data-followup-1227/frozen.json",
            dict(rosters=dict(reserved=[], calibration=[])),
        )
        categories = ["code", "conversation", "documents", "multilingual", "reasoning", "writing"]
        small = categories * 4 + ["code", "reasoning"] * 3 + ["tools"] * 6
        banks = [
            row
            | dict(
                id=str(i),
                role="dev",
                convention="native",
                category=cat,
                input_tokens=32 if i < len(small) else 8192,
                source="fake",
                subtype="test",
            )
            for i, cat in enumerate(small + ["documents", "agentic"] * 6)
        ]
        banks.append(banks[0] | dict(id="alternate"))
        first = min((banks[0], banks[-1]), key=lambda b: data.order(b["id"]))
        first["source"] = marker
        selected = data.dev_rows(tmp_path, tok, banks)
        assert len(selected) == 48 and all(t["id"] != first["id"] for t in selected)


def session(
    root: Path,
    path: Path,
    arm: str,
    tasks: list[Row],
    width: int,
    binding: str,
    models: dict[str, str] | None = None,
) -> None:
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
            argv=native.command(root, arm, models or MODELS, 9999, width),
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
                proposed = 2 * (i + len(block) - slot - 1)
                log.append(
                    f"#calls(b,g,a) = {i} {i} {i}, #gen drafts = {i}, #acc drafts = {i}, #gen tokens = {proposed}, #acc tokens = {i}"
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


def _add_w1ax_tensors(
    writer: gguf.GGUFWriter, *, block_count: int = 1, w1ax: int = 2, wsp: int | None = None
) -> None:
    writer.add_array(
        "dflash.w1ax.tensors",
        [
            f"blk.{layer}.ffn_{proj}.weight"
            for layer in range(block_count)
            for proj in ("gate", "up", "down")
        ],
    )
    for layer in range(block_count):
        for proj in ("gate", "up", "down"):
            stem = f"blk.{layer}.ffn_{proj}"
            writer.add_tensor(
                f"{stem}.w1a1_packed",
                np.zeros((2, 1), dtype=np.int32),
                raw_dtype=gguf.GGMLQuantizationType.I32,
            )
            writer.add_tensor(
                f"{stem}.w1a1_scale",
                np.ones((2,), dtype=np.float32),
                raw_dtype=gguf.GGMLQuantizationType.F32,
            )
            if w1ax == 2:
                writer.add_tensor(
                    f"{stem}.w1ax_midpoint",
                    np.zeros((2,), dtype=np.float32),
                    raw_dtype=gguf.GGMLQuantizationType.F32,
                )
                if proj != "up":
                    writer.add_tensor(
                        f"{stem}.w1ax_gain",
                        np.ones((2,), dtype=np.float32),
                        raw_dtype=gguf.GGMLQuantizationType.F32,
                    )
    proj_dtype = gguf.GGMLQuantizationType.I8 if wsp == 1 else gguf.GGMLQuantizationType.F32
    proj_np = np.int8 if wsp == 1 else np.float32
    for pname in ("fc.weight",) + tuple(
        f"blk.{layer}.attn_{proj}.weight"
        for layer in range(block_count)
        for proj in ("q", "k", "v", "output")
    ):
        writer.add_tensor(pname, np.zeros((2, 2), dtype=proj_np), raw_dtype=proj_dtype)


def _write_gguf(
    path: Path,
    arch: str,
    *,
    name: str,
    w1ax: int | None = None,
    wsp: int | None = None,
    shortlist_size: int | None = None,
    extra_ffn: bool = False,
    block_count: int = 1,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_string("general.name", name)
    if arch == "dflash":
        writer.add_uint32("dflash.block_count", block_count)
    if w1ax is not None:
        writer.add_uint32("dflash.w1ax.version", w1ax)
    if wsp is not None:
        writer.add_uint32("dflash.wsp.version", wsp)
    if shortlist_size is not None:
        writer.add_uint32("dflash.embedding_length", 256)
        writer.add_bool("dflash.component.tied", True)
        writer.add_array("dflash.vocab_shortlist", list(range(shortlist_size)))
        writer.add_uint32("dflash.vocab_shortlist.size", shortlist_size)
        writer.add_bool("dflash.vocab_shortlist.rows_only", True)
        sl_width = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]
        writer.add_tensor(
            "token_embd.shortlist",
            np.zeros((shortlist_size, sl_width), dtype=np.uint8),
            raw_dtype=gguf.GGMLQuantizationType.Q4_K,
        )
    if arch == "dflash" and (w1ax is None or extra_ffn):
        kind = (
            gguf.GGMLQuantizationType.IQ1_S
            if name == "one_bit_competitor"
            else gguf.GGMLQuantizationType.Q4_K
        )
        width = gguf.GGML_QUANT_SIZES[kind][1]
        for layer in range(block_count):
            for proj in ("gate", "up", "down"):
                writer.add_tensor(
                    f"blk.{layer}.ffn_{proj}.weight",
                    np.zeros((1, width), dtype=np.uint8),
                    raw_dtype=kind,
                )
        if w1ax is None:
            for pname in ("fc.weight",) + tuple(
                f"blk.{layer}.attn_{proj}.weight"
                for layer in range(block_count)
                for proj in ("q", "k", "v", "output")
            ):
                writer.add_tensor(
                    pname,
                    np.zeros((2, 2), dtype=np.float32),
                    raw_dtype=gguf.GGMLQuantizationType.F32,
                )
    if arch == "dflash" and w1ax in (1, 2) and block_count > 0:
        _add_w1ax_tensors(writer, block_count=block_count, w1ax=w1ax, wsp=wsp)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_realistic_server(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = textwrap.dedent(
        """
        import http.server
        import json
        import mmap
        import os
        import signal
        import sys
        import threading
        import time
        from pathlib import Path

        import gguf

        argv = sys.argv[1:]
        port = int(argv[argv.index("--port") + 1])
        slots = int(argv[argv.index("-np") + 1])
        ctx = int(argv[argv.index("-c") + 1])
        spec_type = argv[argv.index("--spec-type") + 1]
        drafter = argv[argv.index("-md") + 1] if "-md" in argv else None

        mmaps = []
        handles = []
        for lib in sorted(Path(__file__).resolve().parent.glob("lib*.so*")):
            if not lib.is_file() or lib.is_symlink():
                continue
            f = lib.open("rb")
            handles.append(f)
            mmaps.append(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))

        bd_env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("BITDRAFT_")}
        print("BITDRAFT_ENV=" + json.dumps(bd_env, sort_keys=True), flush=True)
        print(
            f"n_slots = {slots}, n_ctx_slot = {ctx // slots}, kv_unified = 'false'",
            flush=True,
        )
        arm_tag = "target"
        is_wsp = False
        if drafter is not None:
            fields = gguf.GGUFReader(drafter).fields
            arm_tag = str(fields["general.name"].contents()) if "general.name" in fields else "draft"
            print("DFlash exec_cropped active", flush=True)
            if "dflash.w1ax.version" in fields:
                print("W1_M fused gate+up+swiglu+down_pack launched", flush=True)
            if "dflash.wsp.version" in fields and int(fields["dflash.wsp.version"].contents()) == 1:
                is_wsp = True
                print("WSP CUDA packed projections launched", flush=True)

        rates = {
            "target": (0, 0, 0.0020),
            "stock": (2, 4, 0.0016),
            "higher_precision": (3, 4, 0.0014),
            "one_bit_competitor": (3, 5, 0.0015),
            "bitdraft": (4, 5, 0.0010),
        }
        acc_n, prop_n, base_delay = rates.get(arm_tag, (2, 4, 0.0012))
        delay = base_delay * (4 if slots > 1 else 1)
        lock = threading.Lock()
        state = {"calls": 0, "gen": 0, "acc": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def _send(self, payload: dict[str, object]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send({"status": "ok"})
                    return
                self.send_error(404)

            def do_POST(self) -> None:
                if self.path != "/completion":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                time.sleep(delay)
                prompt = req["prompt"]
                settings = dict(req)
                settings.update(
                    {
                        "speculative.types": spec_type,
                        "ignore_eos": False,
                        "grammar": "",
                        "repeat_penalty": 1.0,
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "dynatemp_range": 0.0,
                    }
                )
                timing: dict[str, object] = {
                    "prompt_n": len(prompt),
                    "cache_n": 0,
                    "prompt_ms": 0.1,
                    "predicted_ms": 0.2,
                    "predicted_n": 6,
                }
                if drafter is not None:
                    with lock:
                        state["calls"] += 1
                        state["gen"] += prop_n
                        state["acc"] += acc_n
                        c, g, a = state["calls"], state["gen"], state["acc"]
                        print(
                            f"#calls(b,g,a) = {c} {c} {c}, #gen drafts = {c}, #acc drafts = {c}, "
                            f"#gen tokens = {g}, #acc tokens = {a}",
                            flush=True,
                        )
                    timing.update(draft_n=prop_n, draft_n_accepted=acc_n)
                self._send(
                    {
                        "generation_settings": settings,
                        "id_slot": int(req.get("id_slot", 0)),
                        "timings": timing,
                        "tokens": [1, 2, 3, 4, 5, 6],
                        "content": "<tool_call><function=tool></function></tool_call>",
                        "tokens_evaluated": len(prompt),
                        "tokens_predicted": 6,
                        "stop": True,
                        "stop_type": "eos",
                        "truncated": False,
                        "stopping_word": "",
                    }
                )

        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        server.daemon_threads = False
        stopping = threading.Event()

        def _stop(*_args: object) -> None:
            if not stopping.is_set():
                stopping.set()
                threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _stop)
        try:
            server.serve_forever(poll_interval=0.01)
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            if bd_env.get("BITDRAFT_GPU_TOP1") == "1":
                print(
                    "BITDRAFT_GPU_TOP1 summary enabled=1 compact_batches=8 compact_rows=26 "
                    "compact_bytes=208 raw_bytes_avoided=1024 fallback_nonfinite_batches=0 "
                    "fallback_nonfinite_rows=0 fallback_ineligible_batches=2 "
                    "fallback_ineligible_rows=4 fallback_unsupported_batches=0 "
                    "fallback_unsupported_rows=0 raw_batches=2 raw_rows=4 raw_bytes=1024",
                    flush=True,
                )
            if bd_env.get("BITDRAFT_PACK_FA_CONSISTENT") == "1":
                print(
                    "BITDRAFT_PACK_FA summary enabled=1 nostreamk_calls=12 streamk_calls=4",
                    flush=True,
                )
            if is_wsp and bd_env.get("BITDRAFT_PACK_WSP_CONSISTENT") == "1":
                print(
                    "BITDRAFT_PACK_WSP summary consistent=1 fused_calls=12 cublas_calls=0 "
                    "consistent_kept=12 max_n=3",
                    flush=True,
                )
            if drafter is not None and bd_env.get("BITDRAFT_PACK_PROCESS") == "1":
                print(
                    "BITDRAFT_PACK_SPEC summary pack_process=1 sync_profile=0 proc_calls=10",
                    flush=True,
                )
                print(
                    "BITDRAFT_PACK_KV summary pack_draft=1 pack_process=1 draft_equal_ubatches=4",
                    flush=True,
                )
                print(
                    "BITDRAFT_CUDA_WITNESS wide_nvfp4=10 wide_nvfp4_cols=40 wide_q6k=0 "
                    "wide_q6k_cols=0 q8_hits=10 q8_misses=2 q8_invalid=0 fa_kv_strm=8 "
                    "fa_wide4=0 gdn_direct=4",
                    flush=True,
                )
            elif slots > 1 and bd_env.get("BITDRAFT_GPU_TOP1") == "1":
                print(
                    "BITDRAFT_CUDA_WITNESS wide_nvfp4=10 wide_nvfp4_cols=40 wide_q6k=0 "
                    "wide_q6k_cols=0 q8_hits=10 q8_misses=2 q8_invalid=0 fa_kv_strm=8 "
                    "fa_wide4=0 gdn_direct=0",
                    flush=True,
                )
            server.server_close()
            for m in mmaps:
                m.close()
            for f in handles:
                f.close()
        """
    ).lstrip()
    path.write_text(f"#!{sys.executable}\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _realistic_five_way_fixture(
    root: Path, tokenizer: Path, patch: pytest.MonkeyPatch
) -> tuple[Path, Path, Row, Path]:
    base = inputs(root, tokenizer, patch)
    # Replace dummy model files with realistic GGUF headers and add pinned server + libraries
    _write_gguf(root / MODELS["target"], "qwen35", name="target")
    _write_gguf(root / MODELS["stock"], "dflash", name="stock")
    _write_gguf(root / MODELS["w1m"], "dflash", name="w1m", w1ax=2, shortlist_size=16)
    _write_gguf(root / MODELS["wsp"], "dflash", name="wsp", w1ax=2, wsp=1, shortlist_size=12)
    server_rel = BINS + "llama-server"
    _write_realistic_server(root / server_rel)
    lib_rels = [
        BINS + "libggml-base.so",
        BINS + "libllama.so",
        BINS + "libllama-server-impl.so",
        BINS + "libmtmd.so",
    ]
    for rel in lib_rels:
        lib_path = root / rel
        lib_path.parent.mkdir(parents=True, exist_ok=True)
        lib_path.write_bytes(b"ELF-fixture-" + rel.encode("utf-8") + b"\x00" * 4096)

    # Refresh inputs.json and sampler qualification with real GGUF / server / library digests
    files: dict[str, str] = {
        k: str(v) for k, v in record(read_json(native.INPUTS)["files"]).items()
    }
    for rel in (*MODELS.values(), server_rel, *lib_rels):
        files[rel] = sha256_file(root / rel)
    manifest_inputs = write_json(root / "inputs.json", dict(files=files))
    inputs_hash = sha256_file(manifest_inputs)
    patch.setattr(native, "INPUTS", manifest_inputs)
    patch.setattr(native, "INPUT_HASH", inputs_hash)
    patch.setattr(runner, "INPUT_HASH", inputs_hash)

    sampler = root / "suite13/sampler"
    sampler_libs = {
        Path(rel).name: files[rel]
        for rel in lib_rels
        if not Path(rel).name.startswith(("libmtmd", "libllama-server"))
    }
    receipt = _qualification(
        dict(
            target=file_ref(root / MODELS["target"]),
            source=file_ref(root / FIXED / "source.patch"),
        )
    ) | dict(library_sha256=sampler_libs, verifier_sha256=files[VERIFIER])
    for name in ("stdout", "result"):
        write_json(sampler / (name + ".json"), receipt)
    (sampler / "library-maps.txt").write_text(
        "\n".join(f"0000-0001 r-xp 0000 00:00 1 {(root / rel).resolve()}" for rel in lib_rels)
        + "\n",
        encoding="utf-8",
    )

    out = root / "prepared"
    sources = prepare(root, out, base, patch)
    pending = out / "workloads.json"
    inventory(root, [pending], [])
    histories = root / "histories"
    h_receipt = candidate.history_receipt(root, out, isolation.Clearance())
    write_json(histories / "run.json", h_receipt)
    plan = candidate.rows(out / "history-plan.json")
    session(root, histories / "session", "target", plan, 1, json_sha256(h_receipt))
    # Update library-maps.txt for history session to include our pinned libraries
    (histories / "session/library-maps.txt").write_text(
        (sampler / "library-maps.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )
    write_json(
        histories / "session/seal.json",
        {
            p.name: sha256_file(p)
            for p in (histories / "session").iterdir()
            if p.is_file() and p.name != "seal.json"
        },
    )
    assert main(["suite13-v2", "histories", str(root), str(out), "--run", str(histories)]) == 0
    candidate.assemble(root, out / "assembled", base, sources, histories)
    final = out / "assembled/workloads.json"
    inventory(root, [pending, final], ["suite-dev"])

    # Create the three trained release models + external shortlist for higher_precision
    hp_rel = "release-v2/higher-precision-q4k.gguf"
    comp_rel = "release-v2/one-bit-competitor-iq1s.gguf"
    bd_rel = "release-v2/bitdraft-w1m-wsp.gguf"
    sl_rel = "release-v2/higher-precision.shortlist.i32"
    _write_gguf(root / hp_rel, "dflash", name="higher_precision")
    _write_gguf(root / comp_rel, "dflash", name="one_bit_competitor")
    _write_gguf(root / bd_rel, "dflash", name="bitdraft", w1ax=2, wsp=1, shortlist_size=12)
    (root / sl_rel).parent.mkdir(parents=True, exist_ok=True)
    (root / sl_rel).write_bytes(b"".join(i.to_bytes(4, "little", signed=True) for i in range(16)))

    corpus_hash = "c" * 64
    target_hash = files[MODELS["target"]]
    stock_hash = files[MODELS["stock"]]
    manifest_data: Row = dict(
        schema=RELEASE5_SCHEMA,
        runtime=dict(
            inputs=native.INPUT_HASH,
            source=dict(path=FIXED + "source.patch", sha256=files[FIXED + "source.patch"]),
            server=dict(path=server_rel, sha256=files[server_rel]),
            verifier=dict(path=VERIFIER, sha256=files[VERIFIER]),
            libraries={rel: files[rel] for rel in lib_rels},
            env=dict(ENV),
            consistent=32,
            context=32768,
            depth=3,
            shortlist_request_rows=2048,
            kv_type="f16",
            speculation="draft-dflash",
        ),
        arms=dict(
            target=dict(
                path=MODELS["target"],
                sha256=target_hash,
                format="nvfp4",
                witness="none",
                shortlist=None,
                training=None,
            ),
            stock=dict(
                path=MODELS["stock"],
                sha256=stock_hash,
                format="q4_k_m",
                witness="dflash",
                shortlist=None,
                training=None,
            ),
            higher_precision=dict(
                path=hp_rel,
                sha256=sha256_file(root / hp_rel),
                format="q4_k_control",
                witness="dflash",
                shortlist=dict(path=sl_rel, sha256=sha256_file(root / sl_rel)),
                training=dict(
                    mode="trained",
                    teacher_sha256=target_hash,
                    corpus_sha256=corpus_hash,
                    precision_class="higher_precision",
                    training_run="nvfp4-q4k-control-r1",
                    parent_model_sha256=stock_hash,
                ),
            ),
            one_bit_competitor=dict(
                path=comp_rel,
                sha256=sha256_file(root / comp_rel),
                format="iq1_s_trained",
                witness="dflash",
                shortlist=None,
                training=dict(
                    mode="trained",
                    teacher_sha256=target_hash,
                    corpus_sha256=corpus_hash,
                    precision_class="one_bit",
                    training_run="nvfp4-iq1s-competitor-r1",
                    parent_model_sha256=stock_hash,
                ),
            ),
            bitdraft=dict(
                path=bd_rel,
                sha256=sha256_file(root / bd_rel),
                format="w1m_wsp_v1",
                witness="wsp",
                shortlist=None,
                training=dict(
                    mode="trained",
                    teacher_sha256=target_hash,
                    corpus_sha256=corpus_hash,
                    precision_class="one_bit",
                    training_run="nvfp4-bitdraft-wsp-r1",
                ),
            ),
        ),
    )
    spec_path = write_json(root / "release-v2.json", manifest_data)
    return out, spec_path, manifest_data, final


def test_four_way_release_replay_works_on_v1_and_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: Path
) -> None:
    root = tmp_path
    out, five_spec, _, _ = _realistic_five_way_fixture(root, fake_tokenizer, monkeypatch)
    prior = _write_gguf(root / "four/prior.gguf", "dflash", name="prior")
    cand = _write_gguf(root / "four/cand.gguf", "dflash", name="cand")
    four_spec = write_json(
        root / "release-4way.json",
        dict(
            prior=dict(path="four/prior.gguf", sha256=sha256_file(prior)),
            candidate=dict(path="four/cand.gguf", sha256=sha256_file(cand)),
        ),
    )
    # 5-model manifest must be rejected on v1 suite13
    with pytest.raises(ValueError, match="five-model release requires suite13-v2"):
        main(
            [
                "suite13",
                "public",
                str(root),
                str(root / "suite13"),
                "--run",
                str(root / "bad-v1"),
                "--release",
                str(five_spec),
            ]
        )

    # Replay 4-way release on v2
    models, hashes = models_for(root, four_spec, v2=True)
    assert list(models) == ["target", "stock", "prior", "candidate"]
    tasks, proof = v2.expanded_roster(root, out, "public")
    run = root / "run-4way-v2"
    libs_txt = (root / "suite13/sampler/library-maps.txt").read_text(encoding="utf-8")
    for stage in ("public", "batch"):
        selected = panel(tasks, stage)
        receipt = (
            dict(
                stage=stage,
                models=hashes,
                sampler=sha256_file(root / "suite13/sampler/result.json"),
                inputs=native.INPUT_HASH,
            )
            | proof
        )
        write_json(run / stage / "run.json", receipt)
        for width in (1, 2, 4, 8) if stage == "batch" else (1,):
            for arm in models:
                folder = run / stage / f"b{width}-{arm}"
                session(root, folder, arm, selected, width, json_sha256(receipt), models)
                (folder / "library-maps.txt").write_text(libs_txt, encoding="utf-8")
                write_json(
                    folder / "seal.json",
                    {
                        p.name: sha256_file(p)
                        for p in folder.iterdir()
                        if p.is_file() and p.name != "seal.json"
                    },
                )
        assert (
            main(
                [
                    "suite13-v2",
                    stage,
                    str(root),
                    str(out),
                    "--run",
                    str(run),
                    "--release",
                    str(four_spec),
                ]
            )
            == 0
        )
    assert (
        main(
            [
                "suite13-v2",
                "report",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(four_spec),
            ]
        )
        == 0
    )
    rep: Row = read_json(run / "report-v2.json")
    assert set(rep["workloads"]["general"]["arms"]) == {"target", "stock", "prior", "candidate"}
    assert "release" not in rep and "concurrency_paired" not in rep


def test_five_model_release_v2_live_cli_and_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
) -> None:
    assert fake_nvidia_smi.is_file()
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    root = tmp_path
    out, spec_path, manifest_data, _ = _realistic_five_way_fixture(
        root, fake_tokenizer, monkeypatch
    )
    run = root / "release-run"

    # Also verify uncompressed W1_M bitdraft and W1_M one_bit_competitor are accepted
    w1m_bd = _write_gguf(root / "alt/bd-w1m.gguf", "dflash", name="bitdraft", w1ax=2)
    w1m_comp = _write_gguf(root / "alt/comp-w1m.gguf", "dflash", name="one_bit_competitor", w1ax=2)
    alt = copy.deepcopy(manifest_data)
    alt["arms"]["bitdraft"] |= dict(
        path="alt/bd-w1m.gguf", sha256=sha256_file(w1m_bd), format="w1m", witness="w1m"
    )
    alt["arms"]["one_bit_competitor"] |= dict(
        path="alt/comp-w1m.gguf", sha256=sha256_file(w1m_comp), format="w1m_comp", witness="w1m"
    )
    alt_plan = release_plan(root, write_json(root / "alt-manifest.json", alt), v2=True)
    assert alt_plan.witnesses["bitdraft"] == "w1m"
    assert alt_plan.witnesses["one_bit_competitor"] == "w1m"

    def cli(action: str) -> int:
        return main(
            [
                "suite13-v2",
                action,
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )

    # Full live CLI execution for batch (40 sessions, real HTTP waves at B1/B2/B4/B8)
    assert cli("batch") == 0
    assert len(list((run / "batch").glob("*/seal.json"))) == 40
    # Verify legacy execute() forwarded ENV despite native_environment stripping ambient BITDRAFT_*
    assert _logged_bitdraft_env(run / "batch/b1-g0-target/server.log") == ENV
    # Verify target sessions never speculated and WSP/W1_M logs match per arm
    target_log = (run / "batch/b1-g0-target/server.log").read_text(encoding="utf-8")
    assert "DFlash exec_cropped active" not in target_log
    assert "W1_M fused" not in target_log and "WSP CUDA" not in target_log
    bd_log = (run / "batch/b1-g0-bitdraft/server.log").read_text(encoding="utf-8")
    assert "DFlash exec_cropped active" in bd_log
    assert "W1_M fused gate+up+swiglu+down_pack launched" in bd_log
    assert "WSP CUDA packed projections launched" in bd_log
    hp_log = (run / "batch/b1-g0-higher_precision/server.log").read_text(encoding="utf-8")
    assert "DFlash exec_cropped active" in hp_log
    assert "W1_M fused" not in hp_log and "WSP CUDA" not in hp_log
    hp_launch: Row = read_json(run / "batch/b1-g0-higher_precision/launch.json")
    assert "--spec-draft-shortlist" in hp_launch["argv"]

    # Full live CLI execution for public (25 balanced Latin-square sessions, 428 * 5 requests)
    assert cli("public") == 0
    assert len(list((run / "public").glob("*/seal.json"))) == 25

    # Generate report and verify byte-identical offline replay
    assert cli("report") == 0
    report_path = run / "report-v2.json"
    first_hash = sha256_file(report_path)
    assert cli("report") == 0
    assert sha256_file(report_path) == first_hash

    rep: Row = read_json(report_path)
    assert rep["schema"] == "bitdraft-1.3-nvfp4-report-v2"
    assert rep["scope"] == "five-model candidate v2 release comparison, no release verdict"
    assert rep["release"]["schema"] == RELEASE5_SCHEMA
    assert rep["release"]["manifest_sha256"] == sha256_file(spec_path)
    assert set(rep["release"]["arms"]) == set(RELEASE5_ARMS)
    assert rep["release"]["arms"]["bitdraft"]["gguf"]["wsp_version"] == 1
    assert rep["release"]["arms"]["higher_precision"]["gguf"]["wsp_version"] is None
    assert rep["release"]["arms"]["target"]["gguf"]["architecture"] == "qwen35"
    assert rep["release"]["arms"]["one_bit_competitor"]["gguf"]["ffn_weights"] == {
        "blk.0.ffn_gate.weight": "IQ1_S",
        "blk.0.ffn_up.weight": "IQ1_S",
        "blk.0.ffn_down.weight": "IQ1_S",
    }
    assert rep["bfcl_shape"] == {"public": {"complete_named_call": 72}}

    for scenario in ("general", "thinking", "sampled", "multi", "long", "agentic", "tools"):
        section = rep["workloads"][scenario]
        assert set(section["arms"]) == set(RELEASE5_ARMS)
        assert section["arms"]["target"]["proposed"] == 0
        assert section["arms"]["target"]["acceptance"] is None
        assert section["arms"]["stock"]["acceptance"] == pytest.approx(0.5)
        assert section["arms"]["higher_precision"]["acceptance"] == pytest.approx(0.75)
        assert section["arms"]["one_bit_competitor"]["acceptance"] == pytest.approx(0.6)
        assert section["arms"]["bitdraft"]["acceptance"] == pytest.approx(0.8)
        assert len(section["paired"]) == 20
        for key in (
            "bitdraft/target/speed",
            "bitdraft/stock/speed",
            "bitdraft/higher_precision/speed",
            "bitdraft/one_bit_competitor/speed",
            "bitdraft/stock/difference",
            "bitdraft/higher_precision/difference",
            "bitdraft/one_bit_competitor/difference",
            "one_bit_competitor/higher_precision/difference",
        ):
            assert key in section["paired"]
            ci = section["paired"][key]["ci95"]
            sim = section["paired"][key]["simultaneous95"]
            assert len(ci) == 2 and len(sim) == 2 and sim[0] <= ci[0] <= ci[1] <= sim[1]
        assert section["paired"]["bitdraft/target/speed"]["estimate"] == pytest.approx(
            section["arms"]["bitdraft"]["tps"] / section["arms"]["target"]["tps"]
        )
        assert section["paired"]["bitdraft/higher_precision/difference"][
            "estimate"
        ] == pytest.approx(0.05)
        assert section["paired"]["bitdraft/one_bit_competitor/difference"][
            "estimate"
        ] == pytest.approx(0.2)
    assert {
        k: v["arms"]["target"]["requests"] for k, v in rep["workloads"]["multi"]["sources"].items()
    } == {"speed": 16, "wildchat": 32}

    assert set(rep["concurrency"]) == {"1", "2", "4", "8"}
    assert set(rep["concurrency_paired"]) == {"1", "2", "4", "8"}
    for width in ("1", "2", "4", "8"):
        assert set(rep["concurrency"][width]) == set(RELEASE5_ARMS)
        assert len(rep["concurrency_paired"][width]) == 20
        assert rep["concurrency_paired"][width]["bitdraft/target/speed"][
            "estimate"
        ] == pytest.approx(
            rep["concurrency"][width]["bitdraft"]["tps"]
            / rep["concurrency"][width]["target"]["tps"]
        )
        assert rep["concurrency_paired"][width]["bitdraft/one_bit_competitor/difference"][
            "estimate"
        ] == pytest.approx(0.2)


def _reseal(folder: Path) -> None:
    write_json(
        folder / "seal.json",
        {p.name: sha256_file(p) for p in folder.iterdir() if p.is_file() and p.name != "seal.json"},
    )


def test_five_model_release_v2_negatives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: Path
) -> None:
    root = tmp_path
    out, spec_path, base_manifest, final = _realistic_five_way_fixture(
        root, fake_tokenizer, monkeypatch
    )
    pending = out / "workloads.json"
    run = root / "neg-run"

    def write_variant(name: str, mutate: object) -> Path:
        data_copy = copy.deepcopy(base_manifest)
        assert callable(mutate)
        mutate(data_copy)
        return write_json(root / f"bad-{name}.json", data_copy)

    # 1. Scope & isolation negatives
    with pytest.raises(ValueError, match="histories require target only"):
        main(
            [
                "suite13-v2",
                "histories",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
    for bad_stage in ("repeat", "reference"):
        with pytest.raises(ValueError, match="wrong scope"):
            main(
                [
                    "suite13-v2",
                    bad_stage,
                    str(root),
                    str(out),
                    "--run",
                    str(run),
                    "--release",
                    str(spec_path),
                ]
            )
    inventory(root, [pending, final], ["suite-public"])
    with pytest.raises(ValueError, match="quarantined"):
        main(
            [
                "suite13-v2",
                "public",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
    assert not run.exists()
    inventory(root, [pending, final], ["suite-dev"])

    # 2. Manifest schema & runtime pinning negatives
    for name, fn, match in (
        ("schema", lambda m: m.__setitem__("schema", "wrong"), "unsupported release manifest"),
        ("extra", lambda m: m.__setitem__("extra", 1), "unexpected release manifest"),
        ("rt-inputs", lambda m: m["runtime"].__setitem__("inputs", "0" * 64), "runtime inputs"),
        (
            "rt-server",
            lambda m: m["runtime"]["server"].__setitem__("sha256", "0" * 64),
            "runtime server",
        ),
        (
            "rt-source",
            lambda m: m["runtime"]["source"].__setitem__("sha256", "0" * 64),
            "runtime source",
        ),
        (
            "rt-verifier",
            lambda m: m["runtime"]["verifier"].__setitem__("sha256", "0" * 64),
            "runtime verifier",
        ),
        (
            "rt-libs",
            lambda m: m["runtime"]["libraries"].pop(BINS + "libmtmd.so"),
            "runtime libraries",
        ),
        ("rt-depth", lambda m: m["runtime"].__setitem__("depth", 4), "serving policy"),
        ("rt-consistent", lambda m: m["runtime"].__setitem__("consistent", 0), "serving policy"),
        (
            "rt-spec",
            lambda m: m["runtime"].__setitem__("speculation", "draft-mtp"),
            "serving policy",
        ),
    ):
        bad = write_variant(name, fn)
        with pytest.raises(ValueError, match=match):
            release_plan(root, bad, v2=True)

    # 3. Five-arm comparability, distinctness, target non-speculation & GGUF witness negatives
    mixed = _write_gguf(
        root / "mixed.gguf", "dflash", name="bitdraft", w1ax=2, wsp=1, extra_ffn=True
    )
    bad = write_variant(
        "mixed",
        lambda m: m["arms"]["bitdraft"].update(path="mixed.gguf", sha256=sha256_file(mixed)),
    )
    with pytest.raises(ValueError, match="unpacked"):
        release_plan(root, bad, v2=True)
    for invalid in (str(mixed), "../mixed.gguf"):
        bad = write_variant(
            "path", lambda m, value=invalid: m["arms"]["bitdraft"].update(path=value)
        )
        with pytest.raises(ValueError, match="invalid model path"):
            release_plan(root, bad, v2=True)
    bad = write_variant(
        "shortlist-path",
        lambda m: m["arms"]["higher_precision"]["shortlist"].update(path="../shortlist"),
    )
    with pytest.raises(ValueError, match="invalid shortlist path"):
        release_plan(root, bad, v2=True)
    # E03: reject external shortlist when model already has embedded shortlist, and misaligned sidecar
    bad = write_variant(
        "embedded-plus-external-sl",
        lambda m: m["arms"]["bitdraft"].update(
            shortlist=m["arms"]["higher_precision"]["shortlist"]
        ),
    )
    with pytest.raises(ValueError, match="embedded shortlist"):
        release_plan(root, bad, v2=True)
    bad_sl_file = root / "release-v2/unaligned.shortlist"
    bad_sl_file.write_bytes(b"\x01\x02\x03")
    bad = write_variant(
        "unaligned-sl",
        lambda m: m["arms"]["higher_precision"].update(
            shortlist=dict(path="release-v2/unaligned.shortlist", sha256=sha256_file(bad_sl_file))
        ),
    )
    with pytest.raises(ValueError, match="4-byte aligned"):
        release_plan(root, bad, v2=True)
    non_wsp_bd = _write_gguf(root / "neg/bd-w1m.gguf", "dflash", name="bitdraft", w1ax=2)
    wsp_hp = _write_gguf(root / "neg/hp-wsp.gguf", "dflash", name="hp", w1ax=2, wsp=1)
    for name, fn, match in (
        (
            "mislabeled-competitor",
            lambda m: m["arms"]["one_bit_competitor"].update(
                path=m["arms"]["higher_precision"]["path"],
                sha256=m["arms"]["higher_precision"]["sha256"],
            ),
            "unexpected GGUF FFN precision for one_bit_competitor",
        ),
        (
            "mislabeled-higher-precision",
            lambda m: m["arms"]["higher_precision"].update(
                path=m["arms"]["one_bit_competitor"]["path"],
                sha256=m["arms"]["one_bit_competitor"]["sha256"],
            ),
            "unexpected GGUF FFN precision for higher_precision",
        ),
        (
            "missing-arm",
            lambda m: m["arms"].pop("one_bit_competitor"),
            "five approved release arms",
        ),
        (
            "dup-hash",
            lambda m: (
                m["arms"]["higher_precision"].__setitem__("path", m["arms"]["stock"]["path"])
                or m["arms"]["higher_precision"].__setitem__("sha256", m["arms"]["stock"]["sha256"])
            ),
            "five release models must be distinct",
        ),
        (
            "target-witness",
            lambda m: m["arms"]["target"].__setitem__("witness", "dflash"),
            "target cannot speculate",
        ),
        (
            "target-shortlist",
            lambda m: m["arms"]["target"].__setitem__(
                "shortlist", m["arms"]["higher_precision"]["shortlist"]
            ),
            "target cannot speculate",
        ),
        (
            "target-wrong-hash",
            lambda m: m["arms"]["target"].__setitem__("sha256", "f" * 64),
            "pinned NVFP4",
        ),
        (
            "stock-shortlist",
            lambda m: m["arms"]["stock"].__setitem__(
                "shortlist", m["arms"]["higher_precision"]["shortlist"]
            ),
            "stock arm must stay untouched",
        ),
        (
            "ptq-control",
            lambda m: m["arms"]["one_bit_competitor"]["training"].__setitem__("mode", "ptq"),
            "not PTQ-only",
        ),
        (
            "wrong-teacher",
            lambda m: m["arms"]["higher_precision"]["training"].__setitem__(
                "teacher_sha256", "a" * 64
            ),
            "wrong teacher",
        ),
        (
            "corpus-mismatch",
            lambda m: m["arms"]["one_bit_competitor"]["training"].__setitem__(
                "corpus_sha256", "d" * 64
            ),
            "same pinned training corpus",
        ),
        (
            "same-run",
            lambda m: m["arms"]["one_bit_competitor"]["training"].__setitem__(
                "training_run", m["arms"]["bitdraft"]["training"]["training_run"]
            ),
            "separately trained",
        ),
        (
            "derived-from-bitdraft",
            lambda m: m["arms"]["one_bit_competitor"]["training"].__setitem__(
                "parent_model_sha256", m["arms"]["bitdraft"]["sha256"]
            ),
            "cannot be derived from another trained",
        ),
        (
            "wrong-precision-class",
            lambda m: m["arms"]["higher_precision"]["training"].__setitem__(
                "precision_class", "one_bit"
            ),
            "wrong precision class",
        ),
        (
            "bd-missing-wsp-marker",
            lambda m: (
                m["arms"]["bitdraft"].__setitem__("path", "neg/bd-w1m.gguf")
                or m["arms"]["bitdraft"].__setitem__("sha256", sha256_file(non_wsp_bd))
            ),
            "WSP GGUF",
        ),
        (
            "bd-w1m-has-wsp-marker",
            lambda m: m["arms"]["bitdraft"].__setitem__("witness", "w1m"),
            "without WSP",
        ),
        (
            "bd-plain-dflash",
            lambda m: m["arms"]["bitdraft"].__setitem__("witness", "dflash"),
            "invalid witness for bitdraft",
        ),
        (
            "hp-wsp-witness",
            lambda m: m["arms"]["higher_precision"].__setitem__("witness", "wsp"),
            "invalid witness for higher_precision",
        ),
        (
            "hp-wsp-gguf",
            lambda m: (
                m["arms"]["higher_precision"].__setitem__("path", "neg/hp-wsp.gguf")
                or m["arms"]["higher_precision"].__setitem__("sha256", sha256_file(wsp_hp))
            ),
            "standard DFlash",
        ),
        (
            "shortlist-bad-hash",
            lambda m: m["arms"]["higher_precision"]["shortlist"].__setitem__("sha256", "b" * 64),
            "shortlist pin failed",
        ),
        (
            "shortlist-aliases-model",
            lambda m: (
                m["arms"]["higher_precision"]["shortlist"].__setitem__(
                    "path", m["arms"]["stock"]["path"]
                )
                or m["arms"]["higher_precision"]["shortlist"].__setitem__(
                    "sha256", m["arms"]["stock"]["sha256"]
                )
            ),
            "shortlist cannot alias a model",
        ),
    ):
        bad = write_variant(name, fn)
        with pytest.raises(ValueError, match=match):
            release_plan(root, bad, v2=True)

    # 4. Runtime log witness, target speculation, session completeness & parity tampering negatives
    plan_obj = release_plan(root, spec_path, v2=True)
    tasks, proof = v2.expanded_roster(root, out, "batch")
    batch_tasks = panel(tasks, "batch")
    blocks = schedule_blocks(batch_tasks, list(plan_obj.models), "batch", five_way=True)
    libs_txt = (root / "suite13/sampler/library-maps.txt").read_text(encoding="utf-8")
    receipt = (
        dict(
            stage="batch",
            models=plan_obj.hashes,
            sampler=sha256_file(root / "suite13/sampler/result.json"),
            inputs=native.INPUT_HASH,
            release_schema=RELEASE5_SCHEMA,
            release_manifest=plan_obj.manifest_sha256,
            shortlists=plan_obj.shortlist_hashes,
            witnesses=plan_obj.witnesses,
            schedule=[
                dict(width=w, group=g, arms=ord_arms, count=len(blk), plan=json_sha256(blk))
                for w, g, blk, ord_arms in blocks
            ],
        )
        | proof
    )
    binding = json_sha256(receipt)
    write_json(run / "batch/run.json", receipt)
    for width, group, blk, ord_arms in blocks:
        for arm in ord_arms:
            folder = run / "batch" / f"b{width}-g{group}-{arm}"
            session(root, folder, arm, blk, width, binding, plan_obj.models)
            launch = read_json(folder / "launch.json")
            launch["argv"] = native.command(
                root, arm, plan_obj.models, 9999, width, plan_obj.shortlists[arm]
            )
            write_json(folder / "launch.json", launch)
            (folder / "library-maps.txt").write_text(libs_txt, encoding="utf-8")
            log_lines = [
                line
                for line in (folder / "server.log").read_text(encoding="utf-8").splitlines()
                if not line.startswith(("W1_M fused", "WSP CUDA"))
            ]
            if plan_obj.witnesses[arm] in ("w1m", "wsp"):
                log_lines.insert(2, "W1_M fused gate+up+swiglu+down_pack launched")
            if plan_obj.witnesses[arm] == "wsp":
                log_lines.insert(3, "WSP CUDA packed projections launched")
            (folder / "server.log").write_text("\n".join(log_lines), encoding="utf-8")
            _reseal(folder)
    assert (
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
        == 0
    )

    def replay_batch() -> int:
        return main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )

    # 4a. Missing WSP kernel log on WSP bitdraft arm
    bd_dir = run / "batch/b1-g0-bitdraft"
    bd_log_orig = (bd_dir / "server.log").read_text(encoding="utf-8")
    (bd_dir / "server.log").write_text(
        bd_log_orig.replace("WSP CUDA packed projections launched\n", ""), encoding="utf-8"
    )
    _reseal(bd_dir)
    with pytest.raises(ValueError, match="wrong kernel"):
        replay_batch()
    (bd_dir / "server.log").write_text(bd_log_orig, encoding="utf-8")
    _reseal(bd_dir)

    # 4b. Unexpected W1_M kernel log on higher_precision arm
    hp_dir = run / "batch/b1-g0-higher_precision"
    hp_log_orig = (hp_dir / "server.log").read_text(encoding="utf-8")
    (hp_dir / "server.log").write_text(
        hp_log_orig + "\nW1_M fused gate+up+swiglu+down_pack launched\n", encoding="utf-8"
    )
    _reseal(hp_dir)
    with pytest.raises(ValueError, match="wrong kernel"):
        replay_batch()
    (hp_dir / "server.log").write_text(hp_log_orig, encoding="utf-8")
    _reseal(hp_dir)

    # 4c. Target log claiming DFlash active or W1_M kernel
    t_dir = run / "batch/b1-g0-target"
    t_log_orig = (t_dir / "server.log").read_text(encoding="utf-8")
    (t_dir / "server.log").write_text(
        t_log_orig + "\nDFlash exec_cropped active\n", encoding="utf-8"
    )
    _reseal(t_dir)
    with pytest.raises(ValueError, match="slot or draft mismatch"):
        replay_batch()
    (t_dir / "server.log").write_text(
        t_log_orig + "\nW1_M fused gate+up+swiglu+down_pack launched\n", encoding="utf-8"
    )
    _reseal(t_dir)
    with pytest.raises(ValueError, match="wrong kernel"):
        replay_batch()
    (t_dir / "server.log").write_text(t_log_orig, encoding="utf-8")
    _reseal(t_dir)

    # 4d. Target response claiming draft_n > 0
    t_w1 = t_dir / "1.json"
    t_w1_orig = t_w1.read_bytes()
    t_w1_data: Row = read_json(t_w1)
    t_w1_data["rows"][0]["response"]["timings"]["draft_n"] = 2
    t_w1_data["rows"][0]["response"]["timings"]["draft_n_accepted"] = 1
    write_json(t_w1, t_w1_data, indent=None)
    _reseal(t_dir)
    with pytest.raises(ValueError, match="draft counters inconsistent"):
        replay_batch()
    t_w1.write_bytes(t_w1_orig)
    _reseal(t_dir)

    # 4e. B2 draft count drift from B1 on one_bit_competitor
    b2_dir = run / "batch/b2-g0-one_bit_competitor"
    b2_w1 = b2_dir / "1.json"
    b2_w1_orig = b2_w1.read_bytes()
    b2_log_orig = (b2_dir / "server.log").read_text(encoding="utf-8")
    extra_wave = b2_dir / "999.json"
    extra_wave.write_bytes(b2_w1_orig)
    _reseal(b2_dir)
    with pytest.raises(ValueError, match="unexpected wave"):
        replay_batch()
    extra_wave.unlink()
    lines = b2_log_orig.splitlines()
    early = [i for i, text in enumerate(lines) if "#acc tokens =" in text][1]
    lines[early] = lines[early].split("#gen tokens =")[0] + "#gen tokens = 0, #acc tokens = 0"
    (b2_dir / "server.log").write_text("\n".join(lines), encoding="utf-8")
    _reseal(b2_dir)
    with pytest.raises(ValueError, match="non-monotonic"):
        replay_batch()
    (b2_dir / "server.log").write_text(b2_log_orig, encoding="utf-8")
    _reseal(b2_dir)
    b2_data: Row = read_json(b2_w1)
    b2_data["rows"][0]["response"]["timings"]["draft_n_accepted"] = 0
    write_json(b2_w1, b2_data, indent=None)
    # Also update log counter so it passes wave counter check and hits B1 count parity check!
    fixed_lines = []
    seen = 0
    for line in b2_log_orig.splitlines():
        if "#acc tokens =" in line:
            seen += 1
            if seen >= 2:
                parts = line.rsplit("#acc tokens = ", 1)
                line = f"{parts[0]}#acc tokens = {int(parts[1]) - 1}"
        fixed_lines.append(line)
    (b2_dir / "server.log").write_text("\n".join(fixed_lines), encoding="utf-8")
    _reseal(b2_dir)
    with pytest.raises(ValueError, match="B1 counts changed"):
        replay_batch()
    b2_w1.write_bytes(b2_w1_orig)
    (b2_dir / "server.log").write_text(b2_log_orig, encoding="utf-8")
    _reseal(b2_dir)

    # 4f. Greedy output mismatch on bitdraft vs target
    bd_w1 = bd_dir / "1.json"
    bd_w1_orig = bd_w1.read_bytes()
    bd_w1_data: Row = read_json(bd_w1)
    bd_w1_data["rows"][0]["response"]["tokens"] = [1, 99]
    write_json(bd_w1, bd_w1_data, indent=None)
    _reseal(bd_dir)
    with pytest.raises(ValueError, match="greedy mismatch"):
        replay_batch()
    bd_w1.write_bytes(bd_w1_orig)
    _reseal(bd_dir)

    # 4g. Tampered manifest after stage creation
    altered_manifest = write_variant(
        "changed-run-id",
        lambda m: m["arms"]["bitdraft"]["training"].__setitem__("training_run", "other-run"),
    )
    with pytest.raises(ValueError, match="stage changed"):
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(altered_manifest),
            ]
        )

    # 4h. Tampered runtime library on disk
    lib_file = root / (BINS + "libmtmd.so")
    lib_orig = lib_file.read_bytes()
    lib_file.write_bytes(lib_orig + b"x")
    with pytest.raises(ValueError, match="runtime pin failed"):
        release_plan(root, spec_path, v2=True)
    with pytest.raises(ValueError, match="pin failed"):
        replay_batch()
    lib_file.write_bytes(lib_orig)

    # 4i. Stray extra session directory in run/batch/
    stray = run / "batch/b1-g9-extra"
    stray.mkdir()
    with pytest.raises(ValueError, match="unexpected or missing session"):
        replay_batch()
    stray.rmdir()
    assert replay_batch() == 0


def test_audit_sources_retains_accepted_duplicate_id_trajectory(
    tmp_path: Path, fake_tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retained_inputs(tmp_path, {}, monkeypatch)
    first: Row = dict(
        id="swe-rebench-dup",
        group="repository:org/repo",
        category="agentic",
        family="openhands",
        subject="repository",
        source="swe-rebench",
        source_key="org__repo-1",
        split="repository:org/repo",
        messages=[data.user("first trajectory " + ("a " * 6144))],
    )
    second: Row = dict(
        id="swe-rebench-dup",
        group="repository:org/repo",
        category="agentic",
        family="openhands",
        subject="repository",
        source="swe-rebench",
        source_key="org__repo-1",
        split="repository:org/repo",
        messages=[data.user("second longer trajectory " + ("b " * 9000))],
    )
    with Tokenizer(fake_tokenizer, tmp_path / "model", tmp_path / "log") as tok:
        audit = data.Audit(tmp_path, tok)
        audit.fill([first, second], "agentic", 1, "public", "agentic")
    assert len(audit.tasks) == 1
    chosen = audit.sources["swe-rebench-dup"]
    assert chosen["messages"] == first["messages"]
    wl = candidate.workload(audit.tasks[0], chosen)
    assert wl["messages"] == first["messages"]
    assert wl["ancestry"]["token_sha256"] == canonical_identity(
        dict(tokens=audit.tasks[0]["tokens"])
    )


def _attach_manifest_runtime(
    root: Path, base_manifest: Row, *, name: str = "runtime-v15"
) -> tuple[Path, Path, Row]:
    rt_root = root / name
    bin_dir = rt_root / "build/bin"
    server = _write_realistic_server(bin_dir / "llama-server")
    lib_names = (
        "libggml-base.so.0.28.0",
        "libggml-cpu.so.0.28.0",
        "libggml-cuda.so.0.28.0",
        "libggml.so.0.28.0",
        "libllama-common.so.0.8.0",
        "libllama-server-impl.so",
        "libllama.so.0.8.0",
        "libmtmd.so.0.8.0",
    )
    lib_paths: list[Path] = []
    for lib_name in lib_names:
        lib_path = bin_dir / lib_name
        lib_path.write_bytes(b"ELF-v15-" + lib_name.encode("utf-8") + b"\x00" * 4096)
        lib_paths.append(lib_path)
    (bin_dir / "libggml-base.so").symlink_to("libggml-base.so.0.28.0")
    (bin_dir / "libllama.so").symlink_to("libllama.so.0.8.0")

    cmake_cache = rt_root / "build/CMakeCache.txt"
    cmake_cache.write_text("CMAKE_BUILD_TYPE:STRING=Release\n", encoding="utf-8")
    source_bundle = rt_root / "manifest/source.tar.gz"
    source_bundle.parent.mkdir(parents=True, exist_ok=True)
    source_bundle.write_bytes(b"tar-gz-fixture-" + name.encode("utf-8"))
    source_checkout = rt_root / "source"
    source_checkout.mkdir(parents=True, exist_ok=True)

    runtime_manifest = write_json(
        rt_root / "manifest/runtime.json",
        dict(
            status="observed",
            source_checkout=str(source_checkout.resolve()),
            build_dir=str((rt_root / "build").resolve()),
            source_commit="fffc2848460bfb4e58c6fcb31760d9f3f3c9523d",
            source_bundle=file_ref(source_bundle),
            cmake_cache=file_ref(cmake_cache),
            artifacts=[file_ref(server), *[file_ref(p) for p in lib_paths]],
            qualification="fixture runtime manifest",
        ),
    )

    verifier = rt_root / "helpers/bin/binary-verifier-test"
    verifier.parent.mkdir(parents=True, exist_ok=True)
    verifier.write_bytes(b"ELF-verifier-" + name.encode("utf-8"))

    sampler_dir = rt_root / "sampler"
    sampler_libs = [p for p in lib_paths if not p.name.startswith(("libmtmd", "libllama-server"))]
    write_json(
        sampler_dir / "specification.json",
        dict(
            schema=1,
            device="cuda",
            trials=10000,
            source=file_ref(runtime_manifest),
            binary=file_ref(verifier),
            target=file_ref(root / MODELS["target"]),
            libraries=[file_ref(p) for p in sampler_libs],
        ),
    )
    receipt = _qualification(
        dict(
            target=file_ref(root / MODELS["target"]),
            source=file_ref(runtime_manifest),
        )
    ) | dict(
        library_sha256={p.name: sha256_file(p) for p in sampler_libs},
        verifier_sha256=sha256_file(verifier),
    )
    for stem in ("stdout", "result"):
        write_json(sampler_dir / f"{stem}.json", receipt)
    (sampler_dir / "library-maps.txt").write_text(
        "\n".join(f"0000-0001 r-xp 0000 00:00 1 {p.resolve()}" for p in [verifier, *sampler_libs])
        + "\n",
        encoding="utf-8",
    )

    rel_manifest = copy.deepcopy(base_manifest)
    rel_manifest["runtime"] = dict(
        inputs=native.INPUT_HASH,
        manifest=dict(
            path=runtime_manifest.relative_to(root).as_posix(),
            sha256=sha256_file(runtime_manifest),
        ),
        sampler=dict(
            path=(sampler_dir / "result.json").relative_to(root).as_posix(),
            sha256=sha256_file(sampler_dir / "result.json"),
        ),
        source=dict(
            path=source_bundle.relative_to(root).as_posix(),
            sha256=sha256_file(source_bundle),
        ),
        server=dict(
            path=server.relative_to(root).as_posix(),
            sha256=sha256_file(server),
        ),
        verifier=dict(
            path=verifier.relative_to(root).as_posix(),
            sha256=sha256_file(verifier),
        ),
        libraries={p.relative_to(root).as_posix(): sha256_file(p) for p in lib_paths},
        env=runtime_env_matrix(),
        consistent=32,
        context=32768,
        depth=3,
        shortlist_request_rows=2048,
        kv_type="f16",
        speculation="draft-dflash",
    )
    spec_path = write_json(root / f"release-{name}.json", rel_manifest)
    return runtime_manifest, spec_path, rel_manifest


def _logged_bitdraft_env(server_log: Path) -> dict[str, str]:
    import json

    for line in server_log.read_text(encoding="utf-8").splitlines():
        if line.startswith("BITDRAFT_ENV="):
            parsed = record(json.loads(line.removeprefix("BITDRAFT_ENV=")))
            return {k: str(v) for k, v in parsed.items()}
    raise AssertionError(f"missing BITDRAFT_ENV line in {server_log}")


def test_five_model_release_v2_manifest_runtime_live_and_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
) -> None:
    assert fake_nvidia_smi.is_file()
    for key in list(ENV) + [
        "BITDRAFT_GPU_TOP1",
        "BITDRAFT_PACK_DRAFT",
        "BITDRAFT_PACK_FA_CONSISTENT",
        "BITDRAFT_PACK_WSP_CONSISTENT",
    ]:
        monkeypatch.delenv(key, raising=False)

    root = tmp_path
    out, _, base_manifest, _ = _realistic_five_way_fixture(root, fake_tokenizer, monkeypatch)
    runtime_manifest, spec_path, rel_manifest = _attach_manifest_runtime(root, base_manifest)

    # Shorthand "env": "qualified" is also accepted and resolves to the exact matrix
    shorthand = copy.deepcopy(rel_manifest)
    shorthand["runtime"]["env"] = "qualified"
    shorthand_plan = release_plan(root, write_json(root / "shorthand.json", shorthand), v2=True)
    assert shorthand_plan.runtime is not None
    assert shorthand_plan.runtime.manifest_sha256 == sha256_file(runtime_manifest)

    run = root / "release-v15-run"
    assert (
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
                "--runtime",
                str(runtime_manifest),
            ]
        )
        == 0
    )
    assert len(list((run / "batch").glob("*/seal.json"))) == 40

    # Verify spawned server subprocesses actually received the exact qualified_runtime_env
    # E01: batch B1 speculative uses consistent_fa=True while batch B1 target does not
    assert _logged_bitdraft_env(run / "batch/b1-g0-target/server.log") == qualified_runtime_env(
        1, speculative=False
    )
    assert _logged_bitdraft_env(run / "batch/b1-g0-bitdraft/server.log") == qualified_runtime_env(
        1, speculative=True, consistent_fa=True
    )
    assert _logged_bitdraft_env(run / "batch/b4-g0-target/server.log") == qualified_runtime_env(
        4, speculative=False
    )
    assert _logged_bitdraft_env(run / "batch/b4-g0-bitdraft/server.log") == qualified_runtime_env(
        4, speculative=True
    )

    # Verify cryptographic bindings in run.json, complete.json, and launch.json
    bundle = load_runtime_manifest(runtime_manifest)
    sampler_sha = sha256_file(bundle.sampler_dir / "result.json")
    batch_run: Row = read_json(run / "batch/run.json")
    assert batch_run["sampler"] == sampler_sha
    assert batch_run["runtime"]["manifest_sha256"] == bundle.manifest_sha256
    assert batch_run["runtime"]["server_sha256"] == bundle.server_sha256
    assert batch_run["runtime"]["verifier_sha256"] == bundle.verifier_sha256
    assert batch_run["runtime"]["libraries"] == bundle.library_hashes
    assert batch_run["runtime"]["env"] == runtime_env_matrix()
    assert read_json(run / "batch/complete.json")["code_sha256"] == code_digest()

    b4_bd_launch: Row = read_json(run / "batch/b4-g0-bitdraft/launch.json")
    assert b4_bd_launch["argv"][0] == str(bundle.server)
    assert b4_bd_launch["env"] == qualified_runtime_env(4, speculative=True)
    assert b4_bd_launch["runtime"] == bundle.launch_binding(sampler_sha)

    # Execute public without repeating --runtime (manifest is bound inside spec_path)
    assert (
        main(
            [
                "suite13-v2",
                "public",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
        == 0
    )
    assert len(list((run / "public").glob("*/seal.json"))) == 25
    # E01: ordinary public B1 speculative does NOT set BITDRAFT_PACK_FA_CONSISTENT
    assert _logged_bitdraft_env(run / "public/b1-g0-bitdraft/server.log") == qualified_runtime_env(
        1, speculative=True, consistent_fa=False
    )
    assert read_json(run / "public/complete.json")["code_sha256"] == code_digest()

    # Report works both with and without --runtime and is byte-identical
    assert (
        main(
            [
                "suite13-v2",
                "report",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
        == 0
    )
    report_path = run / "report-v2.json"
    first_hash = sha256_file(report_path)
    assert (
        main(
            [
                "suite13-v2",
                "report",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
                "--runtime",
                str(runtime_manifest),
            ]
        )
        == 0
    )
    assert sha256_file(report_path) == first_hash
    rep: Row = read_json(report_path)
    assert rep["release"]["runtime"]["manifest"]["sha256"] == bundle.manifest_sha256
    assert rep["release"]["runtime"]["sampler"]["sha256"] == sampler_sha
    assert rep["release"]["runtime"]["server"]["sha256"] == bundle.server_sha256
    assert set(rep["concurrency_paired"]) == {"1", "2", "4", "8"}

    # Verify --runtime also works cleanly on 4-way suite13-v2 batch/public/report via runtime_scope
    prior = _write_gguf(root / "four-v15/prior.gguf", "dflash", name="prior")
    cand = _write_gguf(root / "four-v15/cand.gguf", "dflash", name="cand")
    four_spec = write_json(
        root / "release-4way-v15.json",
        dict(
            prior=dict(path="four-v15/prior.gguf", sha256=sha256_file(prior)),
            candidate=dict(path="four-v15/cand.gguf", sha256=sha256_file(cand)),
        ),
    )
    run4 = root / "run-4way-v15"
    for action in ("batch", "public", "report"):
        assert (
            main(
                [
                    "suite13-v2",
                    action,
                    str(root),
                    str(out),
                    "--run",
                    str(run4),
                    "--release",
                    str(four_spec),
                    "--runtime",
                    str(runtime_manifest),
                ]
            )
            == 0
        )
    # Replaying/reporting the manifest-bound 4-way run without --runtime must fail closed
    with pytest.raises(ValueError, match="stage changed"):
        main(
            [
                "suite13-v2",
                "report",
                str(root),
                str(out),
                "--run",
                str(run4),
                "--release",
                str(four_spec),
            ]
        )


def test_manifest_runtime_fail_closed_negatives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
) -> None:
    assert fake_nvidia_smi.is_file()
    for key in list(ENV) + [
        "BITDRAFT_GPU_TOP1",
        "BITDRAFT_PACK_DRAFT",
        "BITDRAFT_PACK_PROCESS",
        "BITDRAFT_PACK_FA_CONSISTENT",
        "BITDRAFT_PACK_WSP_CONSISTENT",
    ]:
        monkeypatch.delenv(key, raising=False)

    root = tmp_path
    out, legacy_spec, base_manifest, _ = _realistic_five_way_fixture(
        root, fake_tokenizer, monkeypatch
    )
    runtime_manifest, spec_path, rel_manifest = _attach_manifest_runtime(root, base_manifest)
    other_runtime, _, _ = _attach_manifest_runtime(root, base_manifest, name="runtime-other")

    # 1. CLI / spec cross-checks
    with pytest.raises(ValueError, match="histories use the pinned suite13 runtime"):
        main(
            [
                "suite13-v2",
                "histories",
                str(root),
                str(out),
                "--run",
                str(root / "bad-hist"),
                "--runtime",
                str(runtime_manifest),
            ]
        )
    with pytest.raises(ValueError, match="--runtime disagrees with release manifest"):
        release_plan(root, spec_path, v2=True, runtime=other_runtime)
    with pytest.raises(ValueError, match="release manifest pins legacy runtime"):
        release_plan(root, legacy_spec, v2=True, runtime=runtime_manifest)

    # 2. p1f0 and mismatched env checks in release spec
    def write_variant(tag: str, mutate: object) -> Path:
        copy_m = copy.deepcopy(rel_manifest)
        assert callable(mutate)
        mutate(copy_m)
        return write_json(root / f"bad-rt-{tag}.json", copy_m)

    for tag, fn, match in (
        (
            "p1f0-fa",
            lambda m: m["runtime"]["env"]["batch_draft"].__setitem__(
                "BITDRAFT_PACK_FA_CONSISTENT", "0"
            ),
            "unsafe p1f0",
        ),
        (
            "p1f0-wsp",
            lambda m: m["runtime"]["env"]["batch_draft"].__setitem__(
                "BITDRAFT_PACK_WSP_CONSISTENT", "0"
            ),
            "unsafe p1f0",
        ),
        (
            "p1f0-flat",
            lambda m: m["runtime"].__setitem__(
                "env", {"BITDRAFT_PACK_DRAFT": "1", "BITDRAFT_PACK_FA_CONSISTENT": "0"}
            ),
            "unsafe p1f0",
        ),
        (
            "legacy-env",
            lambda m: m["runtime"].__setitem__("env", dict(ENV)),
            "qualified runtime env",
        ),
        (
            "wrong-single-env",
            lambda m: m["runtime"]["env"]["single"].__setitem__("BITDRAFT_GPU_TOP1", "0"),
            "runtime environment mismatch",
        ),
        (
            "wrong-batch-b1-env",
            lambda m: m["runtime"]["env"]["batch_b1_draft"].__setitem__(
                "BITDRAFT_PACK_FA_CONSISTENT", "0"
            ),
            "runtime environment mismatch",
        ),
        (
            "wrong-manifest-sha",
            lambda m: m["runtime"]["manifest"].__setitem__("sha256", "0" * 64),
            "runtime manifest sha256 mismatch",
        ),
        (
            "wrong-sampler-sha",
            lambda m: m["runtime"]["sampler"].__setitem__("sha256", "0" * 64),
            "runtime sampler pin mismatch",
        ),
        (
            "wrong-server-sha",
            lambda m: m["runtime"]["server"].__setitem__("sha256", "0" * 64),
            "runtime server pin mismatch",
        ),
        (
            "missing-lib",
            lambda m: m["runtime"]["libraries"].pop("runtime-v15/build/bin/libmtmd.so.0.8.0"),
            "runtime libraries pin mismatch",
        ),
    ):
        bad = write_variant(tag, fn)
        with pytest.raises(ValueError, match=match):
            release_plan(root, bad, v2=True)

    # 3. Instrumented runtime & symlink in runtime.json rejected
    rt_orig_bytes = runtime_manifest.read_bytes()
    rt_data = read_json(runtime_manifest)
    write_json(runtime_manifest, rt_data | dict(verification_trace=True))
    with pytest.raises(ValueError, match="instrumented runtime"):
        load_runtime_manifest(runtime_manifest)
    symlink_artifacts = copy.deepcopy(rt_data)
    symlink_lib = root / "runtime-v15/build/bin/libggml-base.so"
    sequence(symlink_artifacts["artifacts"])[1] = dict(
        path=str(symlink_lib),
        sha256=sha256_file(symlink_lib),
        bytes=symlink_lib.stat().st_size,
    )
    write_json(runtime_manifest, symlink_artifacts)
    with pytest.raises(ValueError, match="symlink not allowed"):
        load_runtime_manifest(runtime_manifest)
    runtime_manifest.write_bytes(rt_orig_bytes)

    # 4. Tampered llama-server, shared library, verifier, source bundle on disk
    bundle = load_runtime_manifest(runtime_manifest)
    for target_file, match in (
        (bundle.server, "size mismatch|sha256 mismatch"),
        (root / "runtime-v15/build/bin/libggml-cuda.so.0.28.0", "size mismatch|sha256 mismatch"),
        (bundle.verifier, "size mismatch|sha256 mismatch"),
        (bundle.source_bundle, "size mismatch|sha256 mismatch"),
    ):
        orig = target_file.read_bytes()
        target_file.write_bytes(orig + b"tampered")
        with pytest.raises(ValueError, match=match):
            load_runtime_manifest(runtime_manifest)
        target_file.write_bytes(orig)

    # 5. Tampered sampler receipt / specification / library-maps / stdout
    sampler_dir = bundle.sampler_dir
    res_path = sampler_dir / "result.json"
    res_orig = res_path.read_bytes()
    for field, value, match in (
        ("runtime_source_sha256", "0" * 64, "unbound CUDA result"),
        ("target_sha256", "0" * 64, "unbound CUDA result"),
        ("verifier_sha256", "0" * 64, "unbound CUDA result"),
        ("library_sha256", {"libggml-base.so.0.28.0": "0" * 64}, "unbound CUDA result"),
    ):
        tampered = read_json(res_path) | {field: value}
        write_json(res_path, tampered)
        with pytest.raises(ValueError, match=match):
            qualification(root, sampler_dir, runtime=bundle)
        res_path.write_bytes(res_orig)

    stdout_path = sampler_dir / "stdout.json"
    stdout_orig = stdout_path.read_bytes()
    write_json(stdout_path, read_json(stdout_path) | dict(eos_stopped=False))
    with pytest.raises(ValueError, match="sampler stdout differs"):
        qualification(root, sampler_dir, runtime=bundle)
    stdout_path.write_bytes(stdout_orig)

    maps_path = sampler_dir / "library-maps.txt"
    maps_orig = maps_path.read_bytes()
    maps_path.write_text(
        "\n".join(
            line
            for line in maps_orig.decode("utf-8").splitlines()
            if "libggml-cuda.so.0.28.0" not in line
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unbound CUDA result"):
        qualification(root, sampler_dir, runtime=bundle)
    maps_path.write_bytes(maps_orig)

    # E09: mismatched sampler trials in specification.json rejected
    spec_sampler_path = sampler_dir / "specification.json"
    spec_sampler_orig = spec_sampler_path.read_bytes()
    write_json(spec_sampler_path, read_json(spec_sampler_path) | dict(trials=20000))
    with pytest.raises(ValueError, match="distribution test"):
        qualification(root, sampler_dir, runtime=bundle)
    spec_sampler_path.write_bytes(spec_sampler_orig)

    # 6. Ambient p1f0 / mismatched env rejected at execution time
    tasks, _ = v2.expanded_roster(root, out, "batch")
    batch_tasks = panel(tasks, "batch")[:4]
    sampler_sha = qualification(root, sampler_dir, runtime=bundle)
    monkeypatch.setenv("BITDRAFT_PACK_FA_CONSISTENT", "0")
    with pytest.raises(ValueError, match="unsafe p1f0"):
        native.execute(
            root,
            root / "exec-p1f0",
            "bitdraft",
            release_plan(root, spec_path, v2=True).models,
            batch_tasks,
            2,
            runtime=bundle,
            sampler_sha256=sampler_sha,
        )
    monkeypatch.delenv("BITDRAFT_PACK_FA_CONSISTENT")
    monkeypatch.setenv("BITDRAFT_GPU_TOP1", "0")
    with pytest.raises(ValueError, match="mismatched ambient runtime environment"):
        native.execute(
            root,
            root / "exec-bad-env",
            "bitdraft",
            release_plan(root, spec_path, v2=True).models,
            batch_tasks,
            2,
            runtime=bundle,
            sampler_sha256=sampler_sha,
        )
    monkeypatch.delenv("BITDRAFT_GPU_TOP1")

    # 7. Session-level tamper checks (p1f0 launch.json & missing library-maps entry)
    run = root / "neg-v15-run"
    assert (
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
        == 0
    )
    b2_bd = run / "batch/b2-g0-bitdraft"
    launch_path = b2_bd / "launch.json"
    launch_orig = launch_path.read_bytes()
    tampered_launch = read_json(launch_path)
    record(tampered_launch["env"])["BITDRAFT_PACK_FA_CONSISTENT"] = "0"
    write_json(launch_path, tampered_launch)
    _reseal(b2_bd)
    with pytest.raises(ValueError, match="unsafe p1f0"):
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
    launch_path.write_bytes(launch_orig)
    _reseal(b2_bd)

    sess_maps = b2_bd / "library-maps.txt"
    sess_maps_orig = sess_maps.read_bytes()
    sess_maps.write_text(
        "\n".join(
            line
            for line in sess_maps_orig.decode("utf-8").splitlines()
            if "libmtmd.so.0.8.0" not in line
        )
        + "\n",
        encoding="utf-8",
    )
    _reseal(b2_bd)
    with pytest.raises(ValueError, match="process or library failure"):
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
    sess_maps.write_bytes(sess_maps_orig)
    _reseal(b2_bd)

    # 8. E05 C++ runtime-v15 log witness negatives & E09 code_sha256 tamper
    b2_log = b2_bd / "server.log"
    b2_log_orig = b2_log.read_text(encoding="utf-8")
    for mutated, match in (
        (
            "\n".join(
                line for line in b2_log_orig.splitlines() if "BITDRAFT_GPU_TOP1 summary" not in line
            ),
            "BITDRAFT_GPU_TOP1 summary",
        ),
        (
            b2_log_orig.replace("fallback_nonfinite_batches=0", "fallback_nonfinite_batches=1"),
            "nonfinite/unsupported",
        ),
        (
            b2_log_orig.replace("fallback_unsupported_batches=0", "fallback_unsupported_batches=1"),
            "nonfinite/unsupported",
        ),
        (
            "\n".join(
                line for line in b2_log_orig.splitlines() if "BITDRAFT_PACK_FA summary" not in line
            ),
            "BITDRAFT_PACK_FA",
        ),
        (
            b2_log_orig.replace("compact_batches=8", "compact_batches=0"),
            "zero compact_batches",
        ),
        (
            b2_log_orig.replace("compact_rows=26", "compact_rows=0"),
            "zero compact_batches or compact_rows",
        ),
        (
            b2_log_orig.replace("nostreamk_calls=12", "nostreamk_calls=0"),
            "BITDRAFT_PACK_FA",
        ),
        (
            b2_log_orig.replace("fused_calls=12", "fused_calls=0"),
            "BITDRAFT_PACK_WSP",
        ),
        (
            b2_log_orig.replace("consistent_kept=12", "consistent_kept=0"),
            "BITDRAFT_PACK_WSP",
        ),
        (
            b2_log_orig.replace("proc_calls=10", "proc_calls=0"),
            "BITDRAFT_PACK_SPEC",
        ),
        (
            b2_log_orig.replace("draft_equal_ubatches=4", "draft_equal_ubatches=0"),
            "BITDRAFT_PACK_KV",
        ),
        (
            "\n".join(
                line for line in b2_log_orig.splitlines() if "BITDRAFT_PACK_KV summary" not in line
            ),
            "BITDRAFT_PACK_KV",
        ),
        (
            "\n".join(
                line
                for line in b2_log_orig.splitlines()
                if "BITDRAFT_PACK_SPEC summary" not in line
            ),
            "BITDRAFT_PACK_SPEC",
        ),
        (
            "\n".join(
                line for line in b2_log_orig.splitlines() if "BITDRAFT_PACK_WSP summary" not in line
            ),
            "BITDRAFT_PACK_WSP",
        ),
        (
            "\n".join(
                line
                for line in b2_log_orig.splitlines()
                if "BITDRAFT_PACK_SPEC summary" not in line
                and "BITDRAFT_PACK_KV summary" not in line
            ),
            "concurrent packing witness",
        ),
        (
            b2_log_orig.replace("fa_wide4=0", "fa_wide4=1"),
            "nonzero fa_wide4",
        ),
    ):
        b2_log.write_text(mutated, encoding="utf-8")
        _reseal(b2_bd)
        with pytest.raises(ValueError, match=match):
            main(
                [
                    "suite13-v2",
                    "batch",
                    str(root),
                    str(out),
                    "--run",
                    str(run),
                    "--release",
                    str(spec_path),
                ]
            )
    # Sampled fallback_ineligible_batches > 0 is explicitly permitted
    b2_log.write_text(
        b2_log_orig.replace("fallback_ineligible_batches=2", "fallback_ineligible_batches=427"),
        encoding="utf-8",
    )
    _reseal(b2_bd)
    # Re-pin complete.json with new session seal for positive replay check
    complete_path = run / "batch/complete.json"
    complete_orig = complete_path.read_bytes()
    comp_data = read_json(complete_path)
    record(comp_data["sessions"])["b2-g0-bitdraft"] = sha256_file(b2_bd / "seal.json")
    write_json(complete_path, comp_data)
    assert (
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
        == 0
    )
    # Tampered code_sha256 in complete.json fails closed
    write_json(complete_path, comp_data | dict(code_sha256="0" * 64))
    with pytest.raises(ValueError, match="result changed"):
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
    b2_log.write_text(b2_log_orig, encoding="utf-8")
    _reseal(b2_bd)
    complete_path.write_bytes(complete_orig)
    assert (
        main(
            [
                "suite13-v2",
                "batch",
                str(root),
                str(out),
                "--run",
                str(run),
                "--release",
                str(spec_path),
            ]
        )
        == 0
    )

    # E05 pure-sampled GPU_TOP1 fallback boundary: 0 compact + 0 ineligible fails, >0 ineligible passes
    sampled_env = qualified_runtime_env(1, speculative=True)
    native._verify_v15_log_witnesses(
        "BITDRAFT_GPU_TOP1 summary enabled=1 compact_batches=0 compact_rows=0 "
        "fallback_nonfinite_batches=0 fallback_ineligible_batches=12 fallback_unsupported_batches=0",
        sampled_env,
        1,
        True,
        "w1m",
        has_greedy=False,
    )
    with pytest.raises(ValueError, match="zero compact and ineligible"):
        native._verify_v15_log_witnesses(
            "BITDRAFT_GPU_TOP1 summary enabled=1 compact_batches=0 compact_rows=0 "
            "fallback_nonfinite_batches=0 fallback_ineligible_batches=0 fallback_unsupported_batches=0",
            sampled_env,
            1,
            True,
            "w1m",
            has_greedy=False,
        )

    # E09: interrupted v15 stage cannot resume after code_sha256 changes (no mixed-code sessions!)
    partial_run = root / "partial-v15-run"
    partial_batch = partial_run / "batch"
    partial_batch.mkdir(parents=True)
    orig_run_doc = read_json(run / "batch/run.json")
    assert orig_run_doc["code_sha256"] == code_digest()
    write_json(partial_batch / "run.json", orig_run_doc)
    first_session = partial_batch / "b1-g0-target"
    first_session.mkdir()
    for f in (run / "batch/b1-g0-target").iterdir():
        if f.is_file():
            (first_session / f.name).write_bytes(f.read_bytes())
    monkeypatch.setattr(runner, "code_digest", lambda *_a, **_kw: "d" * 64)
    with pytest.raises(ValueError, match="code_sha256 mismatch"):
        runner.stage_rows(
            root, out, partial_run, "batch", spec_path, True, v2=True, runtime=runtime_manifest
        )
    assert [p.name for p in partial_batch.iterdir() if p.is_dir()] == ["b1-g0-target"]
    assert not (partial_batch / "complete.json").exists()
    monkeypatch.undo()


def test_suite13_v2_verdict_provenance_policy_and_antitamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
) -> None:
    assert fake_nvidia_smi.is_file()
    for key in list(ENV) + [
        "BITDRAFT_GPU_TOP1",
        "BITDRAFT_PACK_DRAFT",
        "BITDRAFT_PACK_PROCESS",
        "BITDRAFT_PACK_FA_CONSISTENT",
        "BITDRAFT_PACK_WSP_CONSISTENT",
    ]:
        monkeypatch.delenv(key, raising=False)

    root = tmp_path
    out, _, base_manifest, _ = _realistic_five_way_fixture(root, fake_tokenizer, monkeypatch)
    runtime_manifest, decl_spec_path, rel_manifest = _attach_manifest_runtime(root, base_manifest)

    # Locate the active isolation receipt under root
    current_iso = read_json(root / "current.json")
    iso_receipt_path = Path(str(record(current_iso["receipt"])["path"])).resolve()
    iso_pin = dict(
        path=iso_receipt_path.relative_to(root).as_posix(),
        sha256=sha256_file(iso_receipt_path),
    )

    # Create authenticated provenance receipts for all 3 trained arms (E04)
    prov_dir = root / "provenance"
    target_sha = str(rel_manifest["arms"]["target"]["sha256"])
    corpus_sha = str(rel_manifest["arms"]["bitdraft"]["training"]["corpus_sha256"])

    hp_sha = str(rel_manifest["arms"]["higher_precision"]["sha256"])
    iso_sha = iso_pin["sha256"]
    hp_tr = write_json(
        prov_dir / "hp-train-result.json",
        dict(
            event="complete",
            outcome="budget-reached",
            updates=2000,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            clocks=dict(dataset=corpus_sha),
            recipe="1" * 64,
            export=dict(path="exports/hp.gguf", sha256=hp_sha, bytes=123),
        ),
    )
    comp_sha = str(rel_manifest["arms"]["one_bit_competitor"]["sha256"])
    comp_tr = write_json(
        prov_dir / "comp-train-result.json",
        dict(
            event="complete",
            outcome="budget-reached",
            updates=2000,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            recipe="2" * 64,
            export=dict(path="exports/comp.gguf", sha256=comp_sha, bytes=123),
        ),
    )
    bd_base_sha = "e" * 64
    bd_sha = str(rel_manifest["arms"]["bitdraft"]["sha256"])
    bd_tr = write_json(
        prov_dir / "bd-train-result.json",
        dict(
            event="complete",
            outcome="budget-reached",
            updates=2500,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            clocks=dict(dataset=corpus_sha),
            recipe="3" * 64,
            export=dict(path="exports/bd-base.gguf", sha256=bd_base_sha, bytes=123),
        ),
    )
    bd_wsp_exp = write_json(
        prov_dir / "bd-wsp-export.json",
        dict(
            schema="bitdraft-wsp-export-v1",
            base_sha256=bd_base_sha,
            compact_sha256=bd_sha,
            packed_matrices=5,
        ),
    )
    bd_wsp_ver = write_json(
        prov_dir / "bd-wsp-verify.json",
        dict(
            schema="bitdraft-wsp-verify-v1",
            base_sha256=bd_base_sha,
            compact_sha256=bd_sha,
            shortlist_matches=True,
            packed_matrices=5,
        ),
    )

    prov_manifest = copy.deepcopy(rel_manifest)
    prov_manifest["arms"]["higher_precision"]["training"].update(
        train_result=dict(path=hp_tr.relative_to(root).as_posix(), sha256=sha256_file(hp_tr)),
        isolation_receipt=iso_pin,
    )
    prov_manifest["arms"]["one_bit_competitor"]["training"].update(
        train_result=dict(path=comp_tr.relative_to(root).as_posix(), sha256=sha256_file(comp_tr)),
        isolation_receipt=iso_pin,
    )
    prov_manifest["arms"]["bitdraft"]["training"].update(
        train_result=dict(path=bd_tr.relative_to(root).as_posix(), sha256=sha256_file(bd_tr)),
        wsp_export=dict(
            path=bd_wsp_exp.relative_to(root).as_posix(), sha256=sha256_file(bd_wsp_exp)
        ),
        wsp_verify=dict(
            path=bd_wsp_ver.relative_to(root).as_posix(), sha256=sha256_file(bd_wsp_ver)
        ),
        isolation_receipt=iso_pin,
    )
    prov_spec_path = write_json(root / "release-v15-provenance.json", prov_manifest)

    # E04 provenance negatives at release_plan time
    def _bad_prov(tag: str, fn: object, match: str) -> None:
        m = copy.deepcopy(prov_manifest)
        assert callable(fn)
        fn(m)
        with pytest.raises(ValueError, match=match):
            release_plan(root, write_json(root / f"bad-prov-{tag}.json", m), v2=True)

    bad_outcome_tr = write_json(
        prov_dir / "bad-outcome.json",
        read_json(hp_tr) | dict(outcome="signal-stop"),
    )
    _bad_prov(
        "outcome",
        lambda m: m["arms"]["higher_precision"]["training"].update(
            train_result=dict(
                path=bad_outcome_tr.relative_to(root).as_posix(),
                sha256=sha256_file(bad_outcome_tr),
            )
        ),
        "did not reach budget",
    )
    bad_wsp_chain = write_json(
        prov_dir / "bad-wsp-exp.json",
        dict(
            schema="bitdraft-wsp-export-v1",
            base_sha256="f" * 64,
            compact_sha256=bd_sha,
            packed_matrices=5,
        ),
    )
    _bad_prov(
        "wsp-chain",
        lambda m: m["arms"]["bitdraft"]["training"].update(
            wsp_export=dict(
                path=bad_wsp_chain.relative_to(root).as_posix(),
                sha256=sha256_file(bad_wsp_chain),
            )
        ),
        "base_sha256",
    )
    for bad_count in (1, 18):
        bad_wsp_exp_n = write_json(
            prov_dir / f"bad-wsp-exp-{bad_count}.json",
            dict(
                schema="bitdraft-wsp-export-v1",
                base_sha256=bd_base_sha,
                compact_sha256=bd_sha,
                packed_matrices=bad_count,
            ),
        )
        bad_wsp_ver_n = write_json(
            prov_dir / f"bad-wsp-ver-{bad_count}.json",
            dict(
                schema="bitdraft-wsp-verify-v1",
                base_sha256=bd_base_sha,
                compact_sha256=bd_sha,
                shortlist_matches=True,
                packed_matrices=bad_count,
            ),
        )
        _bad_prov(
            f"wsp-packed-count-{bad_count}",
            lambda m, e=bad_wsp_exp_n, v=bad_wsp_ver_n: m["arms"]["bitdraft"]["training"].update(
                wsp_export=dict(path=e.relative_to(root).as_posix(), sha256=sha256_file(e)),
                wsp_verify=dict(path=v.relative_to(root).as_posix(), sha256=sha256_file(v)),
            ),
            "packed_matrices mismatch.*expected 5",
        )
    _bad_prov(
        "missing-wsp-verify",
        lambda m: m["arms"]["bitdraft"]["training"].pop("wsp_verify"),
        "both wsp_export and wsp_verify",
    )
    # E04: reject WSP receipts on non-WSP arm, duplicated WSP receipt, wrong schema, conflicting isolation
    _bad_prov(
        "wsp-on-non-wsp",
        lambda m: m["arms"]["higher_precision"]["training"].update(
            wsp_export=m["arms"]["bitdraft"]["training"]["wsp_export"],
            wsp_verify=m["arms"]["bitdraft"]["training"]["wsp_verify"],
        ),
        "only allowed on WSP arms",
    )
    _bad_prov(
        "dup-wsp-receipt",
        lambda m: m["arms"]["bitdraft"]["training"].update(
            wsp_export=m["arms"]["bitdraft"]["training"]["wsp_verify"],
        ),
        "must be distinct receipts",
    )
    bad_wsp_schema = write_json(
        prov_dir / "bad-wsp-schema.json",
        dict(base_sha256=bd_base_sha, compact_sha256=bd_sha, packed_matrices=5),
    )
    _bad_prov(
        "wrong-wsp-schema",
        lambda m: m["arms"]["bitdraft"]["training"].update(
            wsp_export=dict(
                path=bad_wsp_schema.relative_to(root).as_posix(),
                sha256=sha256_file(bad_wsp_schema),
            )
        ),
        "bitdraft-wsp-export-v1",
    )
    bad_iso_tr = write_json(
        prov_dir / "bad-iso-tr.json",
        read_json(hp_tr) | dict(isolation_receipt_sha256="a" * 64),
    )
    _bad_prov(
        "conflicting-iso-digest",
        lambda m: m["arms"]["higher_precision"]["training"].update(
            train_result=dict(
                path=bad_iso_tr.relative_to(root).as_posix(),
                sha256=sha256_file(bad_iso_tr),
            )
        ),
        "isolation_receipt_sha256 conflicts",
    )
    _bad_prov(
        "missing-iso-pin-with-tr-iso",
        lambda m: m["arms"]["higher_precision"]["training"].pop("isolation_receipt"),
        "isolation_receipt_sha256 conflicts",
    )
    # E04: missing, null, or empty isolation_receipt_sha256 on trained arm must fail closed
    omitted_iso_tr = write_json(
        prov_dir / "omitted-iso-tr.json",
        {k: v for k, v in read_json(hp_tr).items() if k != "isolation_receipt_sha256"},
    )
    _bad_prov(
        "omitted-tr-iso-sha",
        lambda m: m["arms"]["higher_precision"]["training"].update(
            train_result=dict(
                path=omitted_iso_tr.relative_to(root).as_posix(),
                sha256=sha256_file(omitted_iso_tr),
            )
        ),
        "missing non-null isolation_receipt_sha256",
    )
    null_iso_tr = write_json(
        prov_dir / "null-iso-tr.json",
        read_json(hp_tr) | dict(isolation_receipt_sha256=None),
    )
    _bad_prov(
        "null-tr-iso-sha",
        lambda m: m["arms"]["higher_precision"]["training"].update(
            train_result=dict(
                path=null_iso_tr.relative_to(root).as_posix(),
                sha256=sha256_file(null_iso_tr),
            )
        ),
        "missing non-null isolation_receipt_sha256",
    )
    empty_iso_tr = write_json(
        prov_dir / "empty-iso-tr.json",
        read_json(hp_tr) | dict(isolation_receipt_sha256=""),
    )
    _bad_prov(
        "empty-tr-iso-sha",
        lambda m: m["arms"]["higher_precision"]["training"].update(
            train_result=dict(
                path=empty_iso_tr.relative_to(root).as_posix(),
                sha256=sha256_file(empty_iso_tr),
            )
        ),
        "expected nonempty string|invalid train_result isolation_receipt_sha256",
    )
    malformed_iso_tr = write_json(
        prov_dir / "malformed-iso-tr.json",
        read_json(hp_tr) | dict(isolation_receipt_sha256="not-64-hex"),
    )
    _bad_prov(
        "malformed-tr-iso-sha",
        lambda m: m["arms"]["higher_precision"]["training"].update(
            train_result=dict(
                path=malformed_iso_tr.relative_to(root).as_posix(),
                sha256=sha256_file(malformed_iso_tr),
            )
        ),
        "invalid train_result isolation_receipt_sha256",
    )

    # Also verify _verify_verdict_provenance itself rejects omitted / null / empty / wrong digests
    from bitdraft.eval.suite13_verdict import _verify_verdict_provenance

    base_plan = release_plan(root, prov_spec_path, v2=True, runtime=runtime_manifest)
    clearance_now = isolation.Clearance()
    assert base_plan.manifest is not None
    for mut_tag, mut_val, mut_match in (
        ("omitted", "__pop__", "non-null 64-hex"),
        ("none", None, "non-null 64-hex"),
        ("empty", "", "non-null 64-hex"),
        ("mismatch", "0" * 64, "disagrees with isolation_receipt"),
    ):
        tampered_manifest = copy.deepcopy(base_plan.manifest)
        tr_section = record(
            record(record(record(tampered_manifest["arms"])["higher_precision"])["training"])[
                "provenance"
            ]
        )["train_result"]
        tr_map = record(tr_section)
        if mut_val == "__pop__":
            tr_map.pop("isolation_receipt_sha256", None)
        else:
            tr_map["isolation_receipt_sha256"] = mut_val
        tampered_plan = runner.ReleasePlan(
            models=base_plan.models,
            hashes=base_plan.hashes,
            witnesses=base_plan.witnesses,
            shortlists=base_plan.shortlists,
            shortlist_hashes=base_plan.shortlist_hashes,
            five_way=base_plan.five_way,
            manifest_sha256=base_plan.manifest_sha256,
            manifest=tampered_manifest,
            runtime=base_plan.runtime,
        )
        with pytest.raises(ValueError, match=mut_match):
            _verify_verdict_provenance(root, tampered_plan, clearance_now)
        del mut_tag

    # Run full batch + public + report on the provenance-bound manifest
    run = root / "verdict-run"
    for action in ("batch", "public", "report"):
        assert (
            main(
                [
                    "suite13-v2",
                    action,
                    str(root),
                    str(out),
                    "--run",
                    str(run),
                    "--release",
                    str(prov_spec_path),
                    "--runtime",
                    str(runtime_manifest),
                ]
            )
            == 0
        )

    # 1. Unapproved policy -> passed: False with "unapproved release criteria"
    unapproved_policy = write_json(
        root / "policy-unapproved.json",
        dict(
            schema=POLICY_V2_SCHEMA,
            approved=False,
            workloads=dict(
                general=[dict(metric="bitdraft/target/speed", bound="ci95_lower", min=1.1)]
            ),
        ),
    )
    v_unapproved = verdict_v2(
        root, out, run, prov_spec_path, unapproved_policy, root / "verdict-unapproved"
    )
    assert v_unapproved["schema"] == VERDICT_V2_SCHEMA
    assert v_unapproved["passed"] is False
    assert v_unapproved["reasons"] == ["unapproved release criteria"]
    assert (root / "verdict-unapproved/verdict-v2.json").is_file()

    # Refuses overwrite of existing output dir
    with pytest.raises(ValueError, match="verdict output must be new"):
        verdict_v2(root, out, run, prov_spec_path, unapproved_policy, root / "verdict-unapproved")

    # 2. Approved policy with empty criteria -> passed: False ("unapproved release criteria")
    empty_policy = write_json(
        root / "policy-empty.json",
        dict(
            schema=POLICY_V2_SCHEMA,
            approved=True,
            approved_by="Philip",
            workloads={},
            concurrency={},
        ),
    )
    v_empty = verdict_v2(root, out, run, prov_spec_path, empty_policy, root / "verdict-empty")
    assert v_empty["passed"] is False
    assert v_empty["reasons"] == ["unapproved release criteria"]

    # 3. Approved policy with B8 rule -> rejected (B8 exploratory only)
    b8_policy = write_json(
        root / "policy-b8.json",
        dict(
            schema=POLICY_V2_SCHEMA,
            approved=True,
            approved_by="Philip",
            concurrency={"8": [dict(metric="bitdraft/target/speed", bound="ci95_lower", min=1.1)]},
        ),
    )
    with pytest.raises(ValueError, match="B8 concurrency is exploratory"):
        verdict_v2(root, out, run, prov_spec_path, b8_policy, root / "verdict-b8")

    # 4. Approved policy with met thresholds -> passed: True, even if report-v2.json is tampered!
    good_policy = write_json(
        root / "policy-good.json",
        dict(
            schema=POLICY_V2_SCHEMA,
            approved=True,
            approved_by="Philip",
            approved_at="2026-12-30",
            candidate_arm="bitdraft",
            workloads=dict(
                general=[
                    dict(metric="bitdraft/target/speed", bound="ci95_lower", min=0.5, max=100.0),
                    dict(metric="bitdraft/stock/difference", bound="ci95_lower", min=0.25),
                ]
            ),
            concurrency={
                "1": [dict(metric="bitdraft/target/speed", bound="ci95_lower", min=0.5)],
                "2": [
                    dict(
                        metric="bitdraft/one_bit_competitor/difference", bound="estimate", min=0.15
                    )
                ],
                "4": [dict(metric="bitdraft/target/speed", bound="estimate", min=0.5)],
            },
        ),
    )
    # Tamper report-v2.json to prove verdict_v2 NEVER trusts report-v2.json!
    write_json(run / "report-v2.json", dict(tampered=True))
    v_pass = verdict_v2(
        root, out, run, prov_spec_path, good_policy, root / "verdict-pass", runtime=runtime_manifest
    )
    assert v_pass["passed"] is True
    assert v_pass["reasons"] == []
    assert v_pass["code_sha256"] == code_digest()
    assert v_pass["isolation_sha256"] == sha256_file(iso_receipt_path)
    assert len(sequence(v_pass["checks"])) == 5
    assert "b8" in record(v_pass["exploratory"])

    # E08: contradictory --runtime fails closed both directly and through runtime_scope
    other_runtime, _, _ = _attach_manifest_runtime(
        root, base_manifest, name="runtime-other-verdict"
    )
    with pytest.raises(ValueError, match="--runtime disagrees with release manifest"):
        verdict_v2(
            root,
            out,
            run,
            prov_spec_path,
            good_policy,
            root / "verdict-bad-rt-direct",
            runtime=other_runtime,
        )
    with runner.runtime_scope(other_runtime):
        with pytest.raises(ValueError, match="--runtime disagrees with release manifest"):
            verdict_v2(root, out, run, prov_spec_path, good_policy, root / "verdict-bad-rt-scope")
    with runner.runtime_scope(runtime_manifest):
        v_scoped = verdict_v2(
            root, out, run, prov_spec_path, good_policy, root / "verdict-good-rt-scope"
        )
    assert v_scoped["passed"] is True

    # 5. Approved policy with impossible threshold -> passed: False
    strict_policy = write_json(
        root / "policy-strict.json",
        dict(
            schema=POLICY_V2_SCHEMA,
            approved=True,
            approved_by="Philip",
            workloads=dict(
                general=[dict(metric="bitdraft/target/speed", bound="ci95_lower", min=99.0)]
            ),
        ),
    )
    v_fail = verdict_v2(root, out, run, prov_spec_path, strict_policy, root / "verdict-fail")
    assert v_fail["passed"] is False
    assert any("workload general" in str(r) for r in sequence(v_fail["reasons"]))

    # 6. Declaration-only manifest rejected by verdict_v2
    with pytest.raises(ValueError, match="verdict requires pinned provenance"):
        verdict_v2(root, out, run, decl_spec_path, good_policy, root / "verdict-decl")

    # 7. Anti-tamper: chronological violation in a sealed session fails verdict_v2
    sess_dir = run / "public/b1-g0-stock"
    w0 = sess_dir / "0.json"
    w0_orig = w0.read_bytes()
    w0_data = read_json(w0)
    record(sequence(w0_data["rows"])[0])["start"] = 0.0001
    write_json(w0, w0_data, indent=None)
    _reseal(sess_dir)
    pub_comp = run / "public/complete.json"
    pub_comp_orig = pub_comp.read_bytes()
    pub_comp_data = read_json(pub_comp)
    record(pub_comp_data["sessions"])["b1-g0-stock"] = sha256_file(sess_dir / "seal.json")
    write_json(pub_comp, pub_comp_data)
    with pytest.raises(ValueError, match="out of schedule order"):
        verdict_v2(root, out, run, prov_spec_path, good_policy, root / "verdict-chrono")
    w0.write_bytes(w0_orig)
    _reseal(sess_dir)
    pub_comp.write_bytes(pub_comp_orig)

    # 8. Anti-tamper: quarantined isolation13 fails verdict_v2
    pending = out / "workloads.json"
    final = out / "assembled/workloads.json"
    inventory(root, [pending, final], ["suite-public"])
    with pytest.raises(ValueError, match="quarantined"):
        verdict_v2(root, out, run, prov_spec_path, good_policy, root / "verdict-iso")


def _build_e04_wsp_base_and_package(
    base_gguf: Path,
    pkg_dir: Path,
    *,
    variant: str,
    seed: int,
    vocab_size: int = 20480,
) -> None:
    import torch

    from bitdraft.wsp.formats import encode_int_group, save_package

    n_embd = 256
    n_ff = 64
    groups = n_embd // 128
    base_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(base_gguf), "dflash")
    writer.add_string("general.name", "bitdraft")
    writer.add_uint32("dflash.block_count", 1)
    writer.add_uint32("dflash.embedding_length", n_embd)
    writer.add_uint32("dflash.feed_forward_length", n_ff)
    writer.add_uint32("dflash.vocab_size", vocab_size)
    writer.add_uint32("tokenizer.ggml.mask_token_id", vocab_size - 1)
    writer.add_uint32("dflash.w1ax.version", 2)
    writer.add_uint32("dflash.w1ax.activation_bits", 8)
    writer.add_string("dflash.w1ax.profile", "ffn3")
    writer.add_string("dflash.w1ax.bit_order", "little")
    writer.add_string("dflash.w1ax.sign_rule", "nonnegative_is_one")
    writer.add_string("dflash.w1ax.scale_rule", "f32_learned_nonnegative")
    writer.add_string("dflash.w1ax.config_hash", "a" * 64)
    writer.add_array(
        "dflash.w1ax.tensors",
        ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"],
    )
    for proj in ("gate", "up", "down"):
        stem = f"blk.0.ffn_{proj}"
        writer.add_uint32(f"{stem}.w1ax.bits", 8 if proj == "down" else 4)
        writer.add_uint32(f"{stem}.w1ax.mode", 2)
        writer.add_float32(f"{stem}.w1ax.clip", 1.0)
    writer.add_bool("dflash.component.tied", True)
    writer.add_array("dflash.vocab_shortlist", list(range(12)))
    writer.add_uint32("dflash.vocab_shortlist.size", 12)
    q4_w = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]
    if variant == "stored":
        writer.add_bool("dflash.vocab_shortlist.rows_only", True)
        writer.add_tensor(
            "token_embd.shortlist",
            np.zeros((12, q4_w), dtype=np.uint8),
            raw_dtype=gguf.GGMLQuantizationType.Q4_K,
        )
    elif variant == "derived":
        writer.add_bool("dflash.vocab_shortlist.rows_only", True)
        writer.add_uint32("dflash.vocab_shortlist.derived_type", 12)
    elif variant == "full_table":
        writer.add_tensor(
            "output.weight",
            np.zeros((vocab_size, q4_w), dtype=np.uint8),
            raw_dtype=gguf.GGMLQuantizationType.Q4_K,
        )
    else:
        raise ValueError(f"unknown variant: {variant}")

    for proj in ("gate", "up", "down"):
        stem = f"blk.0.ffn_{proj}"
        in_dim, rows = (n_ff, n_embd) if proj == "down" else (n_embd, n_ff)
        writer.add_tensor(
            f"{stem}.w1a1_packed",
            np.zeros((rows, in_dim // 32), dtype=np.int32),
            raw_dtype=gguf.GGMLQuantizationType.I32,
        )
        writer.add_tensor(
            f"{stem}.w1a1_scale",
            np.ones((rows,), dtype=np.float32),
            raw_dtype=gguf.GGMLQuantizationType.F32,
        )
        writer.add_tensor(
            f"{stem}.w1ax_midpoint",
            np.zeros((rows,), dtype=np.float32),
            raw_dtype=gguf.GGMLQuantizationType.F32,
        )
        if proj != "up":
            writer.add_tensor(
                f"{stem}.w1ax_gain",
                np.ones((in_dim,), dtype=np.float32),
                raw_dtype=gguf.GGMLQuantizationType.F32,
            )

    writer.add_tensor(
        "fc.weight",
        np.zeros((n_embd, (n_embd * 8 // 256) * q4_w), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q4_K,
    )
    attn_names = (
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
    )
    for name in attn_names:
        writer.add_tensor(
            name,
            np.zeros((16, 1024), dtype=np.float32),
            raw_dtype=gguf.GGMLQuantizationType.F32,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    gen = torch.Generator().manual_seed(seed)
    pkg_matrices: dict[str, object] = {
        "fc.weight": {"format": "fc_mixed", "shape": [n_embd, n_embd * 8]}
    }
    pkg_tensors: dict[str, torch.Tensor] = {}

    for idx in range(7):
        key = f"fc.weight__c{idx}_"
        cols = (0,) if idx < 6 else (0, 1)
        pkg_tensors[key + "sparse_rows"] = (
            torch.arange(n_embd, dtype=torch.int32)[:, None].expand(n_embd, len(cols)).contiguous()
        )
        pkg_tensors[key + "sparse_cols"] = (
            torch.tensor(cols, dtype=torch.int16)[None, :].expand(n_embd, len(cols)).contiguous()
        )
        pkg_tensors[key + "sparse_vals"] = torch.zeros((n_embd, len(cols)), dtype=torch.float16)
        if idx < 4:
            pkg_tensors[key + "scale"] = torch.ones((n_embd, groups), dtype=torch.float16)
            pkg_tensors[key + "mid"] = torch.zeros((n_embd, groups), dtype=torch.float16)
            pkg_tensors[key + "packed"] = torch.zeros((n_embd, groups, 16), dtype=torch.uint8)
        elif idx == 4:
            pkg_tensors[key + "scale1"] = torch.ones((n_embd, groups), dtype=torch.float16)
            pkg_tensors[key + "scale2"] = torch.ones((n_embd, groups), dtype=torch.float16)
            pkg_tensors[key + "mid"] = torch.zeros((n_embd, groups), dtype=torch.float16)
            pkg_tensors[key + "packed1"] = torch.zeros((n_embd, groups, 16), dtype=torch.uint8)
            pkg_tensors[key + "packed2"] = torch.zeros((n_embd, groups, 16), dtype=torch.uint8)
        else:
            pkg_tensors[key + "scale"] = torch.ones((n_embd, groups), dtype=torch.float16)
            pkg_tensors[key + "zero"] = torch.zeros((n_embd, groups), dtype=torch.float16)
            pkg_tensors[key + "packed"] = torch.zeros((n_embd, groups, 48), dtype=torch.uint8)

    for name in attn_names:
        w = torch.randn((16, 1024), generator=gen) * 0.1
        spec_m, tensors_m = encode_int_group(w, bits=3, group_size=128)
        pkg_matrices[name] = spec_m
        for k, v in tensors_m.items():
            pkg_tensors[f"{name}__{k}"] = v
        if "attn_output" not in name:
            cols_a = (0, 850) if "attn_q" in name else (0, 177, 850)
            pkg_tensors[f"{name}__sparse_rows"] = (
                torch.arange(16, dtype=torch.int32)[:, None].expand(16, len(cols_a)).contiguous()
            )
            pkg_tensors[f"{name}__sparse_cols"] = (
                torch.tensor(cols_a, dtype=torch.int16)[None, :]
                .expand(16, len(cols_a))
                .contiguous()
            )
            pkg_tensors[f"{name}__sparse_vals"] = torch.zeros(
                (16, len(cols_a)), dtype=torch.float16
            )

    save_package(
        pkg_dir,
        {"name": f"e04-{variant}", "matrices": pkg_matrices, "norms": {}},
        pkg_tensors,
    )


def test_e04_real_wsp_export_verify_shortlist_chain_through_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
) -> None:
    from bitdraft.wsp.export import export_wsp_gguf, verify_wsp_gguf

    assert fake_nvidia_smi.is_file()
    for key in list(ENV) + [
        "BITDRAFT_GPU_TOP1",
        "BITDRAFT_PACK_DRAFT",
        "BITDRAFT_PACK_PROCESS",
        "BITDRAFT_PACK_FA_CONSISTENT",
        "BITDRAFT_PACK_WSP_CONSISTENT",
    ]:
        monkeypatch.delenv(key, raising=False)

    root = tmp_path
    out, _, base_manifest, _ = _realistic_five_way_fixture(root, fake_tokenizer, monkeypatch)
    runtime_manifest, _, rel_manifest = _attach_manifest_runtime(root, base_manifest)

    # Build a complete 1-layer W1_M base GGUF + 5-matrix WSP package, then run real
    # export_wsp_gguf + verify_wsp_gguf over it (chained from train_result -> shortlist_receipt).
    bd_train_export_sha = "7" * 64
    sl_base_gguf = root / "release-v2/bd-shortlist-only.gguf"
    pkg_dir = root / "release-v2/wsp-pkg"
    _build_e04_wsp_base_and_package(sl_base_gguf, pkg_dir, variant="stored", seed=42)
    compact_gguf = root / "release-v2/bd-real-wsp.gguf"
    prov_dir = root / "provenance-seam"
    we_receipt = write_json(
        prov_dir / "wsp-export.json",
        export_wsp_gguf(sl_base_gguf, pkg_dir, compact_gguf),
    )
    wv_receipt = write_json(
        prov_dir / "wsp-verify.json",
        verify_wsp_gguf(compact_gguf, sl_base_gguf, pkg_dir),
    )

    sl_receipt = write_json(
        prov_dir / "bd-shortlist.json",
        dict(
            schema="vocabulary-shortlist-v1",
            export=dict(path="exports/bd-raw.gguf", sha256=bd_train_export_sha, bytes=123),
            drafter=dict(path="exports/bd-sl-full.gguf", sha256="8" * 64, bytes=123),
            rows_only=dict(
                drafter=dict(
                    path=sl_base_gguf.relative_to(root).as_posix(),
                    sha256=sha256_file(sl_base_gguf),
                    bytes=sl_base_gguf.stat().st_size,
                )
            ),
        ),
    )

    current_iso = read_json(root / "current.json")
    iso_receipt_path = Path(str(record(current_iso["receipt"])["path"])).resolve()
    iso_sha = sha256_file(iso_receipt_path)
    iso_pin = dict(path=iso_receipt_path.relative_to(root).as_posix(), sha256=iso_sha)
    target_sha = str(rel_manifest["arms"]["target"]["sha256"])
    corpus_sha = str(rel_manifest["arms"]["bitdraft"]["training"]["corpus_sha256"])

    # Also chain a non-WSP arm (one_bit_competitor) through a shortlist_receipt
    comp_raw_sha = "9" * 64
    comp_sha = str(rel_manifest["arms"]["one_bit_competitor"]["sha256"])
    comp_sl_receipt = write_json(
        prov_dir / "comp-shortlist.json",
        dict(
            schema="vocabulary-shortlist-v1",
            export=dict(path="exports/comp-raw.gguf", sha256=comp_raw_sha, bytes=123),
            drafter=dict(path="exports/comp-sl.gguf", sha256=comp_sha, bytes=123),
        ),
    )
    hp_sha = str(rel_manifest["arms"]["higher_precision"]["sha256"])
    hp_tr = write_json(
        prov_dir / "hp-train.json",
        dict(
            outcome="budget-reached",
            updates=2000,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            recipe="a" * 64,
            export=dict(path="exports/hp.gguf", sha256=hp_sha, bytes=123),
        ),
    )
    comp_tr = write_json(
        prov_dir / "comp-train.json",
        dict(
            outcome="budget-reached",
            updates=2000,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            recipe="b" * 64,
            export=dict(path="exports/comp-raw.gguf", sha256=comp_raw_sha, bytes=123),
        ),
    )
    bd_tr = write_json(
        prov_dir / "bd-train.json",
        dict(
            outcome="budget-reached",
            updates=2500,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            recipe="c" * 64,
            export=dict(path="exports/bd-raw.gguf", sha256=bd_train_export_sha, bytes=123),
        ),
    )

    seam_manifest = copy.deepcopy(rel_manifest)
    seam_manifest["arms"]["bitdraft"].update(
        path=compact_gguf.relative_to(root).as_posix(),
        sha256=sha256_file(compact_gguf),
    )
    seam_manifest["arms"]["higher_precision"]["training"].update(
        train_result=dict(path=hp_tr.relative_to(root).as_posix(), sha256=sha256_file(hp_tr)),
        isolation_receipt=iso_pin,
    )
    seam_manifest["arms"]["one_bit_competitor"]["training"].update(
        train_result=dict(path=comp_tr.relative_to(root).as_posix(), sha256=sha256_file(comp_tr)),
        shortlist_receipt=dict(
            path=comp_sl_receipt.relative_to(root).as_posix(), sha256=sha256_file(comp_sl_receipt)
        ),
        isolation_receipt=iso_pin,
    )
    seam_manifest["arms"]["bitdraft"]["training"].update(
        train_result=dict(path=bd_tr.relative_to(root).as_posix(), sha256=sha256_file(bd_tr)),
        shortlist_receipt=dict(
            path=sl_receipt.relative_to(root).as_posix(), sha256=sha256_file(sl_receipt)
        ),
        wsp_export=dict(
            path=we_receipt.relative_to(root).as_posix(), sha256=sha256_file(we_receipt)
        ),
        wsp_verify=dict(
            path=wv_receipt.relative_to(root).as_posix(), sha256=sha256_file(wv_receipt)
        ),
        isolation_receipt=iso_pin,
    )
    seam_spec = write_json(root / "release-e04-seam.json", seam_manifest)

    # Negative: breaking shortlist_receipt upstream export hash fails closed
    bad_sl = write_json(
        prov_dir / "bad-sl.json",
        read_json(sl_receipt) | dict(export=dict(path="x", sha256="0" * 64, bytes=1)),
    )
    bad_m = copy.deepcopy(seam_manifest)
    bad_m["arms"]["bitdraft"]["training"]["shortlist_receipt"] = dict(
        path=bad_sl.relative_to(root).as_posix(), sha256=sha256_file(bad_sl)
    )
    with pytest.raises(ValueError, match="shortlist_receipt export sha256 differs"):
        release_plan(root, write_json(root / "bad-sl-spec.json", bad_m), v2=True)

    # Positive: release_plan + batch + public + verdict_v2 all accept the real chained receipts
    plan_obj = release_plan(root, seam_spec, v2=True, runtime=runtime_manifest)
    assert plan_obj.manifest is not None
    bd_prov = record(record(record(plan_obj.manifest["arms"])["bitdraft"])["training"])[
        "provenance"
    ]
    assert record(record(bd_prov)["wsp_export"])["schema"] == "bitdraft-wsp-export-v1"
    assert record(record(bd_prov)["wsp_verify"])["schema"] == "bitdraft-wsp-verify-v1"
    assert record(record(bd_prov)["shortlist_receipt"])["schema"] == "vocabulary-shortlist-v1"

    run = root / "seam-verdict-run"
    for action in ("batch", "public"):
        assert (
            main(
                [
                    "suite13-v2",
                    action,
                    str(root),
                    str(out),
                    "--run",
                    str(run),
                    "--release",
                    str(seam_spec),
                    "--runtime",
                    str(runtime_manifest),
                ]
            )
            == 0
        )
    policy = write_json(
        root / "seam-policy.json",
        dict(
            schema=POLICY_V2_SCHEMA,
            approved=True,
            approved_by="Philip",
            workloads=dict(
                general=[dict(metric="bitdraft/target/speed", bound="ci95_lower", min=0.5)]
            ),
        ),
    )
    res = verdict_v2(
        root, out, run, seam_spec, policy, root / "seam-verdict", runtime=runtime_manifest
    )
    assert res["passed"] is True
    assert "shortlist_receipt" in record(record(res["provenance"])["bitdraft"])
    assert "shortlist_receipt" in record(record(res["provenance"])["one_bit_competitor"])


def test_e03_stored_shortlist_mirrors_native_dflash_checks(tmp_path: Path) -> None:
    def _build_stored(
        name: str,
        *,
        tied: bool | None = True,
        rows_only: bool | None = True,
        embedding_length: int | None = 256,
        sl_dtype: gguf.GGMLQuantizationType = gguf.GGMLQuantizationType.Q4_K,
        sl_rows: int = 12,
        sl_ids_len: int = 12,
        extra_tensor: str | None = None,
    ) -> Path:
        path = tmp_path / f"{name}.gguf"
        writer = gguf.GGUFWriter(str(path), "dflash")
        writer.add_string("general.name", name)
        writer.add_uint32("dflash.block_count", 1)
        if embedding_length is not None:
            writer.add_uint32("dflash.embedding_length", embedding_length)
        writer.add_uint32("dflash.w1ax.version", 2)
        if tied is not None:
            writer.add_bool("dflash.component.tied", tied)
        writer.add_array("dflash.vocab_shortlist", list(range(sl_ids_len)))
        writer.add_uint32("dflash.vocab_shortlist.size", sl_ids_len)
        if rows_only is not None:
            writer.add_bool("dflash.vocab_shortlist.rows_only", rows_only)
        if sl_dtype == gguf.GGMLQuantizationType.F32:
            arr: np.ndarray[
                tuple[int, ...], np.dtype[np.float32] | np.dtype[np.float16] | np.dtype[np.uint8]
            ] = np.zeros((sl_rows, 256), dtype=np.float32)
        elif sl_dtype == gguf.GGMLQuantizationType.F16:
            arr = np.zeros((sl_rows, 256), dtype=np.float16)
        elif sl_dtype == gguf.GGMLQuantizationType.BF16:
            arr = np.zeros((sl_rows, 512), dtype=np.uint8)
        else:
            width = gguf.GGML_QUANT_SIZES[sl_dtype][1]
            arr = np.zeros((sl_rows, width), dtype=np.uint8)
        writer.add_tensor("token_embd.shortlist", arr, raw_dtype=sl_dtype)
        _add_w1ax_tensors(writer, block_count=1, w1ax=2, wsp=None)
        if extra_tensor is not None:
            q4_w = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]
            writer.add_tensor(
                extra_tensor,
                np.zeros((16, q4_w), dtype=np.uint8),
                raw_dtype=gguf.GGMLQuantizationType.Q4_K,
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path

    valid = _build_stored("valid-stored")
    witness = native.gguf_witness(valid, "w1m")
    assert witness["has_shortlist_tensor"] is True
    assert witness["shortlist_rows_only"] is True
    assert witness["shortlist_size"] == 12

    # Native dflash.cpp:388 requires dflash.component.tied == true
    with pytest.raises(ValueError, match="dflash.component.tied"):
        native.gguf_witness(_build_stored("untied-false", tied=False), "w1m")
    with pytest.raises(ValueError, match="dflash.component.tied"):
        native.gguf_witness(_build_stored("untied-missing", tied=None), "w1m")

    # Native dflash.cpp:388 requires dflash.vocab_shortlist.rows_only == true
    with pytest.raises(ValueError, match="rows_only"):
        native.gguf_witness(_build_stored("ro-false", rows_only=False), "w1m")
    with pytest.raises(ValueError, match="rows_only"):
        native.gguf_witness(_build_stored("ro-missing", rows_only=None), "w1m")

    # Native dflash.cpp:403 rejects unquantized (F32/F16/BF16) and imatrix-only (IQ1_S) types
    for bad_name, bad_dtype in (
        ("f32", gguf.GGMLQuantizationType.F32),
        ("f16", gguf.GGMLQuantizationType.F16),
        ("bf16", gguf.GGMLQuantizationType.BF16),
        ("iq1s", gguf.GGMLQuantizationType.IQ1_S),
    ):
        with pytest.raises(ValueError, match="invalid token_embd.shortlist tensor type"):
            native.gguf_witness(_build_stored(f"bad-{bad_name}", sl_dtype=bad_dtype), "w1m")

    # Native dflash.cpp:388 rejects conflicting full vocabulary tables
    for conflict_name, tensor_name in (
        ("with-output", "output.weight"),
        ("with-tok-embd", "token_embd.weight"),
    ):
        with pytest.raises(ValueError, match="full vocabulary tables"):
            native.gguf_witness(_build_stored(conflict_name, extra_tensor=tensor_name), "w1m")

    # Mismatched row count rejected
    with pytest.raises(ValueError, match="row count differs"):
        native.gguf_witness(_build_stored("row-mismatch", sl_rows=8, sl_ids_len=12), "w1m")

    # Missing dflash.embedding_length rejected on stored shortlist
    with pytest.raises(ValueError, match="stored shortlist GGUF requires dflash.embedding_length"):
        native.gguf_witness(_build_stored("missing-embd-len", embedding_length=None), "w1m")


def test_wave4_gguf_witness_shortlist_size_ids_width_and_d2t(tmp_path: Path) -> None:
    q4_blk_bytes = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]

    def _build(
        name: str,
        *,
        ids: list[int] | None = None,
        declared_size: int | None = 4,
        signed_declared_size: bool = False,
        rows_only: bool = True,
        derived_type: int | None = None,
        store_shortlist_tensor: bool = True,
        sl_cols: int = 2560,
        embedding_length: int | None = 2560,
        tokens: list[str] | None = None,
        dflash_vocab_size: int | None = None,
        output_rows: int | None = None,
        d2t_len: int | None = None,
    ) -> Path:
        sl_ids = [0, 1, 2, 3] if ids is None else ids
        path = tmp_path / f"{name}.gguf"
        writer = gguf.GGUFWriter(str(path), "dflash")
        writer.add_string("general.name", name)
        writer.add_uint32("dflash.block_count", 1)
        writer.add_uint32("dflash.w1ax.version", 2)
        writer.add_bool("dflash.component.tied", True)
        if embedding_length is not None:
            writer.add_uint32("dflash.embedding_length", embedding_length)
        if tokens is not None:
            writer.add_token_list(tokens)
        if dflash_vocab_size is not None:
            writer.add_uint32("dflash.vocab_size", dflash_vocab_size)
        writer.add_array("dflash.vocab_shortlist", sl_ids)
        if declared_size is not None:
            if signed_declared_size:
                writer.add_int32("dflash.vocab_shortlist.size", declared_size)
            else:
                writer.add_uint32("dflash.vocab_shortlist.size", declared_size)
        if rows_only:
            writer.add_bool("dflash.vocab_shortlist.rows_only", True)
        if derived_type is not None:
            writer.add_uint32("dflash.vocab_shortlist.derived_type", derived_type)
        if store_shortlist_tensor:
            assert sl_cols % 256 == 0
            n_blocks = sl_cols // 256
            writer.add_tensor(
                "token_embd.shortlist",
                np.zeros((len(sl_ids), n_blocks * q4_blk_bytes), dtype=np.uint8),
                raw_dtype=gguf.GGMLQuantizationType.Q4_K,
            )
        if output_rows is not None:
            n_blocks = (embedding_length or 256) // 256
            writer.add_tensor(
                "output.weight",
                np.zeros((output_rows, n_blocks * q4_blk_bytes), dtype=np.uint8),
                raw_dtype=gguf.GGMLQuantizationType.Q4_K,
            )
        if d2t_len is not None:
            writer.add_tensor(
                "d2t",
                np.arange(d2t_len, dtype=np.int64),
                raw_dtype=gguf.GGMLQuantizationType.I64,
            )
        _add_w1ax_tensors(writer, block_count=1, w1ax=2, wsp=None)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path

    # 1. Unrestricted (.size=0) stored & full-table exports pass; underfilled passes; overflow/negative rejected
    unrestricted_stored = _build(
        "unrestricted-stored",
        ids=[0, 3, 7, 11],
        declared_size=0,
        tokens=[f"t{i}" for i in range(16)],
    )
    w_unr_stored = native.gguf_witness(unrestricted_stored, "w1m")
    assert w_unr_stored["shortlist_size"] == 4 and w_unr_stored["has_shortlist_tensor"] is True

    unrestricted_full = _build(
        "unrestricted-full",
        ids=[0, 3, 7, 11],
        declared_size=0,
        rows_only=False,
        store_shortlist_tensor=False,
        output_rows=16,
        tokens=[f"t{i}" for i in range(16)],
    )
    w_unr_full = native.gguf_witness(unrestricted_full, "w1m")
    assert w_unr_full["shortlist_size"] == 4 and w_unr_full["shortlist_rows_only"] is False

    underfilled = _build(
        "underfilled",
        ids=[0, 2, 5],
        declared_size=16,
        tokens=[f"t{i}" for i in range(16)],
    )
    assert native.gguf_witness(underfilled, "w1m")["shortlist_size"] == 3

    overflow = _build("overflow", ids=[0, 1, 2, 3], declared_size=3)
    with pytest.raises(ValueError, match="exceeds dflash.vocab_shortlist.size"):
        native.gguf_witness(overflow, "w1m")

    neg_size = _build("neg-size", ids=[0, 1, 2], declared_size=-1, signed_declared_size=True)
    with pytest.raises(ValueError, match="cannot be negative"):
        native.gguf_witness(neg_size, "w1m")

    # 2. Duplicate, negative, and out-of-vocabulary shortlist IDs rejected
    dup_ids = _build("dup-ids", ids=[0, 1, 1, 2], declared_size=4)
    with pytest.raises(ValueError, match="duplicate token IDs"):
        native.gguf_witness(dup_ids, "w1m")

    neg_ids = _build("neg-ids", ids=[-1, 0, 1, 2], declared_size=4)
    with pytest.raises(ValueError, match="negative token IDs"):
        native.gguf_witness(neg_ids, "w1m")

    oov_tokens = _build(
        "oov-tokens",
        ids=[0, 1, 2, 16],
        declared_size=4,
        tokens=[f"t{i}" for i in range(16)],
    )
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        native.gguf_witness(oov_tokens, "w1m")

    oov_meta = _build("oov-meta", ids=[0, 1, 2, 10], declared_size=4, dflash_vocab_size=10)
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        native.gguf_witness(oov_meta, "w1m")

    oov_output = _build(
        "oov-output",
        ids=[0, 1, 2, 12],
        declared_size=4,
        rows_only=False,
        store_shortlist_tensor=False,
        output_rows=12,
    )
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        native.gguf_witness(oov_output, "w1m")

    oov_target_arg = _build("oov-target-arg", ids=[0, 1, 2, 8], declared_size=4)
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        native.gguf_witness(oov_target_arg, "w1m", target_vocab_size=8)

    # 3a. Stored shortlist column width mismatch rejected (1280 cols vs dflash.embedding_length=2560)
    bad_width = _build(
        "bad-width-1280",
        ids=[0, 1, 2, 3],
        declared_size=4,
        sl_cols=1280,
        embedding_length=2560,
        tokens=[f"t{i}" for i in range(16)],
    )
    with pytest.raises(ValueError, match="column width differs from dflash.embedding_length"):
        native.gguf_witness(bad_width, "w1m")

    # 3b. Reduced d2t mapping on rows-only stored & derived shortlists rejected
    d2t_stored = _build(
        "d2t-stored",
        ids=[0, 1, 2, 3],
        declared_size=4,
        tokens=[f"t{i}" for i in range(16)],
        d2t_len=8,
    )
    with pytest.raises(ValueError, match="d2t"):
        native.gguf_witness(d2t_stored, "w1m")

    d2t_derived = _build(
        "d2t-derived",
        ids=[0, 1, 2, 3],
        declared_size=4,
        rows_only=True,
        derived_type=12,
        store_shortlist_tensor=False,
        tokens=[f"t{i}" for i in range(16)],
        d2t_len=8,
    )
    with pytest.raises(ValueError, match="d2t"):
        native.gguf_witness(d2t_derived, "w1m")

    # Vocab size mismatch on rows-only GGUF (vs tokenizer or explicit target_vocab_size) rejected
    reduced_meta = _build(
        "reduced-meta",
        ids=[0, 1, 2, 3],
        declared_size=4,
        tokens=[f"t{i}" for i in range(16)],
        dflash_vocab_size=8,
    )
    with pytest.raises(ValueError, match="inconsistent GGUF vocabulary size"):
        native.gguf_witness(reduced_meta, "w1m")

    reduced_vs_target = _build(
        "reduced-vs-target",
        ids=[0, 1, 2, 3],
        declared_size=4,
        rows_only=True,
        derived_type=12,
        store_shortlist_tensor=False,
        dflash_vocab_size=8,
    )
    with pytest.raises(ValueError, match="differs from target vocabulary size"):
        native.gguf_witness(reduced_vs_target, "w1m", target_vocab_size=16)


@pytest.mark.parametrize("variant", ["derived", "full_table"])
def test_e04_real_wsp_export_verify_derived_and_full_table_variants_through_verdict(
    variant: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_tokenizer: Path,
    fake_nvidia_smi: Path,
) -> None:
    from bitdraft.wsp.export import export_wsp_gguf, verify_wsp_gguf

    assert fake_nvidia_smi.is_file()
    for key in list(ENV) + [
        "BITDRAFT_GPU_TOP1",
        "BITDRAFT_PACK_DRAFT",
        "BITDRAFT_PACK_PROCESS",
        "BITDRAFT_PACK_FA_CONSISTENT",
        "BITDRAFT_PACK_WSP_CONSISTENT",
    ]:
        monkeypatch.delenv(key, raising=False)

    root = tmp_path
    out, _, base_manifest, _ = _realistic_five_way_fixture(root, fake_tokenizer, monkeypatch)
    runtime_manifest, _, rel_manifest = _attach_manifest_runtime(root, base_manifest)

    bd_train_export_sha = "7" * 64
    base_gguf = root / f"release-v2/bd-{variant}.gguf"
    pkg_dir = root / f"release-v2/wsp-pkg-{variant}"
    _build_e04_wsp_base_and_package(base_gguf, pkg_dir, variant=variant, seed=43)
    compact_gguf = root / f"release-v2/bd-real-wsp-{variant}.gguf"
    prov_dir = root / f"provenance-{variant}"
    we_receipt = write_json(
        prov_dir / "wsp-export.json",
        export_wsp_gguf(base_gguf, pkg_dir, compact_gguf),
    )
    wv_receipt = write_json(
        prov_dir / "wsp-verify.json",
        verify_wsp_gguf(compact_gguf, base_gguf, pkg_dir),
    )

    sl_doc: Row = dict(
        schema="vocabulary-shortlist-v1",
        export=dict(path="exports/bd-raw.gguf", sha256=bd_train_export_sha, bytes=123),
        drafter=dict(
            path=base_gguf.relative_to(root).as_posix()
            if variant == "full_table"
            else "exports/bd-sl-full.gguf",
            sha256=sha256_file(base_gguf) if variant == "full_table" else "8" * 64,
            bytes=base_gguf.stat().st_size,
        ),
    )
    if variant == "derived":
        sl_doc["derived"] = dict(
            drafter=dict(
                path=base_gguf.relative_to(root).as_posix(),
                sha256=sha256_file(base_gguf),
                bytes=base_gguf.stat().st_size,
            ),
            derived_type="Q4_K",
        )
    sl_receipt = write_json(prov_dir / "bd-shortlist.json", sl_doc)

    current_iso = read_json(root / "current.json")
    iso_receipt_path = Path(str(record(current_iso["receipt"])["path"])).resolve()
    iso_sha = sha256_file(iso_receipt_path)
    iso_pin = dict(path=iso_receipt_path.relative_to(root).as_posix(), sha256=iso_sha)
    target_sha = str(rel_manifest["arms"]["target"]["sha256"])
    corpus_sha = str(rel_manifest["arms"]["bitdraft"]["training"]["corpus_sha256"])

    hp_sha = str(rel_manifest["arms"]["higher_precision"]["sha256"])
    comp_sha = str(rel_manifest["arms"]["one_bit_competitor"]["sha256"])
    hp_tr = write_json(
        prov_dir / "hp-train.json",
        dict(
            outcome="budget-reached",
            updates=2000,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            recipe="a" * 64,
            export=dict(path="exports/hp.gguf", sha256=hp_sha, bytes=123),
        ),
    )
    comp_tr = write_json(
        prov_dir / "comp-train.json",
        dict(
            outcome="budget-reached",
            updates=2000,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            recipe="b" * 64,
            export=dict(path="exports/comp.gguf", sha256=comp_sha, bytes=123),
        ),
    )
    bd_tr = write_json(
        prov_dir / "bd-train.json",
        dict(
            outcome="budget-reached",
            updates=2500,
            target_sha256=target_sha,
            corpus_sha256=corpus_sha,
            isolation_receipt_sha256=iso_sha,
            recipe="c" * 64,
            export=dict(path="exports/bd-raw.gguf", sha256=bd_train_export_sha, bytes=123),
        ),
    )

    seam_manifest = copy.deepcopy(rel_manifest)
    seam_manifest["arms"]["bitdraft"].update(
        path=compact_gguf.relative_to(root).as_posix(),
        sha256=sha256_file(compact_gguf),
    )
    seam_manifest["arms"]["higher_precision"]["training"].update(
        train_result=dict(path=hp_tr.relative_to(root).as_posix(), sha256=sha256_file(hp_tr)),
        isolation_receipt=iso_pin,
    )
    seam_manifest["arms"]["one_bit_competitor"]["training"].update(
        train_result=dict(path=comp_tr.relative_to(root).as_posix(), sha256=sha256_file(comp_tr)),
        isolation_receipt=iso_pin,
    )
    seam_manifest["arms"]["bitdraft"]["training"].update(
        train_result=dict(path=bd_tr.relative_to(root).as_posix(), sha256=sha256_file(bd_tr)),
        shortlist_receipt=dict(
            path=sl_receipt.relative_to(root).as_posix(), sha256=sha256_file(sl_receipt)
        ),
        wsp_export=dict(
            path=we_receipt.relative_to(root).as_posix(), sha256=sha256_file(we_receipt)
        ),
        wsp_verify=dict(
            path=wv_receipt.relative_to(root).as_posix(), sha256=sha256_file(wv_receipt)
        ),
        isolation_receipt=iso_pin,
    )
    seam_spec = write_json(root / f"release-e04-{variant}.json", seam_manifest)

    plan_obj = release_plan(root, seam_spec, v2=True, runtime=runtime_manifest)
    assert plan_obj.manifest is not None
    bd_gguf_info = record(record(record(plan_obj.manifest["arms"])["bitdraft"])["gguf"])
    assert bd_gguf_info["has_embedded_shortlist"] is True
    if variant == "derived":
        assert bd_gguf_info["shortlist_rows_only"] is True
        assert bd_gguf_info["shortlist_derived_type"] == "Q4_K"
        assert bd_gguf_info["has_shortlist_tensor"] is False
    else:
        assert bd_gguf_info["shortlist_rows_only"] is False
        assert bd_gguf_info["shortlist_derived_type"] is None
        assert bd_gguf_info["has_shortlist_tensor"] is False

    run = root / f"seam-verdict-{variant}"
    for action in ("batch", "public"):
        assert (
            main(
                [
                    "suite13-v2",
                    action,
                    str(root),
                    str(out),
                    "--run",
                    str(run),
                    "--release",
                    str(seam_spec),
                    "--runtime",
                    str(runtime_manifest),
                ]
            )
            == 0
        )
    policy = write_json(
        root / f"seam-policy-{variant}.json",
        dict(
            schema=POLICY_V2_SCHEMA,
            approved=True,
            approved_by="Philip",
            workloads=dict(
                general=[dict(metric="bitdraft/target/speed", bound="ci95_lower", min=0.5)]
            ),
        ),
    )
    res = verdict_v2(
        root, out, run, seam_spec, policy, root / f"verdict-out-{variant}", runtime=runtime_manifest
    )
    assert res["passed"] is True
    bd_prov = record(record(res["provenance"])["bitdraft"])
    assert record(bd_prov["wsp_export"])["schema"] == "bitdraft-wsp-export-v1"
    assert record(bd_prov["wsp_verify"])["schema"] == "bitdraft-wsp-verify-v1"
    assert record(bd_prov["shortlist_receipt"])["schema"] == "vocabulary-shortlist-v1"


@pytest.mark.runtime
def test_real_runtime_v15_manifest_and_sampler_validation() -> None:
    artifacts_root = Path("artifacts").resolve()
    manifest_path = artifacts_root / "runtime-v15/manifest/runtime.json"
    assert manifest_path.is_file(), f"Missing local runtime-v15 manifest: {manifest_path}"
    bundle = load_runtime_manifest(manifest_path)
    assert bundle.manifest_sha256 == (
        "c0c058f3d2a10e7f5e4d996b5b71d6bb8bc8e943f8bbde3a10fdecffe31b31fa"
    )
    assert bundle.source_commit == "fffc2848460bfb4e58c6fcb31760d9f3f3c9523d"
    assert bundle.server_sha256 == (
        "3840b87a5c475cf018507fa34d82c894d0578f657764583b71a8c21f7bf27bc2"
    )
    assert bundle.verifier_sha256 == (
        "7d236464b237446b00dd8bd31250b4d8b43b8c4af87d9a8172dbbaaadd04ac47"
    )
    assert len(bundle.libraries) == 8
    assert len(bundle.sampler_libraries) == 6
    sampler_digest = qualification(artifacts_root, bundle.sampler_dir, runtime=bundle)
    assert sampler_digest == sha256_file(artifacts_root / "runtime-v15/sampler/result.json")


def test_wave5_gguf_witness_and_five_arm_vocab_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_tokenizer: Path
) -> None:
    # 1. Malformed 3D / 1D vocabulary tables (token_embd.weight and output.weight) are rejected
    def _write_bad_table(
        path: Path,
        arch: str,
        tensor_name: str,
        shape: tuple[int, ...],
        *,
        with_d2t: bool = False,
    ) -> Path:
        writer = gguf.GGUFWriter(str(path), arch)
        if arch == "dflash":
            writer.add_uint32("dflash.block_count", 1)
            writer.add_uint32("dflash.w1ax.version", 2)
        writer.add_tensor(
            tensor_name,
            np.zeros(shape, dtype=np.float32),
            raw_dtype=gguf.GGMLQuantizationType.F32,
        )
        if with_d2t:
            writer.add_tensor(
                "d2t",
                np.arange(4, dtype=np.int64),
                raw_dtype=gguf.GGMLQuantizationType.I64,
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path

    bad_te_3d = _write_bad_table(tmp_path / "te-3d.gguf", "qwen35", "token_embd.weight", (2, 16, 4))
    with pytest.raises(ValueError, match="token_embd.weight must be a non-empty 2D"):
        native.gguf_witness(bad_te_3d, "none")

    bad_out_3d = _write_bad_table(tmp_path / "out-3d.gguf", "dflash", "output.weight", (2, 16, 4))
    with pytest.raises(ValueError, match="output.weight must be a non-empty 2D"):
        native.gguf_witness(bad_out_3d, "w1m")

    bad_out_3d_d2t = _write_bad_table(
        tmp_path / "out-3d-d2t.gguf", "dflash", "output.weight", (2, 16, 4), with_d2t=True
    )
    with pytest.raises(ValueError, match="output.weight must be a non-empty 2D"):
        native.gguf_witness(bad_out_3d_d2t, "w1m")

    bad_out_1d = _write_bad_table(tmp_path / "out-1d.gguf", "dflash", "output.weight", (16,))
    with pytest.raises(ValueError, match="output.weight must be a non-empty 2D"):
        native.gguf_witness(bad_out_1d, "w1m")

    # 2. Stored shortlist GGUF without dflash.embedding_length is rejected
    missing_el = tmp_path / "stored-no-el.gguf"
    w_sl = gguf.GGUFWriter(str(missing_el), "dflash")
    w_sl.add_uint32("dflash.block_count", 1)
    w_sl.add_uint32("dflash.w1ax.version", 2)
    w_sl.add_bool("dflash.component.tied", True)
    w_sl.add_array("dflash.vocab_shortlist", [0, 1, 2, 3])
    w_sl.add_uint32("dflash.vocab_shortlist.size", 4)
    w_sl.add_bool("dflash.vocab_shortlist.rows_only", True)
    q4_w = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]
    w_sl.add_tensor(
        "token_embd.shortlist",
        np.zeros((4, q4_w), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q4_K,
    )
    w_sl.write_header_to_file()
    w_sl.write_kv_data_to_file()
    w_sl.write_tensors_to_file()
    w_sl.close()
    with pytest.raises(ValueError, match="stored shortlist GGUF requires dflash.embedding_length"):
        native.gguf_witness(missing_el, "w1m")

    # 3. Five-arm release preflight forwards target vocab_size (248,320) to every drafter arm
    root = tmp_path / "five-arm"
    _, _, manifest_data, _ = _realistic_five_way_fixture(root, fake_tokenizer, monkeypatch)

    # Give target GGUF a 2D token_embd.weight with 248,320 vocab entries
    target_path = root / MODELS["target"]
    tw = gguf.GGUFWriter(str(target_path), "qwen35")
    tw.add_string("general.name", "target")
    tw.add_tensor(
        "token_embd.weight",
        np.zeros((248320, 1), dtype=np.float32),
        raw_dtype=gguf.GGMLQuantizationType.F32,
    )
    tw.write_header_to_file()
    tw.write_kv_data_to_file()
    tw.write_tensors_to_file()
    tw.close()
    assert native.gguf_witness(target_path, "none")["vocab_size"] == 248320

    target_sha = sha256_file(target_path)
    files_map = {k: str(v) for k, v in record(read_json(native.INPUTS)["files"]).items()}
    files_map[MODELS["target"]] = target_sha
    new_inputs = write_json(root / "inputs-vocab.json", dict(files=files_map))
    new_inputs_hash = sha256_file(new_inputs)
    monkeypatch.setattr(native, "INPUTS", new_inputs)
    monkeypatch.setattr(native, "INPUT_HASH", new_inputs_hash)
    monkeypatch.setattr(runner, "INPUT_HASH", new_inputs_hash)

    manifest_data["runtime"]["inputs"] = new_inputs_hash
    manifest_data["arms"]["target"]["sha256"] = target_sha
    for arm in ("higher_precision", "one_bit_competitor", "bitdraft"):
        manifest_data["arms"][arm]["training"]["teacher_sha256"] = target_sha

    def _write_derived_drafter(
        rel: str, *, vocab_size: int | None, shortlist_ids: list[int]
    ) -> tuple[str, str]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        dw = gguf.GGUFWriter(str(p), "dflash")
        dw.add_string("general.name", "bitdraft")
        dw.add_uint32("dflash.block_count", 1)
        dw.add_uint32("dflash.w1ax.version", 2)
        dw.add_uint32("dflash.wsp.version", 1)
        dw.add_bool("dflash.component.tied", True)
        if vocab_size is not None:
            dw.add_uint32("dflash.vocab_size", vocab_size)
        dw.add_array("dflash.vocab_shortlist", shortlist_ids)
        dw.add_uint32("dflash.vocab_shortlist.size", len(shortlist_ids))
        dw.add_bool("dflash.vocab_shortlist.rows_only", True)
        dw.add_uint32("dflash.vocab_shortlist.derived_type", 12)
        _add_w1ax_tensors(dw, block_count=1, w1ax=2, wsp=1)
        dw.write_header_to_file()
        dw.write_kv_data_to_file()
        dw.write_tensors_to_file()
        dw.close()
        return rel, sha256_file(p)

    # Derived GGUF with 248,319 vocab entries against 248,320-token target is rejected
    bad_rel, bad_sha = _write_derived_drafter(
        "release-v2/bd-derived-248319.gguf", vocab_size=248319, shortlist_ids=[0, 1, 2, 3]
    )
    bad_manifest = copy.deepcopy(manifest_data)
    bad_manifest["arms"]["bitdraft"].update(path=bad_rel, sha256=bad_sha)
    with pytest.raises(ValueError, match="differs from target vocabulary size"):
        release_plan(root, write_json(root / "rel-248319.json", bad_manifest), v2=True)

    # Derived GGUF without vocab metadata but with OOV token ID 248,320 is rejected via target_vocab_size
    oov_rel, oov_sha = _write_derived_drafter(
        "release-v2/bd-derived-oov.gguf", vocab_size=None, shortlist_ids=[0, 1, 248320]
    )
    oov_manifest = copy.deepcopy(manifest_data)
    oov_manifest["arms"]["bitdraft"].update(path=oov_rel, sha256=oov_sha)
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        release_plan(root, write_json(root / "rel-oov.json", oov_manifest), v2=True)

    # Derived GGUF with matching 248,320 vocab entries passes and records vocab_size in plan metadata
    ok_rel, ok_sha = _write_derived_drafter(
        "release-v2/bd-derived-248320.gguf", vocab_size=248320, shortlist_ids=[0, 1, 248319]
    )
    ok_manifest = copy.deepcopy(manifest_data)
    ok_manifest["arms"]["bitdraft"].update(path=ok_rel, sha256=ok_sha)
    plan = release_plan(root, write_json(root / "rel-248320.json", ok_manifest), v2=True)
    assert plan.manifest is not None
    arms_info = record(plan.manifest["arms"])
    assert record(record(arms_info["target"])["gguf"])["vocab_size"] == 248320
    assert record(record(arms_info["bitdraft"])["gguf"])["vocab_size"] == 248320

    # Shortlist GGUF with dflash.d2t metadata is rejected by gguf_witness
    d2t_meta = root / "release-v2/bd-d2t-meta.gguf"
    dw = gguf.GGUFWriter(str(d2t_meta), "dflash")
    dw.add_string("general.name", "bitdraft")
    dw.add_uint32("dflash.block_count", 1)
    dw.add_uint32("dflash.w1ax.version", 2)
    dw.add_uint32("dflash.wsp.version", 1)
    dw.add_bool("dflash.component.tied", True)
    dw.add_uint32("dflash.vocab_size", 248320)
    dw.add_array("dflash.vocab_shortlist", [0, 1, 2, 3])
    dw.add_uint32("dflash.vocab_shortlist.size", 4)
    dw.add_bool("dflash.vocab_shortlist.rows_only", True)
    dw.add_uint32("dflash.vocab_shortlist.derived_type", 12)
    dw.add_array("dflash.d2t", [0, 1, 2, 3])
    dw.write_header_to_file()
    dw.write_kv_data_to_file()
    dw.write_tensors_to_file()
    dw.close()
    with pytest.raises(ValueError, match="d2t reduced vocabulary mapping"):
        native.gguf_witness(d2t_meta, "wsp", target_vocab_size=248320)

    # Wave 13 checks: W1AX version bounds, d2t + external shortlist, duplicate/OOV/capacity external shortlist
    bad_w1ax3 = root / "release-v2/bad-w1ax3.gguf"
    w3 = gguf.GGUFWriter(str(bad_w1ax3), "dflash")
    w3.add_uint32("dflash.block_count", 1)
    w3.add_uint32("dflash.w1ax.version", 3)
    w3.write_header_to_file()
    w3.write_kv_data_to_file()
    w3.write_tensors_to_file()
    w3.close()
    with pytest.raises(ValueError, match="w1ax.version in \\{1, 2\\}"):
        native.gguf_witness(bad_w1ax3, "w1m", target_vocab_size=248320)

    bad_wsp_v1 = root / "release-v2/bad-wsp-w1ax1.gguf"
    w1 = gguf.GGUFWriter(str(bad_wsp_v1), "dflash")
    w1.add_uint32("dflash.block_count", 1)
    w1.add_uint32("dflash.w1ax.version", 1)
    w1.add_uint32("dflash.wsp.version", 1)
    w1.write_header_to_file()
    w1.write_kv_data_to_file()
    w1.write_tensors_to_file()
    w1.close()
    with pytest.raises(ValueError, match="w1ax.version == 2"):
        native.gguf_witness(bad_wsp_v1, "wsp", target_vocab_size=248320)

    # Wave 14 checks: scalar UINT32 version markers and W1AX v1 forbidden tensors
    bad_i32_w1ax = root / "release-v2/bad-i32-w1ax.gguf"
    wi = gguf.GGUFWriter(str(bad_i32_w1ax), "dflash")
    wi.add_uint32("dflash.block_count", 1)
    wi.add_int32("dflash.w1ax.version", 2)
    wi.write_header_to_file()
    wi.write_kv_data_to_file()
    wi.write_tensors_to_file()
    wi.close()
    with pytest.raises(ValueError, match="scalar UINT32"):
        native.gguf_witness(bad_i32_w1ax, "w1m", target_vocab_size=248320)

    bad_i32_wsp = root / "release-v2/bad-i32-wsp.gguf"
    ws = gguf.GGUFWriter(str(bad_i32_wsp), "dflash")
    ws.add_uint32("dflash.block_count", 1)
    ws.add_uint32("dflash.w1ax.version", 2)
    ws.add_int32("dflash.wsp.version", 1)
    ws.write_header_to_file()
    ws.write_kv_data_to_file()
    ws.write_tensors_to_file()
    ws.close()
    with pytest.raises(ValueError, match="scalar UINT32"):
        native.gguf_witness(bad_i32_wsp, "wsp", target_vocab_size=248320)

    bad_v1_mid = root / "release-v2/bad-v1-midpoint.gguf"
    vm = gguf.GGUFWriter(str(bad_v1_mid), "dflash")
    vm.add_uint32("dflash.block_count", 1)
    vm.add_uint32("dflash.w1ax.version", 1)
    vm.add_tensor(
        "blk.0.ffn_down.w1ax_midpoint",
        np.zeros((8,), dtype=np.float32),
        raw_dtype=gguf.GGMLQuantizationType.F32,
    )
    vm.write_header_to_file()
    vm.write_kv_data_to_file()
    vm.write_tensors_to_file()
    vm.close()
    with pytest.raises(ValueError, match="w1ax_midpoint"):
        native.gguf_witness(bad_v1_mid, "w1m", target_vocab_size=248320)

    bad_v1_out = root / "release-v2/bad-v1-output.gguf"
    vo = gguf.GGUFWriter(str(bad_v1_out), "dflash")
    vo.add_uint32("dflash.block_count", 1)
    vo.add_uint32("dflash.w1ax.version", 1)
    vo.add_tensor(
        "output.weight",
        np.zeros((4, 8), dtype=np.float32),
        raw_dtype=gguf.GGMLQuantizationType.F32,
    )
    vo.write_header_to_file()
    vo.write_kv_data_to_file()
    vo.write_tensors_to_file()
    vo.close()
    with pytest.raises(ValueError, match="cannot carry output.weight"):
        native.gguf_witness(bad_v1_out, "w1m")

    dup_sl = root / "release-v2/dup-shortlist.i32"
    dup_sl.write_bytes(b"".join(i.to_bytes(4, "little", signed=True) for i in (0, 0, 2, 3)))
    dup_manifest = copy.deepcopy(ok_manifest)
    dup_manifest["arms"]["higher_precision"]["shortlist"] = dict(
        path="release-v2/dup-shortlist.i32", sha256=sha256_file(dup_sl)
    )
    with pytest.raises(ValueError, match="negative or duplicate"):
        release_plan(root, write_json(root / "rel-dup-sl.json", dup_manifest), v2=True)

    oov_sl = root / "release-v2/oov-shortlist.i32"
    oov_sl.write_bytes(b"".join(i.to_bytes(4, "little", signed=True) for i in (0, 1, 248320)))
    oov_sl_manifest = copy.deepcopy(ok_manifest)
    oov_sl_manifest["arms"]["higher_precision"]["shortlist"] = dict(
        path="release-v2/oov-shortlist.i32", sha256=sha256_file(oov_sl)
    )
    with pytest.raises(ValueError, match="exceed vocabulary size"):
        release_plan(root, write_json(root / "rel-oov-sl.json", oov_sl_manifest), v2=True)

    d2t_hp = root / "release-v2/hp-d2t.gguf"
    hd = gguf.GGUFWriter(str(d2t_hp), "dflash")
    hd.add_string("general.name", "higher_precision")
    hd.add_uint32("dflash.block_count", 1)
    hd.add_uint32("dflash.vocab_size", 248320)
    q4k_row = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]
    for proj in ("gate", "up", "down"):
        hd.add_tensor(
            f"blk.0.ffn_{proj}.weight",
            np.zeros((1, q4k_row), dtype=np.uint8),
            raw_dtype=gguf.GGMLQuantizationType.Q4_K,
        )
    for pname in ("fc.weight",) + tuple(
        f"blk.0.attn_{proj}.weight" for proj in ("q", "k", "v", "output")
    ):
        hd.add_tensor(
            pname,
            np.zeros((2, 2), dtype=np.float32),
            raw_dtype=gguf.GGMLQuantizationType.F32,
        )
    hd.add_tensor(
        "d2t", np.array([0, 7, 3], dtype=np.int64), raw_dtype=gguf.GGMLQuantizationType.I64
    )
    hd.add_tensor(
        "output.weight",
        np.zeros((3, q4k_row), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.Q4_K,
    )
    hd.write_header_to_file()
    hd.write_kv_data_to_file()
    hd.write_tensors_to_file()
    hd.close()
    d2t_sl_manifest = copy.deepcopy(ok_manifest)
    d2t_sl_manifest["arms"]["higher_precision"].update(
        path="release-v2/hp-d2t.gguf", sha256=sha256_file(d2t_hp)
    )
    with pytest.raises(ValueError, match="carries a d2t mapping"):
        release_plan(root, write_json(root / "rel-d2t-sl.json", d2t_sl_manifest), v2=True)
