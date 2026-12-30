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


def _write_gguf(
    path: Path,
    arch: str,
    *,
    name: str,
    w1ax: int | None = None,
    wsp: int | None = None,
    shortlist_size: int | None = None,
    extra_ffn: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_string("general.name", name)
    if w1ax is not None:
        writer.add_uint32("dflash.w1ax.version", w1ax)
    if wsp is not None:
        writer.add_uint32("dflash.wsp.version", wsp)
    if shortlist_size is not None:
        writer.add_uint32("dflash.vocab_shortlist.size", shortlist_size)
    if arch == "dflash" and (w1ax is None or extra_ffn):
        kind = (
            gguf.GGMLQuantizationType.IQ1_S
            if name == "one_bit_competitor"
            else gguf.GGMLQuantizationType.Q4_K
        )
        width = gguf.GGML_QUANT_SIZES[kind][1]
        writer.add_tensor(
            "blk.0.ffn_up.weight", np.zeros((1, width), dtype=np.uint8), raw_dtype=kind
        )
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
        if drafter is not None:
            fields = gguf.GGUFReader(drafter).fields
            arm_tag = str(fields["general.name"].contents()) if "general.name" in fields else "draft"
            print("DFlash exec_cropped active", flush=True)
            if "dflash.w1ax.version" in fields:
                print("W1_M fused gate+up+swiglu+down_pack launched", flush=True)
            if "dflash.wsp.version" in fields and int(fields["dflash.wsp.version"].contents()) == 1:
                print("WSP CUDA packed projections launched", flush=True)

        rates = {
            "target": (0, 0, 0.0020),
            "stock": (2, 4, 0.0016),
            "higher_precision": (3, 4, 0.0014),
            "one_bit_competitor": (3, 5, 0.0015),
            "bitdraft": (4, 5, 0.0010),
        }
        acc_n, prop_n, delay = rates.get(arm_tag, (2, 4, 0.0012))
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
    _write_gguf(root / MODELS["w1m"], "dflash", name="w1m", w1ax=2, shortlist_size=65536)
    _write_gguf(root / MODELS["wsp"], "dflash", name="wsp", w1ax=2, wsp=1, shortlist_size=24576)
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
    _write_gguf(root / bd_rel, "dflash", name="bitdraft", w1ax=2, wsp=1, shortlist_size=24576)
    (root / sl_rel).parent.mkdir(parents=True, exist_ok=True)
    (root / sl_rel).write_bytes(b"\x01\x00\x00\x00" * 16)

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
        "blk.0.ffn_up.weight": "IQ1_S"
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
    assert _logged_bitdraft_env(run / "batch/b1-g0-target/server.log") == qualified_runtime_env(
        1, speculative=False
    )
    assert _logged_bitdraft_env(run / "batch/b1-g0-bitdraft/server.log") == qualified_runtime_env(
        1, speculative=True
    )
    assert _logged_bitdraft_env(run / "batch/b4-g0-target/server.log") == qualified_runtime_env(
        4, speculative=False
    )
    assert _logged_bitdraft_env(run / "batch/b4-g0-bitdraft/server.log") == qualified_runtime_env(
        4, speculative=True
    )

    # Verify cryptographic bindings in run.json and launch.json
    bundle = load_runtime_manifest(runtime_manifest)
    sampler_sha = sha256_file(bundle.sampler_dir / "result.json")
    batch_run: Row = read_json(run / "batch/run.json")
    assert batch_run["sampler"] == sampler_sha
    assert batch_run["runtime"]["manifest_sha256"] == bundle.manifest_sha256
    assert batch_run["runtime"]["server_sha256"] == bundle.server_sha256
    assert batch_run["runtime"]["verifier_sha256"] == bundle.verifier_sha256
    assert batch_run["runtime"]["libraries"] == bundle.library_hashes
    assert batch_run["runtime"]["env"] == runtime_env_matrix()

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
