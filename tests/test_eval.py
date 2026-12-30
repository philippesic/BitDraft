import json
from pathlib import Path

import pytest

from bitdraft.config import qualified_runtime_env
from bitdraft.data import isolation
from bitdraft.eval import gate
from bitdraft.eval.calibrate import calibration_arm, predict, tokens_per_round
from bitdraft.eval.compare import Arm, Comparison, FilePin, run_comparison
from bitdraft.eval.gate import RULES, balanced_general, drift_margin, judge, require_roster
from bitdraft.eval.live import Sandbox, calls
from bitdraft.eval.metrics import (
    by_scenario,
    compact_json,
    length_band,
    native_counts,
    reconcile,
    reported_band,
    rounds,
    signature,
    totals,
    verify_generation,
)
from bitdraft.eval.stats import against_baseline, interval, paired
from bitdraft.eval.verifier import reduce_verifier_trace
from bitdraft.io import (
    Record,
    canonical_json,
    file_ref,
    number,
    read_json,
    record,
    sha256_file,
    write_json,
)
from bitdraft.runtime.server import (
    completion_payload,
    cuda_identity,
    parse_resident_memory,
    request,
    resident_memory,
    server_argv,
)


def _gen(payload: Record, speculative: bool) -> Record:
    return {
        "seed": payload["seed"],
        "top_k": payload["top_k"],
        "n_predict": payload["n_predict"],
        "temperature": payload["temperature"],
        "top_p": payload["top_p"],
        "min_p": payload["min_p"],
        "ignore_eos": False,
        "grammar": "",
        "repeat_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "dynatemp_range": 0.0,
        "speculative.types": "draft-dflash" if speculative else "none",
    }


def _row(
    arm: str,
    group: str,
    task: str,
    category: str,
    wall: float,
    proposed: int,
    accepted: int,
    scenario: str = "general",
) -> Record:
    return {
        "arm": arm,
        "group": group,
        "task": task,
        "category": category,
        "scenario": scenario,
        "rep": 0,
        "seed": 8101,
        "tokens": 100,
        "wall_seconds": wall,
        "stop_type": "eos",
        "correct": True,
        "native": {
            "proposed": proposed,
            "accepted": accepted,
            "acceptance": accepted / proposed if proposed else None,
        },
        "server_prompt_seconds": 0.05,
        "server_prediction_seconds": wall - 0.05,
    }


def test_server_argv_and_completion_payload() -> None:
    tgt = server_argv(
        Path("/s"), Path("/t"), 8080, 32768, unified_cache=True, context_checkpoints=False
    )
    assert "--kv-unified" in tgt and tgt[tgt.index("--ctx-checkpoints") + 1] == "0"
    dft = server_argv(
        Path("/s"), Path("/t"), 8081, 16384, drafter=Path("/d"), depth=5, shortlist=Path("/sl")
    )
    assert dft[dft.index("--spec-draft-n-max") + 1] == "5"
    assert dft[dft.index("--spec-draft-shortlist") + 1] == "/sl"
    with pytest.raises(ValueError, match="shortlist"):
        server_argv(Path("/s"), Path("/t"), 8080, 4096, shortlist=Path("/sl"))
    payload = completion_payload([1, 2, 3], 64, 8101, temperature=0.7, top_p=0.9)
    assert (
        payload["n_predict"] == 64
        and payload["temperature"] == 0.7
        and payload["return_tokens"] is True
    )


def test_metrics_verification_reconcile_and_aggregates() -> None:
    payload = completion_payload([1, 2], 16, 8101)
    resp: Record = {
        "tokens": [5, 6, 7, 8, 9],
        "content": "hello",
        "stop_type": "eos",
        "stopping_word": "",
        "truncated": False,
        "generation_settings": _gen(payload, True),
        "timings": {"draft_n": 6, "draft_n_accepted": 3, "prompt_ms": 10.0, "predicted_ms": 40.0},
    }
    assert signature(resp)["tokens"] == [5, 6, 7, 8, 9]
    verify_generation(resp, payload, speculative=True)
    with pytest.raises(ValueError):
        verify_generation(resp, payload, speculative=False)
    assert native_counts(resp, True) == {"proposed": 6, "accepted": 3, "acceptance": 0.5}
    with pytest.raises(ValueError, match="draft counters"):
        native_counts(resp, False)

    log = (
        "#calls(b,g,a) = 1 1 1, #gen drafts = 1, #acc drafts = 1, #gen tokens = 3, #acc tokens = 1\n"
        "#calls(b,g,a) = 2 2 2, #gen drafts = 3, #acc drafts = 2, #gen tokens = 9, #acc tokens = 4\n"
    )
    warm = resp | {"timings": {"draft_n": 3, "draft_n_accepted": 1}}
    reconcile(log, [warm, resp], warmups=1)
    with pytest.raises(ValueError, match="disagree"):
        reconcile(log, [warm, resp | {"timings": {"draft_n": 6, "draft_n_accepted": 4}}], warmups=1)

    assert rounds(2, 22, 15, 10)["derived_rounds"] == 10
    assert [length_band(n) for n in (100, 512, 2048, 8192)] == [0, 1, 2, 3]
    assert reported_band(20000) == 4
    rows = [
        _row("target", "g1", "t1", "code", 2.0, 0, 0, "coding-requests"),
        _row("target", "g2", "t2", "code", 2.0, 0, 0, "coding-requests"),
        _row("baseline", "g1", "t1", "code", 1.0, 60, 40, "coding-requests"),
        _row("baseline", "g2", "t2", "code", 1.0, 60, 40, "coding-requests"),
    ]
    assert totals(rows[2:])["tokens_per_second"] == pytest.approx(100.0)
    summary = record(record(by_scenario(rows)["coding-requests"])["summary"])
    assert number(record(summary["baseline"])["speed_vs_target"]) == pytest.approx(2.0)


def test_stats_paired_interval_and_against_baseline() -> None:
    assert interval([]) == {"available": False}
    assert interval([float(i) for i in range(41)]) == {"lower": 1.0, "upper": 39.0}
    rows: list[Record] = []
    for idx, (cat, tb, tc) in enumerate(
        [("code", 2.0, 1.5), ("code", 2.2, 1.6), ("math", 1.8, 1.4), ("math", 2.1, 1.5)]
    ):
        rows.append(_row("baseline", f"g{idx}", f"t{idx}", cat, tb, 80, 40))
        rows.append(_row("cand", f"g{idx}", f"t{idx}", cat, tc, 80, 52))
    res = paired(rows, "cand", "baseline", draws=200, family=2)
    assert res["interval_available"] is True and number(res["speed_ratio"]) > 1.2
    assert number(res["acceptance_difference"]) == pytest.approx(0.15)
    assert against_baseline(rows)["cand"] == paired(rows, "cand", "baseline", family=1)
    sparse = rows + [
        _row("baseline", "g9", "t9", "rare", 2.0, 80, 40),
        _row("cand", "g9", "t9", "rare", 1.5, 80, 52),
    ]
    assert paired(sparse, "cand", "baseline", draws=200)["interval_available"] is False


def test_calibrate_math_predict_and_arm(tmp_path: Path) -> None:
    assert tokens_per_round([0.8, 0.5, 0.2], 0) == pytest.approx(1.0)
    assert tokens_per_round([0.8, 0.5, 0.2], 3) == pytest.approx(2.5)
    survival_rows: list[Record] = [
        {
            "task": f"t{i}",
            "category": "code",
            "tokens": 61,
            "accepted": 30,
            "wall_seconds": 0.4,
            "predicted_ms": 350.0,
            "draft_rounds": 30,
            "reached": [24, 15, 6],
        }
        for i in range(2)
    ]
    costs: list[Record] = [
        {"depth": d, "ms_per_round": 10.0 + d, "overhead_seconds_per_request": 0.05}
        for d in range(4)
    ]
    rec = record(predict(survival_rows, costs, depth=3)["recommendation"])
    assert rec["depth"] in (1, 2, 3) and number(rec["speculation_gain"]) > 1.0

    pin_a = FilePin.capture(write_json(tmp_path / "a.gguf", {"id": "a"}))
    pin_b = FilePin.capture(write_json(tmp_path / "b.gguf", {"id": "b"}))
    spec = Comparison(
        source=pin_a,
        binary=pin_a,
        libraries=(pin_a,),
        target=pin_a,
        arms=(Arm("target", None), Arm("cand", pin_a)),
        workload=pin_a,
        tasks=(),
        repeats=1,
        warmups=0,
        context=1024,
        depth=3,
        role="dev",
        tier="screen",
        protected=frozenset({"heldout24"}),
        shortlists=(("cand", pin_b),),
    )
    assert calibration_arm(spec, pin_a) == Arm("cand", pin_a)
    with pytest.raises(ValueError, match="unambiguous"):
        calibration_arm(spec, pin_b)


def test_verifier_trace_oracle() -> None:
    def line(entry: Record) -> str:
        return "log BINARY_VERIFIER_TRACE " + json.dumps(entry)

    summary = reduce_verifier_trace(
        [
            line(
                {
                    "proposed": [10, 11],
                    "target_argmax": [10, 11, 12],
                    "accepted_tokens": [10, 11, 12],
                    "eog_ids": [99],
                    "rejection": False,
                    "replay": False,
                    "committed": True,
                }
            ),
            line(
                {
                    "proposed": [20, 21],
                    "target_argmax": [20, 99, 22],
                    "accepted_tokens": [20, 99],
                    "eog_ids": [99],
                    "rejection": False,
                    "replay": False,
                    "committed": True,
                }
            ),
            line(
                {
                    "proposed": [30, 31],
                    "target_argmax": [30, 32, 33],
                    "accepted_tokens": [30, 32],
                    "eog_ids": [99],
                    "rejection": False,
                    "replay": True,
                    "committed": True,
                }
            ),
            line(
                {
                    "proposed": [40, 41],
                    "target_argmax": [40, 41, 42],
                    "accepted_tokens": [40, 41, 42],
                    "eog_ids": [99],
                    "rejection": False,
                    "replay": False,
                    "committed": False,
                }
            ),
        ]
    )
    assert (
        summary["rounds"],
        summary["proposed"],
        summary["accepted"],
        summary["rolled_back_rounds"],
        summary["eog_rounds"],
    ) == (4, 6, 3, 1, 1)
    with pytest.raises(ValueError, match="oracle"):
        reduce_verifier_trace(
            [
                line(
                    {
                        "proposed": [10, 11],
                        "target_argmax": [10, 12, 13],
                        "accepted_tokens": [10, 11, 13],
                        "eog_ids": [99],
                        "rejection": False,
                        "replay": False,
                        "committed": True,
                    }
                )
            ]
        )


def test_gate_balanced_roster_judge_and_verdict() -> None:
    assert [t["id"] for t in balanced_general([{"id": f"t{i}"} for i in range(6)])] == [
        "t0",
        "t2",
        "t4",
        "t1",
        "t3",
        "t5",
    ]
    manifest: Record = {
        "schema": "release-gate-prepared-v2",
        "workloads": {name: {"sha256": digest} for name, digest in gate.WORKLOADS.items()},
    }
    require_roster(manifest, {"sha256": gate.DEFINITION})
    with pytest.raises(ValueError):
        require_roster(manifest | {"schema": "old"}, {"sha256": gate.DEFINITION})

    good_rows: list[Record] = []
    bad_rows: list[Record] = []
    for idx in range(4):
        for scen in ("general", "tool-calls"):
            good_rows.append(_row("stock", f"g{idx}", f"{scen}-{idx}", "c", 1.0, 80, 40, scen))
            good_rows.append(_row("cand", f"g{idx}", f"{scen}-{idx}", "c", 0.85, 80, 48, scen))
            bad_rows.append(_row("stock", f"g{idx}", f"{scen}-{idx}", "c", 1.0, 80, 40, scen))
            bad_rows.append(_row("cand", f"g{idx}", f"{scen}-{idx}", "c", 1.2, 80, 30, scen))
    assert judge(good_rows, "cand", "stock", RULES["stock"], ["tool-calls"], [])["passed"] is True
    assert judge(bad_rows, "cand", "stock", RULES["stock"], ["tool-calls"], [])["passed"] is False
    assert drift_margin(
        {"interval_available": True, "speed_ratio_95_interval": {"lower": 0.98, "upper": 1.03}}
    ) == pytest.approx(0.03)


def test_live_calls_and_sandbox(tmp_path: Path) -> None:
    native = "<tool_call><function=read_file><parameter=path> src/app.py </parameter><parameter=start_line>2</parameter></function></tool_call>"
    assert calls(native) == [("read_file", {"path": "src/app.py", "start_line": 2})]
    assert calls(
        '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>', json_only=True
    ) == [("list_files", {})]
    with pytest.raises(ValueError, match="duplicate"):
        calls(
            "<tool_call><function=read_file><parameter=path>a</parameter><parameter=path>b</parameter></function></tool_call>"
        )

    box = Sandbox(
        tmp_path / "sb",
        {"schema": 1, "files": {"pkg/app.py": "a = 1\nb = 2\n"}, "checks": "print('OK')\n"},
    )
    assert box.invoke("list_files", {}) == "pkg/app.py"
    assert (
        box.invoke("replace_text", {"path": "pkg/app.py", "old": "b = 2", "new": "b = 20"})
        == "Text replaced."
    )
    assert box.state()["pkg/app.py"] == "a = 1\nb = 20\n"
    with pytest.raises(ValueError):
        box.invoke("read_file", {"path": "../checks/check.py"})


@pytest.mark.parametrize(
    "fault", ["split-group", "duplicate", "category", "scenario", "query", "time", "counts"]
)
def test_paired_integrity(fault: str) -> None:
    rows = [
        _row(arm, f"g{i}", f"t{i}", "math", 1, 10, 5)
        for i in range(3)
        for arm in ("candidate", "baseline")
    ]
    if fault in {"split-group", "duplicate"}:
        rows.extend(
            [row | {"group": "extra", "rep": int(fault == "split-group")} for row in rows[:2]]
        )
    elif fault == "query":
        rows[0]["request_sha256"] = "another request"
    elif fault == "time":
        rows[0]["wall_seconds"] = 0
        rows[1]["wall_seconds"] = 0
        rows.extend([row | {"rep": 1, "wall_seconds": 1} for row in rows[:2]])
    elif fault == "counts":
        rows[0]["native"] = {"proposed": 2, "accepted": 3}
    else:
        rows[0][fault] = "wrong"
    with pytest.raises(ValueError):
        paired(rows, "candidate", "baseline", draws=100)


@pytest.mark.parametrize("control", ["stock", "custom"])
def test_request_weighting_and_named_control(control: str) -> None:
    rows: list[Record] = []
    for group in ("one", "two"):
        for seed, tokens, seconds, proposed, accepted in [(1, 20, 2, 15, 12), (2, 80, 3, 85, 28)]:
            for arm in ("candidate", control):
                rows.append(
                    _row(
                        arm,
                        group,
                        group,
                        "math",
                        seconds * (1 if arm == "candidate" else 2),
                        proposed,
                        accepted if arm == "candidate" else 0,
                    )
                    | {"tokens": tokens, "seed": seed}
                )
    result = record(
        by_scenario(rows, paired_control=control if control == "custom" else None)["general"]
    )
    summary = record(record(result["summary"])["candidate"])
    assert summary["tokens_per_second"] == 20
    assert summary["acceptance"] == 0.4
    assert summary["speed_vs_" + control] == 2
    pair = record(record(result["comparisons"])["candidate/" + control])
    assert pair["groups"] == 2 and pair["speed_ratio"] == 2
    assert pair["acceptance_difference"] == 0.4


def test_server_proxy_bypass_nonzero_gpu_and_multiline_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.server
    import os
    import stat
    import sys
    import textwrap
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = False
    port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
        assert request(port, "health", timeout=5.0) == {"status": "ok"}
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)

    bin_dir = tmp_path / "smi-bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text(
        f"#!{sys.executable}\n"
        + textwrap.dedent(
            """
            import sys
            args = sys.argv[1:]
            idx = args[args.index("-i") + 1] if "-i" in args else "ALL"
            if any("memory.used" in a for a in args):
                print("3072")
                print("1024")
            else:
                print(f"GPU-{idx}, 570.00, 16384 MiB, UUID-{idx}")
            """
        ).lstrip(),
        encoding="utf-8",
    )
    smi.chmod(smi.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    assert cuda_identity().strip() == "GPU-1, 570.00, 16384 MiB, UUID-1"
    assert resident_memory() == pytest.approx(3072.0)
    assert parse_resident_memory("2048\n1024\n") == pytest.approx(2048.0)
    with pytest.raises(ValueError, match="empty resident memory"):
        parse_resident_memory(" \n ")


def test_compare_v15_runtime_env_library_maps_isolation_and_sampler_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_nvidia_smi: Path
) -> None:
    import stat
    import sys
    import textwrap

    from tests.test_gate import _qualification

    assert fake_nvidia_smi.is_file()
    bin_dir = tmp_path / "rt-bin"
    bin_dir.mkdir()
    lib = bin_dir / "libggml.so"
    lib.write_bytes(b"ELF-lib" + b"\x00" * 4096)
    srv = bin_dir / "llama-server"
    srv.write_text(
        f"#!{sys.executable}\n"
        + textwrap.dedent(
            """
            import http.server, json, mmap, os, signal, sys
            from pathlib import Path

            argv = sys.argv[1:]
            port = int(argv[argv.index("--port") + 1])
            drafter = argv[argv.index("-md") + 1] if "-md" in argv else None
            spec_type = argv[argv.index("--spec-type") + 1]
            f = (Path(__file__).resolve().parent / "libggml.so").open("rb")
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            env_out = {k: v for k, v in sorted(os.environ.items()) if k.startswith("BITDRAFT_")}
            print("ENV=" + json.dumps(env_out, sort_keys=True), flush=True)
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
                    self._send({"status": "ok"})
                def do_POST(self) -> None:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
                    if self.path == "/apply-template":
                        self._send({"prompt": "user:hi"})
                        return
                    if self.path == "/tokenize":
                        self._send({"tokens": [10, 11]})
                        return
                    state["calls"] += 1
                    draft_n = 3 if drafter else 0
                    draft_acc = 2 if drafter else 0
                    if drafter:
                        state["gen"] += draft_n
                        state["acc"] += draft_acc
                        print(
                            f"#calls(b,g,a) = {state['calls']} {state['calls']} {state['calls']}, "
                            f"#gen drafts = {state['calls']}, #acc drafts = {state['calls']}, "
                            f"#gen tokens = {state['gen']}, #acc tokens = {state['acc']}",
                            flush=True,
                        )
                    self._send(
                        {
                            "tokens": [1, 2, 99],
                            "content": "ok",
                            "stop_type": "eos",
                            "stopping_word": "",
                            "truncated": False,
                            "stop": True,
                            "tokens_predicted": 3,
                            "tokens_evaluated": 2,
                            "generation_settings": {
                                "seed": body["seed"],
                                "top_k": body["top_k"],
                                "n_predict": body["n_predict"],
                                "temperature": body["temperature"],
                                "top_p": body["top_p"],
                                "min_p": body["min_p"],
                                "ignore_eos": False,
                                "grammar": "",
                                "repeat_penalty": 1.0,
                                "frequency_penalty": 0.0,
                                "presence_penalty": 0.0,
                                "dynatemp_range": 0.0,
                                "speculative.types": spec_type,
                            },
                            "timings": {
                                "draft_n": draft_n,
                                "draft_n_accepted": draft_acc,
                                "prompt_ms": 1.0,
                                "predicted_ms": 2.0,
                                "cache_n": 0,
                                "prompt_n": 2,
                                "predicted_n": 3,
                            },
                        }
                    )

            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
            try:
                server.serve_forever(poll_interval=0.01)
            except SystemExit:
                pass
            finally:
                server.server_close()
                m.close()
                f.close()
            """
        ).lstrip(),
        encoding="utf-8",
    )
    srv.chmod(srv.stat().st_mode | stat.S_IXUSR)

    target_path = tmp_path / "target.gguf"
    target_path.write_bytes(b"q4km-target")
    cand_path = tmp_path / "cand.gguf"
    cand_path.write_bytes(b"q4km-cand")
    wl_path = write_json(
        tmp_path / "wl.json",
        {
            "schema": 1,
            "tasks": [
                {
                    "id": "t0",
                    "group": "g0",
                    "role": "dev",
                    "category": "math",
                    "scenario": "general",
                    "messages": [{"role": "user", "content": "hi"}],
                    "output_cap": 8,
                }
            ],
        },
    )
    binary_ref = file_ref(srv)
    lib_ref = file_ref(lib)
    source_ref = file_ref(
        write_json(tmp_path / "runtime.json", {"artifacts": [binary_ref, lib_ref]})
    )
    base_spec: Record = {
        "schema": "native-comparison-v1",
        "source": source_ref,
        "binary": binary_ref,
        "libraries": [lib_ref],
        "target": file_ref(target_path),
        "arms": [
            {"name": "target", "drafter": None},
            {"name": "cand", "drafter": file_ref(cand_path)},
        ],
        "workload": file_ref(wl_path),
        "role": "dev",
        "tier": "pilot",
        "repeats": 1,
        "warmups": 0,
        "context": 4096,
        "depth": 3,
        "runtime_env": "qualified",
    }

    # Reject p1f0 in runtime_env
    bad_p1f0 = write_json(
        tmp_path / "p1f0.json",
        base_spec
        | {"runtime_env": {"BITDRAFT_PACK_DRAFT": "1", "BITDRAFT_PACK_FA_CONSISTENT": "0"}},
    )
    with pytest.raises(ValueError, match="unsafe p1f0"):
        Comparison.load(bad_p1f0)

    # E02/E10: reject non-approved or non-BITDRAFT_* keys in runtime_env
    for bad_key, bad_val in (
        ("CUDA_VISIBLE_DEVICES", "1"),
        ("GGML_CUDA_DECODE_CONSISTENT", "0"),
        ("LD_LIBRARY_PATH", "/tmp/evil"),
        ("BITDRAFT_GPU_TOP1_FORCE_FALLBACK", "1"),
        ("UNAPPROVED_VAR", "1"),
    ):
        bad_env = write_json(
            tmp_path / f"bad-env-{bad_key}.json",
            base_spec | {"runtime_env": {bad_key: bad_val}},
        )
        with pytest.raises(ValueError, match="approved BITDRAFT_\\* variables"):
            Comparison.load(bad_env)

    # E02/E10: reject runtime_env on frozen v1 gate tier
    gate_wl = write_json(
        tmp_path / "gate-wl.json",
        {
            "schema": 1,
            "tasks": [
                {
                    "id": "g0",
                    "group": "g0",
                    "role": "confirmation",
                    "category": "math",
                    "scenario": "general",
                    "messages": [{"role": "user", "content": "hi"}],
                    "output_cap": 8,
                }
            ],
        },
    )
    gate_base = base_spec | {"role": "confirmation", "tier": "gate", "workload": file_ref(gate_wl)}
    for bad_gate_env in ("qualified", {"BITDRAFT_GPU_TOP1": "1"}, None):
        bad_gate = write_json(
            tmp_path / f"bad-gate-{type(bad_gate_env).__name__}.json",
            gate_base | {"runtime_env": bad_gate_env},
        )
        with pytest.raises(ValueError, match="not permitted on the frozen v1 gate"):
            Comparison.load(bad_gate)

    # Approved BITDRAFT_* dict in non-gate comparison is accepted
    ok_custom_env = write_json(
        tmp_path / "ok-custom-env.json",
        base_spec | {"runtime_env": {"BITDRAFT_GPU_TOP1": "1", "BITDRAFT_PREFILL": "1"}},
    )
    assert Comparison.load(ok_custom_env).env_dict() == {
        "BITDRAFT_GPU_TOP1": "1",
        "BITDRAFT_PREFILL": "1",
    }

    # Reject mismatched sampler trials against sibling specification.json
    sampler_dir = tmp_path / "sampler"
    sampler_dir.mkdir()
    qual = _qualification(base_spec) | {"library_sha256": {"libggml.so": lib_ref["sha256"]}}
    qual_path = write_json(sampler_dir / "result.json", qual)
    write_json(sampler_dir / "specification.json", {"schema": 1, "device": "cuda", "trials": 20000})
    bad_trials_spec = write_json(
        tmp_path / "bad-trials.json",
        base_spec
        | {
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 0,
                "min_p": 0.0,
                "seeds": [9201],
                "qualification": file_ref(qual_path),
            }
        },
    )
    with pytest.raises(ValueError, match="distribution test"):
        Comparison.load(bad_trials_spec).verify()

    # Run comparison with isolation.TARGET matched so isolation_sha256 is bound in result.json
    monkeypatch.setattr(isolation, "TARGET", sha256_file(target_path))
    monkeypatch.setattr(isolation, "CURRENT", tmp_path / "current.json")
    monkeypatch.setattr(isolation, "SNAPSHOT", sha256_file(write_json(tmp_path / "snap", {})))
    write_json(tmp_path / "bank", {})
    iso_dir = tmp_path / "iso"
    iso_raw: Record = {
        "schema": isolation.POLICY,
        "snapshot": file_ref(tmp_path / "snap"),
        "banks": [file_ref(tmp_path / "bank")],
        "workloads": [file_ref(wl_path)],
        "streams": [],
        "dev": [],
    }
    iso_spec = write_json(iso_dir / "plan.json", iso_raw)
    from bitdraft.data.protection import canonical_identity

    iso_rep = write_json(
        iso_dir / "report.json", {"binding": canonical_identity([isolation.POLICY, iso_raw])}
    )
    iso_rev = write_json(
        iso_dir / "review.json",
        {
            "report_sha256": sha256_file(iso_rep),
            "semantic_review": "clear",
            "reviewer": "fixture",
        },
    )
    iso_rcpt = write_json(
        iso_dir / "receipt.json",
        {
            "schema": isolation.POLICY,
            "spec": file_ref(iso_spec),
            "report": file_ref(iso_rep),
            "review": file_ref(iso_rev),
            "quarantined": [],
            "dependencies": [],
            "dev": [],
            "admissions": [],
        },
    )
    write_json(
        tmp_path / "current.json",
        {"inventory": isolation.inventory_hashes(iso_raw), "receipt": file_ref(iso_rcpt)},
    )
    out = tmp_path / "cmp-out"
    res = run_comparison(write_json(tmp_path / "cmp.json", base_spec), out)
    expected_env = qualified_runtime_env(1, speculative=True)
    assert res["runtime_env"] == expected_env
    assert res["isolation_sha256"] == sha256_file(iso_rcpt)
    cmd = read_json(out / "0-0-target/command.json")
    assert cmd["runtime_env"] == expected_env
    log = (out / "0-0-cand/server.log").read_text(encoding="utf-8")
    assert "ENV=" + json.dumps(expected_env, sort_keys=True) in log
    assert read_json(out / "0-0-cand/release.json") == {"returncode": 0, "reaped": True}
    assert compact_json(res) and canonical_json(res)
