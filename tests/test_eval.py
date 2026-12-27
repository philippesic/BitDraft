import json
from pathlib import Path

import pytest

from bitdraft.eval import gate
from bitdraft.eval.calibrate import calibration_arm, predict, tokens_per_round
from bitdraft.eval.compare import Arm, Comparison, FilePin
from bitdraft.eval.gate import (
    RULES,
    balanced_general,
    drift_margin,
    gate_verdict,
    judge,
    require_roster,
)
from bitdraft.eval.live import Sandbox, calls
from bitdraft.eval.metrics import (
    by_scenario,
    compact_json,
    json_sha256,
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
from bitdraft.io import Record, file_ref, number, record, sha256_file, write_json
from bitdraft.runtime.server import completion_payload, server_argv


def _gen_settings(
    payload: Record,
    speculative: bool,
    speculation: str = "draft-dflash",
) -> Record:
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
        "speculative.types": speculation if speculative else "none",
    }


def _stat_row(
    arm: str,
    group: str,
    task: str,
    category: str,
    tokens: int,
    wall: float,
    proposed: int,
    accepted: int,
    scenario: str = "general",
    rep: int = 0,
    seed: int = 8101,
    correct: bool = True,
) -> Record:
    return {
        "arm": arm,
        "group": group,
        "task": task,
        "category": category,
        "scenario": scenario,
        "rep": rep,
        "seed": seed,
        "tokens": tokens,
        "wall_seconds": wall,
        "stop_type": "eos",
        "correct": correct,
        "native": {
            "proposed": proposed,
            "accepted": accepted,
            "acceptance": accepted / proposed if proposed else None,
        },
        "server_prompt_seconds": 0.05,
        "server_prediction_seconds": wall - 0.05,
    }


def test_server_argv_and_completion_payload() -> None:
    target_argv = server_argv(
        Path("/bin/llama-server"),
        Path("/m/target.gguf"),
        8080,
        32768,
        unified_cache=True,
        context_checkpoints=False,
    )
    assert "--spec-type" in target_argv
    assert target_argv[target_argv.index("--spec-type") + 1] == "none"
    assert "--kv-unified" in target_argv
    assert "--ctx-checkpoints" in target_argv
    assert target_argv[target_argv.index("--ctx-checkpoints") + 1] == "0"
    assert "-md" not in target_argv

    draft_argv = server_argv(
        Path("/bin/llama-server"),
        Path("/m/target.gguf"),
        8081,
        16384,
        drafter=Path("/m/draft.gguf"),
        depth=5,
        speculation="draft-dflash",
        shortlist=Path("/m/shortlist.i32"),
    )
    assert draft_argv[draft_argv.index("--spec-draft-n-max") + 1] == "5"
    assert draft_argv[draft_argv.index("--spec-draft-shortlist") + 1] == "/m/shortlist.i32"
    assert draft_argv[draft_argv.index("--spec-type") + 1] == "draft-dflash"

    with pytest.raises(ValueError, match="shortlist"):
        server_argv(Path("/bin/s"), Path("/m/t"), 8080, 4096, shortlist=Path("/m/sl"))
    with pytest.raises(ValueError, match="unsupported"):
        server_argv(Path("/bin/s"), Path("/m/t"), 8080, 4096, drafter=Path("/m/d"), speculation="x")

    payload = completion_payload([1, 2, 3], 64, 8101, temperature=0.7, top_p=0.9)
    assert payload == {
        "prompt": [1, 2, 3],
        "n_predict": 64,
        "temperature": 0.7,
        "seed": 8101,
        "top_p": 0.9,
        "top_k": 0,
        "min_p": 0.0,
        "cache_prompt": False,
        "return_tokens": True,
    }


def test_metrics_verification_reconcile_and_aggregates() -> None:
    payload = completion_payload([1, 2], 16, 8101)
    resp: Record = {
        "tokens": [5, 6, 7, 8, 9],
        "content": "hello",
        "stop_type": "eos",
        "stopping_word": "",
        "truncated": False,
        "generation_settings": _gen_settings(payload, speculative=True),
        "timings": {"draft_n": 6, "draft_n_accepted": 3, "prompt_ms": 10.0, "predicted_ms": 40.0},
    }
    assert signature(resp) == {
        "tokens": [5, 6, 7, 8, 9],
        "content": "hello",
        "stop_type": "eos",
        "stopping_word": "",
        "truncated": False,
    }
    verify_generation(resp, payload, speculative=True)
    with pytest.raises(ValueError):
        verify_generation(resp, payload, speculative=False)
    bad_pen = resp | {"generation_settings": _gen_settings(payload, True) | {"repeat_penalty": 1.1}}
    with pytest.raises(ValueError, match="penalty"):
        verify_generation(bad_pen, payload, speculative=True)

    counts = native_counts(resp, speculative=True)
    assert counts == {"proposed": 6, "accepted": 3, "acceptance": 0.5}
    zero_resp = resp | {"timings": {"draft_n": 0, "draft_n_accepted": 0}}
    assert native_counts(zero_resp, speculative=True)["acceptance"] is None

    log = (
        "#calls(b,g,a) = 1 1 1, #gen drafts = 1, #acc drafts = 1, #gen tokens = 3, #acc tokens = 1\n"
        "#calls(b,g,a) = 2 2 2, #gen drafts = 3, #acc drafts = 2, #gen tokens = 9, #acc tokens = 4\n"
    )
    warm = resp | {"timings": {"draft_n": 3, "draft_n_accepted": 1}}
    reconcile(log, [warm, resp], warmups=1)
    mismatch = resp | {"timings": {"draft_n": 6, "draft_n_accepted": 4}}
    with pytest.raises(ValueError, match="disagree"):
        reconcile(log, [warm, mismatch], warmups=1)
    fallback_log = (
        "#calls(b,g,a) = 1 1 1, #gen drafts = 1, #acc drafts = 1, #gen tokens = 3, #acc tokens = 1\n"
        "#calls(b,g,a) = 2 1 1, #gen drafts = 1, #acc drafts = 1, #gen tokens = 3, #acc tokens = 1\n"
    )
    with pytest.raises(ValueError, match="fallback-only"):
        reconcile(fallback_log, [warm, zero_resp], warmups=1)

    rnd = rounds(requests=2, tokens=22, proposed=15, accepted=10)
    assert rnd == {
        "derived_rounds": 10,
        "proposed_per_round": 1.5,
        "accepted_per_round": 1.0,
        "emitted_per_round": 2.0,
    }
    assert rounds(1, 10, 0, 0)["derived_rounds"] is None

    assert [length_band(n) for n in (100, 512, 2048, 8192, 16384)] == [0, 1, 2, 3, 3]
    assert reported_band(20000) == 4
    with pytest.raises(ValueError):
        length_band(16385)

    rows = [
        _stat_row("target", "g1", "t1", "code", 100, 2.0, 0, 0, scenario="coding-requests"),
        _stat_row("target", "g2", "t2", "code", 100, 2.0, 0, 0, scenario="coding-requests"),
        _stat_row("baseline", "g1", "t1", "code", 100, 1.0, 60, 40, scenario="coding-requests"),
        _stat_row("baseline", "g2", "t2", "code", 100, 1.0, 60, 40, scenario="coding-requests"),
    ]
    tot = totals([r for r in rows if r["arm"] == "baseline"])
    assert tot["tokens_per_second"] == pytest.approx(100.0)
    assert tot["acceptance"] == pytest.approx(80 / 120)
    scen = by_scenario(rows)
    coding = record(scen["coding-requests"])
    summary = record(coding["summary"])
    base_summary = record(summary["baseline"])
    assert number(base_summary["speed_vs_target"]) == pytest.approx(2.0)


def test_stats_paired_interval_and_against_baseline() -> None:
    assert interval([]) == {"available": False}
    assert interval([float(i) for i in range(41)]) == {"lower": 1.0, "upper": 39.0}
    with pytest.raises(ValueError):
        interval([1.0], alpha=1.0)

    rows: list[Record] = []
    for idx, (cat, t_base, t_cand) in enumerate(
        [("code", 2.0, 1.5), ("code", 2.2, 1.6), ("math", 1.8, 1.4), ("math", 2.1, 1.5)]
    ):
        g = f"g{idx}"
        rows.append(_stat_row("baseline", g, f"task-{idx}", cat, 100, t_base, 80, 40))
        rows.append(_stat_row("cand", g, f"task-{idx}", cat, 100, t_cand, 80, 52))
    res = paired(rows, "cand", "baseline", draws=200, family=2)
    assert res["interval_available"] is True
    assert res["comparison_family"] == 2
    assert isinstance(res["speed_ratio"], float) and res["speed_ratio"] > 1.2
    assert isinstance(res["acceptance_difference"], float)
    assert res["acceptance_difference"] == pytest.approx(0.15)
    assert against_baseline(rows)["cand"] == paired(rows, "cand", "baseline", family=1)

    sparse = rows + [
        _stat_row("baseline", "g9", "task-9", "rare", 100, 2.0, 80, 40),
        _stat_row("cand", "g9", "task-9", "rare", 100, 1.5, 80, 52),
    ]
    assert paired(sparse, "cand", "baseline", draws=200)["interval_available"] is False
    two_sparse = sparse + [
        _stat_row("baseline", "g10", "task-10", "rare2", 100, 2.0, 80, 40),
        _stat_row("cand", "g10", "task-10", "rare2", 100, 1.5, 80, 52),
    ]
    assert (
        paired(two_sparse, "cand", "baseline", draws=200, merge_sparse=True)["interval_available"]
        is True
    )
    with pytest.raises(ValueError):
        against_baseline(rows, control="target")


def test_calibrate_math_predict_and_arm(tmp_path: Path) -> None:
    assert tokens_per_round([0.8, 0.5, 0.2], 0) == pytest.approx(1.0)
    assert tokens_per_round([0.8, 0.5, 0.2], 3) == pytest.approx(2.5)
    assert tokens_per_round([0.8, 0.5, 0.2], 1) == pytest.approx(2.5 / (0.5 + 2 * 0.5))

    survival_rows: list[Record] = [
        {
            "task": "t1",
            "category": "code",
            "tokens": 61,
            "accepted": 30,
            "wall_seconds": 0.40,
            "predicted_ms": 350.0,
            "draft_rounds": 30,
            "reached": [24, 15, 6],
        },
        {
            "task": "t2",
            "category": "math",
            "tokens": 61,
            "accepted": 30,
            "wall_seconds": 0.40,
            "predicted_ms": 350.0,
            "draft_rounds": 30,
            "reached": [24, 15, 6],
        },
    ]
    costs: list[Record] = [
        {"depth": 0, "ms_per_round": 10.0, "overhead_seconds_per_request": 0.05},
        {"depth": 1, "ms_per_round": 11.0, "overhead_seconds_per_request": 0.05},
        {"depth": 2, "ms_per_round": 12.0, "overhead_seconds_per_request": 0.05},
        {"depth": 3, "ms_per_round": 14.0, "overhead_seconds_per_request": 0.05},
    ]
    pred = predict(survival_rows, costs, depth=3)
    rec = record(pred["recommendation"])
    assert rec["depth"] in (1, 2, 3)
    assert number(rec["speculation_gain"]) > 1.0

    pin_a = FilePin.capture(write_json(tmp_path / "a.gguf", {"id": "a"}))
    pin_b = FilePin.capture(write_json(tmp_path / "b.gguf", {"id": "b"}))
    pin_sl = FilePin.capture(write_json(tmp_path / "sl.i32", {"id": "sl"}))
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
        shortlists=(("cand", pin_sl),),
    )
    assert calibration_arm(spec, pin_a) == Arm("cand", pin_a)
    with pytest.raises(ValueError, match="unambiguous"):
        calibration_arm(spec, pin_b)
    dup_spec = Comparison(
        source=pin_a,
        binary=pin_a,
        libraries=(pin_a,),
        target=pin_a,
        arms=(Arm("target", None), Arm("c1", pin_a), Arm("c2", pin_a)),
        workload=pin_a,
        tasks=(),
        repeats=1,
        warmups=0,
        context=1024,
        depth=3,
        role="dev",
        tier="screen",
        protected=frozenset({"heldout24"}),
    )
    with pytest.raises(ValueError, match="unambiguous"):
        calibration_arm(dup_spec, pin_a)


def test_verifier_trace_oracle() -> None:
    def trace(entry: Record) -> str:
        return "log BINARY_VERIFIER_TRACE " + json.dumps(entry)

    lines = [
        trace(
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
        trace(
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
        trace(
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
        trace(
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
    summary = reduce_verifier_trace(lines)
    assert summary["rounds"] == 4
    assert summary["proposed"] == 6
    assert summary["accepted"] == 3
    assert summary["rolled_back_rounds"] == 1
    assert summary["eog_rounds"] == 1

    bad = trace(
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
    with pytest.raises(ValueError, match="oracle"):
        reduce_verifier_trace([bad])


def test_gate_balanced_roster_judge_and_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks: list[Record] = [{"id": f"t{i}"} for i in range(6)]
    assert [t["id"] for t in balanced_general(tasks)] == ["t0", "t2", "t4", "t1", "t3", "t5"]

    definition_ref: Record = {"sha256": gate.DEFINITION}
    good_manifest: Record = {
        "schema": "release-gate-prepared-v2",
        "workloads": {name: {"sha256": digest} for name, digest in gate.WORKLOADS.items()},
    }
    require_roster(good_manifest, definition_ref)
    with pytest.raises(ValueError):
        require_roster(good_manifest | {"schema": "old"}, definition_ref)

    fail_rows: list[Record] = []
    for idx in range(2):
        g = f"g{idx}"
        fail_rows.append(_stat_row("stock", g, f"a{idx}", "c", 100, 1.0, 80, 40, "general"))
        fail_rows.append(_stat_row("cand", g, f"a{idx}", "c", 100, 1.2, 80, 30, "general"))
    failed = judge(fail_rows, "cand", "stock", RULES["stock"], [], [])
    assert failed["passed"] is False
    assert drift_margin({"interval_available": False}) is None
    assert drift_margin(
        {"interval_available": True, "speed_ratio_95_interval": {"lower": 0.98, "upper": 1.03}}
    ) == pytest.approx(0.03)

    bin_path = tmp_path / "llama-server"
    lib_path = tmp_path / "libggml.so"
    target_path = tmp_path / "target.gguf"
    stock_path = tmp_path / "stock.gguf"
    cand_path = tmp_path / "cand.gguf"
    ctrl_path = tmp_path / "ctrl.gguf"
    for path, content in (
        (bin_path, b"srv"),
        (lib_path, b"lib"),
        (target_path, b"tgt"),
        (stock_path, b"stk"),
        (cand_path, b"cnd"),
        (ctrl_path, b"ctl"),
    ):
        path.write_bytes(content)
    runtime_path = write_json(
        tmp_path / "runtime.json",
        {"artifacts": [file_ref(bin_path), file_ref(lib_path)], "verification_trace": False},
    )
    def_path = write_json(
        tmp_path / "def.json",
        {
            "scenarios": [
                {"name": "general", "role": "primary"},
                {"name": "tool-calls", "role": "guardrail"},
                {"name": "held-out-convention", "role": "reported"},
            ]
        },
    )
    workload_defs = {
        "general-0": ("general", ["g0a", "g0b"]),
        "general-1": ("general", ["g1a", "g1b"]),
        "tool-calls": ("tool-calls", ["tc0", "tc1"]),
        "held-out-convention": ("held-out-convention", ["hc0", "hc1"]),
    }
    workload_paths: dict[str, Path] = {}
    for wname, (scen, ids) in workload_defs.items():
        wtasks: list[Record] = [
            {
                "id": tid,
                "group": f"grp-{tid}",
                "role": "confirmation",
                "category": "code",
                "scenario": scen,
                "messages": [{"role": "user", "content": f"prompt {tid}"}],
                "output_cap": 16,
            }
            for tid in ids
        ]
        workload_paths[wname] = write_json(
            tmp_path / f"{wname}.json", {"schema": 1, "tasks": wtasks}
        )
    manifest_path = write_json(
        tmp_path / "manifest.json",
        {
            "schema": "release-gate-prepared-v2",
            "definition": file_ref(def_path),
            "workloads": {name: file_ref(p) for name, p in workload_paths.items()},
        },
    )
    monkeypatch.setattr(gate, "DEFINITION", sha256_file(def_path))
    monkeypatch.setattr(
        gate, "WORKLOADS", {name: sha256_file(p) for name, p in workload_paths.items()}
    )
    monkeypatch.setattr(gate, "STOCK", sha256_file(stock_path))

    def build_panel(
        name: str,
        wname: str,
        arms: list[tuple[str, Path | None]],
        walls: dict[str, float],
    ) -> Record:
        comp_path = write_json(
            tmp_path / f"comp-{name}.json",
            {
                "schema": "native-comparison-v1",
                "source": file_ref(runtime_path),
                "binary": file_ref(bin_path),
                "libraries": [file_ref(lib_path)],
                "target": file_ref(target_path),
                "arms": [
                    {"name": aname, "drafter": None if apath is None else file_ref(apath)}
                    for aname, apath in arms
                ],
                "workload": file_ref(workload_paths[wname]),
                "repeats": 1,
                "warmups": 0,
                "context": 32768,
                "depth": 3,
                "role": "confirmation",
                "tier": "gate",
            },
        )
        spec = Comparison.load(comp_path)
        res_dir = tmp_path / f"res-{name}"
        res_dir.mkdir()
        (res_dir / "specification.json").write_bytes(comp_path.read_bytes())
        (res_dir / "workload.json").write_bytes(workload_paths[wname].read_bytes())
        (res_dir / "gpu.txt").write_text("RTX-5080\n", encoding="utf-8")
        launches: list[Record] = []
        rows: list[Record] = []
        for pos, arm in enumerate(spec.arms):
            cell = res_dir / f"0-0-{arm.name}"
            cell.mkdir()
            port = 9100 + pos
            cmd: Record = {
                "argv": spec.server_args(arm, port),
                "binary": spec.binary.to_record(),
                "target": spec.target.to_record(),
                "drafter": None if arm.drafter is None else arm.drafter.to_record(),
                "decode_consistent": "32",
            }
            (cell / "command.json").write_bytes(compact_json(cmd))
            launches.append(
                {
                    "arm": arm.name,
                    "cell": cell.name,
                    "port": port,
                    "model_sha256": (arm.drafter or spec.target).sha256,
                    "command_sha256": json_sha256(cmd),
                }
            )
            cell_rows: list[Record] = []
            for idx, task in enumerate(spec.tasks):
                prompt = [1, 2, 3]
                query = completion_payload(prompt, 16, 8101)
                speculative = arm.drafter is not None
                proposed, accepted = (12, 8) if speculative else (0, 0)
                wall = walls[arm.name]
                resp: Record = {
                    "tokens": [5, 6, 7, 8, 9, 10, 11, 12],
                    "content": "answer",
                    "stop_type": "eos",
                    "stopping_word": "",
                    "truncated": False,
                    "tokens_predicted": 8,
                    "tokens_evaluated": 3,
                    "generation_settings": _gen_settings(query, speculative),
                    "timings": {
                        "predicted_n": 8,
                        "prompt_ms": 10.0,
                        "predicted_ms": wall * 1000 - 10.0,
                        **(
                            {"draft_n": proposed, "draft_n_accepted": accepted}
                            if speculative
                            else {}
                        ),
                    },
                }
                (cell / f"{idx}-request.json").write_bytes(compact_json(query))
                (cell / f"{idx}-response.json").write_bytes(compact_json(resp))
                row: Record = {
                    "launch": pos,
                    "request_index": idx,
                    "request_sha256": json_sha256(query),
                    "response_sha256": json_sha256(resp),
                    "arm": arm.name,
                    "task": task["id"],
                    "group": task["group"],
                    "category": task["category"],
                    "scenario": task["scenario"],
                    "seed": 8101,
                    "rep": 0,
                    "order_group": 0,
                    "input_tokens": 3,
                    "length_band": 0,
                    "tokens": 8,
                    "stop_type": "eos",
                    "cap_hit": False,
                    "correct": True,
                    "wall_seconds": wall,
                    "native": native_counts(resp, speculative),
                    "server_prompt_seconds": 0.01,
                    "server_prediction_seconds": wall - 0.01,
                }
                cell_rows.append(row)
                rows.append(row)
            (cell / "measurements.json").write_bytes(
                compact_json({"rows_sha256": json_sha256(cell_rows)})
            )
        result_path = res_dir / "result.json"
        result_path.write_bytes(
            compact_json(
                {
                    "status": "complete",
                    **spec.result_metadata(),
                    "specification_sha256": sha256_file(comp_path),
                    "workload_sha256": spec.workload.sha256,
                    "gpu_sha256": sha256_file(res_dir / "gpu.txt"),
                    "code_sha256": "abc123",
                    "launches": launches,
                    "rows": rows,
                }
            )
        )
        return {"comparison": file_ref(comp_path), "result": file_ref(result_path)}

    arms_fwd = [
        ("target", None),
        ("stock", stock_path),
        ("cand", cand_path),
        ("ctrl", ctrl_path),
    ]
    arms_rev = [
        ("target", None),
        ("ctrl", ctrl_path),
        ("cand", cand_path),
        ("stock", stock_path),
    ]
    fast_walls = {"target": 2.0, "stock": 1.0, "cand": 0.85, "ctrl": 0.84}
    drift_panels = [
        build_panel(
            "d0",
            "general-0",
            [("target", None), ("s1", stock_path), ("s2", stock_path)],
            {"target": 2.0, "s1": 1.0, "s2": 1.01},
        ),
        build_panel(
            "d1",
            "general-1",
            [("target", None), ("s2", stock_path), ("s1", stock_path)],
            {"target": 2.0, "s1": 1.0, "s2": 1.01},
        ),
    ]
    pass_spec = write_json(
        tmp_path / "verdict-pass.json",
        {
            "schema": "gate-verdict-v4",
            "definition": file_ref(def_path),
            "manifest": file_ref(manifest_path),
            "results": [
                build_panel("g0", "general-0", arms_fwd, fast_walls),
                build_panel("g1", "general-1", arms_rev, fast_walls),
                build_panel("tc", "tool-calls", arms_fwd, fast_walls),
                build_panel("hc", "held-out-convention", arms_fwd, fast_walls),
            ],
            "candidate": "cand",
            "comparators": {"stock": "stock", "control": "ctrl"},
            "drift": {"first": "s1", "second": "s2", "results": drift_panels},
        },
    )
    verdict = gate_verdict(pass_spec, tmp_path / "verdict-pass-out")
    assert verdict["passed"] is True
    drift_out = record(verdict["drift"])
    assert number(drift_out["margin"]) < 0.05

    tiny_lead_walls = {"target": 2.0, "stock": 1.0, "cand": 0.998, "ctrl": 0.99}
    fail_spec = write_json(
        tmp_path / "verdict-fail.json",
        {
            "schema": "gate-verdict-v4",
            "definition": file_ref(def_path),
            "manifest": file_ref(manifest_path),
            "results": [
                build_panel("fg0", "general-0", arms_fwd, tiny_lead_walls),
                build_panel("fg1", "general-1", arms_rev, tiny_lead_walls),
                build_panel("ftc", "tool-calls", arms_fwd, tiny_lead_walls),
                build_panel("fhc", "held-out-convention", arms_fwd, tiny_lead_walls),
            ],
            "candidate": "cand",
            "comparators": {"stock": "stock", "control": "ctrl"},
            "drift": {"first": "s1", "second": "s2", "results": drift_panels},
        },
    )
    failed_verdict = gate_verdict(fail_spec, tmp_path / "verdict-fail-out")
    assert failed_verdict["passed"] is False


def test_live_calls_and_sandbox(tmp_path: Path) -> None:
    native_text = (
        "<tool_call><function=read_file>"
        "<parameter=path> src/app.py </parameter>"
        "<parameter=start_line>2</parameter>"
        "<parameter=end_line>4</parameter>"
        "</function></tool_call>"
    )
    assert calls(native_text) == [
        ("read_file", {"path": "src/app.py", "start_line": 2, "end_line": 4})
    ]
    json_text = '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>'
    assert calls(json_text, json_only=True) == [("list_files", {})]

    with pytest.raises(ValueError, match="JSON"):
        calls(native_text, json_only=True)
    with pytest.raises(ValueError, match="duplicate"):
        calls(
            "<tool_call><function=read_file><parameter=path>a</parameter>"
            "<parameter=path>b</parameter></function></tool_call>"
        )
    with pytest.raises(ValueError):
        calls("<tool_call>unclosed")

    fixture: Record = {
        "schema": 1,
        "files": {"pkg/app.py": "a = 1\nb = 2\nc = 3\n"},
        "checks": "print('ACCEPTANCE_CHECKS_PASSED')\n",
    }
    box = Sandbox(tmp_path / "sb", fixture)
    assert box.invoke("list_files", {}) == "pkg/app.py"
    assert box.invoke("read_file", {"path": "pkg/app.py", "start_line": 2, "end_line": 3}) == (
        "b = 2\nc = 3\n"
    )
    assert (
        box.invoke("replace_text", {"path": "pkg/app.py", "old": "b = 2", "new": "b = 20"})
        == "Text replaced."
    )
    assert box.state()["pkg/app.py"] == "a = 1\nb = 20\nc = 3\n"
    assert box.invoke("write_file", {"path": "new.txt", "content": "hi"}) == "File written."
    assert len(box.state(byte_hashes=True)["new.txt"]) == 64

    with pytest.raises(ValueError):
        box.invoke("read_file", {"path": "../checks/check.py"})
    with pytest.raises(ValueError):
        box.invoke("read_file", {"path": "/etc/passwd"})
    link = box.work / "escape.py"
    link.symlink_to(box.checks / "check.py")
    with pytest.raises(ValueError, match="symlink"):
        box.invoke("read_file", {"path": "escape.py"})
