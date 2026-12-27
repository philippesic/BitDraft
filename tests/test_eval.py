import json
from pathlib import Path

import pytest

from bitdraft.eval import gate
from bitdraft.eval.calibrate import calibration_arm, predict, tokens_per_round
from bitdraft.eval.compare import Arm, Comparison, FilePin
from bitdraft.eval.gate import RULES, balanced_general, drift_margin, judge, require_roster
from bitdraft.eval.live import Sandbox, calls
from bitdraft.eval.metrics import (
    by_scenario,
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
from bitdraft.io import Record, number, record, write_json
from bitdraft.runtime.server import completion_payload, server_argv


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
