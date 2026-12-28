from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from bitdraft.cli import main
from bitdraft.eval.gate import DEFINITION, default_definition_path
from bitdraft.eval.suite13 import MODELS, Row, query, waves
from bitdraft.eval.suite13_data import valid_bfcl
from bitdraft.eval.suite13_run import ROSTER, ROSTER_HASH, SIZES, compare_rows, panel
from bitdraft.eval.suite13_stats import Sample, concurrent, coverage, precision, totals
from bitdraft.io import read_json, sequence, sha256_file, write_json


def test_independent_roster_and_frozen_v1() -> None:
    assert sha256_file(default_definition_path()) == DEFINITION
    assert sha256_file(ROSTER) == ROSTER_HASH
    rows = [sequence(v) for v in sequence(read_json(ROSTER)["rows"])]
    assert len(rows) == len({r[3] for r in rows})
    for part, counts in SIZES.items():
        assert Counter(r[1] for r in rows if r[0] == part) == counts
    public = [r for r in rows if r[0] == "public"]
    assert len(public) == 342
    for scenario, count, categories in (
        ("general", 10, 11),
        ("thinking", 6, 4),
        ("sampled", 6, 11),
        ("long", 4, 6),
        ("tools", 12, 6),
    ):
        actual = Counter(r[2] for r in public if r[1] == scenario)
        assert len(actual) == categories and set(actual.values()) == {count}
    assert all(
        Counter(r[4] for r in public if r[1] == "sampled" and r[2] == c)
        == {9201: 2, 9202: 2, 9203: 2}
        for c in {r[2] for r in public if r[1] == "general"}
    )


def test_suite_cli_rejects_damaged_inputs_and_forbidden_release(tmp_path: Path) -> None:
    path = str(tmp_path)
    write_json(tmp_path / "tasks.json", dict(tasks=[]))
    with pytest.raises(ValueError, match="incomplete public"):
        main(["suite13", "batch", path, path, "--run", path])
    with pytest.raises(ValueError, match="wrong scope"):
        main(["suite13", "reference", path, path, "--run", path, "--release", path])
    with pytest.raises(ValueError, match="prior and candidate"):
        main(
            [
                "suite13",
                "report",
                path,
                path,
                "--run",
                path,
                "--release",
                str(tmp_path / "tasks.json"),
            ]
        )


def test_schema_seed_caps_and_wave_policy() -> None:
    tool: Row = dict(
        function=dict(
            name="weather",
            description="Forecast",
            parameters=dict(
                type="object", required=["town"], properties=dict(town=dict(type="string"))
            ),
        )
    )
    assert valid_bfcl([tool], "simple")
    assert not valid_bfcl([tool, tool], "multiple")
    tool["function"]["parameters"]["required"] = ["city"]
    assert not valid_bfcl([tool], "simple")
    task: Row = dict(part="dev", scenario="sampled", cap=1024, seed=9202, id="a", tokens=[1, 2, 3])
    caps = panel([task], "dev")
    assert sorted(t["cap"] for t in caps) == [256, 512, 1024, 2048]
    payload = query(task, 3)
    assert payload["id_slot"] == 3 and payload["seed"] == 9202
    assert (
        payload["temperature"] == 0.7
        and payload["top_p"] == 0.9
        and payload["top_k"] == payload["min_p"] == 0
    )
    assert payload["cache_prompt"] is False and not payload.get("ignore_eos")
    assert [len(w) for w in waves(caps, 2)] == [1, 2, 2]
    with pytest.raises(ValueError, match="incomplete waves"):
        waves(caps, 8)


def test_both_arms_can_agree_but_miss_external_b1() -> None:
    task: Row = dict(id="case", scenario="batch")
    ref: Row = dict(id="case", signature="target", accepted=0, proposed=0)
    b1 = ref | dict(accepted=5, proposed=12)
    compare_rows([b1], [ref], [b1], [task])
    with pytest.raises(ValueError, match="B1 counts"):
        compare_rows([b1 | dict(accepted=4)], [ref], [b1], [task])
    with pytest.raises(ValueError, match="greedy mismatch"):
        compare_rows([b1 | dict(signature="changed")], [ref], [b1], [task])


def examples(n: int) -> list[Row]:
    return [
        dict(
            id=str(i),
            category=str(i % 2),
            group=str(i),
            family="source",
            seed=8101,
            arm=a,
            n=100 * (i + 1),
            wall=(1 + i * i) / (j + 1),
            seconds=(1 + i * i) / (j + 1),
            accepted=2 * j,
            proposed=4 * j,
            hit=False,
            width=1,
            input=64,
            subject="test",
            format="text",
            compress=0.7,
        )
        for i in range(n)
        for j, a in enumerate(MODELS)
    ]


def test_paired_draws_and_complete_request_totals() -> None:
    arms = list(MODELS)
    rows = examples(4)
    sample = Sample(rows, arms)
    result = precision(Sample(examples(8), arms), sample, "general")
    assert len(result["trials"]) == 1 and result["trials"][0]["passed"]
    assert result["trials"][0]["p95"]["stock/acceptance"] == 0
    assert sample.intervals()["stock/target/speed"]["ci95"] == [2, 2]
    weights = sample.weights(sample.counts)
    assert weights.shape == (10000, 4) and np.all(weights[:, ::2].sum(axis=1) == 2)
    assert np.array_equal(weights, sample.weights(sample.counts))
    assert np.all(sample.weights(sample.counts, True) == 1)
    stock = [r for r in rows if r["arm"] == "stock"]
    assert totals(stock)["tps"] == pytest.approx(1000 / 9)
    shares = coverage(stock)
    assert shares["0"]["prompt_share"] == 0.5 and shares["0"]["token_share"] == 0.4
    assert shares["0"]["time_share"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="duplicate group"):
        Sample(rows + rows, arms)
    with pytest.raises(ValueError, match="source pairs"):
        Sample([r if r["arm"] == "target" else r | dict(seed=8) for r in rows], arms)


def test_concurrent_uses_wave_span() -> None:
    rows = [
        r | dict(width=w, wave=int(r["id"]) // w, wall=2.0 if r["arm"] == "target" else 1.0)
        for w in (1, 2, 4, 8)
        for r in examples(32)
    ]
    data = concurrent(rows, list(MODELS))
    assert data["8"]["stock"]["seconds"] == 4 and data["8"]["stock"]["wave_ci95"] == [2, 2]
    assert data["2"]["target"]["seconds"] == 32


def test_bfcl_shape_does_not_count_plain_or_partial_answers() -> None:
    from bitdraft.eval.suite13_report import call_shape

    offered = {"weather": {"town"}}
    good = "<tool_call>\n<function=weather>\n<parameter=town>Rome</parameter>\n</function>\n</tool_call>"
    assert call_shape(good * 2, offered) == "complete_named_call"
    assert call_shape("Sunny", offered) == "no_call"
    assert call_shape(good[:-1], offered) == "incomplete"
    assert call_shape(good.replace("town", "name"), offered) == "missing_required"
    assert call_shape(good.replace("weather", "news"), offered) == "unknown_function"


def test_historical_runs_cannot_become_release_reports() -> None:
    from bitdraft.eval.suite13_report import evidence_scope

    receipt = {"isolation": "a" * 64}
    assert evidence_scope({"public": {}}, False).startswith("historical")
    assert evidence_scope({"public": receipt, "batch": receipt}, True) == "release comparison"
    with pytest.raises(ValueError, match="release needs isolation"):
        evidence_scope({"public": {}}, True)
    with pytest.raises(ValueError, match="inconsistent isolation"):
        evidence_scope({"public": receipt, "batch": {}}, False)
