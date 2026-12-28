from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from bitdraft.cli import main
from bitdraft.eval.gate import DEFINITION, default_definition_path
from bitdraft.eval.suite13 import MODELS, Row, query, waves
from bitdraft.eval.suite13_data import valid_bfcl
from bitdraft.eval.suite13_roster import ROSTER, ROSTER_HASH, SIZES
from bitdraft.eval.suite13_run import compare_rows, panel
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


def test_candidate_extends_all_frozen_panels_without_reassignment() -> None:
    from bitdraft.data.isolation import SNAPSHOT
    from bitdraft.eval.suite13 import INPUT_HASH
    from bitdraft.eval.suite13_candidate import CANDIDATE, CANDIDATE_HASH, PUBLIC, check_additions
    from bitdraft.eval.suite13_data import CAPS

    assert sha256_file(CANDIDATE) == CANDIDATE_HASH
    data = read_json(CANDIDATE)
    assert data["schema"] == "bitdraft-1.3-nvfp4-candidate-v2"
    assert data["base"] == ROSTER_HASH and data["inputs"] == INPUT_HASH
    assert data["isolation"] == SNAPSHOT
    assert data["counts"] == SIZES | {"public": PUBLIC}
    assert PUBLIC == SIZES["public"] | dict(multi=48, long=48, agentic=60)
    assert sum(PUBLIC.values()) == 428
    assert [sum(SIZES[k].values()) for k in ("batch", "reference", "dev")] == [32, 632, 52]
    old = [sequence(v) for v in sequence(read_json(ROSTER)["rows"])]
    rows = [sequence(v) for v in sequence(data["rows"])]
    assert Counter((r[0], r[4]) for r in rows) == {
        ("multi", "pending-history"): 32,
        ("agentic", "rendered"): 30,
        ("long", "rendered"): 24,
    }
    assert len({r[3] for r in rows}) == 86
    assert Counter(r[1] for r in rows if r[0] == "multi") == dict(
        writing=8, code=6, extraction=6, science=6, reasoning=6
    )
    assert len({r[2] for r in rows} | {r[3] for r in old}) == 1144
    base: list[Row] = [
        dict(id=r[3], part=r[0], scenario=r[1], category=r[2], group=r[3], content=r[6], tokens=[i])
        for i, r in enumerate(old)
    ]
    tasks: list[Row] = [
        dict(
            id=r[2],
            part="public",
            scenario="history" if r[0] == "multi" else r[0],
            category=r[1],
            group=r[3],
            content=r[5],
            tokens=[i],
            input=1,
            seed=8101,
            cap=1024 if r[0] == "multi" else 512,
        )
        for i, r in enumerate(rows, len(base))
    ]
    check_additions(base, tasks, True)
    with pytest.raises(ValueError, match="multi quotas"):
        check_additions(base, tasks, False)
    ready = [
        r | dict(scenario="multi", cap=CAPS["multi"]) if r["scenario"] == "history" else r
        for r in tasks
    ]
    check_additions(base, ready, False)
    for part in SIZES:
        reserved = next(r for r in base if r["part"] == part)
        for k in ("id", "tokens", "group", "content"):
            with pytest.raises(ValueError, match=f"duplicate {k}"):
                check_additions(base, [tasks[0] | {k: reserved[k]}, *tasks[1:]], True)
    with pytest.raises(ValueError, match="wrong .* quotas"):
        check_additions(base, [tasks[0] | dict(category="wrong"), *tasks[1:]], True)
    with pytest.raises(ValueError, match="unexpected cap"):
        check_additions(base, [tasks[0] | dict(cap=1), *tasks[1:]], True)


def test_candidate_cli_refuses_overwrite_measurement_and_history_substitution(
    tmp_path: Path,
) -> None:
    path = str(tmp_path)
    with pytest.raises(ValueError, match="fresh directory"):
        main(["suite13", "candidate", path, path])
    for flag in ("--run", "--release"):
        with pytest.raises(ValueError, match="candidate uses only"):
            main(["suite13", "candidate", path, path, flag, path])
    with pytest.raises(ValueError, match="candidate-only"):
        main(["suite13", "prepare", path, path, "--histories", path])
    write_json(tmp_path / "suite13" / "tasks.json", dict(tasks=[]))
    with pytest.raises(ValueError, match="incomplete public"):
        main(["suite13", "candidate", path, str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()


def test_pending_history_is_auditable_without_a_standin_answer(
    tmp_path: Path, fake_tokenizer: Path
) -> None:
    from bitdraft.data.isolation import bench_rows
    from bitdraft.data.overlap import passages
    from bitdraft.data.protection import canonical_identity
    from bitdraft.data.tokenizer import Tokenizer
    from bitdraft.eval.suite13_candidate import with_history, workload
    from bitdraft.eval.suite13_data import materialize, user

    source: Row = dict(
        id="one",
        group="wildchat:x",
        source="wildchat",
        source_key="x",
        category="code",
        subject="code",
        family="wildchat",
        messages=[user("Implement a queue")],
        followup="Now bound its size",
        source_row_index=5,
    )
    with Tokenizer(fake_tokenizer, tmp_path / "model", tmp_path / "log") as tok:
        history = materialize(source, tok, "history")
        assert history["tokens"] == list(tok.tokenize("user:Implement a queue"))
        assert history["cap"] == 1024
        path = write_json(
            tmp_path / "workloads.json", dict(schema=1, tasks=[workload(history, source)])
        )
        [(role, row)] = list(bench_rows(dict(workloads=[path], dev=[])))
        assert role == "import-public" and source["followup"] in passages(row)
        assert row["messages"] == source["messages"]
        assert row["ancestry"] == dict(
            source="wildchat",
            source_key="x",
            token_sha256=canonical_identity({"tokens": history["tokens"]}),
        )
        answer: Row = dict(id="one", answer="Sample", signature="digest", hit=True)
        selected = source | dict(scenario="multi")
        with pytest.raises(ValueError, match="wrong history"):
            with_history(selected, answer | dict(id="other"))
        final = with_history(selected, answer)
        assert "followup" not in final and len(source["messages"]) == 1
        assert final["messages"] == [
            user("Implement a queue"),
            dict(role="assistant", content="Sample"),
            user(source["followup"]),
        ]
        complete = materialize(final, tok, "multi")
        assert complete["tokens"] != history["tokens"] and complete["history"] == "digest"
        assert complete["cap"] == 512
