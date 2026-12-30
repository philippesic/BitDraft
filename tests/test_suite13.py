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
    with pytest.raises(ValueError, match="protected suite identity"):
        panel([task | dict(family="org/Held_Out-24")], "dev")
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


def test_bfcl_shape_does_not_count_plain_or_partial_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bitdraft.eval import suite13, suite13_data
    from bitdraft.eval.suite13_report import call_shape, tool_audit
    from bitdraft.io import canonical_json

    offered = {"weather": {"town"}}
    good = "<tool_call>\n<function=weather>\n<parameter=town>Rome</parameter>\n</function>\n</tool_call>"
    assert call_shape(good * 2, offered) == "complete_named_call"
    assert call_shape("Sunny", offered) == "no_call"
    assert call_shape("", offered) == "no_call"
    assert call_shape("   \n\t ", offered) == "no_call"
    assert call_shape(good[:-1], offered) == "incomplete"
    assert call_shape(good.replace("town", "name"), offered) == "missing_required"
    assert call_shape(good.replace("weather", "news"), offered) == "unknown_function"

    # E07: tool_audit classifies empty/whitespace BFCL responses as no_call and rejects non-str
    files = {}
    for kind in suite13_data.KINDS:
        rel = f"update-gate/inputs/BFCL_v3_{kind}.json"
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if kind == "simple":
            p.write_bytes(
                b"".join(
                    canonical_json(
                        dict(
                            id=f"c{i}",
                            question=[[suite13_data.user("q")]],
                            function=[
                                dict(
                                    name="weather",
                                    description="Forecast",
                                    parameters=dict(
                                        type="object",
                                        required=["town"],
                                        properties=dict(town=dict(type="string")),
                                    ),
                                )
                            ],
                        )
                    )
                    for i in (1, 2)
                )
            )
        else:
            p.write_bytes(b"")
        files[rel] = sha256_file(p)
    inp = write_json(tmp_path / "inputs.json", dict(files=files))
    monkeypatch.setattr(suite13, "INPUTS", inp)
    monkeypatch.setattr(suite13, "INPUT_HASH", sha256_file(inp))
    run = tmp_path / "run"
    write_json(
        run / "public/b1-target/1.json", dict(rows=[dict(id="bfcl:c1", response=dict(content=""))])
    )
    write_json(
        run / "public/b1-target/2.json",
        dict(rows=[dict(id="bfcl:c2", response=dict(content="  \n "))]),
    )
    rows: list[Row] = [
        dict(id="bfcl:c1", arm="target", scenario="tools"),
        dict(id="bfcl:c2", arm="target", scenario="tools"),
    ]
    assert tool_audit(tmp_path, run, "public", rows) == {"no_call": 2}
    write_json(
        run / "public/b1-target/1.json",
        dict(rows=[dict(id="bfcl:c1", response=dict(content=None))]),
    )
    with pytest.raises(ValueError, match="must be a string"):
        tool_audit(tmp_path, run, "public", rows)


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


def _write_gguf(
    path: Path,
    arch: str,
    *,
    w1ax: int | None = None,
    wsp: int | None = None,
    shortlist_size: int | None = None,
    shortlist_array: list[object] | None = None,
    rows_only: bool = False,
    derived_type: int | None = None,
    tied: bool = False,
    shortlist_tensor_rows: int | None = None,
    block_count: int | None = 1,
    ffn_projections: tuple[str, ...] = ("gate", "up", "down"),
    tag: str = "",
) -> Path:
    import gguf

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(path), arch)
    if tag:
        writer.add_string("general.name", tag)
    if arch == "dflash" and block_count is not None:
        writer.add_uint32("dflash.block_count", block_count)
    if w1ax is not None:
        writer.add_uint32("dflash.w1ax.version", w1ax)
    if wsp is not None:
        writer.add_uint32("dflash.wsp.version", wsp)
    if tied:
        writer.add_bool("dflash.component.tied", True)
    if shortlist_array is not None:
        writer.add_array("dflash.vocab_shortlist", shortlist_array)
    elif shortlist_size is not None:
        writer.add_array("dflash.vocab_shortlist", list(range(shortlist_size)))
    if shortlist_size is not None:
        writer.add_uint32("dflash.vocab_shortlist.size", shortlist_size)
    if rows_only:
        writer.add_bool("dflash.vocab_shortlist.rows_only", True)
    if derived_type is not None:
        writer.add_uint32("dflash.vocab_shortlist.derived_type", derived_type)
    if shortlist_tensor_rows is not None:
        writer.add_uint32("dflash.embedding_length", 256)
        width = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]
        writer.add_tensor(
            "token_embd.shortlist",
            np.zeros((shortlist_tensor_rows, width), dtype=np.uint8),
            raw_dtype=gguf.GGMLQuantizationType.Q4_K,
        )
    if arch == "dflash" and w1ax is None and block_count is not None:
        width = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q4_K][1]
        for layer in range(block_count):
            for proj in ffn_projections:
                writer.add_tensor(
                    f"blk.{layer}.ffn_{proj}.weight",
                    np.zeros((1, width), dtype=np.uint8),
                    raw_dtype=gguf.GGMLQuantizationType.Q4_K,
                )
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
    elif arch == "dflash" and w1ax in (1, 2) and block_count is not None and block_count > 0:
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
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_gguf_witness_and_target_cannot_speculate_command(tmp_path: Path) -> None:
    from bitdraft.eval.suite13 import command, gguf_witness

    target = _write_gguf(tmp_path / "target.gguf", "qwen35", tag="target")
    stock = _write_gguf(tmp_path / "stock.gguf", "dflash", tag="stock")
    w1m = _write_gguf(tmp_path / "w1m.gguf", "dflash", w1ax=2, shortlist_size=16, tag="w1m")
    wsp = _write_gguf(
        tmp_path / "wsp.gguf",
        "dflash",
        w1ax=2,
        wsp=1,
        shortlist_size=12,
        rows_only=True,
        shortlist_tensor_rows=12,
        tied=True,
        tag="wsp",
    )
    derived_wsp = _write_gguf(
        tmp_path / "derived_wsp.gguf",
        "dflash",
        w1ax=2,
        wsp=1,
        shortlist_size=12,
        rows_only=True,
        derived_type=12,
        tied=True,
        tag="derived_wsp",
    )
    bad_wsp = _write_gguf(tmp_path / "bad_wsp.gguf", "dflash", w1ax=2, wsp=2, tag="bad")
    raw = tmp_path / "plain.bin"
    raw.write_bytes(b"not-a-gguf")

    assert gguf_witness(target, "none") == dict(
        architecture="qwen35",
        block_count=None,
        vocab_size=None,
        has_d2t=False,
        w1ax_version=None,
        wsp_version=None,
        shortlist_size=None,
        has_embedded_shortlist=False,
        shortlist_rows_only=False,
        has_shortlist_tensor=False,
        shortlist_derived_type=None,
        ffn_weights={},
    )
    stock_w = gguf_witness(stock, "dflash")
    assert stock_w["architecture"] == "dflash" and stock_w["block_count"] == 1
    assert len(stock_w["ffn_weights"]) == 3
    assert gguf_witness(w1m, "w1m")["w1ax_version"] == 2
    assert gguf_witness(wsp, "wsp") == dict(
        architecture="dflash",
        block_count=1,
        vocab_size=None,
        has_d2t=False,
        w1ax_version=2,
        wsp_version=1,
        shortlist_size=12,
        has_embedded_shortlist=True,
        shortlist_rows_only=True,
        has_shortlist_tensor=True,
        shortlist_derived_type=None,
        ffn_weights={},
    )
    assert gguf_witness(derived_wsp, "wsp") == dict(
        architecture="dflash",
        block_count=1,
        vocab_size=None,
        has_d2t=False,
        w1ax_version=2,
        wsp_version=1,
        shortlist_size=12,
        has_embedded_shortlist=True,
        shortlist_rows_only=True,
        has_shortlist_tensor=False,
        shortlist_derived_type="Q4_K",
        ffn_weights={},
    )

    # E03 negatives: incomplete FFN, non-INT32 shortlist array, size/rows_only/derived_type mismatches
    partial_ffn = _write_gguf(
        tmp_path / "partial.gguf", "dflash", block_count=2, ffn_projections=("gate", "up")
    )
    with pytest.raises(ValueError, match="complete 3\\*n_layers"):
        gguf_witness(partial_ffn, "dflash")
    for tag, bad_arr in (("str", ["a", "b"]), ("flt", [1.0, 2.0])):
        bad_arr_gguf = _write_gguf(
            tmp_path / f"sl-{tag}.gguf",
            "dflash",
            w1ax=2,
            shortlist_size=2,
            shortlist_array=list(bad_arr),
        )
        with pytest.raises(ValueError, match="INT32 array"):
            gguf_witness(bad_arr_gguf, "w1m")
    sl_underfilled = _write_gguf(
        tmp_path / "sl-underfilled.gguf",
        "dflash",
        w1ax=2,
        shortlist_size=16,
        shortlist_array=[1, 2, 3],
    )
    assert gguf_witness(sl_underfilled, "w1m")["shortlist_size"] == 3
    sl_unrestricted = _write_gguf(
        tmp_path / "sl-unrestricted.gguf",
        "dflash",
        w1ax=2,
        shortlist_size=0,
        shortlist_array=[1, 2, 3],
    )
    assert gguf_witness(sl_unrestricted, "w1m")["shortlist_size"] == 3
    sl_overflow = _write_gguf(
        tmp_path / "sl-overflow.gguf",
        "dflash",
        w1ax=2,
        shortlist_size=2,
        shortlist_array=[1, 2, 3],
    )
    with pytest.raises(ValueError, match="exceeds dflash.vocab_shortlist.size"):
        gguf_witness(sl_overflow, "w1m")
    bad_rows_only = _write_gguf(
        tmp_path / "bad-ro.gguf", "dflash", w1ax=2, shortlist_size=8, rows_only=True
    )
    with pytest.raises(ValueError, match="token_embd.shortlist"):
        gguf_witness(bad_rows_only, "w1m")
    bad_sl_tensor = _write_gguf(
        tmp_path / "bad-sl-t.gguf",
        "dflash",
        w1ax=2,
        shortlist_size=8,
        rows_only=True,
        shortlist_tensor_rows=4,
    )
    with pytest.raises(ValueError, match="row count differs"):
        gguf_witness(bad_sl_tensor, "w1m")
    bad_derived_no_ro = _write_gguf(
        tmp_path / "bad-der-no-ro.gguf",
        "dflash",
        w1ax=2,
        shortlist_size=8,
        derived_type=12,
        tied=True,
    )
    with pytest.raises(ValueError, match="derived_type requires rows_only"):
        gguf_witness(bad_derived_no_ro, "w1m")
    for bad_dt in (0, 19, 999):
        bad_derived_kind = _write_gguf(
            tmp_path / f"bad-der-{bad_dt}.gguf",
            "dflash",
            w1ax=2,
            shortlist_size=8,
            rows_only=True,
            derived_type=bad_dt,
            tied=True,
        )
        with pytest.raises(ValueError, match="invalid dflash.vocab_shortlist.derived_type"):
            gguf_witness(bad_derived_kind, "w1m")
    bad_derived_untied = _write_gguf(
        tmp_path / "bad-der-untied.gguf",
        "dflash",
        w1ax=2,
        shortlist_size=8,
        rows_only=True,
        derived_type=12,
        tied=False,
    )
    with pytest.raises(ValueError, match="dflash.component.tied"):
        gguf_witness(bad_derived_untied, "w1m")
    bad_derived_with_tensor = _write_gguf(
        tmp_path / "bad-der-tensor.gguf",
        "dflash",
        w1ax=2,
        shortlist_size=8,
        rows_only=True,
        derived_type=12,
        tied=True,
        shortlist_tensor_rows=8,
    )
    with pytest.raises(ValueError, match="cannot carry token_embd.shortlist"):
        gguf_witness(bad_derived_with_tensor, "w1m")

    with pytest.raises(ValueError, match="not a GGUF"):
        gguf_witness(raw, "dflash")
    with pytest.raises(ValueError, match="target GGUF"):
        gguf_witness(stock, "none")
    with pytest.raises(ValueError, match="target GGUF"):
        gguf_witness(wsp, "none")
    with pytest.raises(ValueError, match="standard DFlash"):
        gguf_witness(w1m, "dflash")
    with pytest.raises(ValueError, match="standard DFlash"):
        gguf_witness(wsp, "dflash")
    with pytest.raises(ValueError, match="without WSP"):
        gguf_witness(wsp, "w1m")
    with pytest.raises(ValueError, match="W1_M GGUF"):
        gguf_witness(stock, "w1m")
    with pytest.raises(ValueError, match="WSP GGUF"):
        gguf_witness(w1m, "wsp")
    with pytest.raises(ValueError, match="WSP GGUF"):
        gguf_witness(bad_wsp, "wsp")

    models = dict(target="target.gguf", bitdraft="wsp.gguf", higher_precision="stock.gguf")
    target_argv = command(tmp_path, "target", models, 8000, 1)
    assert (
        "--spec-type" in target_argv and target_argv[target_argv.index("--spec-type") + 1] == "none"
    )
    assert "-md" not in target_argv and "--spec-draft-shortlist" not in target_argv
    assert "--spec-draft-shortlist-request-rows" not in target_argv
    with pytest.raises(ValueError, match="target cannot speculate"):
        command(tmp_path, "target", models, 8000, 1, shortlist="sl.i32")
    hp_argv = command(tmp_path, "higher_precision", models, 8000, 4, shortlist="sl.i32")
    assert hp_argv[hp_argv.index("--spec-type") + 1] == "draft-dflash"
    assert hp_argv[hp_argv.index("--spec-draft-shortlist") + 1] == str(tmp_path / "sl.i32")
    assert "--cont-batching" in hp_argv and "--no-kv-unified" in hp_argv


def test_five_way_balanced_schedule_properties() -> None:
    from itertools import combinations

    from bitdraft.eval.suite13_run import RELEASE5_ARMS, schedule_blocks

    arms = list(RELEASE5_ARMS)
    public_tasks: list[Row] = []
    idx = 0
    for scenario, count, cats in (
        ("general", 110, [f"c{i}" for i in range(11)]),
        ("thinking", 24, [f"t{i}" for i in range(4)]),
        ("sampled", 66, [f"c{i}" for i in range(11)]),
        ("multi", 48, ["code", "writing", "extraction", "reasoning", "science"]),
        ("long", 48, [f"l{i}" for i in range(6)]),
        ("agentic", 60, ["agentic"]),
        ("tools", 72, [f"f{i}" for i in range(6)]),
    ):
        for j in range(count):
            idx += 1
            public_tasks.append(
                dict(
                    id=f"{scenario}-{j}",
                    scenario=scenario,
                    family="wildchat" if scenario == "multi" and j >= 16 else "speed",
                    category=cats[j % len(cats)],
                    seed=9201 + (j % 3) if scenario == "sampled" else 8101,
                )
            )
    blocks = schedule_blocks(public_tasks, arms, "public", five_way=True)
    assert len(blocks) == 5
    seen_ids = [t["id"] for _, _, blk, _ in blocks for t in blk]
    assert len(seen_ids) == len(set(seen_ids)) == 428
    for scenario in ("general", "thinking", "sampled", "multi", "long", "agentic", "tools"):
        per_block = [sum(t["scenario"] == scenario for t in blk) for _, _, blk, _ in blocks]
        assert max(per_block) - min(per_block) <= 1
    orders = [ord_arms for _, _, _, ord_arms in blocks]
    for arm in arms:
        positions = [ord_arms.index(arm) for ord_arms in orders]
        assert sorted(positions) == [0, 1, 2, 3, 4]
    for a, b in combinations(arms, 2):
        before = sum(ord_arms.index(a) < ord_arms.index(b) for ord_arms in orders)
        assert before in (2, 3)

    batch_tasks = [
        dict(id=f"batch-{j}", scenario="batch", category=f"cat-{j % 4}", seed=8101)
        for j in range(32)
    ]
    b_blocks = schedule_blocks(batch_tasks, arms, "batch", five_way=True)
    assert len(b_blocks) == 8
    middles = []
    for width in (1, 2, 4, 8):
        w_blocks = [(g, blk, ord_arms) for w, g, blk, ord_arms in b_blocks if w == width]
        assert [g for g, _, _ in w_blocks] == [0, 1]
        assert [len(blk) for _, blk, _ in w_blocks] == [16, 16]
        assert len({t["id"] for _, blk, _ in w_blocks for t in blk}) == 32
        ord0, ord1 = w_blocks[0][2], w_blocks[1][2]
        assert ord1 == list(reversed(ord0))
        middles.append(ord0[2])
        for arm in arms:
            assert (ord0.index(arm) + ord1.index(arm)) / 2 == 2.0
        for a, b in combinations(arms, 2):
            assert (ord0.index(a) < ord0.index(b)) != (ord1.index(a) < ord1.index(b))
    assert len(set(middles)) == 4


def test_five_way_stats_target_cannot_speculate_and_concurrent_paired() -> None:
    from bitdraft.eval.suite13_run import RELEASE5_ARMS
    from bitdraft.eval.suite13_stats import concurrent_paired

    arms = list(RELEASE5_ARMS)
    rates = dict(
        target=(0, 0, 1.0),
        stock=(2, 4, 0.8),
        higher_precision=(3, 4, 0.7),
        one_bit_competitor=(3, 5, 0.75),
        bitdraft=(4, 5, 0.5),
    )
    rows: list[Row] = [
        dict(
            id=str(i),
            category=str(i % 2),
            group=str(i),
            family="source",
            seed=8101,
            arm=arm,
            n=100,
            wall=rates[arm][2],
            seconds=rates[arm][2],
            accepted=rates[arm][0],
            proposed=rates[arm][1],
            hit=False,
            width=1,
            input=32,
            subject="test",
            format="text",
            compress=0.7,
        )
        for i in range(4)
        for arm in arms
    ]
    paired = Sample(rows, arms).intervals()
    assert len(paired) == 20
    assert paired["bitdraft/target/speed"]["estimate"] == pytest.approx(2.0)
    assert paired["bitdraft/stock/speed"]["estimate"] == pytest.approx(1.6)
    assert paired["bitdraft/higher_precision/speed"]["estimate"] == pytest.approx(1.4)
    assert paired["bitdraft/one_bit_competitor/speed"]["estimate"] == pytest.approx(1.5)
    assert paired["bitdraft/higher_precision/difference"]["estimate"] == pytest.approx(0.05)
    assert paired["bitdraft/one_bit_competitor/difference"]["estimate"] == pytest.approx(0.2)

    bad_target = [r | dict(proposed=2, accepted=1) if r["arm"] == "target" else r for r in rows]
    with pytest.raises(ValueError, match="invalid totals"):
        totals([r for r in bad_target if r["arm"] == "target"])
    with pytest.raises(ValueError, match="target cannot speculate"):
        Sample(bad_target, arms).point()
    with pytest.raises(ValueError, match="first arm must be target"):
        Sample(rows, list(reversed(arms)))

    batch_rows: list[Row] = [
        dict(
            id=str(i),
            category="0",
            group=str(i),
            family="source",
            seed=8101,
            arm=arm,
            n=100,
            wall=rates[arm][2],
            seconds=rates[arm][2],
            accepted=rates[arm][0],
            proposed=rates[arm][1],
            hit=False,
            width=w,
            wave=(i // w) + 1,
        )
        for w in (1, 2, 4, 8)
        for i in range(32)
        for arm in arms
    ]
    cp = concurrent_paired(batch_rows, arms)
    assert set(cp) == {"1", "2", "4", "8"}
    for w in ("1", "2", "4", "8"):
        assert len(cp[w]) == 20
        assert cp[w]["bitdraft/target/speed"]["estimate"] == pytest.approx(2.0)
        assert cp[w]["bitdraft/stock/speed"]["ci95"] == pytest.approx([1.6, 1.6])
        assert cp[w]["bitdraft/one_bit_competitor/difference"]["estimate"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="target cannot speculate"):
        concurrent_paired(
            [r | dict(proposed=1, accepted=0) if r["arm"] == "target" else r for r in batch_rows],
            arms,
        )

    for report in (concurrent, concurrent_paired):
        with pytest.raises(ValueError, match="first arm"):
            report(batch_rows, arms[::-1])
        for change, message in (
            (dict(id="other"), "unpaired concurrent wave"),
            (dict(n=99), "unpaired concurrent wave"),
            (dict(wall=1.5), "inconsistent wave wall"),
        ):
            changed = [
                r | change if r["arm"] == "stock" and r["width"] == 8 and r["id"] == "1" else r
                for r in batch_rows
            ]
            with pytest.raises(ValueError, match=message):
                report(changed, arms)
