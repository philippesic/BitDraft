import json
from pathlib import Path

import pytest

from benchmarks.acceptance import reduce_rounds
from benchmarks.specification import CaptureContract, Specification
from bitdraft.contracts import Record, record


def contract() -> Record:
    return {
        "target": "a" * 64,
        "tokenizer": "b" * 64,
        "template": "c" * 64,
        "taps": [2, 6],
        "hidden": 16,
        "semantics": "pre-block",
        "objective": "hard-label",
    }


def spec() -> Record:
    return {
        "schema": 1,
        "candidate": contract(),
        "capture": contract(),
        "features": [],
        "storage_bytes": 2,
        "capture_limit_bytes": 100000,
        "tasks": [
            {
                "id": "one",
                "group": "one",
                "role": "train",
                "category": "code",
                "input_tokens": 128,
                "output_cap": 32,
            }
        ],
    }


def test_contract_refuses_cross_target_and_semantics() -> None:
    expected = CaptureContract.parse(contract())
    for field, value in (
        ("target", "d" * 64),
        ("semantics", "post-block"),
        ("hidden", 32),
        ("objective", "soft-label"),
        ("taps", [3, 7]),
    ):
        actual = contract()
        actual[field] = value
        with pytest.raises(ValueError, match=field):
            expected.require(CaptureContract.parse(actual))


def test_forecast_and_group_leakage(tmp_path: Path) -> None:
    path = tmp_path / "spec.json"
    raw = spec()
    path.write_text(json.dumps(raw))
    assert Specification.load(path).report()["maximum_feature_bytes"] == 10240
    raw["tasks"] = [
        {
            "id": "a",
            "group": "same",
            "role": "train",
            "category": "code",
            "input_tokens": 1,
            "output_cap": 1,
        },
        {
            "id": "b",
            "group": "same",
            "role": "dev",
            "category": "code",
            "input_tokens": 1,
            "output_cap": 1,
        },
    ]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="crosses data roles"):
        Specification.load(path)


def test_acceptance_excludes_target_correction_and_bonus() -> None:
    result = reduce_rounds(
        [
            {"proposed": [10, 11, 12], "accepted": 1, "target_tokens": [20], "emitted": [10, 20]},
            {"proposed": [30, 31], "accepted": 2, "target_tokens": [40], "emitted": [30, 31, 40]},
        ]
    )
    assert result["accepted"] == 3
    assert result["proposed"] == 5
    assert result["acceptance"] == 0.6
    assert result["emitted"] == 5
    with pytest.raises(ValueError, match="emitted tokens"):
        reduce_rounds([{"proposed": [10], "accepted": 1, "target_tokens": [], "emitted": [99]}])


def test_summary_reports_rounds_and_speed_relative_to_controls() -> None:
    from benchmarks.metrics import relative_speed, server_seconds, totals

    def row(tokens: int, proposed: int, accepted: int) -> Record:
        return {
            "tokens": tokens,
            "wall_seconds": 1.0,
            "correct": True,
            "stop_type": "eos",
            "native": {"proposed": proposed, "accepted": accepted},
            **server_seconds([{"timings": {"prompt_ms": 250.0, "predicted_ms": 500.0}}]),
        }

    drafted = totals([row(11, 8, 6), row(9, 8, 2)])
    assert drafted["derived_rounds"] == 10
    assert drafted["proposed_per_round"] == 1.6
    assert drafted["accepted_per_round"] == 0.8
    assert drafted["emitted_per_round"] == 1.8
    assert drafted["server_prompt_seconds"] == 0.5
    assert drafted["server_prediction_seconds"] == 1.0
    mixed = [
        row(11, 8, 6),
        {key: value for key, value in row(9, 8, 2).items() if "server" not in key},
    ]
    assert totals(mixed)["server_prompt_seconds"] is None
    assert server_seconds([{"timings": {"predicted_ms": 1.0}}]) == {}
    plain = totals([row(5, 0, 0)])
    assert plain["derived_rounds"] is None and plain["accepted_per_round"] is None
    summaries = relative_speed(
        {"target": plain, "baseline": totals([row(40, 8, 8)]), "candidate": drafted}
    )
    assert record(summaries["candidate"])["speed_vs_target"] == 2.0
    assert record(summaries["candidate"])["speed_vs_baseline"] == 0.25
    assert record(summaries["target"])["speed_vs_target"] == 1.0
    assert "speed_vs_baseline" not in record(relative_speed({"candidate": drafted})["candidate"])


def test_fallback_has_no_acceptance_denominator() -> None:
    result = reduce_rounds([{"proposed": [], "accepted": 0, "target_tokens": [2], "emitted": [2]}])
    assert result["acceptance"] is None
    assert result["activation"] == "fallback_only"


def test_coverage_requires_real_strata_and_length_supply() -> None:
    from benchmarks.coverage import select

    rows: list[Record] = [
        {"id": str(i), "category": category, "subtype": subtype, "length_band": band}
        for i, (category, subtype, band) in enumerate(
            (
                ("code", "editing", 0),
                ("code", "generation", 2),
                ("conversation", "followup", 0),
                ("conversation", "followup", 2),
            )
        )
    ]
    chosen = select(rows, (2, 0, 0, 2, 0, 0), (2, 0, 2, 0))
    assert {row["id"] for row in chosen} == {"0", "1", "2", "3"}
    with pytest.raises(ValueError, match="cannot satisfy"):
        select(rows, (2, 0, 0, 2, 0, 0), (2, 2, 0, 0))


def test_paired_statistics_preserve_groups_and_missing_pairs() -> None:
    from benchmarks.statistics import against_baseline, paired

    rows: list[Record] = [
        {
            "arm": arm,
            "group": group,
            "task": group,
            "rep": 0,
            "tokens": 10,
            "wall_seconds": seconds,
            "native": {"proposed": 4, "accepted": accepted},
        }
        for group in ("one", "two")
        for arm, seconds, accepted in (("baseline", 1.0, 2), ("candidate", 0.5, 3))
    ]
    result = paired(rows, "candidate", "baseline", 100)
    assert result["speed_ratio"] == 2
    assert result["acceptance_difference"] == 0.25
    assert result["speed_ratio_95_interval"] == {"lower": 2.0, "upper": 2.0}
    with pytest.raises(ValueError, match="both arms"):
        paired(rows[:-1], "candidate", "baseline", 100)
    with pytest.raises(ValueError, match="distinct arms"):
        paired(rows, "candidate", "candidate", 100)
    for alias in ("stock", "baseline", "other"):
        rotated = [
            {**row, "arm": alias if row["arm"] == "baseline" else "candidate"}
            for row in reversed(rows)
        ]
        summaries = against_baseline(rotated)
        if alias == "other":
            assert summaries == {}
            explicit = against_baseline(rotated, control=alias)
            assert record(explicit["candidate"])["speed_ratio"] == 2
            with pytest.raises(ValueError, match="measured drafter"):
                against_baseline(rotated, control="absent")
        else:
            assert set(summaries) == {"candidate"}
            assert record(summaries["candidate"])["speed_ratio"] == 2


def test_paired_draws_preserve_request_order_and_weighted_counts() -> None:
    from benchmarks.statistics import paired

    times = ((0.1, 0.2), (0.3, 0.4), (0.5, 0.6), (0.7, 0.8))
    rows: list[Record] = [
        {
            "arm": arm,
            "group": str(i),
            "task": str(i),
            "rep": rep,
            "tokens": i + 1 if arm == "candidate" else 2,
            "wall_seconds": seconds if arm == "candidate" else 1.0,
            "native": {"proposed": 2 * i, "accepted": i + rep if arm == "candidate" and i else 0},
        }
        for i, group in enumerate(times)
        for rep, seconds in enumerate(group)
        for arm in ("candidate", "baseline")
    ]
    result = paired(rows, "candidate", "baseline", draws=100, family=5)
    assert result["speed_ratio"] == 10 / sum(t for group in times for t in group)
    assert result["acceptance_difference"] == 15 / 24
    assert result["speed_ratio_95_interval"] == {"lower": 2.678571428571429, "upper": 3.0}
    assert result["simultaneous_speed_ratio_interval"] == {"lower": 8 / 3, "upper": 3.125}
    assert result["acceptance_difference_95_interval"] == {"lower": 7 / 12, "upper": 0.75}
    for row in rows:
        row["native"] = {"proposed": 0, "accepted": 0}
    fallback = paired(rows, "candidate", "baseline", draws=100)
    assert fallback["acceptance_difference"] is None
    assert fallback["acceptance_difference_95_interval"] == {"available": False}
    rows[0]["wall_seconds"] = float("inf")
    with pytest.raises(ValueError, match="finite number"):
        paired(rows, "candidate", "baseline", draws=100)


def test_capture_replies_preserve_messages_and_refuse_eof() -> None:
    import os

    from benchmarks.capture import Replies

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as source, os.fdopen(write_fd, "wb") as target:
        target.write(b'{"ready":true}\n{"status":"complete"}\n')
        target.flush()
        replies = Replies(source)
        assert replies.receive(1) == {"ready": True}
        assert replies.receive(1) == {"status": "complete"}
        target.close()
        with pytest.raises(ValueError, match="exited"):
            replies.receive(1)


def test_native_bundle_refuses_paths_and_links(tmp_path: Path) -> None:
    import io
    import tarfile

    from benchmarks.native import unpack_bundle

    for index, name in enumerate(("../escape", "/escape", "source/file")):
        path = tmp_path / (str(index) + ".tgz")
        with tarfile.open(path, "w:gz") as archive:
            member = tarfile.TarInfo(name)
            if name == "source/file":
                member.type = tarfile.SYMTYPE
                member.linkname = "../../escape"
                archive.addfile(member)
            else:
                member.size = 1
                archive.addfile(member, io.BytesIO(b"x"))
        if name == "source/file":
            with tarfile.open(path, "r:gz") as archive:
                assert archive.getmember(name).linkname == "../../escape"
        with pytest.raises(ValueError, match="regular source"):
            unpack_bundle(path, tmp_path / "output", 1024)


def test_native_build_rejects_retired_patch_spec_before_unpacking(tmp_path: Path) -> None:
    from benchmarks.native import build

    spec = tmp_path / "build.json"
    spec.write_text(
        '{"schema":1,"bundle":null,"cuda_compiler":null,"architecture":"120","jobs":1,"unpacked_bytes":50,"source_edits":["multislot_dflash_v1"]}'
    )
    with pytest.raises(ValueError, match="unsupported native build"):
        build(spec, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_fixed_cohort_rejects_narrow_categories_lengths_and_related_groups() -> None:
    from benchmarks.comparison import require_cohort
    from benchmarks.coverage import SHORT

    categories = ("code", "reasoning", "documents", "conversation", "structured", "writing")
    labels = [name for name, count in zip(categories, SHORT, strict=True) for _ in range(count)]
    lengths = [100] * 60 + [1000] * 36 + [4000] * 18 + [10000] * 6
    tasks: tuple[Record, ...] = tuple(
        {"id": str(i), "group": str(i), "category": category, "ancestry": {"input_tokens": length}}
        for i, (category, length) in enumerate(zip(labels, lengths, strict=True))
    )
    require_cohort("short", tasks)
    for broken in (
        ({**tasks[0], "category": "documents"}, *tasks[1:]),
        ({**tasks[0], "ancestry": {"input_tokens": 10000}}, *tasks[1:]),
        ({**tasks[0], "group": tasks[1]["group"]}, *tasks[1:]),
    ):
        with pytest.raises(ValueError, match="coverage"):
            require_cohort("short", broken)


def test_storage_selection_keeps_coverage_and_required_harness() -> None:
    from benchmarks.coverage import select

    rows: list[Record] = [
        {
            "id": name,
            "group": name,
            "source": "unit",
            "role": "train",
            "category": "code",
            "subtype": kind,
            "length_band": 0,
            "input_tokens": tokens,
        }
        for name, kind, tokens in [
            ("edit-long", "editing", 500),
            ("edit-short", "editing", 100),
            ("generate-long", "generation", 400),
            ("generate-short", "generation", 80),
        ]
    ]
    selected = select(rows, (2, 0, 0, 0, 0, 0), (2, 0, 0, 0), 180)
    assert {row["id"] for row in selected} == {"edit-short", "generate-short"}
    with pytest.raises(ValueError, match="input-token budget"):
        select(rows, (2, 0, 0, 0, 0, 0), (2, 0, 0, 0), 179)
    rows[0]["harness"] = "project-training"
    assert rows[0] in select(rows, (2, 0, 0, 0, 0, 0), (2, 0, 0, 0), 580)
    rows[0]["source"] = "project-replay"
    with pytest.raises(ValueError, match="roles"):
        select(rows, (2, 0, 0, 0, 0, 0), (2, 0, 0, 0))


def test_native_comparison_refuses_server_not_produced_by_declared_build(tmp_path: Path) -> None:
    from benchmarks.comparison import Arm, Comparison
    from benchmarks.native import file_reference
    from bitdraft.records import artifact, canonical

    server, library, source = (
        tmp_path / name for name in ["llama-server", "libtest.so", "build.json"]
    )
    server.write_bytes(b"server")
    library.write_bytes(b"library")
    source.write_bytes(canonical({"artifacts": [file_reference(library)]}))
    binary = artifact(file_reference(server), tmp_path)
    lib = artifact(file_reference(library), tmp_path)
    built = artifact(file_reference(source), tmp_path)
    spec = Comparison(
        built,
        binary,
        (lib,),
        binary,
        (Arm("target", None), Arm("baseline", binary)),
        binary,
        (),
        1,
        0,
        16,
        2,
        "dev",
        "pilot",
        frozenset(),
    )
    with pytest.raises(ValueError, match="authenticated build"):
        spec.verify()
    source.write_bytes(canonical({"artifacts": [file_reference(library), file_reference(server)]}))
    from dataclasses import replace

    replace(spec, source=artifact(file_reference(source), tmp_path)).verify()


def test_depth_calibration_splits_deep_rounds_and_picks_fastest_depth() -> None:
    from benchmarks.calibration import predict, round_cost, tokens_per_round
    from benchmarks.metrics import draft_statistics

    line = (
        "statistics draft-dflash: #calls(b,g,a) =    2     40     40, #gen drafts = 40, "
        "#acc drafts = 30, #gen tokens = 80, #acc tokens = 30, #mean acc len = 1.75, "
        "#acc rate/pos = (0.500, 0.250), dur(b,g,a) = 0.001, 60.000, 0.000 ms"
    )
    assert draft_statistics(line) == [
        {"rounds": 40, "accepted": 30, "reached": [20, 10], "draft_ms": 60.0}
    ]
    assert tokens_per_round([0.5, 0.25], 0) == 1.0
    assert tokens_per_round([0.5, 0.25], 1) == pytest.approx(1.4)
    assert tokens_per_round([0.5, 0.25], 2) == pytest.approx(1.75)

    def row(category: str, reached: list[int]) -> Record:
        return {
            "category": category,
            "tokens": sum(reached) + 101,
            "accepted": sum(reached),
            "wall_seconds": 1.0,
            "predicted_ms": 500.0,
            "draft_rounds": 100,
            "draft_ms": 100.0,
            "reached": reached,
        }

    def cost(depth: int, milliseconds: float) -> Record:
        timing = {"draft_ms": 100.0} if depth else {}
        return round_cost(
            {
                "depth": depth,
                "seconds": 1.0,
                "rows": [
                    {
                        "tokens": 101,
                        "accepted": 0,
                        "wall_seconds": 1.2,
                        "predicted_ms": milliseconds * 100,
                        **timing,
                    }
                ],
            }
        )

    model = predict(
        [row("code", [60, 40]), row("writing", [40, 10])],
        [cost(0, 5.0), cost(1, 8.0), cost(2, 9.5)],
        2,
    )
    categories = record(model["by_category"])
    assert record(model["survival"])["share_reaching_position"] == [0.5, 0.25]
    assert record(model["recommendation"])["depth"] == 2
    assert record(categories["code"])["depth"] == 2
    assert record(categories["writing"])["depth"] == 1


def test_speculation_must_activate_after_warmup_in_every_session() -> None:
    from benchmarks.metrics import reconcile

    active: Record = {"timings": {"draft_n": 2, "draft_n_accepted": 1}}
    fallback: Record = {"timings": {}}
    line = "#calls(b,g,a) = {} 1 1, #gen drafts = 1, #acc drafts = 1, #gen tokens = {}, #acc tokens = {}"
    warmup = line.format(1, 2, 1) + "\n"
    reconcile(warmup + line.format(2, 4, 2), [active, active], 1)
    with pytest.raises(ValueError, match="fallback-only"):
        reconcile(warmup + line.format(2, 2, 1), [active, fallback], 1)


def test_unqualified_pilot_and_calibration_arm(tmp_path: Path) -> None:
    from dataclasses import replace

    from benchmarks.calibration import calibration_arm
    from benchmarks.comparison import Arm, Comparison, Sampling
    from benchmarks.runner import scientific_scope
    from benchmarks.serving import server_arguments
    from bitdraft.data import Artifact

    drafter = Artifact(tmp_path / "model", "a" * 64, 1)
    sidecar = Artifact(tmp_path / "shortlist", "b" * 64, 1)
    sampling = Sampling(temperature=0.7)
    assert "unqualified" in scientific_scope(sampling)
    assert "qualified target" in scientific_scope(replace(sampling, qualification=sidecar))

    arms = (Arm("target", None), Arm("measured", drafter))
    spec = Comparison(
        drafter,
        drafter,
        (drafter,),
        drafter,
        arms,
        drafter,
        (),
        1,
        1,
        32768,
        3,
        "dev",
        "pilot",
        frozenset(),
        shortlists=(("measured", sidecar),),
    )
    chosen = calibration_arm(spec, drafter)
    assert chosen == arms[1]
    assert str(sidecar.path) in server_arguments(spec, chosen, 0)
    with pytest.raises(ValueError, match="unambiguous"):
        calibration_arm(spec, sidecar)
    with pytest.raises(ValueError, match="unambiguous"):
        calibration_arm(replace(spec, arms=(*arms, Arm("duplicate", drafter))), drafter)
