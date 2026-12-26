from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.comparison import Comparison
from benchmarks.metrics import native_counts, signature, totals
from benchmarks.native import file_reference
from benchmarks.references import register
from benchmarks.runner import historical_comparisons
from benchmarks.runtime_policy import arguments, payload
from benchmarks.serving import server_arguments
from bitdraft.contracts import Record, record, sequence
from bitdraft.data import Artifact
from bitdraft.records import artifact, canonical, identity, read, reference


def evidence(root: Path) -> Path:
    for name in ("llama-server", "libnative.so", "target", "drafter"):
        (root / name).write_bytes(name.encode())
    (root / "build.json").write_bytes(
        canonical(
            {
                "artifacts": [
                    file_reference(root / name) for name in ("llama-server", "libnative.so")
                ]
            }
        )
    )
    tasks: list[Record] = [
        {
            "id": str(i),
            "group": str(i),
            "category": "code",
            "role": "dev",
            "messages": [{"role": "user", "content": "task"}],
            "output_cap": 2,
        }
        for i in range(2)
    ]
    (root / "workload.json").write_bytes(canonical({"schema": 1, "tasks": tasks}))
    spec: Record = {
        "schema": "native-comparison-v1",
        "source": file_reference(root / "build.json"),
        "binary": file_reference(root / "llama-server"),
        "libraries": [file_reference(root / "libnative.so")],
        "target": file_reference(root / "target"),
        "arms": [
            {"name": "target", "drafter": None},
            {"name": "baseline", "drafter": file_reference(root / "drafter")},
        ],
        "workload": file_reference(root / "workload.json"),
        "repeats": 1,
        "warmups": 0,
        "context": 16,
        "depth": 2,
        "tier": "pilot",
        "role": "dev",
    }
    (root / "specification.json").write_bytes(canonical(spec))
    rows: list[Record] = []
    settings: Record = {
        "seed": 8101,
        "top_k": 0,
        "n_predict": 2,
        "temperature": 0.0,
        "top_p": 1.0,
        "min_p": 0.0,
        "ignore_eos": False,
        "grammar": "",
        "repeat_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "dynatemp_range": 0.0,
    }
    for arm in ("target", "baseline"):
        cell = root / ("0-0-" + arm)
        cell.mkdir()
        (cell / "command.json").write_bytes(
            canonical(
                {
                    "argv": arguments(
                        root / "llama-server",
                        root / "target",
                        root / "drafter" if arm != "target" else None,
                        16,
                        2,
                        12345,
                    )
                }
            )
        )
        for i in range(2):
            response: Record = {
                "tokens": [7],
                "content": "answer",
                "stop_type": "eos",
                "stopping_word": "",
                "truncated": False,
                "timings": {"draft_n": 2, "draft_n_accepted": 1},
                "generation_settings": settings
                | {"speculative.types": "none" if arm == "target" else "draft-dflash"},
            }
            (cell / f"{i}-response.json").write_bytes(canonical(response))
            (cell / f"{i}-request.json").write_bytes(
                canonical(payload([9], 2, 0.0, 1.0, 0, 0.0, 8101))
            )
            rows.append(
                {
                    "task": str(i),
                    "group": str(i),
                    "category": "code",
                    "length_band": 0,
                    "arm": arm,
                    "rep": 0,
                    "correct": True,
                    "wall_seconds": 1.0,
                    "tokens": 1,
                    "native": native_counts(response, arm != "target"),
                }
            )
        (cell / "server.log").write_text(
            "\n".join(
                f"#calls(b,g,a) = {i} 0 0, #gen drafts = 0, #acc drafts = 0, #gen tokens = {i * 2}, #acc tokens = {i}"
                for i in (1, 2)
            )
        )
    (root / "gpu.txt").write_text("test GPU")
    (root / "result.json").write_bytes(
        canonical(
            {
                "status": "complete",
                "rows": rows,
                "summary": {
                    arm: totals([row for row in rows if row["arm"] == arm])
                    for arm in ("target", "baseline")
                },
            }
        )
    )
    return root / "specification.json"


def attach_receipts(path: Path) -> None:
    root = path.parent
    spec = Comparison.load(path)
    result = read(root / "result.json")
    launches: list[Record] = []
    for position, arm in enumerate(spec.arms):
        cell = root / ("0-0-" + arm.name)
        command: Record = {
            "argv": server_arguments(spec, arm, 12345),
            "binary": reference(spec.binary),
            "target": reference(spec.target),
            "drafter": reference(arm.drafter) if arm.drafter else None,
            "decode_consistent": "32",
        }
        (cell / "command.json").write_bytes(canonical(command))
        launches.append(
            {
                "arm": arm.name,
                "cell": cell.name,
                "port": 12345,
                "model_sha256": (arm.drafter or spec.target).sha256,
                "command_sha256": identity(command),
            }
        )
        for row in map(record, sequence(result["rows"])):
            if row["arm"] == arm.name:
                row.update(
                    launch=position, order_group=0, seed=8101, request_index=int(str(row["task"]))
                )
    result.update(
        **spec.result_metadata(),
        launches=launches,
        specification_sha256=Artifact.capture(path).sha256,
        workload_sha256=spec.workload.sha256,
        gpu_sha256=Artifact.capture(root / "gpu.txt").sha256,
    )
    (root / "progress.json").write_bytes(canonical({"rows": result["rows"]}))
    (root / "result.json").write_bytes(canonical(result))


def test_references_deduplicate_validate_raw_and_preserve_historical_scope(tmp_path: Path) -> None:
    path = evidence(tmp_path)
    refs: list[tuple[str, object]] = []
    for name in ("target", "baseline"):
        registration = tmp_path / "registration.json"
        registration.write_bytes(
            canonical(
                {
                    "schema": 1,
                    "comparison": file_reference(path),
                    "result": file_reference(tmp_path / "result.json"),
                    "arm": name,
                    "rep": 0,
                }
            )
        )
        first = register(registration, tmp_path / "registry")
        second = register(registration, tmp_path / "registry")
        assert (
            first["reused"] is False
            and second["reused"] is True
            and first["reference"] == second["reference"]
        )
        refs.append((name, first["reference"]))
    spec = replace(
        Comparison.load(path),
        references=tuple((name, artifact(ref, tmp_path)) for name, ref in refs),
    )
    cached = spec.cached()
    from benchmarks.comparison import Arm
    from benchmarks.suite import evaluated_drafter

    model = artifact(file_reference(tmp_path / "drafter"), tmp_path)
    with_previous = replace(
        spec,
        arms=(Arm("candidate", model),),
        references=(*spec.references, ("prior-leader", spec.references[1][1])),
    )
    assert evaluated_drafter(with_previous, "prior-leader") == model
    assert evaluated_drafter(with_previous, "candidate") == model
    for forbidden in ("target", "baseline", "missing"):
        with pytest.raises(ValueError, match="experimental"):
            evaluated_drafter(with_previous, forbidden)
    assert record(cached["target"]["signatures"])["0"] == signature(
        read(tmp_path / "0-0-target/0-response.json")
    )
    rows = [{**record(row), "arm": "candidate"} for row in sequence(cached["baseline"]["rows"])]
    comparison = record(historical_comparisons(rows, cached)["candidate/baseline"])
    assert comparison["acceptance_difference"] == 0
    assert "speed_ratio_95_interval" not in comparison and "historical_speed_ratio" in comparison
    subset = record(historical_comparisons(rows[:1], cached)["candidate/baseline"])
    assert subset["groups"] == 1 and subset["acceptance_difference"] == 0
    target_record = read(artifact(refs[0][1], tmp_path).path, 16 * 1024 * 1024)
    old_arguments = [
        value
        for value in sequence(record(target_record["protocol"])["target_arguments"])
        if value not in {"--cache-ram", "0"}
    ]
    old_era = tmp_path / "old-era-target.json"
    old_era.write_bytes(
        canonical(
            {
                **target_record,
                "protocol": {
                    **record(target_record["protocol"]),
                    "policy": "native-greedy-request-v2",
                    "target_arguments": old_arguments,
                },
            }
        )
    )
    for broken in (
        replace(
            spec,
            references=(
                ("target", artifact(file_reference(old_era), tmp_path)),
                spec.references[1],
            ),
        ),
        replace(spec, depth=3),
        replace(spec, tasks=({**spec.tasks[0], "output_cap": 3}, *spec.tasks[1:])),
        replace(spec, references=spec.references[:1]),
    ):
        with pytest.raises(ValueError):
            broken.cached()
    (tmp_path / "0-0-baseline/0-response.json").unlink()
    with pytest.raises((ValueError, OSError)):
        spec.cached()


def test_partial_duplicate_or_counter_mismatch_cannot_be_registered(tmp_path: Path) -> None:
    path = evidence(tmp_path)
    result_path = tmp_path / "result.json"
    original = read(result_path)
    registration = tmp_path / "registration.json"
    for rows in (
        sequence(original["rows"])[:-1],
        sequence(original["rows"]) + sequence(original["rows"])[:1],
        [
            {**record(row), "native": {"accepted": 0, "proposed": 2, "acceptance": 0.0}}
            if record(row)["arm"] == "baseline"
            else row
            for row in sequence(original["rows"])
        ],
    ):
        result_path.write_bytes(canonical({**original, "rows": rows}))
        registration.write_bytes(
            canonical(
                {
                    "schema": 1,
                    "comparison": file_reference(path),
                    "result": file_reference(result_path),
                    "arm": "baseline",
                    "rep": 0,
                }
            )
        )
        with pytest.raises(ValueError):
            register(registration, tmp_path / "registry")


def test_screen_enforces_categories_lengths_caps_and_independent_groups() -> None:
    from benchmarks.comparison import require_cohort

    categories = [
        name
        for name, count in (
            ("code", 15),
            ("reasoning", 10),
            ("documents", 12),
            ("conversation", 10),
            ("structured", 8),
            ("writing", 5),
        )
        for _ in range(count)
    ]
    lengths = [100] * 30 + [1000] * 18 + [4000] * 9 + [10000] * 3
    tasks: tuple[Record, ...] = tuple(
        {
            "id": str(i),
            "group": str(i),
            "category": category,
            "output_cap": 128,
            "ancestry": {"input_tokens": length},
        }
        for i, (category, length) in enumerate(zip(categories, lengths, strict=True))
    )
    require_cohort("screen", tasks)
    for first in (
        {**tasks[0], "category": "documents"},
        {**tasks[0], "output_cap": 1024},
        {**tasks[0], "group": "1"},
        {**tasks[0], "ancestry": {"input_tokens": 10000}},
    ):
        with pytest.raises(ValueError):
            require_cohort("screen", (first, *tasks[1:]))


def screen_v2_tasks() -> tuple[Record, ...]:
    shape = (
        ("thinking-on", "code", 8),
        ("thinking-on", "reasoning", 6),
        ("agentic-coding", "code", 6),
        ("agentic-coding", "structured", 6),
        ("chat-writing", "writing", 8),
        ("chat-writing", "conversation", 8),
        ("reasoning", "reasoning", 6),
        ("coding-requests", "code", 6),
        ("long-documents", "documents", 6),
    )
    tasks: list[Record] = []
    for scenario, category, count in shape:
        for _ in range(count):
            index = len(tasks)
            task: Record = {
                "id": "t" + str(index),
                "group": "g" + str(index),
                "role": "dev",
                "category": category,
                "scenario": scenario,
                "messages": [{"role": "user", "content": "task"}],
                "output_cap": 256 if scenario == "thinking-on" else 128,
                "ancestry": {"input_tokens": 100},
            }
            if scenario == "thinking-on":
                task["thinking"] = True
            if category == "structured":
                task["harness"] = "tools"
                task["messages"] = [
                    {"role": "system", "content": "tools harness"},
                    {"role": "user", "content": "task"},
                ]
            tasks.append(task)
    return tuple(tasks)


def test_screen_v2_requires_release_scenarios_caps_thinking_and_independent_groups() -> None:
    from benchmarks.comparison import require_cohort

    tasks = screen_v2_tasks()
    require_cohort("screen-v2", tasks)
    with pytest.raises(ValueError):
        require_cohort("screen", tasks)
    last = len(tasks) - 1
    for index, change in (
        (last, {"scenario": "reasoning"}),
        (last, {"scenario": "structured-tools"}),
        (last, {"output_cap": 256}),
        (0, {"output_cap": 128}),
        (0, {"output_cap": 2048}),
        (last, {"group": "g0"}),
        (last, {"thinking": True, "output_cap": 256}),
        (0, {"thinking": False, "output_cap": 128}),
    ):
        broken = tasks[:index] + ({**tasks[index], **change},) + tasks[index + 1 :]
        with pytest.raises(ValueError, match="screen-v2"):
            require_cohort("screen-v2", broken)
    with pytest.raises(ValueError, match="screen-v2"):
        require_cohort("screen-v2", tasks[:-1])


def test_screen_v2_loads_fresh_and_candidate_only_with_harness_requests(tmp_path: Path) -> None:
    path = evidence(tmp_path)
    (tmp_path / "workload.json").write_bytes(
        canonical({"schema": 1, "tasks": list(screen_v2_tasks())})
    )
    raw = read(path) | {"tier": "screen-v2", "workload": file_reference(tmp_path / "workload.json")}
    path.write_bytes(canonical(raw))
    spec = Comparison.load(path)
    assert spec.tier == "screen-v2" and len(spec.tasks) == 60
    harness = [
        task
        for task in sequence(spec.arm_protocol("baseline")["tasks"])
        if "harness" in record(task)
    ]
    assert len(harness) == 6
    path.write_bytes(canonical(raw | {"repeats": 2}))
    with pytest.raises(ValueError, match="one greedy pass"):
        Comparison.load(path)
    path.write_bytes(canonical(raw | {"role": "train"}))
    with pytest.raises(ValueError):
        Comparison.load(path)
    candidate_only = raw | {
        "arms": [{"name": "candidate", "drafter": file_reference(tmp_path / "drafter")}],
        "references": {
            name: file_reference(tmp_path / "result.json") for name in ("target", "baseline")
        },
    }
    path.write_bytes(canonical(candidate_only))
    assert {name for name, _ in Comparison.load(path).references} == {"target", "baseline"}


def test_screen_v2_reports_plain_agentic_requests_as_tokens(tmp_path: Path) -> None:
    from dataclasses import replace

    from benchmarks.scenarios import scenario_report

    spec = Comparison.load(evidence(tmp_path))
    spec = replace(spec, tasks=tuple(task | {"scenario": "agentic-coding"} for task in spec.tasks))
    rows = [record(row) for row in sequence(read(tmp_path / "result.json")["rows"])]
    result = record(scenario_report(rows, spec, {})["agentic-coding"])
    assert result["speed_measure"] == "emitted tokens per second"
    assert "tokens_per_second" in record(record(result["summary"])["baseline"])


def test_sampled_reference_preserves_seed_paths_and_projects_complete_source(
    tmp_path: Path,
) -> None:
    path = evidence(tmp_path)
    specification = read(path)
    qualification = tmp_path / "sampler.json"
    qualification.write_bytes(
        canonical(
            {
                "status": "passed",
                "eos_stopped": True,
                "target_sha256": record(specification["target"])["sha256"],
                "runtime_source_sha256": record(specification["source"])["sha256"],
                "functions_tested": ["sample-and-match", "rejection"],
            }
        )
    )
    specification["sampling"] = {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 0,
        "min_p": 0.0,
        "seeds": [8101, 8102, 8103],
        "qualification": file_reference(qualification),
    }
    path.write_bytes(canonical(specification))
    original = read(tmp_path / "result.json")
    rows: list[Record] = []
    for seed in (8101, 8102, 8103):
        for arm in ("target", "baseline"):
            cell = tmp_path / ("0-0-" + str(seed) + "-" + arm)
            cell.mkdir()
            previous = tmp_path / ("0-0-" + arm)
            for name in ("command.json", "server.log"):
                (cell / name).write_bytes((previous / name).read_bytes())
            for index in range(2):
                response = read(previous / f"{index}-response.json")
                record(response["generation_settings"]).update(
                    {"seed": seed, "temperature": 0.7, "top_p": 0.9}
                )
                response["tokens"] = [seed + (1 if arm == "baseline" else 0)]
                (cell / f"{index}-response.json").write_bytes(canonical(response))
                (cell / f"{index}-request.json").write_bytes(
                    canonical(payload([9], 2, 0.7, 0.9, 0, 0.0, seed))
                )
                row = next(
                    record(row)
                    for row in sequence(original["rows"])
                    if record(row)["arm"] == arm and record(row)["task"] == str(index)
                )
                rows.append({**row, "seed": seed})
    original.update({"rows": rows, "sampled": True})
    (tmp_path / "result.json").write_bytes(canonical(original))
    desired = read(path)
    record(desired["sampling"])["seeds"] = [8101, 8102]
    projection = tmp_path / "projection.json"
    projection.write_bytes(canonical(desired))
    refs: dict[str, object] = {}
    for arm in ("target", "baseline"):
        registration = tmp_path / "registration.json"
        registration.write_bytes(
            canonical(
                {
                    "schema": 1,
                    "comparison": file_reference(projection),
                    "result": file_reference(tmp_path / "result.json"),
                    "arm": arm,
                    "rep": 0,
                }
            )
        )
        refs[arm] = register(registration, tmp_path / "registry")["reference"]
    desired["arms"] = [
        {
            "name": "candidate",
            "drafter": record(sequence(specification["arms"])[1])["drafter"],
        }
    ]
    desired["references"] = refs
    projection.write_bytes(canonical(desired))
    cached = Comparison.load(projection).cached()
    assert len(sequence(cached["target"]["rows"])) == 4
    assert cached["target"]["signatures"] != cached["baseline"]["signatures"]
    assert set(record(cached["target"]["signatures"])) == {"0/8101", "0/8102", "1/8101", "1/8102"}
