import sys
from pathlib import Path

import pytest

from bitdraft.eval import compare, gate
from bitdraft.eval.calibrate import calibrate_depth
from bitdraft.eval.compare import (
    Comparison,
    cell_name,
    command_identity,
    launch_receipt,
    measurement_receipt,
    run_comparison,
)
from bitdraft.eval.metrics import compact_json, json_sha256, native_counts, server_seconds
from bitdraft.eval.verifier import verify_greedy, verify_sampler
from bitdraft.io import Record, file_ref, read_json, record, sequence, string, write_json
from bitdraft.runtime.server import completion_payload


def _file(path: Path, value: object) -> Record:
    path.write_bytes(compact_json(value))
    return file_ref(path)


def _workload(path: Path, scenario: str, role: str) -> Record:
    tasks = [
        {
            "id": f"{path.stem}-{i}",
            "group": f"group-{path.stem}-{i}",
            "role": role,
            "category": "math",
            "scenario": scenario,
            "messages": [{"role": "user", "content": f"Question {i}"}],
            "output_cap": 8,
        }
        for i in range(2)
    ]
    return _file(path, {"schema": 1, "tasks": tasks})


@pytest.fixture()
def comparison(tmp_path: Path, fake_llama_server: Path) -> Record:
    binary = file_ref(fake_llama_server)
    lib = _file(tmp_path / "libggml.so", "lib")
    return {
        "schema": "native-comparison-v1",
        "source": _file(tmp_path / "build.json", {"artifacts": [binary, lib]}),
        "binary": binary,
        "libraries": [lib],
        "target": _file(tmp_path / "target", "target"),
        "arms": [
            {"name": "target", "drafter": None},
            {"name": "candidate", "drafter": _file(tmp_path / "candidate", "candidate")},
        ],
        "workload": _workload(tmp_path / "dev.json", "sampled", "dev"),
        "role": "dev",
        "tier": "pilot",
        "repeats": 1,
        "warmups": 0,
        "context": 32768,
        "depth": 3,
    }


def _qualification(spec: Record) -> Record:
    cases: list[Record] = []
    for p, q, match, reject in (
        ([0.55, 0.35, 0.1], [0.1, 0.7, 0.2], 3200, 5500),
        ([0.55, 0.35, 0.1], [1.0, 0.0, 0.0], 5500, 5500),
        ([0.55, 0.35, 0.1], [0.55, 0.35, 0.1], 4350, 10000),
        ([0.0, 0.6, 0.4], [0.5, 0.5, 0.0], 3000, 5000),
    ):
        for algorithm, accepted in (("sample-and-match", match), ("rejection", reject)):
            cases.append(
                {
                    "algorithm": algorithm,
                    "p": p,
                    "q": q,
                    "trials": 10000,
                    "observed": [round(prob * 10000) for prob in p],
                    "accepted": accepted,
                    "expected_acceptance": accepted / 10000,
                }
            )
    return {
        "status": "passed",
        "device": "cuda",
        "returncode": 0,
        "process_reaped": True,
        "eos_stopped": True,
        "eos_returned_tokens": [99],
        "match_eos_returned_tokens": [99],
        "target_sha256": record(spec["target"])["sha256"],
        "runtime_source_sha256": record(spec["source"])["sha256"],
        "functions_tested": ["rejection", "sample-and-match"],
        "distribution_cases": cases,
    }


def _sampling(qualification: Record | None, *seeds: int) -> Record:
    return {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 0,
        "min_p": 0.0,
        "seeds": list(seeds),
        "qualification": qualification,
    }


@pytest.mark.parametrize("trials", [10000, 20000])
def test_sampler_checks_native_trial_count(tmp_path: Path, comparison: Record, trials: int) -> None:
    payload = _qualification(comparison) | {"device": "cpu"}
    helper = tmp_path / "verifier"
    out = tmp_path / "sampler"
    helper.write_text(
        f"""#!{sys.executable}
import mmap, time
from pathlib import Path
root = Path(__file__).parent
with (root / 'libggml.so').open('rb') as lib, mmap.mmap(lib.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
    for _ in range(200):
        if (root / 'sampler/library-maps.txt').exists():
            break
        time.sleep(0.01)
    print({compact_json(payload).decode()!r})
"""
    )
    helper.chmod(0o755)
    spec = write_json(
        tmp_path / "sampler-spec.json",
        {
            "schema": 1,
            "source": comparison["source"],
            "target": comparison["target"],
            "binary": file_ref(helper),
            "libraries": comparison["libraries"],
            "trials": trials,
            "device": "cpu",
        },
    )
    if trials == 10000:
        receipt = verify_sampler(spec, out)
        assert receipt["status"] == "passed"
        assert receipt["library_sha256"] == {
            "libggml.so": file_ref(tmp_path / "libggml.so")["sha256"]
        }
        assert receipt["verifier_sha256"] == file_ref(helper)["sha256"]
    else:
        with pytest.raises(ValueError, match="distribution test"):
            verify_sampler(spec, out)
        assert read_json(out / "result.json")["status"] == "failed"


@pytest.mark.parametrize("qualified", [False, True])
def test_sampled_pilot_scope(
    tmp_path: Path, comparison: Record, fake_nvidia_smi: Path, qualified: bool
) -> None:
    receipt = _file(tmp_path / "sampler.json", _qualification(comparison)) if qualified else None
    comparison["sampling"] = _sampling(receipt, 9201)
    result = run_comparison(write_json(tmp_path / "spec.json", comparison), tmp_path / "out")
    assert result["distribution_qualified"] is qualified
    assert ("unqualified" in string(result["scientific"])) is not qualified
    assert len(sequence(result["rows"])) == 4
    if receipt:
        assert result["qualification_sha256"] == receipt["sha256"]


@pytest.mark.parametrize(
    "fault",
    [
        "summary-only",
        "returncode",
        "process_reaped",
        "device",
        "target_sha256",
        "runtime_source_sha256",
        "match_eos_returned_tokens",
        "missing-case",
        "duplicate-case",
        "observed",
        "accepted",
        "trials",
    ],
)
def test_reject_bad_sampled_receipt(tmp_path: Path, comparison: Record, fault: str) -> None:
    receipt = _qualification(comparison)
    cases = sequence(receipt["distribution_cases"])
    if fault == "summary-only":
        del receipt["distribution_cases"]
    elif fault == "missing-case":
        cases.pop()
    elif fault == "duplicate-case":
        cases[-1] = cases[1]
    elif fault in {"observed", "accepted", "trials"}:
        record(cases[0])[fault] = [0, 0, 10000] if fault == "observed" else 1
    else:
        receipt[fault] = {
            "returncode": 1,
            "process_reaped": False,
            "device": "cpu",
            "match_eos_returned_tokens": [42],
        }.get(fault, "wrong")
    comparison["sampling"] = _sampling(_file(tmp_path / "receipt.json", receipt), 9201)
    with pytest.raises(ValueError, match="sampler|sampled"):
        Comparison.load(write_json(tmp_path / "spec.json", comparison)).verify()


def _panel(folder: Path, raw: Record, fault: str) -> Record:
    folder.mkdir()
    path = folder / "specification.json"
    comparison = _file(path, raw)
    spec = Comparison.load(path)
    (folder / "workload.json").write_bytes(spec.workload.path.read_bytes())
    gpu = _file(folder / "gpu.txt", "gpu")
    launches: list[Record] = []
    rows: list[Record] = []
    sampling = spec.sampling
    for seed in sampling.seeds:
        for arm in spec.arms:
            cell = folder / cell_name(spec, 0, 0, seed, arm)
            cell.mkdir()
            _file(cell / "command.json", command_identity(spec, arm, 9000))
            position = len(launches)
            launches.append(launch_receipt(spec, arm, cell, 9000))
            start = len(rows)
            for index, task in enumerate(spec.tasks):
                prompt = [index + (10 if fault == "drift-prompt" else 0)]
                query = completion_payload(prompt, 8, seed, sampling.temperature, sampling.top_p)
                drafting = arm.drafter is not None
                response: Record = {
                    "tokens": [1, 2, 3, 4],
                    "content": "text",
                    "stop_type": "eos",
                    "stopping_word": "",
                    "truncated": False,
                    "stop": True,
                    "tokens_predicted": 4,
                    "tokens_evaluated": 1,
                    "generation_settings": query
                    | {
                        "ignore_eos": False,
                        "grammar": "",
                        "repeat_penalty": 1,
                        "frequency_penalty": 0,
                        "presence_penalty": 0,
                        "dynatemp_range": 0,
                        "speculative.types": "none,draft-dflash"
                        if drafting
                        else "none,draft-mtp"
                        if fault == "wrong-mode"
                        else "none,none",
                    },
                    "timings": {
                        "prompt_n": 1,
                        "cache_n": 0,
                        "predicted_n": 4,
                        "prompt_ms": 1,
                        "predicted_ms": 2,
                        **({"draft_n": 3, "draft_n_accepted": 2} if drafting else {}),
                    },
                }
                _file(cell / f"{index}-request.json", query)
                _file(cell / f"{index}-response.json", response)
                rows.append(
                    {
                        **measurement_receipt(position, index, query, response),
                        **server_seconds([response]),
                        "native": native_counts(response, drafting),
                        "task": task["id"],
                        "category": task["category"],
                        "scenario": task["scenario"],
                        "group": task["group"],
                        "arm": arm.name,
                        "seed": seed,
                        "rep": 0,
                        "order_group": 0,
                        "tokens": 4,
                        "input_tokens": 1,
                        "length_band": 0,
                        "stop_type": "eos",
                        "cap_hit": False,
                        "correct": True,
                        "wall_seconds": 0.75 if arm.name == "candidate" else 1.0,
                    }
                )
            if arm.drafter is not None:
                (cell / "server.log").write_text(
                    "".join(
                        f"#calls(b,g,a) = {i} {i} {i}, #gen drafts = {i}, #acc drafts = {i}, "
                        f"#gen tokens = {i * 3}, #acc tokens = {i * 2}\n"
                        for i in range(1, len(spec.tasks) + 1)
                    )
                )
                for row in rows[start:]:
                    row["verification_rounds"] = 2 if fault == "wrong-rounds" else 1
            _file(cell / "measurements.json", {"rows_sha256": json_sha256(rows[start:])})
    result = spec.result_metadata() | {
        "status": "complete",
        "code_sha256": "a" * 64,
        "specification_sha256": comparison["sha256"],
        "workload_sha256": spec.workload.sha256,
        "gpu_sha256": gpu["sha256"],
        "launches": launches,
        "rows": rows,
    }
    if fault == "failed":
        result.update(status="failed", diagnostic=True, protocol={})
    if fault == "receipt" and sampling.temperature:
        result["qualification_sha256"] = "b" * 64
    if fault in {"incorrect-target", "wrong-drift"}:
        rows[0 if fault == "incorrect-target" else -1]["correct"] = False
    if fault == "repeats":
        rows.extend([row | {"rep": 1} for row in rows])
    if fault == "fallback":
        for row in rows:
            if row["arm"] == "candidate" and row["seed"] == 9203:
                row["native"] = {"proposed": 0, "accepted": 0}
    return {"comparison": comparison, "result": _file(folder / "result.json", result)}


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("valid", ""),
        ("stock-as-control", "distinct speculative"),
        ("candidate-as-control", "distinct speculative"),
        ("wrong-drift", "invalid gate output"),
        ("same-drift", "distinct speculative"),
        ("failed", "comparison protocol"),
        ("fallback", "fallback-only"),
        ("incorrect-target", "invalid gate output"),
        ("repeats", "incomplete gate execution"),
        ("target-as-control", "distinct"),
        ("drift-prompt", "gate prompt"),
        ("receipt", "comparison protocol"),
        ("wrong-mode", "speculative mode"),
        ("wrong-rounds", "verification rounds"),
    ],
)
def test_standalone_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, comparison: Record, fault: str, message: str
) -> None:
    definition = file_ref(gate.default_definition_path())
    workloads = {
        name: _workload(
            tmp_path / f"{name}.json",
            name.split("-")[0] if name.startswith("general") else name,
            "confirmation",
        )
        for name in gate.WORKLOADS
    }
    monkeypatch.setattr(gate, "WORKLOADS", {name: ref["sha256"] for name, ref in workloads.items()})
    stock = _file(tmp_path / "stock", "stock")
    monkeypatch.setattr(gate, "STOCK", stock["sha256"])
    manifest = _file(
        tmp_path / "manifest.json",
        {"schema": "release-gate-prepared-v2", "definition": definition, "workloads": workloads},
    )
    control = _file(tmp_path / "control", "target" if fault == "target-as-control" else "control")
    comparison.update(tier="gate", role="confirmation")
    target, candidate = sequence(comparison["arms"])
    baseline = {"name": "stock", "drafter": stock}
    results, drift = [], []
    for name, workload in workloads.items():
        arms = [candidate, baseline, {"name": "control", "drafter": control}]
        raw = comparison | {"workload": workload}
        if name == "sampled":
            raw["sampling"] = _sampling(
                _file(tmp_path / "sampler.json", _qualification(comparison)), 9201, 9202, 9203
            )
        if name == "general-1":
            arms.reverse()
        raw["arms"] = [target, *arms]
        results.append(
            _panel(
                tmp_path / name,
                raw,
                fault
                if name in {"general-0", "sampled"} and fault not in {"wrong-drift", "drift-prompt"}
                else "",
            )
        )
        if name.startswith("general"):
            copies = [baseline, {"name": "again", "drafter": stock}]
            if name == "general-1":
                copies.reverse()
            drift.append(
                _panel(
                    tmp_path / f"drift-{name}",
                    raw | {"arms": [target, *copies]},
                    fault if fault in {"wrong-drift", "drift-prompt"} else "",
                )
            )
    spec = write_json(
        tmp_path / "verdict.json",
        {
            "schema": "gate-verdict-v4",
            "definition": definition,
            "manifest": manifest,
            "results": results,
            "candidate": "candidate",
            "comparators": {
                "stock": "stock",
                "control": fault.removesuffix("-as-control")
                if fault in {"stock-as-control", "candidate-as-control"}
                else "control",
            },
            "drift": {
                "first": "stock",
                "second": "stock" if fault == "same-drift" else "again",
                "results": drift,
            },
        },
    )
    out = tmp_path / "out"
    if message:
        with pytest.raises(ValueError, match=message):
            gate.gate_verdict(spec, out)
        assert not (out / "verdict.json").exists()
    else:
        assert gate.gate_verdict(spec, out)["passed"] is True
        assert record(read_json(out / "verdict.json")["drift"])["complete"] is True


@pytest.mark.parametrize(
    "mode",
    [
        "prediction-count",
        "input-count",
        "timing-count",
        "negative-time",
        "unfinished",
        "cached",
        "truncated",
        "prompt-drift",
        "sampled-prompt-drift",
        "sampled-variant",
    ],
)
def test_comparison_native_evidence(
    tmp_path: Path, comparison: Record, fake_nvidia_smi: Path, mode: str
) -> None:
    sampled = mode.startswith("sampled-")
    name = "prompt-drift" if mode == "sampled-prompt-drift" else mode
    record(sequence(comparison["arms"])[1])["drafter"] = _file(tmp_path / name, name)
    if sampled:
        comparison["sampling"] = _sampling(None, 9201, 9202)
    else:
        comparison["workload"] = _workload(tmp_path / "general.json", "general", "dev")
    path = write_json(tmp_path / "spec.json", comparison)
    out = tmp_path / "out"
    if mode == "sampled-variant":
        result = run_comparison(path, out)
        summary = record(result["summary"])
        assert record(summary["target"])["tokens"] == 16
        assert record(summary["candidate"])["tokens"] == 20
        assert record(summary["candidate"])["verification_rounds"] == 4
        assert record(summary["candidate"])["accepted_per_verification_round"] == 2
        assert result["distribution_qualified"] is False
    else:
        with pytest.raises(ValueError, match="native|prompt"):
            run_comparison(path, out)
        assert not (out / "result.json").exists()


@pytest.mark.parametrize("mode", ["empty", "sampled", "bad-target", "valid"])
def test_greedy_verifier_needs_diagnostic_arms(tmp_path: Path, mode: str) -> None:
    summary: Record = {"target": {"correct": mode != "bad-target", "proposed": 0, "accepted": 0}}
    logs: Record = {}
    if mode != "empty":
        summary["candidate"] = {"correct": True, "proposed": 1, "accepted": 1}
        trace = {
            "proposed": [1],
            "accepted_tokens": [1, 2],
            "target_argmax": [1, 2],
            "replay": False,
            "committed": True,
            "rejection": False,
            "eog_ids": [99],
        }
        log = tmp_path / "server.log"
        log.write_bytes(b"BINARY_VERIFIER_TRACE " + compact_json(trace))
        logs["candidate"] = file_ref(log)
    result = _file(
        tmp_path / "result.json",
        {
            "status": "complete",
            "diagnostic": True,
            "sampled": mode == "sampled",
            "summary": summary,
        },
    )
    path = write_json(tmp_path / "trace.json", {"schema": 1, "comparison": result, "logs": logs})
    if mode == "valid":
        assert verify_greedy(path, tmp_path / "out")["status"] == "passed"
    else:
        with pytest.raises(ValueError, match="greedy|target|arm"):
            verify_greedy(path, tmp_path / "out")


def test_nvfp4_profile(tmp_path: Path, comparison: Record, monkeypatch: pytest.MonkeyPatch) -> None:
    def load(**updates: object) -> Comparison:
        return Comparison.load(write_json(tmp_path / "spec.json", comparison | updates))

    assert "target_profile" not in load().result_metadata()
    comparison["target_profile"] = "bitdraft-1.3-nvfp4"
    with pytest.raises(ValueError, match="pinned"):
        load()
    pin = "5447bdb8596601fa20f41e849da0a15fca7da389d3ffdab6d0aeb64634064fa5"
    declared = record(comparison["target"]) | {"sha256": pin}
    spec = load(target=declared)
    assert spec.result_metadata()["target_sha256"] == pin
    assert spec.result_metadata()["target_profile"] == comparison["target_profile"]
    for arm, expected in zip(spec.arms, ["none", "draft-dflash"], strict=True):
        argv = spec.server_args(arm, 9001)
        assert argv[argv.index("--spec-type") + 1] == expected
    with pytest.raises(ValueError, match="sha256 mismatch"):
        spec.verify()
    with pytest.raises(ValueError, match="MTP"):
        load(target=declared, speculation={"candidate": "draft-mtp"})
    with pytest.raises(ValueError, match="frozen v1"):
        load(
            target=declared,
            tier="gate",
            role="confirmation",
            workload=_workload(tmp_path / "gate.json", "general", "confirmation"),
        )

    monkeypatch.setattr(compare, "NVFP4_SHA256", record(comparison["target"])["sha256"])
    receipt = _qualification(comparison)
    for libraries in [None, {"libggml.so": "other"}]:
        faulty = receipt if libraries is None else receipt | {"library_sha256": libraries}
        with pytest.raises(ValueError, match="libraries"):
            load(sampling=_sampling(_file(tmp_path / "bad.json", faulty), 9201)).verify()
    receipt["library_sha256"] = {"libggml.so": file_ref(tmp_path / "libggml.so")["sha256"]}
    load(sampling=_sampling(_file(tmp_path / "ok.json", receipt), 9201)).verify()


def test_rotated_session_receipts(
    tmp_path: Path, comparison: Record, fake_nvidia_smi: Path
) -> None:
    comparison.update(
        tier="comparison",
        warmups=1,
        workload=_workload(tmp_path / "general.json", "general", "dev"),
    )
    out = tmp_path / "rotated"
    result = run_comparison(write_json(tmp_path / "spec.json", comparison), out)
    launches = [record(launch) for launch in sequence(result["launches"])]
    assert [launch["arm"] for launch in launches] == ["target", "candidate", "candidate", "target"]
    for position, launch in enumerate(launches):
        folder = out / string(launch["cell"])
        rows = [
            record(row) for row in sequence(result["rows"]) if record(row)["launch"] == position
        ]
        assert len(rows) == 1 and rows[0]["correct"] is True
        assert read_json(folder / "measurements.json") == {"rows_sha256": json_sha256(rows)}
    summary = record(record(result["summary"])["candidate"])
    assert (
        summary["requests"],
        summary["verification_rounds"],
        summary["proposed"],
        summary["accepted"],
    ) == (2, 2, 6, 4)


@pytest.mark.parametrize(
    ("mode", "cost_tasks"),
    [("mismatch", 1), ("survival-drift", 1), ("survival-drift", 2), ("valid", 2)],
)
def test_exact_calibration_references(
    tmp_path: Path, comparison: Record, fake_nvidia_smi: Path, mode: str, cost_tasks: int
) -> None:
    drafter = _file(tmp_path / f"{mode}.gguf", mode)
    record(sequence(comparison["arms"])[1])["drafter"] = drafter
    workload = tmp_path / "general.json"
    _workload(workload, "general", "dev")
    data = read_json(workload)
    record(sequence(data["tasks"])[0])["output_cap"] = 32
    comparison["workload"] = _file(workload, data)
    plan = write_json(
        tmp_path / "calibrate.json",
        {
            "schema": "depth-calibration-v1",
            "comparison": _file(tmp_path / "base.json", comparison),
            "drafter": drafter,
            "tasks": 2,
            "cost_tasks": cost_tasks,
            "survival_cap": 16,
            "cost_cap": 24,
            "max_depth": 2,
            "exact": True,
        },
    )
    out = tmp_path / "out"
    if mode == "valid":
        calibrate_depth(plan, out)
        extra = sequence(read_json(out / "survival-target" / "rows.json")["rows"])
        assert len(extra) == 1 and record(extra[0])["task"] == "general-0"
        assert record(extra[0])["output_cap"] == 16
        assert len(sequence(read_json(out / "cost-d0" / "rows.json")["rows"])) == 2
        return
    with pytest.raises(ValueError, match="greedy output"):
        calibrate_depth(plan, out)
    assert (out / "failure.json").is_file() and not (out / "calibration.json").exists()
