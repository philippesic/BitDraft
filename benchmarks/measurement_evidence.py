from pathlib import Path

from benchmarks.comparison import Arm, Comparison
from benchmarks.coverage import reported_band
from benchmarks.metrics import (
    native_counts,
    server_seconds,
    signature,
    valid_sample,
    verify_generation,
)
from benchmarks.runtime_policy import payload
from benchmarks.serving import server_arguments
from bitdraft.contracts import Record, integer, number, record, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import canonical, identity, read, reference


def cell_name(spec: Comparison, rep: int, group: int, seed: int, arm: Arm) -> str:
    sampled = f"{seed}-" if spec.sampling.temperature else ""
    return f"{rep}-{group}-{sampled}{arm.name}"


def launch(spec: Comparison, arm: Arm, folder: Path, port: int) -> Record:
    command = read(folder / "command.json")
    shortlist = spec.shortlist_of(arm.name)
    expected = {
        "argv": server_arguments(spec, arm, port),
        "binary": reference(spec.binary),
        "target": reference(spec.target),
        "drafter": reference(arm.drafter) if arm.drafter else None,
        "decode_consistent": "32",
        **({"shortlist": reference(shortlist)} if shortlist else {}),
    }
    if not 0 < port < 65536 or canonical(command) != canonical(expected):
        raise ValueError("native launch differs from comparison")
    return {
        "arm": arm.name,
        "cell": folder.name,
        "port": port,
        "model_sha256": (arm.drafter or spec.target).sha256,
        "command_sha256": identity(command),
    }


def measurement(position: int, index: int, query: Record, response: Record) -> Record:
    return {
        "launch": position,
        "request_index": index,
        "request_sha256": identity(query),
        "response_sha256": identity(response),
    }


def verify_response(
    spec: Comparison,
    arm: Arm,
    seed: int,
    task: Record,
    folder: Path,
    position: int,
    index: int,
    row: Record,
    signatures: dict[str, str],
) -> None:
    query = read(folder / f"{index}-request.json")
    response = read(folder / f"{index}-response.json")
    prompt = sequence(query["prompt"])
    cap = integer(task["output_cap"])
    sampling = spec.sampling
    expected = payload(
        prompt, cap, sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p, seed
    )
    ancestry = record(task.get("ancestry", {}))
    if (
        canonical(query) != canonical(expected)
        or not prompt
        or any(integer(token) < 0 for token in prompt)
        or len(prompt) + cap > spec.context
        or ("token_sha256" in ancestry and ancestry["token_sha256"] != identity({"tokens": prompt}))
    ):
        raise ValueError("gate request differs from frozen protocol")
    speculative = arm.drafter is not None
    verify_generation(response, query, speculative, spec.speculation_of(arm.name))
    tokens = len(sequence(response["tokens"]))
    timings = record(response["timings"])
    metrics = native_counts(response, speculative)
    if (
        not valid_sample(response, cap)
        or integer(response["tokens_predicted"]) != tokens
        or integer(response["tokens_evaluated"]) != len(prompt)
        or integer(timings["predicted_n"]) != tokens
        or integer(metrics["accepted"]) > tokens
        or (
            not speculative
            and (integer(timings.get("draft_n", 0)) or integer(timings.get("draft_n_accepted", 0)))
        )
        or number(timings["predicted_ms"]) < 0
        or number(timings["prompt_ms"]) < 0
    ):
        raise ValueError("invalid native gate response")
    key = string(task["id"])
    matched = identity([prompt, None if sampling.temperature else signature(response)])
    if signatures.setdefault(key, matched) != matched:
        raise ValueError("gate prompt or greedy output differs from target")
    fields: Record = {
        **measurement(position, index, query, response),
        "arm": arm.name,
        "task": key,
        "seed": seed,
        "rep": 0,
        "input_tokens": len(prompt),
        "length_band": reported_band(len(prompt)),
        "tokens": tokens,
        "stop_type": response["stop_type"],
        "cap_hit": response["stop_type"] == "limit",
        "native": metrics,
        **server_seconds([response]),
    }
    if canonical({key: row.get(key) for key in fields}) != canonical(fields):
        raise ValueError("gate measurement differs from native session")


def verify_panel(
    spec: Comparison, folder: Path, comparison: Artifact, data: Record, rows: list[Record]
) -> None:
    if (
        data.get("specification_sha256") != comparison.sha256
        or data.get("workload_sha256") != spec.workload.sha256
        or Artifact.capture(folder / "workload.json").sha256 != spec.workload.sha256
        or data.get("gpu_sha256") != Artifact.capture(folder / "gpu.txt").sha256
    ):
        raise ValueError("gate measurement input identity mismatch")
    launches = sequence(data["launches"])
    sessions = [(seed, arm) for seed in spec.sampling.seeds for arm in spec.arms]
    if len(launches) != len(sessions) or len(rows) != len(sessions) * len(spec.tasks):
        raise ValueError("incomplete gate execution")
    signatures: dict[str, str] = {}
    for position, (seed, arm) in enumerate(sessions):
        cell = folder / cell_name(spec, 0, 0, seed, arm)
        receipt = record(launches[position])
        expected = launch(spec, arm, cell, integer(receipt["port"]))
        if canonical(receipt) != canonical(expected):
            raise ValueError("gate launch identity mismatch")
        start = position * len(spec.tasks)
        measured = rows[start : start + len(spec.tasks)]
        for index, (task, row) in enumerate(zip(spec.tasks, measured, strict=True), spec.warmups):
            verify_response(spec, arm, seed, task, cell, position, index, row, signatures)
        if read(cell / "measurements.json") != {"rows_sha256": identity(measured)}:
            raise ValueError("gate rows differ from saved session measurements")
