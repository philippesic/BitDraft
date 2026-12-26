from pathlib import Path

from benchmarks.comparison import Arm, Comparison
from benchmarks.coverage import reported_band, selection_order
from benchmarks.metrics import (
    native_counts,
    server_seconds,
    signature,
    valid_sample,
    verify_generation,
)
from benchmarks.runtime_policy import LIVE_TIERS, payload
from benchmarks.serving import server_arguments
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, number, record, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import canonical, identity, read, reference


def execution_blocks(
    spec: Comparison,
) -> list[tuple[int, int, tuple[Record, ...], tuple[Arm, ...], int]]:
    count = spec.block_count()
    grouped = count > 1
    ordered = tuple(sorted(spec.tasks, key=selection_order)) if grouped else spec.tasks
    blocks: list[tuple[int, int, tuple[Record, ...], tuple[Arm, ...], int]] = []
    for rep in range(spec.repeats):
        for group in range(count):
            shift = (rep + group) % len(spec.arms)
            arms = spec.arms[shift:] + spec.arms[:shift]
            blocks.extend(
                (rep, group, ordered[group::count], arms, seed) for seed in spec.sampling.seeds
            )
    return blocks


def save_inputs(specification: Path, spec: Comparison, store: Store) -> Record:
    saved = store.root / "specification.json"
    store.atomic(saved, specification.read_bytes())
    store.atomic(store.root / "workload.json", spec.workload.path.read_bytes())
    digest = Artifact.capture(saved).sha256
    if (
        Comparison.load(specification) != spec
        or Artifact.capture(specification).sha256 != digest
        or Artifact.capture(store.root / "workload.json").sha256 != spec.workload.sha256
    ):
        raise ValueError("comparison inputs changed before launch")
    return {
        "specification_sha256": digest,
        "workload_sha256": spec.workload.sha256,
        "gpu_sha256": Artifact.capture(store.root / "gpu.txt").sha256,
    }


def cell_name(spec: Comparison, rep: int, group: int, seed: int, arm: Arm) -> str:
    sampled = f"{seed}-" if spec.sampling.temperature else ""
    return f"{rep}-{group}-{sampled}{arm.name}"


def command_identity(spec: Comparison, arm: Arm, port: int) -> Record:
    shortlist = spec.shortlist_of(arm.name)
    return {
        "argv": server_arguments(spec, arm, port),
        "binary": reference(spec.binary),
        "target": reference(spec.target),
        "drafter": reference(arm.drafter) if arm.drafter else None,
        "decode_consistent": "32",
        **({"shortlist": reference(shortlist)} if shortlist else {}),
    }


def launch(spec: Comparison, arm: Arm, folder: Path, port: int) -> Record:
    command = read(folder / "command.json")
    if not 0 < port < 65536 or canonical(command) != canonical(command_identity(spec, arm, port)):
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


def verify_source(spec: Comparison, folder: Path, result: Record) -> None:
    if (
        result.get("specification_sha256") != Artifact.capture(folder / "specification.json").sha256
        or result.get("workload_sha256") != spec.workload.sha256
        or Artifact.capture(folder / "workload.json").sha256 != spec.workload.sha256
        or result.get("gpu_sha256") != Artifact.capture(folder / "gpu.txt").sha256
        or result.get("protocol") != spec.reference_protocol()
    ):
        raise ValueError("measurement source identity mismatch")
    live = spec.tier in LIVE_TIERS or (spec.tier == "pilot" and result.get("workflow") is True)
    launches = sequence(result.get("launches", []))
    rows = sequence(result["rows"])
    position = offset = 0
    for rep, group, tasks, arms, seed in execution_blocks(spec):
        for arm in arms:
            if position >= len(launches) or offset + len(tasks) > len(rows):
                raise ValueError("incomplete source measurements")
            cell = folder / (
                f"{rep}-{arm.name}" if live else cell_name(spec, rep, group, seed, arm)
            )
            receipt = record(launches[position])
            if canonical(receipt) != canonical(
                launch(spec, arm, cell, integer(receipt.get("port")))
            ):
                raise ValueError("measurement launch identity mismatch")
            for index, task in enumerate(tasks, spec.warmups):
                row = record(rows[offset])
                if (
                    row.get("arm") != arm.name
                    or row.get("task") != task["id"]
                    or row.get("group") != task["group"]
                    or row.get("category") != task["category"]
                    or integer(row.get("rep")) != rep
                    or integer(row.get("launch")) != position
                    or (
                        not live
                        and (
                            integer(row.get("order_group")) != group
                            or integer(row.get("seed")) != seed
                            or integer(row.get("request_index")) != index
                        )
                    )
                ):
                    raise ValueError("measurement task or launch identity mismatch")
                offset += 1
            position += 1
    if position != len(launches) or offset != len(rows):
        raise ValueError("unexpected source measurements")
    progress = folder / "progress.json"
    if not progress.is_file() or Artifact.capture(progress).sha256 != identity({"rows": rows}):
        raise ValueError("source rows differ from recorded progress")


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
