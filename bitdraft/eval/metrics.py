import json
import re
from collections.abc import Sequence
from typing import cast

from bitdraft.eval.stats import paired, validate_measurement
from bitdraft.io import Record, integer, number, record, sequence, sha256_bytes, string
from bitdraft.runtime.server import DEFAULT_SPECULATION


def compact_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_sha256(value: object) -> str:
    return sha256_bytes(compact_json(value))


def length_band(tokens: int) -> int:
    if tokens < 512:
        return 0
    if tokens < 2048:
        return 1
    if tokens < 8192:
        return 2
    if tokens <= 16384:
        return 3
    raise ValueError("prompt exceeds admitted bank length")


def reported_band(tokens: int) -> int:
    return 4 if tokens > 16384 else length_band(tokens)


def selection_order(row: Record) -> str:
    return json_sha256({"seed": 8101, "id": row["id"]})


def task_scenario(task: Record, sampled: bool = False) -> str:
    if sampled:
        return "sampled"
    if task.get("thinking") is True:
        return "thinking-on"
    if "scenario" in task:
        return string(task["scenario"])
    return {
        "code": "coding-requests",
        "conversation": "chat-writing",
        "writing": "chat-writing",
        "reasoning": "reasoning",
        "documents": "long-documents",
        "structured": "structured-tools",
    }.get(string(task["category"]), "unclassified")


def signature(response: Record) -> Record:
    return {
        key: response[key]
        for key in ("tokens", "content", "stop_type", "stopping_word", "truncated")
    }


def valid_sample(response: Record, cap: int) -> bool:
    tokens = sequence(response["tokens"])
    return (
        bool(tokens)
        and len(tokens) <= cap
        and all(type(token) is int and integer(token) >= 0 for token in tokens)
        and response.get("truncated") is False
        and response.get("stop_type") in {"eos", "limit"}
        and (response["stop_type"] != "limit" or len(tokens) == cap)
    )


def verify_generation(
    response: Record, payload: Record, speculative: bool, speculation: str = DEFAULT_SPECULATION
) -> None:
    settings = record(response["generation_settings"])
    for key in ("seed", "top_k", "n_predict"):
        if integer(settings[key]) != integer(payload[key]):
            raise ValueError("native generation setting differs from request: " + key)
    for key in ("temperature", "top_p", "min_p"):
        if abs(number(settings[key]) - number(payload[key])) > 1e-6:
            raise ValueError("native sampling setting differs from request: " + key)
    if settings.get("ignore_eos") is not False or settings.get("grammar") != "":
        raise ValueError(
            "native stopping/grammar settings differ from the qualified request policy"
        )
    if any(
        number(settings[key]) != expected
        for key, expected in (
            ("repeat_penalty", 1.0),
            ("frequency_penalty", 0.0),
            ("presence_penalty", 0.0),
            ("dynatemp_range", 0.0),
        )
    ):
        raise ValueError("unrequested native penalty or dynamic temperature")
    modes = {mode.strip() for mode in string(settings["speculative.types"]).split(",")} - {"none"}
    if modes != ({speculation} if speculative else set()):
        raise ValueError("actual native speculative mode differs from the selected arm")


def native_counts(response: Record, speculative: bool) -> Record:
    timings = record(response["timings"])
    if ("draft_n" in timings) != ("draft_n_accepted" in timings):
        raise ValueError("incomplete native draft counters")
    proposed = integer(timings.get("draft_n", 0))
    accepted = integer(timings.get("draft_n_accepted", 0))
    if not 0 <= accepted <= proposed or (not speculative and proposed):
        raise ValueError("native draft counters inconsistent")
    return {
        "proposed": proposed,
        "accepted": accepted,
        "acceptance": accepted / proposed if proposed else None,
    }


def verify_completion(
    response: Record, query: Record, speculative: bool, speculation: str
) -> Record:
    verify_generation(response, query, speculative, speculation)
    prompt = sequence(query["prompt"])
    timings = record(response["timings"])
    tokens = len(sequence(response["tokens"]))
    counts = native_counts(response, speculative)
    if (
        not prompt
        or any(integer(token) < 0 for token in prompt)
        or not valid_sample(response, integer(query["n_predict"]))
        or response.get("stop") is not True
        or not isinstance(response.get("content"), str)
        or response.get("stopping_word") != ""
        or integer(response.get("tokens_evaluated")) != len(prompt)
        or integer(response.get("tokens_predicted")) != tokens
        or integer(timings.get("predicted_n")) != tokens
        or integer(counts["accepted"]) > tokens
        or number(timings.get("predicted_ms")) < 0
        or number(timings.get("prompt_ms")) < 0
        or (
            not query["cache_prompt"]
            and (
                integer(timings.get("cache_n")) != 0
                or integer(timings.get("prompt_n")) != len(prompt)
            )
        )
    ):
        raise ValueError("invalid native response, token counts, timings or stopping")
    return counts


def rounds(requests: int, tokens: int, proposed: int, accepted: int) -> Record:
    derived = tokens - accepted - requests
    if not proposed or derived <= 0:
        return {
            "derived_rounds": None,
            "proposed_per_round": None,
            "accepted_per_round": None,
            "emitted_per_round": None,
        }
    return {
        "derived_rounds": derived,
        "proposed_per_round": proposed / derived,
        "accepted_per_round": accepted / derived,
        "emitted_per_round": (accepted + derived) / derived,
    }


def server_seconds(responses: list[Record]) -> Record:
    timings = [record(response["timings"]) for response in responses]
    if any("prompt_ms" not in value or "predicted_ms" not in value for value in timings):
        return {}
    return {
        "server_prompt_seconds": sum(number(value["prompt_ms"]) for value in timings) / 1000,
        "server_prediction_seconds": sum(number(value["predicted_ms"]) for value in timings) / 1000,
    }


def server_totals(rows: list[Record]) -> Record:
    complete = all("server_prompt_seconds" in row for row in rows)
    return {
        name: sum(number(row[name]) for row in rows) if complete else None
        for name in ("server_prompt_seconds", "server_prediction_seconds")
    }


def totals(rows: list[Record]) -> Record:
    if not rows:
        raise ValueError("empty comparison")
    for row in rows:
        validate_measurement(row)
    seconds = sum(number(row["wall_seconds"]) for row in rows)
    tokens = sum(integer(row["tokens"]) for row in rows)
    proposed = sum(integer(record(row["native"])["proposed"]) for row in rows)
    accepted = sum(integer(record(row["native"])["accepted"]) for row in rows)
    verified = (
        sum(integer(row["verification_rounds"]) for row in rows)
        if all("verification_rounds" in row for row in rows)
        else None
    )
    return {
        "requests": len(rows),
        "tokens": tokens,
        "wall_seconds": seconds,
        "tokens_per_second": tokens / seconds,
        "proposed": proposed,
        "accepted": accepted,
        "acceptance": accepted / proposed if proposed else None,
        "correct": all(row["correct"] is True for row in rows),
        "cap_hits": sum(row.get("stop_type") == "limit" for row in rows),
        "eos_stops": sum(row.get("stop_type") == "eos" for row in rows),
        **rounds(len(rows), tokens, proposed, accepted),
        "verification_rounds": verified,
        "accepted_per_verification_round": accepted / verified if verified else None,
        **server_totals(rows),
    }


def relative_speed(
    summaries: Record, metric: str = "tokens_per_second", paired_control: str | None = None
) -> Record:
    references = {
        name: number(record(summaries[name])[metric])
        for name in ("target", "baseline", "stock", paired_control)
        if name is not None and name in summaries
    }
    return {
        arm: {
            **record(value),
            **{
                "speed_vs_" + name: number(record(value)[metric]) / speed
                for name, speed in references.items()
            },
        }
        for arm, value in summaries.items()
    }


def unit_totals(rows: list[Record]) -> Record:
    summary = totals(rows)
    if all("completed" in row for row in rows):
        summary["tasks"] = summary.pop("requests")
        summary["assigned_tasks_per_second"] = len(rows) / number(summary["wall_seconds"])
        summary["seconds_per_assigned_task"] = number(summary["wall_seconds"]) / len(rows)
        summary["raw_wall_seconds"] = sum(
            number(row.get("raw_wall_seconds", row["wall_seconds"])) for row in rows
        )
        for field in (
            "derived_rounds",
            "verification_rounds",
            "accepted_per_verification_round",
            "accepted_per_round",
            "emitted_per_round",
            "proposed_per_round",
            "cap_hits",
            "eos_stops",
        ):
            summary.pop(field)
    return summary


def draft_statistics(log: str) -> list[Record]:
    pattern = (
        r"#calls\(b,g,a\) =\s*\d+\s+\d+\s+(\d+),.*?#acc tokens =\s*(\d+)"
        r"(?:, #mean acc len =\s*[\d.]+, #acc rate/pos = \(([^)]*)\))?"
        r"(?:, dur\(b,g,a\) = [\d.]+, ([\d.]+), [\d.]+ ms)?"
    )
    rows: list[Record] = []
    for match in re.finditer(pattern, log):
        calls, accepted, shares, drafting = cast(
            tuple[str, str, str | None, str | None], match.groups()
        )
        round_count = int(calls)
        rates = [float(value) for value in shares.split(",")] if shares else []
        rows.append(
            {
                "rounds": round_count,
                "accepted": int(accepted),
                "reached": [round(rate * round_count) for rate in rates],
                "draft_ms": float(drafting) if drafting else None,
            }
        )
    return rows


def reconcile(log: str, responses: list[Record], warmups: int) -> list[int]:
    pattern = r"#calls\(b,g,a\) =\s*(\d+)\s+(\d+)\s+(\d+), #gen drafts =\s*(\d+), #acc drafts =\s*(\d+), #gen tokens =\s*(\d+), #acc tokens =\s*(\d+)"
    matches = list(re.finditer(pattern, log))
    if len(matches) != len(responses):
        raise ValueError("native final log does not reconcile with request count")
    last_proposed, last_accepted, last_rounds = 0, 0, 0
    measured: list[int] = []
    for index, (match, response) in enumerate(zip(matches, responses, strict=True), 1):
        if int(match[1]) != index:
            raise ValueError("native request boundary is ambiguous")
        proposed, accepted = int(match[6]), int(match[7])
        timings = native_counts(response, True)
        if (proposed - last_proposed, accepted - last_accepted) != (
            timings["proposed"],
            timings["accepted"],
        ):
            raise ValueError("native response and independent final log disagree")
        count = int(match[3]) - last_rounds
        if (
            count < 0
            or count > proposed - last_proposed
            or bool(count) != (proposed > last_proposed)
        ):
            raise ValueError("native verification rounds disagree with proposals")
        if index > warmups:
            measured.append(count)
        last_proposed, last_accepted, last_rounds = proposed, accepted, int(match[3])
    if not any(measured):
        raise ValueError("fallback-only speculative session after warmup")
    return measured


def by_scenario(
    rows: list[Record],
    tasks: Sequence[Record] = (),
    sampled: bool = False,
    arm_bytes: dict[str, int] | None = None,
    resident_gpu_mib: Record | None = None,
    paired_control: str | None = None,
) -> Record:
    task_map = {string(task["id"]): task for task in tasks}
    names = sorted({string(row["arm"]) for row in rows})
    normalized = [
        {
            **row,
            "scenario": task_scenario(task_map[string(row["task"])], sampled)
            if string(row["task"]) in task_map
            else string(row.get("scenario", "unclassified")),
        }
        for row in rows
    ]
    sizes = arm_bytes or {}
    output: Record = {}
    for scenario in sorted({string(row["scenario"]) for row in normalized}):
        selected = [row for row in normalized if row["scenario"] == scenario]
        assigned = scenario == "agentic-coding" and all("completed" in row for row in selected)
        comparisons: Record = {}
        for name in names:
            for control in dict.fromkeys(
                ("target", "baseline", "stock", "prior-leader", paired_control)
            ):
                if control is None or name == control or control not in names:
                    continue
                comparisons[name + "/" + control] = paired(
                    [{**row, "tokens": 1} for row in selected] if assigned else selected,
                    name,
                    control,
                )
        output[scenario] = {
            "summary": relative_speed(
                {
                    name: {
                        **unit_totals([row for row in selected if row["arm"] == name]),
                        "drafter_bytes": sizes.get(name, 0),
                        "resident_gpu_mib": (resident_gpu_mib or {}).get(name),
                        **(
                            {
                                "completed_tasks": sum(
                                    row["completed"] is True
                                    for row in selected
                                    if row["arm"] == name
                                )
                            }
                            if all("completed" in row for row in selected)
                            else {}
                        ),
                    }
                    for name in names
                },
                "assigned_tasks_per_second" if assigned else "tokens_per_second",
                paired_control,
            ),
            "comparisons": comparisons,
            "speed_measure": "assigned tasks per second, including failed tasks and tools"
            if assigned
            else "emitted tokens per second",
            "by_outcome": {
                outcome: {
                    name: unit_totals(members)
                    for name in names
                    if (
                        members := [
                            row
                            for row in selected
                            if row["arm"] == name and row.get("completed") is completed
                        ]
                    )
                }
                for outcome, completed in (("completed", True), ("failed", False))
            }
            if any("completed" in row for row in selected)
            else {},
            "timing_scope": "sampled throughput: same requests and seeds, potentially unequal token paths; not a quality or latency equivalence claim"
            if sampled
            else "matched greedy output paths",
        }
    return output
