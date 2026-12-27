import json
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pyarrow.parquet

from bitdraft.config import native_environment
from bitdraft.eval.compare import (
    Arm,
    Comparison,
    FilePin,
    cell_name,
    code_digest,
    launch_receipt,
    measurement_receipt,
)
from bitdraft.eval.metrics import (
    compact_json,
    json_sha256,
    reconcile,
    reported_band,
    server_seconds,
    signature,
    task_scenario,
    verify_completion,
)
from bitdraft.eval.stats import paired
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    file_ref,
    integer,
    number,
    parse_json,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
)
from bitdraft.runtime.server import completion_payload

DEFINITION = "92eb558ca38acb51e5f6b4b3edc6fa2296324f910ae05fae060237b50d2dc3c8"
STOCK = "83586a63eab58b4ef9dd1d72de667738fcedb289e97d98d01d8df66f23df610f"
WORKLOADS: dict[str, str] = {
    "general-0": "afee0c07a0a0815c3e09ec9ddf79ea7013070d96e2e7b2193b638c1c851f7843",
    "general-1": "b1746e3f79b6be2c4143d87da17012f6b4257f8b776fc1036ea34d59275ccf17",
    "agentic-replay": "96304b4ead89844ab4fa60a1d3a2ee971b09322e37690e0c4c86852b9d593503",
    "held-out-convention": "1599f39f223b0132efd947e9d80629f6c3e1617be07adf66cbb37d8306b42a57",
    "long-input": "6395641e4d903e0ce153fd4bf6cbc619ccaa22e270dfb7bb0558d44bd0887bac",
    "sampled": "d627fdb67c36e5992f4cadc6c2a2e2bd67ebb23a96a4a433c29adbac5f9c93b6",
    "thinking-on": "ddd3fff72a90508e590a39bbc93d65cdc6121c5c9ed3786cfb9c5720a4213218",
    "tool-calls": "2725c249e8b05d3bd220b274052531056f10f3bf53879a937f3a9fbf602ec1fa",
}
PRIMARY = "general"
PREPARE_FIELDS = frozenset(
    {
        "schema",
        "definition",
        "qualitative",
        "throughput",
        "agentic",
        "agentic_tools",
        "tools",
        "seed",
        "counts",
        "tokenizer",
        "target",
    }
)
VERDICT_FIELDS = frozenset(
    {"schema", "definition", "manifest", "results", "candidate", "comparators", "drift"}
)
THINKING_CATEGORIES = frozenset({"math", "reasoning", "coding", "stem"})
AGENT_CHARACTERS = (8000, 120000)
AGENT_TOKENS = (6144, 24576)
SEEDS = {"sampled": frozenset({9201, 9202, 9203})}
GREEDY = frozenset({8101})


@dataclass(frozen=True)
class Rule:
    primary_floor: float
    primary_strict: bool
    guardrail_floor: float
    below_parity_limit: int | None


RULES = {
    "stock": Rule(1.00, True, 0.97, 2),
    "control": Rule(0.97, False, 0.95, None),
}


def default_definition_path() -> Path:
    return Path(__file__).resolve().with_name("release-gate-v1.json")


def balanced_general(tasks: list[Record]) -> list[Record]:
    return tasks[::2] + tasks[1::2]


def require_roster(manifest: Record, definition: Record) -> None:
    hashes = {
        name: string(record(ref)["sha256"]) for name, ref in record(manifest["workloads"]).items()
    }
    if (
        definition["sha256"] != DEFINITION
        or manifest.get("schema") != "release-gate-prepared-v2"
        or hashes != WORKLOADS
    ):
        raise ValueError("expected frozen balanced gate roster and definition")


def _parquet_rows(path: Path, columns: list[str] | None = None) -> Iterator[Record]:
    source = pyarrow.parquet.ParquetFile(str(path))
    for batch in source.iter_batches(256, columns=columns):
        for value in batch.to_pylist():
            yield record(value)


def _json_rows(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield record(parse_json(line))


class _Tokenizer:
    def __init__(self, binary: Path, target: Path, log: Path) -> None:
        self.log = log.open("w", encoding="utf-8")
        self.process: subprocess.Popen[str] = subprocess.Popen(
            [str(binary), str(target)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            env=native_environment(binary.parent, device="cpu"),
        )
        if self.process.stdout is None:
            self.close()
            raise ValueError("native vocabulary helper has no response pipe")
        ready = record(parse_json(self.process.stdout.readline()))
        if ready.get("ready") is not True or ready.get("native_chat_template") is not True:
            self.close()
            raise ValueError(
                "rebuild the tokenizer helper with the authoritative native chat renderer"
            )

    def render_tokens(self, messages: list[Record], tools: list[Record]) -> tuple[int, ...]:
        if self.process.stdin is None or self.process.stdout is None:
            raise ValueError("tokenizer pipes unavailable")
        encoded = compact_json({"messages": messages, "tools": tools})
        if len(encoded) > 2 * 1024 * 1024:
            raise ValueError("prompt exceeds bounded native request protocol")
        self.process.stdin.write(encoded.decode("utf-8") + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise ValueError("native prompt helper exited; inspect tokenizer.log")
        reply = record(parse_json(line))
        if "error" in reply:
            raise ValueError(string(reply["error"]))
        tokens = tuple(integer(v) for v in sequence(reply["tokens"]))
        if len(tokens) != integer(reply["n_tokens"]):
            raise ValueError("native tokenizer count disagreement")
        return tokens

    def close(self) -> None:
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=15)
        if self.process.stdout is not None:
            self.process.stdout.close()
        self.log.close()


def openhands_call(value: object) -> Record:
    call = record(value)
    function = record(call["function"])
    return {
        "id": string(call.get("id", "call")),
        "type": "function",
        "function": {
            "name": string(function["name"]),
            "arguments": function.get("arguments", "{}"),
        },
    }


def convert_react(messages: list[Record], tools: list[Record]) -> list[Record]:
    if not tools:
        return messages
    functions = [record(t["function"]) if "function" in t else t for t in tools]
    listing = json.dumps(functions, ensure_ascii=False, indent=1)
    names = ", ".join(string(fn["name"]) for fn in functions)
    instruction = (
        "Answer the user's request. You have access to these tools:\n\n"
        + listing
        + "\n\nUse this format:\nThought: your reasoning\nAction: one of ["
        + names
        + "]\nAction Input: the JSON arguments\nObservation: the tool result\n"
        "(repeat Thought/Action/Action Input/Observation as needed)\n"
        "Thought: I know the final answer\nFinal Answer: the answer"
    )
    rendered: list[Record] = []
    system_seen = False
    for message in messages:
        role = string(message["role"])
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        if role == "system":
            rendered.append(
                {"role": "system", "content": (text + "\n\n" if text else "") + instruction}
            )
            system_seen = True
        elif role == "assistant" and message.get("tool_calls"):
            call_lines: list[str] = []
            for raw_call in sequence(message["tool_calls"]):
                call = record(raw_call)
                fn = record(call["function"]) if "function" in call else call
                raw_args = fn.get("arguments", {})
                args: object = raw_args
                if isinstance(raw_args, str):
                    try:
                        args = parse_json(raw_args)
                    except ValueError:
                        args = raw_args
                call_lines.append(
                    "Action: "
                    + string(fn["name"])
                    + "\nAction Input: "
                    + json.dumps(args, ensure_ascii=False)
                )
            body = (text + "\n" if text else "") + "\n".join(call_lines)
            rendered.append({"role": "assistant", "content": body})
        elif role == "tool":
            wrapped = "Observation: " + text
            if rendered and rendered[-1]["role"] == "user":
                rendered[-1] = {
                    "role": "user",
                    "content": string(rendered[-1]["content"]) + "\n\n" + wrapped,
                }
            else:
                rendered.append({"role": "user", "content": wrapped})
        else:
            rendered.append({"role": role, "content": text})
    if not system_seen:
        rendered.insert(0, {"role": "system", "content": instruction})
    return rendered


def _order(value: object, seed: int) -> str:
    return json_sha256({"value": value, "seed": seed})


def _by_order(field_name: str, seed: int) -> Callable[[Record], str]:
    def key(row: Record) -> str:
        return _order(row[field_name], seed)

    return key


def _by_name(seed: int) -> Callable[[str], str]:
    def key(name: str) -> str:
        return _order(name, seed)

    return key


def _gate_task(
    key: str,
    group: str,
    category: str,
    scenario: str,
    messages: list[Record],
    cap: int,
    source: str,
    tools: list[Record] | None = None,
    thinking: bool = False,
) -> Record:
    result: Record = {
        "id": "gate-" + json_sha256({"key": key, "scenario": scenario})[:24],
        "group": group,
        "role": "confirmation",
        "category": category,
        "scenario": scenario,
        "messages": messages,
        "output_cap": cap,
        "thinking": thinking,
        "ancestry": {
            "source": source,
            "source_key": key,
            "prior_use": "public-benchmark",
            "role_origin": "release-gate-v1",
        },
    }
    if tools:
        result["tools"] = tools
    return result


def _object_types(value: object) -> object:
    if isinstance(value, dict):
        mapped = {string(k): _object_types(v) for k, v in cast(dict[object, object], value).items()}
        if mapped.get("type") == "dict":
            mapped["type"] = "object"
        if mapped.get("type") == "float":
            mapped["type"] = "number"
        if mapped.get("type") == "tuple":
            mapped["type"] = "array"
        return mapped
    if isinstance(value, list):
        return [_object_types(v) for v in cast(list[object], value)]
    return value


def _checked(value: object, root: Path) -> FilePin:
    ref = FilePin.parse(value, root)
    ref.verify()
    return ref


def prepare_gate(spec_path: Path, output_dir: Path) -> Record:
    raw = read_json(spec_path)
    if set(raw) != PREPARE_FIELDS or raw["schema"] != "release-gate-prepare-v2":
        raise ValueError("unsupported release gate preparation specification")
    if output_dir.exists():
        raise ValueError("release gate output must be new")
    root = spec_path.resolve().parent
    definition = _checked(raw["definition"], root)
    seed = integer(raw["seed"])
    counts = record(raw["counts"])
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_bytes(output_dir / "specification.json", spec_path.read_bytes())
    texts: list[str] = []
    workloads: dict[str, list[Record]] = {}

    qualitative_ref = _checked(raw["qualitative"], root)
    qualitative = list(_parquet_rows(qualitative_ref.path))
    if len(qualitative) != 880:
        raise ValueError("SPEED-Bench qualitative split must hold 880 prompts")
    if any("FULL BENCHMARK DATA SHOULD BE FETCHED" in json.dumps(r["turns"]) for r in qualitative):
        raise ValueError("qualitative prompts still masked; run the upstream preparation")
    per_category: dict[str, list[Record]] = {}
    for row in qualitative:
        texts.extend(string(v) for v in sequence(row["turns"]))
        per_category.setdefault(string(row["category"]), []).append(row)
    general: list[Record] = []
    thinking: list[Record] = []
    sampled: list[Record] = []
    sampled_count = integer(counts["sampled_per_category"])
    for category, rows in sorted(per_category.items()):
        for row in rows:
            key = "speed:" + string(row["question_id"])
            messages: list[Record] = [
                {"role": "user", "content": string(sequence(row["turns"])[0])}
            ]
            general.append(
                _gate_task(key, key, category, "general", messages, 1024, "speed-bench-qualitative")
            )
            if category in THINKING_CATEGORIES:
                thinking.append(
                    _gate_task(
                        key,
                        key,
                        category,
                        "thinking-on",
                        messages,
                        2048,
                        "speed-bench-qualitative",
                        thinking=True,
                    )
                )
        for row in sorted(rows, key=_by_order("question_id", seed))[:sampled_count]:
            key = "speed:" + string(row["question_id"])
            messages = [{"role": "user", "content": string(sequence(row["turns"])[0])}]
            sampled.append(
                _gate_task(key, key, category, "sampled", messages, 1024, "speed-bench-qualitative")
            )
    workloads["general"] = balanced_general(general)
    workloads["thinking-on"] = thinking
    workloads["sampled"] = sampled

    long_rows: list[Record] = []
    per_class = integer(counts["long_per_entropy_class"])
    for value in sequence(raw["throughput"]):
        ref = _checked(value, root)
        classes: dict[str, list[Record]] = {}
        for row in _parquet_rows(ref.path):
            classes.setdefault(string(row["category"]), []).append(row)
        for entropy, members in sorted(classes.items()):
            for row in sorted(members, key=_by_order("question_id", seed))[:per_class]:
                key = "speed-throughput:" + ref.path.parent.name + ":" + string(row["question_id"])
                turns = [string(v) for v in sequence(row["turns"])]
                if any("FULL BENCHMARK DATA SHOULD BE FETCHED" in t for t in turns):
                    raise ValueError("throughput prompt still masked; run the upstream preparation")
                texts.append(turns[0])
                long_rows.append(
                    _gate_task(
                        key,
                        key,
                        entropy,
                        "long-input",
                        [{"role": "user", "content": turns[0]}],
                        512,
                        "speed-bench-throughput",
                    )
                )
    workloads["long-input"] = long_rows

    agentic_ref = _checked(raw["agentic"], root)
    tools_ref = _checked(raw["agentic_tools"], root)
    agent_tools = [
        record(v) for v in sequence(parse_json(tools_ref.path.read_text(encoding="utf-8")))
    ]
    repositories: dict[str, list[str]] = {}
    for row in _parquet_rows(agentic_ref.path, ["repo", "instance_id"]):
        repositories.setdefault(string(row["repo"]).lower(), []).append(string(row["instance_id"]))
    reserved = sorted(repositories, key=_by_name(seed))[: integer(counts["agentic_repositories"])]
    chosen_instances = {min(repositories[name], key=_by_name(seed)) for name in reserved}
    trajectories: dict[str, Record] = {}
    for row in _parquet_rows(agentic_ref.path, ["repo", "instance_id", "trajectory"]):
        if string(row["instance_id"]) in chosen_instances:
            trajectories[string(row["repo"]).lower()] = row
    binary = _checked(raw["tokenizer"], root)
    target = _checked(raw["target"], root)
    agentic: list[Record] = []
    tokenizer = _Tokenizer(binary.path, target.path, output_dir / "tokenizer.log")
    try:
        for repository in reserved:
            trajectory = trajectories[repository]
            history: list[Record] = []
            cuts: list[int] = []
            size = 0
            for value in sequence(trajectory["trajectory"]):
                step = record(value)
                role = string(step["role"])
                content = step.get("content")
                text = content if isinstance(content, str) else ""
                if role == "assistant":
                    if AGENT_CHARACTERS[0] <= size <= AGENT_CHARACTERS[1]:
                        cuts.append(len(history))
                    message: Record = {"role": "assistant", "content": text}
                    if step.get("tool_calls"):
                        message["tool_calls"] = [
                            openhands_call(v) for v in sequence(step["tool_calls"])
                        ]
                    history.append(message)
                elif role == "tool":
                    history.append(
                        {
                            "role": "tool",
                            "content": text,
                            "tool_call_id": str(step.get("tool_call_id", "")),
                        }
                    )
                elif role in {"system", "user"}:
                    history.append({"role": role, "content": text})
                size += len(text)
            instance = string(trajectory["instance_id"])
            cut = next(
                (
                    point
                    for _, point in sorted(
                        (_order([instance, point], seed), point) for point in cuts
                    )
                    if AGENT_TOKENS[0]
                    <= len(tokenizer.render_tokens(history[:point], agent_tools))
                    <= AGENT_TOKENS[1]
                ),
                None,
            )
            if cut is None:
                raise ValueError("reserved repository has no history in the declared token range")
            agentic.append(
                _gate_task(
                    "swe-rebench:" + instance,
                    "repository:" + repository,
                    "agentic",
                    "agentic-replay",
                    history[:cut],
                    1024,
                    "swe-rebench-openhands",
                    agent_tools,
                )
            )
    finally:
        tokenizer.close()
    workloads["agentic-replay"] = agentic

    tool_rows: list[Record] = []
    held_out: list[Record] = []
    per_file = integer(counts["tool_calls_per_file"])
    for value in sequence(raw["tools"]):
        ref = _checked(value, root)
        rows = list(_json_rows(ref.path))
        for item in rows:
            for turn in sequence(item["question"]):
                for part in sequence(turn):
                    texts.append(string(record(part)["content"]))
        for entry in sorted(rows, key=_by_order("id", seed))[:per_file]:
            req: list[Record] = [record(m) for m in sequence(sequence(entry["question"])[0])]
            functions = [record(_object_types(f)) for f in sequence(entry["function"])]
            offered: list[Record] = [{"type": "function", "function": f} for f in functions]
            key = "bfcl:" + string(entry["id"])
            category = ref.path.stem.removeprefix("BFCL_v3_")
            tool_rows.append(
                _gate_task(key, key, category, "tool-calls", req, 512, "bfcl", offered)
            )
            converted = convert_react(req, offered)
            held_out.append(
                _gate_task(key, key, category, "held-out-convention", converted, 512, "bfcl")
            )
    workloads["tool-calls"] = tool_rows
    workloads["held-out-convention"] = held_out

    files: dict[str, Record] = {}
    sizes: dict[str, int] = {}
    workload_dir = output_dir / "workloads"
    workload_dir.mkdir(parents=True, exist_ok=False)
    for name, tasks in workloads.items():
        if not tasks or len(tasks) > 600:
            for part in range(0, len(tasks), 440):
                chunk = tasks[part : part + 440]
                path = workload_dir / f"{name}-{part // 440}.json"
                atomic_write_bytes(path, compact_json({"schema": 1, "tasks": chunk}))
                files[f"{name}-{part // 440}"] = file_ref(path)
        else:
            path = workload_dir / f"{name}.json"
            atomic_write_bytes(path, compact_json({"schema": 1, "tasks": tasks}))
            files[name] = file_ref(path)
        sizes[name] = len(tasks)
    gate_texts = output_dir / "gate-texts.jsonl"
    with gate_texts.open("wb") as sink:
        for text in texts:
            if text.strip():
                sink.write(compact_json({"text": text}) + b"\n")
    exclusions = {
        "schema": 1,
        "identities": sorted(
            {"repository:" + name for name in reserved}
            | {
                string(record(t["ancestry"])["source_key"])
                for tasks in workloads.values()
                for t in tasks
            }
        ),
    }
    atomic_write_bytes(output_dir / "gate-exclusions.json", compact_json(exclusions))
    result: Record = {
        "schema": "release-gate-prepared-v2",
        "definition": file_ref(definition.path),
        "workloads": files,
        "sizes": sizes,
        "categories": {
            name: dict(Counter(string(t["category"]) for t in tasks))
            for name, tasks in workloads.items()
        },
        "reserved_repositories": reserved,
        "gate_texts": file_ref(gate_texts),
        "exclusions": file_ref(output_dir / "gate-exclusions.json"),
        "limitations": [
            "multi-turn SPEED-Bench prompts use their first turn only",
            "agentic replay histories come from Qwen3-Coder-480B trajectories, cut before one assistant turn at 6K-24K rendered tokens",
            "agentic histories are decontaminated by repository split only; their shared OpenHands boilerplate would match every trajectory",
        ],
        "code_sha256": code_digest(),
    }
    require_roster(result, file_ref(definition.path))
    atomic_write_bytes(output_dir / "result.json", compact_json(result))
    return result


def verify_response(
    spec: Comparison,
    arm: Arm,
    seed: int,
    task: Record,
    folder: Path,
    position: int,
    index: int,
    row: Record | None,
    signatures: dict[str, str],
) -> Record:
    query = read_json(folder / f"{index}-request.json")
    response = read_json(folder / f"{index}-response.json")
    prompt = [integer(tok) for tok in sequence(query["prompt"])]
    cap = integer(task["output_cap"])
    sampling = spec.sampling
    expected = completion_payload(
        prompt, cap, seed, sampling.temperature, sampling.top_p, sampling.top_k, sampling.min_p
    )
    ancestry = record(task.get("ancestry", {}))
    if (
        compact_json(query) != compact_json(expected)
        or not prompt
        or any(token < 0 for token in prompt)
        or len(prompt) + cap > spec.context
        or (
            "token_sha256" in ancestry
            and ancestry["token_sha256"] != json_sha256({"tokens": prompt})
        )
    ):
        raise ValueError("gate request differs from frozen protocol")
    speculative = arm.drafter is not None
    metrics = verify_completion(response, query, speculative, spec.speculation_of(arm.name))
    tokens = len(sequence(response["tokens"]))
    key = string(task["id"])
    matched = json_sha256([prompt, None if sampling.temperature else signature(response)])
    if signatures.setdefault(key, matched) != matched:
        raise ValueError("gate prompt or greedy output differs from target")
    if row is None:
        return response
    fields: Record = {
        **measurement_receipt(position, index, query, response),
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
    if compact_json({k: row.get(k) for k in fields}) != compact_json(fields):
        raise ValueError("gate measurement differs from native session")
    return response


def verify_panel(
    spec: Comparison,
    folder: Path,
    comparison: FilePin,
    data: Record,
    rows: list[Record],
    signatures: dict[str, str] | None = None,
) -> None:
    if (
        data.get("specification_sha256") != comparison.sha256
        or data.get("workload_sha256") != spec.workload.sha256
        or sha256_file(folder / "workload.json") != spec.workload.sha256
        or data.get("gpu_sha256") != sha256_file(folder / "gpu.txt")
    ):
        raise ValueError("gate measurement input identity mismatch")
    launches = sequence(data["launches"])
    sessions = [(seed, arm) for seed in spec.sampling.seeds for arm in spec.arms]
    if len(launches) != len(sessions) or len(rows) != len(sessions) * len(spec.tasks):
        raise ValueError("incomplete gate execution")
    if signatures is None:
        signatures = {}
    for position, (seed, arm) in enumerate(sessions):
        cell = folder / cell_name(spec, 0, 0, seed, arm)
        receipt = record(launches[position])
        expected = launch_receipt(spec, arm, cell, integer(receipt["port"]))
        if compact_json(receipt) != compact_json(expected):
            raise ValueError("gate launch identity mismatch")
        start = position * len(spec.tasks)
        measured = rows[start : start + len(spec.tasks)]
        responses = [
            verify_response(
                spec,
                arm,
                seed,
                spec.tasks[i % len(spec.tasks)],
                cell,
                position,
                i,
                None,
                signatures,
            )
            for i in range(spec.warmups)
        ]
        for index, (task, row) in enumerate(zip(spec.tasks, measured, strict=True), spec.warmups):
            responses.append(
                verify_response(spec, arm, seed, task, cell, position, index, row, signatures)
            )
        if arm.drafter is not None:
            counts = reconcile(
                (cell / "server.log").read_text(encoding="utf-8", errors="replace"),
                responses,
                spec.warmups,
            )
            for row, count in zip(measured, counts, strict=True):
                if "verification_rounds" in row and integer(row["verification_rounds"]) != count:
                    raise ValueError("gate verification rounds disagree with native session")
        if read_json(cell / "measurements.json") != {"rows_sha256": json_sha256(measured)}:
            raise ValueError("gate rows differ from saved session measurements")


def scenarios(definition: Record) -> tuple[list[str], list[str]]:
    guardrails: list[str] = []
    reported: list[str] = []
    for value in sequence(definition["scenarios"]):
        scenario = record(value)
        name, role = string(scenario["name"]), string(scenario["role"])
        if name == PRIMARY:
            if role != "primary":
                raise ValueError("the general scenario must be the primary outcome")
        elif role == "guardrail":
            guardrails.append(name)
        else:
            reported.append(name)
    return guardrails, reported


def roster(manifest: Record, definition: Record, root: Path) -> dict[str, frozenset[str]]:
    require_roster(manifest, definition)
    if string(record(manifest["definition"])["sha256"]) != string(definition["sha256"]):
        raise ValueError("the workload manifest belongs to a different gate definition")
    expected: dict[str, set[str]] = {}
    for value in record(manifest["workloads"]).values():
        ref = _checked(value, root)
        for task in sequence(read_json(ref.path)["tasks"]):
            item = record(task)
            ids = expected.setdefault(string(item["scenario"]), set())
            task_id = string(item["id"])
            if task_id in ids:
                raise ValueError("duplicate gate task in manifest")
            ids.add(task_id)
    return {name: frozenset(ids) for name, ids in expected.items()}


def coverage(
    rows: list[Record], arms: list[str], expected: dict[str, frozenset[str]]
) -> dict[str, list[str]]:
    seen: dict[tuple[str, str], dict[str, Counter[tuple[int, int]]]] = {}
    for row in rows:
        key = (string(row["scenario"]), string(row["arm"]))
        counts = seen.setdefault(key, {}).setdefault(string(row["task"]), Counter())
        counts[integer(row["seed"]), integer(row["rep"])] += 1
    problems: dict[str, list[str]] = {}
    for scenario, ids in expected.items():
        seeds = Counter((seed, 0) for seed in SEEDS.get(scenario, GREEDY))
        for arm in arms:
            found = seen.get((scenario, arm), {})
            missing = len(ids - set(found))
            extra = len(set(found) - ids)
            wrong = sum(1 for task in ids & set(found) if found[task] != seeds)
            if missing or extra or wrong:
                problems.setdefault(scenario, []).append(
                    f"{arm}: {missing} missing, {extra} unexpected, {wrong} with wrong seeds or repetitions"
                )
    return problems


def drift_margin(summary: Record) -> float | None:
    if summary.get("interval_available") is not True:
        return None
    bounds = record(summary["speed_ratio_95_interval"])
    return max(abs(1 - number(bounds["lower"])), abs(number(bounds["upper"]) - 1))


def lower_bound(summary: Record) -> float | None:
    if summary.get("interval_available") is not True:
        return None
    return number(record(summary["speed_ratio_95_interval"])["lower"])


def judge(
    rows: list[Record],
    candidate: str,
    comparator: str,
    rule: Rule,
    guardrails: list[str],
    reported: list[str],
) -> Record:
    grouped: dict[str, list[Record]] = {}
    for row in rows:
        if string(row["arm"]) in {candidate, comparator}:
            grouped.setdefault(string(row["scenario"]), []).append(row)
    failures: list[str] = []
    invalid = sum(1 for values in grouped.values() for row in values if row["correct"] is not True)
    if invalid:
        failures.append(f"{invalid} outputs are not exact or valid")
    outcomes: dict[str, Record] = {}
    for name in [PRIMARY, *guardrails, *reported]:
        if name not in grouped:
            if name in reported:
                continue
            failures.append("missing scenario " + name)
            continue
        try:
            summary = paired(grouped[name], candidate, comparator)
        except ValueError as error:
            if name not in reported:
                failures.append(f"{name}: {error}")
            continue
        outcomes[name] = summary
        if name in reported:
            continue
        bound = lower_bound(summary)
        if bound is None:
            failures.append("no interval for " + name)
            continue
        if name == PRIMARY:
            passed = (
                bound > rule.primary_floor if rule.primary_strict else bound >= rule.primary_floor
            )
            if not passed:
                failures.append(f"primary lower bound {bound:.4f} misses {rule.primary_floor}")
        elif bound < rule.guardrail_floor:
            failures.append(
                f"guardrail {name} lower bound {bound:.4f} below {rule.guardrail_floor}"
            )
    if rule.below_parity_limit is not None:
        below = [
            name
            for name in guardrails
            if name in outcomes and (lower_bound(outcomes[name]) or 0.0) < 1.0
        ]
        if len(below) > rule.below_parity_limit:
            failures.append(f"{len(below)} guardrails below parity: " + ", ".join(below))
    return {
        "comparator": comparator,
        "passed": not failures,
        "failures": failures,
        "scenarios": outcomes,
        "reported_only": [name for name in reported if name in outcomes],
    }


def validate_rows(spec: Comparison, rows: list[Record]) -> None:
    tasks = {string(task["id"]): task for task in spec.tasks}
    arms = {arm.name for arm in spec.arms}
    proposals: Counter[tuple[str, int]] = Counter()
    for row in rows:
        task = tasks.get(string(row["task"]))
        arm, seed = string(row["arm"]), integer(row["seed"])
        scenario = string(row["scenario"])
        if (
            task is None
            or arm not in arms
            or seed not in spec.sampling.seeds
            or integer(row["order_group"]) != 0
            or any(row[key] != task[key] for key in ("scenario", "group", "category"))
            or scenario != task_scenario(task, sampled=spec.sampling.temperature > 0)
            or set(spec.sampling.seeds) != SEEDS.get(scenario, GREEDY)
            or row["correct"] is not True
            or not 0 < integer(row["tokens"]) <= integer(task["output_cap"])
            or number(row["wall_seconds"]) <= 0
        ):
            raise ValueError("invalid gate output or request outside the comparison protocol")
        native = record(row["native"])
        proposed, accepted = integer(native["proposed"]), integer(native["accepted"])
        if not 0 <= accepted <= proposed or (arm == "target" and proposed):
            raise ValueError("invalid gate draft counters")
        if arm != "target":
            proposals[arm, seed] += proposed
    if any(count == 0 for count in proposals.values()):
        raise ValueError("fallback-only gate session")


@dataclass
class Evidence:
    root: Path
    workloads: set[str]
    runs: set[tuple[str, ...]] = field(default_factory=set)
    arms: dict[str, tuple[str, int, str, str | None]] = field(default_factory=dict)
    signatures: dict[str, dict[str, str]] = field(default_factory=dict)

    def load(
        self, values: object, names: list[str], drift: bool = False
    ) -> tuple[list[Record], list[Record]]:
        if "target" in names or len(set(names)) != len(names):
            raise ValueError("gate roles require distinct speculative arm names")
        rows: list[Record] = []
        sources: list[Record] = []
        orders: set[tuple[str, ...]] = set()
        seen: set[str] = set()
        for value in sequence(values):
            pair = record(value)
            if set(pair) != {"comparison", "result"}:
                raise ValueError("each gate result needs its comparison specification")
            comparison = _checked(pair["comparison"], self.root)
            result = _checked(pair["result"], self.root)
            spec = Comparison.load(comparison.path)
            if (
                spec.tier != "gate"
                or spec.diagnostic
                or spec.repeats != 1
                or spec.context != 32768
                or spec.workload.sha256 not in self.workloads
                or spec.workload.sha256 in seen
                or (drift and any(task["scenario"] != PRIMARY for task in spec.tasks))
                or sha256_file(result.path.with_name("specification.json")) != comparison.sha256
            ):
                raise ValueError("expected fresh, unique gate comparisons on the frozen workloads")
            spec.verify()
            seen.add(spec.workload.sha256)
            data = read_json(result.path)
            required = spec.result_metadata() | {"status": "complete"}
            if compact_json({k: data.get(k) for k in required}) != compact_json(required) or (
                "historical_references" in data and data["historical_references"] != {}
            ):
                raise ValueError("gate result does not match its completed comparison protocol")
            gpu = FilePin.capture(result.path.with_name("gpu.txt"))
            self.runs.add(
                (
                    *spec.runtime_identity(),
                    str(spec.warmups),
                    string(data["code_sha256"]),
                    gpu.sha256,
                )
            )
            if len(self.runs) != 1 or not gpu.size:
                raise ValueError("gate runs must match target, runtime, warmups, code and GPU")
            order = tuple(arm.name for arm in spec.arms if arm.name in names)
            if len(order) != len(names):
                raise ValueError("gate role missing from the measured arms")
            if all(task["scenario"] == PRIMARY for task in spec.tasks):
                if drift and len(spec.arms) != 3:
                    raise ValueError("drift requires exactly two speculative arms")
                orders.add(tuple(arm.name for arm in spec.arms[1:]))
            for arm in spec.arms:
                if arm.drafter is None:
                    continue
                shortlist = spec.shortlist_of(arm.name)
                policy = (
                    arm.drafter.sha256,
                    spec.depth_of(arm.name),
                    spec.speculation_of(arm.name),
                    shortlist.sha256 if shortlist is not None else None,
                )
                if self.arms.setdefault(arm.name, policy) != policy:
                    raise ValueError("gate drafter or serving policy changed between comparisons")
            models = {self.arms[name][0] for name in names}
            if spec.target.sha256 in models or (not drift and len(models) != len(names)):
                raise ValueError("gate roles require distinct target and drafter files")
            panel = [record(row) for row in sequence(data["rows"])]
            validate_rows(spec, panel)
            verify_panel(
                spec,
                result.path.parent,
                comparison,
                data,
                panel,
                self.signatures.setdefault(spec.workload.sha256, {}),
            )
            rows.extend(panel)
            sources.append(
                {
                    "comparison": comparison.to_record(),
                    "result": result.to_record(),
                    "gpu": gpu.to_record(),
                }
            )
        if not sources:
            raise ValueError("gate comparisons required")
        if len(orders) != 2 or any(tuple(reversed(order)) not in orders for order in orders):
            raise ValueError("both arm orders required across the general splits")
        return rows, sources


def gate_verdict(spec_path: Path, output_dir: Path) -> Record:
    raw = read_json(spec_path)
    if set(raw) != VERDICT_FIELDS or raw["schema"] != "gate-verdict-v4":
        raise ValueError(
            "gate-verdict-v4 requires authenticated comparison/result pairs for each workload and drift split"
        )
    root = spec_path.resolve().parent
    definition_ref = _checked(raw["definition"], root)
    definition = definition_ref.to_record()
    guardrails, reported = scenarios(read_json(definition_ref.path))
    manifest_ref = _checked(raw["manifest"], root)
    manifest = read_json(manifest_ref.path)
    expected = roster(manifest, definition, root)
    if set(expected) != {PRIMARY, *guardrails, *reported}:
        raise ValueError("the workload manifest's scenarios differ from the gate definition")
    evidence = Evidence(
        root, {string(record(ref)["sha256"]) for ref in record(manifest["workloads"]).values()}
    )
    candidate = string(raw["candidate"])
    comparators = record(raw["comparators"])
    if not set(comparators) <= set(RULES) or not comparators:
        raise ValueError("comparators are stock and/or control")
    arms = [candidate, *(string(name) for name in comparators.values())]
    rows, sources = evidence.load(raw["results"], arms)
    if "stock" in comparators and evidence.arms[string(comparators["stock"])][0] != STOCK:
        raise ValueError("stock comparator differs from frozen Baseline")
    gaps = coverage(rows, ["target", *arms], expected)
    verdicts = {
        kind: judge(rows, candidate, string(name), RULES[kind], guardrails, reported)
        for kind, name in comparators.items()
    }
    for verdict in verdicts.values():
        for scenario in [PRIMARY, *guardrails]:
            for problem in gaps.get(scenario, []):
                verdict["failures"] = [
                    *sequence(verdict["failures"]),
                    f"incomplete {scenario}: {problem}",
                ]
                verdict["passed"] = False
    transfer = {name: gaps.get(name, []) for name in reported}
    drift: Record | None = None
    if raw["drift"] is not None:
        drift_raw = record(raw["drift"])
        if set(drift_raw) != {"first", "second", "results"}:
            raise ValueError("drift requires first, second and authenticated results per split")
        pair = [string(drift_raw["first"]), string(drift_raw["second"])]
        drift_rows, drift_sources = evidence.load(drift_raw["results"], pair, drift=True)
        stock_name = string(comparators.get("stock", pair[0]))
        if evidence.arms[stock_name][0] != STOCK or any(
            evidence.arms[name] != evidence.arms[stock_name] for name in pair
        ):
            raise ValueError("drift arms must repeat the stock model and serving policy")
        drift_gaps = coverage(drift_rows, ["target", *pair], {PRIMARY: expected[PRIMARY]})
        positions = [
            {**row, "arm": "earlier" if integer(row["launch"]) == 1 else "later"}
            for row in drift_rows
            if row["arm"] != "target"
        ]
        drift = ({} if drift_gaps else paired(positions, "earlier", "later")) | {
            "ratio": "earlier/later",
            "results": drift_sources,
            "first": pair[0],
            "second": pair[1],
            "complete": not drift_gaps,
            "gaps": drift_gaps.get(PRIMARY, []),
            "margin": None,
        }
        margin = drift_margin(drift) if not drift_gaps else None
        drift["margin"] = margin
        stock = verdicts.get("stock")
        if stock is not None and PRIMARY in record(stock["scenarios"]):
            lead = number(record(record(stock["scenarios"])[PRIMARY])["speed_ratio"]) - 1
            stock["claimable_lead"] = margin is not None and lead > margin
    missing = [f"{kind} comparator" for kind in RULES if kind not in verdicts]
    if drift is None:
        missing.append("reversed-order drift run")
    elif record(verdicts.get("stock", {})).get("claimable_lead") is not True:
        missing.append("a general lead above the measured session drift")
    result: Record = {
        "schema": "gate-verdict-result-v4",
        "definition": definition,
        "manifest": manifest_ref.to_record(),
        "results": sources,
        "candidate": candidate,
        "verdicts": verdicts,
        "drafter_sha256": {name: policy[0] for name, policy in evidence.arms.items()},
        "drift": drift,
        "transfer_evidence": {
            "complete": not any(transfer.values()),
            "gaps": transfer,
            "role": "reported only; not a pass condition",
        },
        "missing_for_release": missing,
        "passed": not missing and all(verdict["passed"] is True for verdict in verdicts.values()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(output_dir / "verdict.json", compact_json(result))
    return result
