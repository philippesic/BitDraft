import json
import os
import re
import signal
import subprocess
from pathlib import Path
from typing import cast

from bitdraft.clock import now
from bitdraft.eval.compare import (
    LIVE_TIERS,
    Comparison,
    FilePin,
    arm_session,
    code_digest,
    launch_receipt,
    save_inputs,
)
from bitdraft.eval.metrics import (
    compact_json,
    json_sha256,
    reconcile,
    server_seconds,
    signature,
    totals,
    verify_completion,
)
from bitdraft.eval.stats import against_baseline, partitions
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    integer,
    number,
    parse_json,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)
from bitdraft.runtime.server import (
    DEFAULT_SPECULATION,
    LIVE_SECONDS,
    LIVE_TURNS,
    completion_payload,
    cuda_identity,
    process_owner,
    request,
)

SYSTEMS: dict[str, str] = {
    "minimal": "You are a helpful coding assistant.",
    "coding": "You are working in a project. Inspect relevant context, preserve existing behavior, make the smallest complete change, and verify your answer. Explain assumptions and remaining limitations clearly.",
    "tools": "You are a coding agent with file and test tools. Read the current files before editing. Use tools when they help, follow project instructions, preserve unrelated work, run focused checks, and give a concise final answer grounded in their results.",
}

TOOLS: list[Record] = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }
    for name, description, properties, required in (
        ("list_files", "List project files.", {}, []),
        (
            "read_file",
            "Read a project file; optional inclusive line range starts at one.",
            {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            ["path"],
        ),
        (
            "replace_text",
            "Replace exactly one matching text block in a project file.",
            {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
            ["path", "old", "new"],
        ),
        (
            "write_file",
            "Replace one project file with complete text.",
            {"path": {"type": "string"}, "content": {"type": "string"}},
            ["path", "content"],
        ),
        ("run_tests", "Run the protected project acceptance checks.", {}, []),
    )
]


class Sandbox:
    def __init__(self, root: Path, fixture: Record) -> None:
        self.root = root.resolve()
        self.work = self.root / "work"
        self.checks = self.root / "checks"
        self.work.mkdir(parents=True, exist_ok=True)
        self.checks.mkdir(parents=True, exist_ok=True)
        for name, value in record(fixture["files"]).items():
            if not isinstance(value, str):
                raise ValueError("fixture file must be text")
            self.write(name, value)
        atomic_write_bytes(self.checks / "check.py", string(fixture["checks"]).encode("utf-8"))
        self.diagnostics = fixture.get("diagnostics")
        if self.diagnostics not in {None, "stable-compiler-paths-v1"}:
            raise ValueError("unsupported diagnostic normalization")
        self.environment = fixture.get("environment")
        if self.environment not in {None, "no-python-bytecode-v1"}:
            raise ValueError("unsupported sandbox environment")
        self.runs = 0
        self.followup_checks = fixture.get("followup_checks")

    def advance(self) -> None:
        if self.followup_checks is None:
            raise ValueError("fixture has no followup phase")
        atomic_write_bytes(self.checks / "check.py", string(self.followup_checks).encode("utf-8"))
        self.followup_checks = None

    def path(self, name: str) -> Path:
        selected = Path(name)
        if selected.is_absolute() or ".." in selected.parts or not selected.parts:
            raise ValueError("path must stay in the project workspace")
        path = self.work / selected
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise ValueError("symlink paths are forbidden")
        if self.work not in path.resolve().parents:
            raise ValueError("path escapes workspace")
        return path

    def write(self, name: str, content: str) -> None:
        encoded = content.encode("utf-8")
        if len(encoded) > 128 * 1024:
            raise ValueError("file exceeds tool size bound")
        atomic_write_bytes(self.path(name), encoded)

    def invoke(self, name: str, arguments: Record) -> str:
        if name == "list_files" and not arguments:
            return "\n".join(
                str(path.relative_to(self.work))
                for path in sorted(self.work.rglob("*"))
                if path.is_file()
            )
        if name == "read_file" and {"path"} <= set(arguments) <= {"path", "start_line", "end_line"}:
            path = self.path(string(arguments["path"]))
            if path.stat().st_size > 128 * 1024:
                raise ValueError("file exceeds tool read bound")
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            start = integer(arguments.get("start_line", 1))
            end = integer(arguments.get("end_line", max(1, len(lines))))
            if not 1 <= start <= end:
                raise ValueError("invalid inclusive line range")
            return "".join(lines[start - 1 : end]) if lines else "[Empty file.]"
        if name == "replace_text" and set(arguments) == {"path", "old", "new"}:
            path = self.path(string(arguments["path"]))
            if path.stat().st_size > 128 * 1024:
                raise ValueError("file exceeds tool read bound")
            text = path.read_text(encoding="utf-8")
            old = string(arguments["old"])
            if not old or text.count(old) != 1:
                raise ValueError("old text must match exactly once")
            new = arguments["new"]
            if not isinstance(new, str):
                raise ValueError("replacement must be text")
            self.write(string(arguments["path"]), text.replace(old, new, 1))
            return "Text replaced."
        if name == "write_file" and set(arguments) == {"path", "content"}:
            content = arguments["content"]
            if not isinstance(content, str):
                raise ValueError("file content must be text")
            self.write(string(arguments["path"]), content)
            return "File written."
        if name == "run_tests" and not arguments:
            return str(self.test()["output"])
        raise ValueError("unknown tool or invalid arguments")

    def state(self, byte_hashes: bool = False) -> dict[str, str]:
        return {
            str(path.relative_to(self.work)): sha256_file(path)
            if byte_hashes
            else path.read_text(encoding="utf-8")
            for path in sorted(self.work.rglob("*"))
            if path.is_file() and not path.is_symlink()
        }

    def test(self) -> Record:
        self.runs += 1
        argv = [
            "/usr/bin/prlimit",
            "--as=1073741824",
            "--cpu=20",
            "--nproc=4096",
            "--fsize=4194304",
            "--nofile=128",
            "--",
            "/usr/bin/bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind",
            "/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(self.work),
            "/work",
            "--ro-bind",
            str(self.checks),
            "/checks",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            *(
                ["--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
                if self.environment == "no-python-bytecode-v1"
                else []
            ),
            "/usr/bin/python3",
            "-I",
            "-B",
            "/checks/check.py",
        ]
        log_path = self.root / f"test-{self.runs}.log"
        timed_out = False
        with log_path.open("wb") as output:
            process: subprocess.Popen[bytes] = subprocess.Popen(
                argv, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        text = log_path.read_bytes()[:16384].decode("utf-8", errors="replace")
        if self.diagnostics == "stable-compiler-paths-v1":
            text = re.sub(
                r"/tmp/cc[A-Za-z0-9]{6}(?=\.(?:o|s|c|cc|cpp)\b)", "/tmp/compiler-temporary", text
            )
        return {
            "passed": cast(int, process.returncode) == 0
            and "ACCEPTANCE_CHECKS_PASSED" in text
            and not timed_out,
            "returncode": process.returncode,
            "timed_out": timed_out,
            "output": text,
        }


def calls(content: str, json_only: bool = False) -> list[tuple[str, Record]]:
    values: list[tuple[str, Record]] = []
    for body in cast(list[str], re.findall(r"<tool_call>(.*?)</tool_call>", content, re.S)):
        if body.lstrip().startswith("{"):
            raw = record(parse_json(body))
            values.append((string(raw["name"]), record(raw["arguments"])))
            continue
        if json_only:
            raise ValueError("tool call must contain a JSON object")
        function = re.fullmatch(r"\s*<function=([a-z_]+)>(.*?)</function>\s*", body, re.S)
        if function is None:
            raise ValueError("malformed native tool call")
        parameters = cast(
            list[tuple[str, str]],
            re.findall(r"<parameter=([a-z_]+)>\s?([\s\S]*?)</parameter>", function[2]),
        )
        if len({name for name, _ in parameters}) != len(parameters):
            raise ValueError("duplicate tool parameters")
        values.append(
            (
                function[1],
                {
                    name: int(value.strip())
                    if name in {"start_line", "end_line"}
                    else value.strip()
                    if name == "path"
                    else value
                    for name, value in parameters
                },
            )
        )
    if len(values) > 8 or "<tool_call>" in content and not values:
        raise ValueError("invalid or excessive tool calls")
    return values


def execute_task(
    port: int,
    task: Record,
    sandbox: Sandbox,
    context: int,
    speculative: bool,
    speculation: str = DEFAULT_SPECULATION,
) -> tuple[Record, list[Record], list[Record]]:
    messages = [dict(record(value)) for value in sequence(task["messages"])]
    json_tools = task.get("harness") == "json-tools"
    if json_tools:
        instructions = (
            "Available tools: "
            + json.dumps(TOOLS, separators=(",", ":"))
            + '\nTo call a tool, write <tool_call>{"name":"tool_name","arguments":{}}</tool_call>.'
            + " Put a JSON object inside each tag pair, with arguments matching the tool schema."
        )
        if messages[0]["role"] == "system":
            messages[0]["content"] = string(messages[0]["content"]) + "\n\n" + instructions
        else:
            messages.insert(0, {"role": "system", "content": instructions})
    responses: list[Record] = []
    model_seconds, tool_seconds = 0.0, 0.0
    tokens = proposed = accepted = 0
    began = now()
    reason = "turn-limit"
    followup = task.get("followup")
    phase_checks: list[Record] = []
    context_tokens: list[int] = []
    prompt_hashes: list[str] = []
    stop_repeated = task.get("scenario") == "agentic-coding"
    previous_content: str | None = None
    loop: Record | None = None
    excluded_seconds = 0.0
    cap = integer(task["output_cap"])
    for turn in range(LIVE_TURNS):
        if now() - began >= LIVE_SECONDS:
            reason = "task-deadline"
            break
        call_began = now()
        template: Record = {"messages": messages}
        if not json_tools:
            template["tools"] = TOOLS
        rendered = request(port, "apply-template", template)
        identifiers = [
            integer(tok)
            for tok in sequence(
                request(
                    port,
                    "tokenize",
                    {
                        "content": string(rendered["prompt"]),
                        "add_special": True,
                        "parse_special": True,
                    },
                )["tokens"]
            )
        ]
        context_tokens.append(len(identifiers))
        prompt_hashes.append(json_sha256(identifiers))
        if len(identifiers) + cap > context:
            reason = "context-limit"
            break
        start = now()
        query = completion_payload(identifiers, cap, 8101)
        query["cache_prompt"] = turn > 0
        response = request(port, "completion", query, timeout=900.0)
        request_seconds = now() - start
        model_seconds += request_seconds
        responses.append(response)
        counters = verify_completion(response, query, speculative, speculation)
        content = response["content"]
        if not isinstance(content, str):
            raise ValueError("native content is not text")
        if stop_repeated and content == previous_content:
            duplicate_model_seconds = request_seconds
            excluded_seconds = now() - call_began
            model_seconds -= duplicate_model_seconds
            loop = {
                "response_index": len(responses) - 1,
                "tokens": len(sequence(response["tokens"])),
                "model_seconds": duplicate_model_seconds,
                "excluded_seconds": excluded_seconds,
                "native": counters,
            }
            messages.append({"role": "assistant", "content": content})
            reason = "repeated-assistant"
            break
        previous_content = content
        tokens += len(sequence(response["tokens"]))
        proposed += integer(counters["proposed"])
        accepted += integer(counters["accepted"])
        try:
            selected = calls(content, json_only=json_tools)
        except (ValueError, KeyError) as error:
            messages.extend(
                [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "Tool format error: " + str(error)},
                ]
            )
            continue
        if not selected:
            messages.append({"role": "assistant", "content": content})
            if followup is not None:
                start = now()
                phase_checks.append(sandbox.test())
                sandbox.advance()
                tool_seconds += now() - start
                messages.append({"role": "user", "content": string(followup)})
                followup = None
                continue
            reason = "model-finished"
            break
        ids = [f"call_{turn}_{index}" for index in range(len(selected))]
        if json_tools:
            messages.append({"role": "assistant", "content": content})
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                        for call_id, (name, arguments) in zip(ids, selected, strict=True)
                    ],
                }
            )
        for call_id, (name, arguments) in zip(ids, selected, strict=True):
            start = now()
            try:
                reply = sandbox.invoke(name, arguments)
            except (OSError, ValueError) as error:
                reply = "Tool error: " + (
                    str(error.strerror) if isinstance(error, OSError) else str(error)
                )
            tool_seconds += now() - start
            bounded = (
                reply
                if len(reply) <= 16384
                else reply[:16384] + "\n[Output truncated; request a smaller line range.]"
            )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": bounded})
    start = now()
    checks = sandbox.test()
    tool_seconds += now() - start
    raw_elapsed = now() - began
    elapsed = raw_elapsed - excluded_seconds
    return (
        {
            "completed": checks["passed"] is True
            and followup is None
            and loop is None
            and all(check["passed"] is True for check in phase_checks),
            "phase_checks": phase_checks,
            "termination": reason,
            "checks": checks,
            "turns": len(responses),
            "context_tokens": context_tokens,
            "prompt_sha256": prompt_hashes,
            "tokens": tokens,
            "wall_seconds": elapsed,
            "raw_wall_seconds": raw_elapsed,
            "loop": loop,
            "model_seconds": model_seconds,
            "tool_seconds": tool_seconds,
            "overhead_seconds": max(0.0, elapsed - model_seconds - tool_seconds),
            "native": {"proposed": proposed, "accepted": accepted},
            **server_seconds(responses[:-1] if loop is not None else responses),
        },
        messages,
        responses,
    )


def summarize_live(rows: list[Record]) -> Record:
    counters = totals(rows)
    seconds = sum(number(row["wall_seconds"]) for row in rows)
    completed = sum(row["completed"] is True for row in rows)
    return {
        "tasks": len(rows),
        "completed": completed,
        "completion_rate": completed / len(rows),
        "elapsed_seconds": seconds,
        "raw_elapsed_seconds": sum(
            number(row.get("raw_wall_seconds", row["wall_seconds"])) for row in rows
        ),
        "looped_tasks": sum(row.get("loop") is not None for row in rows),
        "loop_detection_seconds": sum(
            number(record(row["loop"])["excluded_seconds"])
            for row in rows
            if row.get("loop") is not None
        ),
        "seconds_per_assigned_task": seconds / len(rows),
        "assigned_tasks_per_second": len(rows) / seconds,
        "tokens_per_second": integer(counters["tokens"]) / seconds,
        "model_seconds": sum(number(row["model_seconds"]) for row in rows),
        "tool_seconds": sum(number(row["tool_seconds"]) for row in rows),
        "correct": all(row["correct"] is True for row in rows),
        "tokens": counters["tokens"],
        "proposed": counters["proposed"],
        "accepted": counters["accepted"],
        "acceptance": counters["acceptance"],
        "server_prompt_seconds": counters["server_prompt_seconds"],
        "server_prediction_seconds": counters["server_prediction_seconds"],
    }


def by_completion(rows: list[Record], names: list[str]) -> Record:
    return {
        outcome: {
            name: summarize_live(selected)
            for name in names
            if (
                selected := [
                    row for row in rows if row["arm"] == name and row["completed"] is completed
                ]
            )
        }
        for outcome, completed in (("completed", True), ("failed", False))
    }


def run_live(spec_path: Path, output_dir: Path) -> Record:
    spec = Comparison.load(spec_path)
    spec.verify()
    if spec.sampling.temperature:
        raise ValueError(
            "sampled live workflows require a separately qualified harness; this entry is greedy"
        )
    if spec.uses_exact_b1_greedy():
        raise ValueError("b1-greedy-q8-rs-cg0 is not permitted in live sandbox runs")
    if spec.tier not in LIVE_TIERS | {"pilot"} or output_dir.exists():
        raise ValueError("live tier or explicit pilot and a new output required")
    fixtures: dict[str, Record] = {}
    root = spec_path.resolve().parent
    for task in spec.tasks:
        ref = FilePin.parse(task["fixture"], root)
        ref.verify()
        fixture = read_json(ref.path)
        if (
            set(fixture) - {"followup_checks", "diagnostics", "environment"}
            != {"schema", "files", "checks"}
            or fixture["schema"] != 1
        ):
            raise ValueError("unsupported live fixture")
        if ("followup_checks" in fixture) != ("followup" in task):
            raise ValueError("live followup requires separate protected phase checks")
        fixtures[string(task["id"])] = fixture
    return _run_live_leased(spec_path, output_dir, spec, fixtures)


def _run_live_leased(
    spec_path: Path, output_dir: Path, spec: Comparison, fixtures: dict[str, Record]
) -> Record:
    began_panel = now()
    output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_bytes(output_dir / "gpu.txt", cuda_identity().encode("utf-8"))
    code = code_digest()
    inputs = save_inputs(spec_path, spec, output_dir)
    write_json(output_dir / "owner.json", process_owner(os.getpid()))
    launches: list[Record] = []
    rows: list[Record] = []
    arm_elapsed: Record = {}
    references: dict[str, str] = {}
    try:
        for rep in range(spec.repeats):
            arms = list(spec.arms)
            if rep:
                arms = arms[rep % len(arms) :] + arms[: rep % len(arms)]
            for arm in arms:
                began_arm = now()
                cell_dir = output_dir / f"{rep}-{arm.name}"
                responses: list[Record] = []
                with arm_session(spec, arm, cell_dir) as port:
                    position = len(launches)
                    launches.append(launch_receipt(spec, arm, cell_dir, port))
                    for index in range(spec.warmups):
                        warm_dir = cell_dir / f"warmup-{index}"
                        task = spec.tasks[0]
                        sandbox = Sandbox(warm_dir / "sandbox", fixtures[string(task["id"])])
                        row, transcript, generated = execute_task(
                            port,
                            task,
                            sandbox,
                            spec.context,
                            arm.drafter is not None,
                            spec.speculation_of(arm.name),
                        )
                        responses.extend(generated)
                        atomic_write_bytes(
                            warm_dir / "result.json",
                            compact_json(
                                {
                                    "row": row,
                                    "messages": transcript,
                                    "responses": generated,
                                    "scope": "warmup; excluded from primary task totals",
                                }
                            ),
                        )
                    warmup_count = len(responses)
                    for task in spec.tasks:
                        name = string(task["id"])
                        task_dir = cell_dir / name
                        sandbox = Sandbox(task_dir / "sandbox", fixtures[name])
                        row, transcript, generated = execute_task(
                            port,
                            task,
                            sandbox,
                            spec.context,
                            arm.drafter is not None,
                            spec.speculation_of(arm.name),
                        )
                        responses.extend(generated)
                        atomic_write_bytes(
                            task_dir / "transcript.json",
                            compact_json({"messages": transcript, "responses": generated}),
                        )
                        state = sandbox.state(task.get("scenario") == "agentic-coding")
                        fingerprint = json_sha256(
                            {
                                "responses": [signature(value) for value in generated],
                                "prompts": row["prompt_sha256"],
                                "files": state,
                                "passed": row["completed"],
                            }
                        )
                        if arm.name == "target" and name not in references:
                            references[name] = fingerprint
                        row.update(
                            {
                                "arm": arm.name,
                                "task": name,
                                "group": task["group"],
                                "category": task["category"],
                                **{
                                    key: task[key]
                                    for key in ("scenario", "project", "style", "task_kind")
                                    if key in task
                                },
                                "rep": rep,
                                "launch": position,
                                "correct": references.get(name) == fingerprint,
                                "state_sha256": fingerprint,
                            }
                        )
                        rows.append(row)
                        atomic_write_bytes(
                            output_dir / "progress.json", compact_json({"rows": rows})
                        )
                arm_elapsed[f"{rep}-{arm.name}"] = now() - began_arm
                if arm.drafter is not None:
                    reconcile(
                        (cell_dir / "server.log").read_text(encoding="utf-8", errors="replace"),
                        responses,
                        warmup_count,
                    )
        if code_digest() != code:
            raise ValueError("live benchmark source changed during execution")
        names = [arm.name for arm in spec.arms]
        depths = spec.arm_depths()
        result: Record = {
            "status": "complete",
            **spec.result_metadata(),
            **inputs,
            "workflow": True,
            "launches": launches,
            "rows": rows,
            "elapsed_seconds": now() - began_panel,
            "arm_elapsed_seconds": arm_elapsed,
            "summary": {
                arm.name: {
                    **summarize_live([row for row in rows if row["arm"] == arm.name]),
                    "depth": depths[arm.name],
                }
                for arm in spec.arms
            },
            "code_sha256": code,
            "by_completion": by_completion(rows, names),
            "by_category": partitions(
                rows,
                "category",
                lambda values: {
                    name: summarize_live([row for row in values if row["arm"] == name])
                    for name in names
                },
            ),
            "paired_task_rate_against_baseline": against_baseline(
                [{**row, "tokens": 1} for row in rows], spec.paired_control
            ),
            "scope": "controlled live filesystem/tool tasks; all tasks and failures count; deployment transfer requires application traces",
        }
        spec.verify()
        atomic_write_bytes(output_dir / "result.json", compact_json(result))
        return result
    except BaseException as error:
        atomic_write_bytes(
            output_dir / "failure.json",
            compact_json({"error": str(error), "completed_tasks": len(rows)}),
        )
        raise
