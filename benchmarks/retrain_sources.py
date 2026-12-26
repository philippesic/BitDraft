import gzip
import json
import re
from pathlib import Path
from typing import Callable, Iterator, cast

from benchmarks.protection import tool_families
from benchmarks.sources import (
    candidate,
    commitpack,
    glaive,
    oasst2_flagged,
    qasper,
    text_field,
    ultrachat_label,
)
from benchmarks.training_files import approved_file
from bitdraft.contracts import Record, record, sequence, string
from bitdraft.json_stream import invalid_constant, unique
from bitdraft.numerical.prompting import parquet_rows
from bitdraft.records import identity

ADMITTED_LICENSES = {"cc by 4.0", "cc-by-4.0", "odc-by", "odc by"}
COMPETITION_MATH = re.compile(r"\\boxed|olympiad|AIME|AMC\b|IMO\b", re.IGNORECASE)
MULTILINGUAL_PROMPT_CHARACTERS = 4000
NEMOTRON_LANGUAGES = {
    "multilingual_de",
    "multilingual_es",
    "multilingual_fr",
    "multilingual_it",
    "multilingual_ja",
}


def prompt_messages(messages: list[Record]) -> list[Record] | None:
    kept: list[Record] = []
    for message in messages:
        role = string(message["role"])
        content = message.get("content")
        if not isinstance(content, str):
            return None
        if role == "system":
            if content.strip():
                kept.append({"role": "system", "content": content})
            continue
        if role != "user":
            break
        if not content.strip():
            return None
        kept.append({"role": "user", "content": content})
        break
    return kept if kept and kept[-1]["role"] == "user" else None


def chat_label(text: str) -> tuple[str, str]:
    label = ultrachat_label(text)
    if label is not None:
        return label
    if len(text) > 6000:
        return "documents", "pasted_document"
    if re.match(r"^(?:who|what|where|when|why|how|explain|describe|compare)\b", text, re.I):
        return "conversation", "question"
    return "conversation", "open_request"


def nemotron(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        if string(row["license"]).lower() not in ADMITTED_LICENSES:
            continue
        messages = prompt_messages([record(v) for v in sequence(row["messages"])])
        if messages is None:
            continue
        text = string(messages[-1]["content"])
        split = string(row["category"])
        if split == "chat":
            category, subtype = chat_label(text)
        elif split == "code":
            category, subtype = "code", "generation"
        elif split == "stem":
            category, subtype = "reasoning", "science"
        elif split in NEMOTRON_LANGUAGES:
            if COMPETITION_MATH.search(text) or len(text) > MULTILINGUAL_PROMPT_CHARACTERS:
                continue
            category, subtype = "multilingual", split.removeprefix("multilingual_")
        else:
            continue
        key = string(row["uuid"])
        yield candidate("nemotron-" + split, key, key, category, subtype, messages)


def wildchat(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        if row.get("toxic") is not False or row.get("redacted") is not False:
            continue
        turns = [record(v) for v in sequence(row["conversation"])]
        if not turns or turns[0]["role"] != "user":
            continue
        first = text_field(turns[0]["content"]).strip()
        if not first or len(first) > 60000:
            continue
        language = text_field(row.get("language"))
        if language and language != "English":
            category, subtype = "multilingual", language.lower()
        else:
            category, subtype = chat_label(first)
        key = string(row["conversation_hash"])
        yield candidate(
            "wildchat", key, key, category, subtype, [{"role": "user", "content": first}]
        )


def flagged_tree(prompt: Record) -> bool:
    pending = [prompt]
    while pending:
        message = pending.pop()
        if (
            message.get("deleted") is True
            or message.get("review_result") is False
            or oasst2_flagged(message)
        ):
            return True
        pending.extend(record(child) for child in sequence(message.get("replies") or []))
    return False


def oasst2_trees(path: Path) -> Iterator[Record]:
    with gzip.open(path, "rt") as source:
        for line in source:
            tree = record(cast(object, json.loads(line)))
            prompt = record(tree["prompt"])
            if flagged_tree(prompt):
                continue
            text = text_field(prompt.get("text")).strip()
            if not text:
                continue
            language = text_field(prompt.get("lang"))
            if language == "en":
                category, subtype = chat_label(text)
            else:
                category, subtype = "multilingual", language
            key = string(tree["message_tree_id"])
            yield candidate(
                "oasst2", key, key, category, subtype, [{"role": "user", "content": text}]
            )


def oasst_training(path: Path) -> Iterator[Record]:
    trees = {
        string(row["message_tree_id"])
        for row in parquet_rows(path.parent / "train.parquet", ["message_tree_id"])
    }
    for row in oasst2_trees(path):
        if row["source_key"] in trees:
            yield row


def edit_requests(path: Path) -> Iterator[Record]:
    for row in commitpack(path, repository_aliases=True):
        if row["source_license"] in {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc"}:
            yield row


def aya(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row.get("inputs")).strip()
        if not text or len(text) > MULTILINGUAL_PROMPT_CHARACTERS:
            continue
        language = text_field(row.get("language_code")) or text_field(row.get("language"))
        if language in {"eng", "en", "English"}:
            continue
        key = identity({"aya": text})
        yield candidate(
            "aya", key, key, "multilingual", language.lower(), [{"role": "user", "content": text}]
        )


def gsm8k(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["question"]).strip()
        key = identity({"gsm8k": text})
        yield candidate(
            "gsm8k", key, key, "reasoning", "arithmetic", [{"role": "user", "content": text}]
        )


def orca_math(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["question"]).strip()
        if not text:
            continue
        key = identity({"orca-math": text})
        yield candidate(
            "orca-math", key, key, "reasoning", "arithmetic", [{"role": "user", "content": text}]
        )


def oss_instruct(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["instruction"]).strip()
        if not text:
            continue
        key = identity({"oss-instruct": text})
        yield candidate(
            "oss-instruct", key, key, "code", "generation", [{"role": "user", "content": text}]
        )


PG19_TASKS = (
    (
        "documents",
        "summary",
        "Summarize the following excerpt from a book. Cover the main events, characters and themes.\n\n",
    ),
    (
        "documents",
        "question",
        "Read the following excerpt from a book and answer: who are the main characters, and how does each change over the excerpt?\n\n",
    ),
    (
        "structured",
        "extraction",
        'Read the following excerpt and return a JSON object with keys "characters" (list of names), "places" (list) and "events" (list of one-sentence events in order). Return only JSON.\n\n',
    ),
)
PG19_CHARACTERS = (6000, 16000, 32000, 48000)


def pg19(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["text"])
        book = text_field(row.get("short_book_title")) or identity({"pg19": text[:200]})
        start = len(text) // 3
        lengths = [length for length in PG19_CHARACTERS if length <= len(text) - start]
        if not lengths:
            if len(text) - start < PG19_CHARACTERS[0] // 2:
                continue
            lengths = [PG19_CHARACTERS[0]]
        index = int(identity({"book": book})[:8], 16) % len(lengths)
        characters = lengths[index]
        excerpt = text[start : start + characters]
        category, subtype, instruction = PG19_TASKS[
            int(identity({"book": book, "length": characters})[:4], 16) % len(PG19_TASKS)
        ]
        key = book + ":" + str(index)
        yield candidate(
            "pg19",
            key,
            book,
            category,
            subtype,
            [{"role": "user", "content": instruction + excerpt}],
        )


GOVREPORT_CHARACTERS = (8000, 24000, 48000)
GOVREPORT_TASKS = (
    (
        "documents",
        "report_summary",
        "Summarize the following government report for a busy reader.\n\n",
    ),
    (
        "documents",
        "report_question",
        "Read the following report and list its main findings and recommendations.\n\n",
    ),
    (
        "structured",
        "extraction",
        'Read the following report and return a JSON object with keys "agencies" (list), "findings" (list of short strings) and "recommendations" (list). Return only JSON.\n\n',
    ),
)


def govreport(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        report = text_field(row["report"])
        key = identity({"govreport": report[:2000]})
        choice = int(key[:4], 16)
        characters = GOVREPORT_CHARACTERS[choice % len(GOVREPORT_CHARACTERS)]
        category, subtype, instruction = GOVREPORT_TASKS[(choice // 7) % len(GOVREPORT_TASKS)]
        excerpt = report[:characters]
        if len(excerpt) < 4000:
            continue
        yield candidate(
            "govreport",
            key,
            key,
            category,
            subtype,
            [{"role": "user", "content": instruction + excerpt}],
        )


SHAREGPT_ROLES = {"system": "system", "human": "user", "user": "user", "gpt": "assistant"}
TOOLS_BLOCK = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)


def tools_from_system(text: str) -> list[Record]:
    found = [cast(str, m.group(1)) for m in TOOLS_BLOCK.finditer(text)]
    if len(found) != text.count("<tools>") or len(found) != text.count("</tools>"):
        return []
    blocks = [block for block in found if block.strip()]
    if len(blocks) > 1:
        return []
    if blocks:
        body = blocks[0].strip()
    else:
        prefix, start, rest = text.partition("[")
        if not start or "{" in prefix:
            return []
        body = start + rest
    decoder = json.JSONDecoder(object_pairs_hook=unique, parse_constant=invalid_constant)
    items: list[object] = []
    while body:
        try:
            value, end = cast(tuple[object, int], decoder.raw_decode(body))
        except ValueError:
            return []
        if isinstance(value, list):
            if items or (blocks and body[end:].strip()):
                return []
            items = sequence(value)
            break
        if not blocks or not isinstance(value, dict):
            return []
        items.append(value)
        body = body[end:].strip()
    tools: list[Record] = []
    names: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            return []
        entry = record(item)
        function = entry.get("function", entry)
        if entry.get("type", "function") != "function" or not isinstance(function, dict):
            return []
        name = record(function).get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            return []
        names.add(name.strip())
        tools.append({"type": "function", "function": function})
    return tools


def glaive_training(path: Path) -> Iterator[Record]:
    for row in glaive(path):
        tools = [record(value) for value in sequence(row["tools"])]
        names = [record(tool["function"]).get("name") for tool in tools]
        if not names or not all(isinstance(name, str) and name.strip() for name in names):
            continue
        families = tool_families(tools)
        yield row | {"split": families[0], "aliases": families}


def sharegpt_tools(source: str, rows: list[Record]) -> Iterator[Record]:
    for row in rows:
        turns = [record(v) for v in sequence(row.get("conversations", []))]
        system = text_field(row.get("system"))
        messages: list[Record] = []
        for turn in turns:
            role = SHAREGPT_ROLES.get(string(turn.get("from", "")))
            if role == "system":
                system = text_field(turn["value"])
            elif role == "user":
                messages.append({"role": "user", "content": text_field(turn["value"])})
                break
        if not messages or not system:
            continue
        tools = tools_from_system(system)
        if not tools:
            continue
        key = identity({source: messages, "tools": tools})
        item = candidate(source, key, key, "tools", "tool_request", messages, tools)
        families = tool_families(tools)
        item["split"] = families[0]
        item["aliases"] = families
        yield item


def json_list(path: Path) -> list[Record]:
    value = cast(object, json.loads(path.read_text()))
    return [record(v) for v in sequence(value)]


def hermes(path: Path) -> Iterator[Record]:
    yield from sharegpt_tools("hermes", json_list(path))


def toolace(path: Path) -> Iterator[Record]:
    yield from sharegpt_tools("toolace", json_list(path))


AGENT_CONTEXT_CHARACTERS = (8000, 70000)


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


def swe_rebench(path: Path) -> Iterator[Record]:
    tools = [
        record(v)
        for v in sequence(cast(object, json.loads((path.parent / "tools.json").read_text())))
    ]
    for row in parquet_rows(path):
        repository = string(row["repo"])
        steps = [record(v) for v in sequence(row["trajectory"])]
        messages: list[Record] = []
        cuts: list[int] = []
        size = 0
        for step in steps:
            role = string(step["role"])
            content = text_field(step.get("content"))
            if role == "assistant":
                if AGENT_CONTEXT_CHARACTERS[0] <= size <= AGENT_CONTEXT_CHARACTERS[1]:
                    cuts.append(len(messages))
                message: Record = {"role": "assistant", "content": content}
                calls = step.get("tool_calls")
                if calls:
                    message["tool_calls"] = [openhands_call(v) for v in sequence(calls)]
                messages.append(message)
            elif role == "tool":
                messages.append(
                    {
                        "role": "tool",
                        "content": content,
                        "tool_call_id": text_field(step.get("tool_call_id")),
                    }
                )
            elif role in {"system", "user"}:
                messages.append({"role": role, "content": content})
            size += len(content)
        if not cuts:
            continue
        instance = string(row["instance_id"])
        cut = cuts[int(identity({"cut": instance})[:4], 16) % len(cuts)]
        candidate_row = candidate(
            "swe-rebench", instance, instance, "agentic", "session_turn", messages[:cut], tools
        )
        candidate_row["aliases"] = ["repository:" + repository.lower()]
        candidate_row["split"] = "repository:" + repository.lower()
        yield candidate_row


ADAPTERS: dict[str, tuple[str, str, str, Callable[[Path], Iterator[Record]]]] = {
    "commitpack": (
        "bigcode/commitpackft",
        "mit",
        "fc56fe33c030c6daa414c2b112c932b8eed085e6",
        edit_requests,
    ),
    "aya": (
        "CohereLabs/aya_dataset",
        "apache-2.0",
        "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
        aya,
    ),
    "glaive": (
        "glaiveai/glaive-function-calling-v2",
        "apache-2.0",
        "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
        glaive_training,
    ),
    "govreport": (
        "ccdv/govreport-summarization",
        "US government works",
        "4e21184e01ae8017e2c036e180fe5e541fef60a0",
        govreport,
    ),
    "gsm8k": ("openai/gsm8k", "mit", "740312add88f781978c0658806c59bc2815b9866", gsm8k),
    "hermes": (
        "NousResearch/hermes-function-calling-v1",
        "apache-2.0",
        "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
        hermes,
    ),
    "nemotron": (
        "nvidia/Nemotron-Post-Training-Dataset-v2",
        "cc-by-4.0/odc-by rows",
        "5c89e01dd720ae0f4058445ed49c5fb68a03c76e",
        nemotron,
    ),
    "oasst2-trees": (
        "OpenAssistant/oasst2",
        "apache-2.0",
        "179dd21fc55192153d94adb0e0ce8f69e222bf75",
        oasst_training,
    ),
    "orca-math": (
        "microsoft/orca-math-word-problems-200k",
        "mit",
        "29255d1770cc4eac66e5e7fa378cba542c026350",
        orca_math,
    ),
    "oss-instruct": (
        "bigcode/self-oss-instruct-sc2-exec-filter-50k",
        "odc-by",
        "356bb069eee815daa6e23e9a282eeefe1490ad44",
        oss_instruct,
    ),
    "pg19": (
        "emozilla/pg19",
        "apache-2.0; public-domain texts",
        "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4",
        pg19,
    ),
    "qasper": ("allenai/qasper", "cc-by-4.0", "qasper-train-dev-v0.3", qasper),
    "swe-rebench": (
        "nebius/SWE-rebench-openhands-trajectories",
        "cc-by-4.0",
        "35455389ab51bf5e2306bfd436ef72d0f98bf882",
        swe_rebench,
    ),
    "toolace": (
        "Team-ACE/ToolACE",
        "apache-2.0",
        "6bda777c88d21e5a204703c1ee45597a8fa4f734",
        toolace,
    ),
    "wildchat": (
        "allenai/WildChat-4.8M",
        "odc-by",
        "c827c6df8fcf008219ffaffa4d1dd77491099367",
        wildchat,
    ),
}


def validate_source(row: Record) -> Callable[[Path], Iterator[Record]]:
    if "source" in row:
        source = string(row["source"])
        if source.startswith("nemotron-") and source.removeprefix("nemotron-") in {
            "chat",
            "code",
            "stem",
            *NEMOTRON_LANGUAGES,
        }:
            kind = "nemotron"
        elif source == "oasst2":
            kind = "oasst2-trees"
        else:
            kind = source
    else:
        kind = string(row["kind"])
    entry = ADAPTERS.get(kind)
    if (
        entry is None
        or row.get("repository") != entry[0]
        or row.get("license") != entry[1]
        or row.get("revision") != entry[2]
    ):
        raise ValueError("unaudited retrain source or revision: " + kind)
    if "source" in row:
        approved_file(kind, string(row.get("source_sha256")))
    return entry[3]
