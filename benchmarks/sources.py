import ast
import json
import re
import tarfile
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, cast

from bitdraft.contracts import Record, number, record, sequence, string
from bitdraft.numerical.prompting import json_rows, parquet_rows
from bitdraft.records import identity


def text_field(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("source text field must be a string")
    return value


def candidate(
    source: str,
    key: str,
    group: str,
    category: str,
    subtype: str,
    messages: list[Record],
    tools: list[Record] | None = None,
) -> Record:
    return {
        "id": source + "-" + identity({"key": key})[:24],
        "source": source,
        "source_key": key,
        "group": source + ":" + group,
        "category": category,
        "subtype": subtype,
        "messages": messages,
        "tools": tools or [],
        "prior_use": "unknown",
    }


def legacy(root: Path) -> Iterator[Record]:
    for path in sorted((*root.glob("train-*.jsonl"), *root.glob("dev-*.jsonl"))):
        if ".index." in path.name:
            continue
        index = {string(row["id"]): row for row in json_rows(path.with_suffix(".index.jsonl"))}
        for row in json_rows(path):
            key = string(row["id"])
            meta = index[key]
            source = string(meta["source_id"])
            subtype = string(meta["category"])
            category = "code" if source == "magicoder" else "reasoning"
            if source == "dolly":
                if subtype in {"summarization", "closed_qa", "information_extraction"}:
                    category = "documents"
                elif subtype in {"creative_writing", "brainstorming"}:
                    category = "writing"
                else:
                    continue
            result = candidate(
                "legacy-" + source,
                key,
                string(meta.get("topic") or meta["group"]),
                category,
                subtype,
                [record(v) for v in sequence(row["messages"])],
            )
            result["prior_use"] = (
                "historical_train" if path.name.startswith("train-") else "consumed_dev"
            )
            result["inherited_role"] = "train" if path.name.startswith("train-") else "dev"
            result["aliases"] = [
                key,
                meta["group"],
                *([meta["topic"]] if meta.get("topic") else []),
            ]
            yield result


def ultrachat_label(first: str) -> tuple[str, str] | None:
    intro = first.split("\n", 1)[0][:400]
    lead = r"^(?:(?:can|could|would) you |please |i (?:want|need) you to )?"
    if re.search(
        lead + r"(?:translate\b|provide (?:me with )?(?:a )?translation\b)", intro, re.IGNORECASE
    ):
        request = re.split(
            r"Answer according to:|Generate according to:|Given the text:",
            intro,
            flags=re.IGNORECASE,
        )[0]
        if re.search(
            r"\b(?:into|to|in) (?:standard )?(?:english|spanish|french|german|italian|portuguese|russian|chinese|japanese|korean|arabic|hindi|dutch|polish|swedish|turkish|vietnamese|greek|hebrew)\b",
            request,
            re.IGNORECASE,
        ):
            return "writing", "translation"
        return None
    if re.search(
        lead
        + r"(?:(?:create|develop|design|make|plan|outline)\b.{0,100}\b(?:plan|schedule|itinerary|strategy)\b|(?:solve|answer|explain)\b.{0,80}\b(?:riddle|puzzle|logic problem)\b)",
        intro,
        re.IGNORECASE,
    ):
        return "reasoning", "non_arithmetic"
    if re.search(
        lead + r"(?:write|rewrite|revise|edit|compose|rephrase|draft)\b", intro, re.IGNORECASE
    ) and not re.search(
        r"\b(?:code|python|javascript|program|function|algorithm|sql|script)\b",
        intro,
        re.IGNORECASE,
    ):
        return "writing", "writing"
    return None


def ultrachat(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        messages = [record(v) for v in sequence(row["messages"])]
        users = [i for i, message in enumerate(messages) if message["role"] == "user"]
        if not users:
            continue
        key = string(row["prompt_id"])
        first = text_field(messages[0]["content"])
        if not first.strip():
            continue
        label = ultrachat_label(first)
        if label is not None:
            category, subtype = label
            yield candidate("ultrachat", key, key, category, subtype, messages[:1])
            continue
        if len(users) > 1:
            yield candidate(
                "ultrachat", key, key, "conversation", "followup", messages[: users[-1] + 1]
            )


def glaive(path: Path) -> Iterator[Record]:
    decoder = json.JSONDecoder()
    rows = sequence(cast(object, json.loads(path.read_text())))
    for index, value in enumerate(rows):
        row = record(value)
        text = string(row["system"])
        start = text.find("{")
        if start < 0:
            continue
        tools: list[Record] = []
        try:
            while start < len(text):
                definition, end = cast(tuple[object, int], decoder.raw_decode(text[start:]))
                tools.append({"type": "function", "function": record(definition)})
                start += end
                remaining = text[start:]
                next_start = remaining.find("{")
                if next_start < 0:
                    break
                start += next_start
        except (ValueError, TypeError):
            continue
        parts = cast(
            list[str],
            re.split(r"(?:^|\n{2,})(USER|ASSISTANT|FUNCTION RESPONSE):\s*", string(row["chat"])),
        )
        messages: list[Record] = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Use the supplied functions when appropriate.",
            }
        ]
        prefixes: dict[str, list[list[Record]]] = {
            "tool_request": [],
            "tool_result": [],
            "tool_abstention": [],
        }
        valid = True
        calls = 0
        for position in range(1, len(parts), 2):
            role = parts[position]
            content = parts[position + 1].replace("<|endoftext|>", "").strip()
            if not content:
                continue
            if role == "USER":
                messages.append({"role": "user", "content": content})
            elif role == "FUNCTION RESPONSE":
                if not calls:
                    valid = False
                    break
                messages.append(
                    {"role": "tool", "tool_call_id": "call_" + str(calls), "content": content}
                )
                prefixes["tool_result"].append(list(messages))
            elif content.startswith("<functioncall>"):
                try:
                    function = record(
                        cast(object, ast.literal_eval(content[len("<functioncall>") :].strip()))
                    )
                    arguments = function["arguments"]
                    parsed = (
                        record(cast(object, json.loads(arguments)))
                        if isinstance(arguments, str)
                        else record(arguments)
                    )
                    if (
                        function["name"] not in {record(tool["function"])["name"] for tool in tools}
                        or messages[-1]["role"] != "user"
                    ):
                        valid = False
                        break
                    prefixes["tool_request"].append(list(messages))
                    calls += 1
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_" + str(calls),
                                    "type": "function",
                                    "function": {
                                        "name": string(function["name"]),
                                        "arguments": parsed,
                                    },
                                }
                            ],
                        }
                    )
                except (ValueError, SyntaxError, KeyError, TypeError):
                    valid = False
                    break
            else:
                if messages[-1]["role"] == "user":
                    prefixes["tool_abstention"].append(list(messages))
                messages.append({"role": "assistant", "content": content})
        available = [key for key, values in prefixes.items() if values]
        if valid and available and tools:
            bucket = int(identity({"group": index, "seed": 8101})[:8], 16) % 10
            subtype = (
                "tool_request" if bucket < 7 else "tool_result" if bucket < 9 else "tool_abstention"
            )
            if not prefixes[subtype]:
                subtype = available[0]
            selected = prefixes[subtype][-1]
            yield candidate(
                "glaive",
                str(index),
                str(index),
                "structured",
                subtype,
                selected,
                tools,
            )


def qasper(path: Path) -> Iterator[Record]:
    yield from qasper_member(path, "qasper-train-v0.3.json", None)


def qasper_development(path: Path) -> Iterator[Record]:
    yield from qasper_member(path, "qasper-dev-v0.3.json", "dev")


def qasper_member(path: Path, member_name: str, inherited: str | None) -> Iterator[Record]:
    with tarfile.open(path, "r:gz") as archive:
        member = archive.getmember(member_name)
        source = archive.extractfile(member)
        if source is None:
            raise ValueError("missing QASPER training member")
        papers = record(cast(object, json.load(source)))
    for key, value in papers.items():
        paper = record(value)
        sections = [record(v) for v in sequence(paper["full_text"])]
        text = "\n\n".join(
            text_field(s["section_name"])
            + "\n"
            + "\n".join(text_field(p) for p in sequence(s["paragraphs"]))
            for s in sections
        )
        questions = sequence(paper["qas"])
        if not questions or not text:
            continue
        question = string(record(questions[0])["question"])
        title = string(paper["title"])
        content = (
            "Read the paper and answer the question using its evidence. State when the paper does not supply an answer.\n\n"
            + title
            + "\n\nAbstract:\n"
            + text_field(paper.get("abstract"))
            + "\n\n"
            + text
            + "\n\nQuestion: "
            + question
        )
        result = candidate(
            "qasper", key, key, "documents", "paper_qa", [{"role": "user", "content": content}]
        )
        if inherited is not None:
            result["inherited_role"] = inherited
        yield result


def commitpack(path: Path, *, repository_aliases: bool = False) -> Iterator[Record]:
    rows = list(json_rows(path))
    parents: dict[str, str] = {}

    def repositories(row: Record) -> list[str]:
        names = string(row["repos"]).split(",")
        if repository_aliases:
            names = [name.strip().lower() for name in names]
            if not all(names):
                raise ValueError("repository identity required")
        return sorted(set(names))

    def find(name: str) -> str:
        parents.setdefault(name, name)
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    for row in rows:
        names = repositories(row)
        for name in names:
            left, right = find(names[0]), find(name)
            parents[max(left, right)] = min(left, right)
    components: dict[str, list[str]] = {}
    if repository_aliases:
        for name in sorted(parents):
            components.setdefault(find(name), []).append("repository:" + name)
    for row in rows:
        old = text_field(row["old_contents"])
        if not old.strip():
            continue
        key = string(row["commit"])
        filename = string(row["old_file"])
        names = repositories(row)
        group = find(names[0])
        content = (
            "Edit the existing Python file to implement the following change. Return the updated code.\n\nChange:\n"
            + string(row["message"])
            + "\n\nFile: "
            + filename
            + "\n```python\n"
            + old
            + "\n```"
        )
        result = candidate(
            "commitpack",
            key + ":" + filename,
            group,
            "code",
            "editing",
            [{"role": "user", "content": content}],
        )
        result["source_license"] = row["license"]
        if repository_aliases:
            result["aliases"] = components[group]
            result["split"] = "repository:" + group
        yield result


def math_problems(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        problem = text_field(row["problem"]).strip()
        if not problem:
            continue
        key = identity({"problem": problem})
        result = candidate(
            "math",
            key,
            key,
            "reasoning",
            "competition_math",
            [{"role": "user", "content": problem}],
        )
        result["topic"] = string(row["type"])
        yield result


OASST2_AMBIGUOUS_PII = ContextVar("oasst2_ambiguous_pii", default=0)


def pii_flagged(value: object) -> bool:
    if isinstance(value, dict):
        value = record(value).get("value")
    if value is None:
        OASST2_AMBIGUOUS_PII.set(OASST2_AMBIGUOUS_PII.get() + 1)
        return True
    return number(value) > 0


def oasst2_flagged(row: Record) -> bool:
    if row.get("labels") is not None:
        labels = record(row["labels"])
        if "pii" in labels and pii_flagged(labels["pii"]):
            return True
        names, values = sequence(labels.get("name") or []), sequence(labels.get("value") or [])
        if len(names) != len(values) and "pii" in names:
            return pii_flagged(None)
        if any(
            name == "pii" and pii_flagged(value) for name, value in zip(names, values, strict=True)
        ):
            return True
    if row.get("detoxify") is not None:
        toxicity = record(row["detoxify"]).get("toxicity")
        return toxicity is not None and number(toxicity) > 0.5
    return False


def message_identity(row: Record) -> str:
    return string(row["message_id"])


def oasst2(path: Path) -> Iterator[Record]:
    rows = [
        row
        for row in parquet_rows(path)
        if row["lang"] == "en" and row["deleted"] is not True and row["review_result"] is not False
    ]
    children: dict[str, list[Record]] = {}
    for row in rows:
        if row["parent_id"] is not None:
            children.setdefault(string(row["parent_id"]), []).append(row)

    def rank(row: Record) -> tuple[int, str]:
        value = row.get("rank")
        return (value if isinstance(value, int) else 1 << 30), string(row["created_date"])

    for root in sorted(
        (row for row in rows if row["parent_id"] is None and row["role"] == "prompter"),
        key=message_identity,
    ):
        thread = [root]
        while True:
            replies = sorted(
                (
                    row
                    for row in children.get(string(thread[-1]["message_id"]), [])
                    if row["role"] == "assistant"
                ),
                key=rank,
            )
            if not replies:
                break
            prompts = sorted(
                (
                    row
                    for row in children.get(string(replies[0]["message_id"]), [])
                    if row["role"] == "prompter"
                ),
                key=rank,
            )
            if not prompts:
                break
            thread.extend((replies[0], prompts[0]))
        if any(oasst2_flagged(row) for row in thread):
            continue
        messages: list[Record] = [
            {
                "role": "user" if row["role"] == "prompter" else "assistant",
                "content": text_field(row["text"]),
            }
            for row in thread
        ]
        if any(not string(message["content"]).strip() for message in messages):
            continue
        label = ultrachat_label(string(messages[0]["content"]))
        category, subtype = (
            (label[0], label[1] if len(messages) == 1 else label[1] + "_followup")
            if label is not None and label[0] == "writing"
            else ("conversation", "followup" if len(messages) > 1 else "open_request")
        )
        key = string(root["message_tree_id"])
        yield candidate("oasst2", key, key, category, subtype, messages)
