import ast
import gzip
import json
import re
import tarfile
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import cast

from bitdraft.data.protection import canonical_identity, tool_families
from bitdraft.data.tokenizer import json_rows, parquet_rows
from bitdraft.io import (
    Record,
    number,
    parse_json,
    record,
    sequence,
    sha256_file,
    string,
)

TRAINING_FILES: dict[str, dict[str, str]] = {
    "aya": {
        "51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06": "data/train-00000-of-00001.parquet"
    },
    "commitpack": {
        "d167da37e1058371c48e057cd8815d03700c867dd8bcf58e61420d4dcd288d73": "data/python/data.jsonl"
    },
    "glaive": {
        "e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad": "glaive-function-calling-v2.json"
    },
    "govreport": {
        "ce7786d8626c94c58163b195b6d4c6ddaa01ff0a9c3574ac21399ae56c3dd3a3": "document/train-00001-of-00002.parquet"
    },
    "gsm8k": {
        "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d": "main/train-00000-of-00001.parquet"
    },
    "hermes": {
        "fb2df9fe3f295dfd65b223c2dbf04d6b90006357d737f8f8927749f0bea09527": "func-calling-singleturn.json"
    },
    "nemotron": {
        "04a8f69fec8989ebf95a598902b242412f43acc140b2333e8b570e4c0605a959": "data/stem-00001-of-00002.parquet",
        "07ea5d70a45c298c38fd518ecb8f4d8834b83ca58cff93f0f10a91874302b6f4": "data/chat-00009-of-00012.parquet",
        "13f27d0c2e84e60c22641ad7ffbeb6117ea1e7be24de12546e768db9e82fae3f": "data/code-00001-of-00002.parquet",
    },
    "oasst2-trees": {
        "7a886a16ccfc1173c4f00a6897523e3c95b2785a86ee44a18a98f4f2807ee29b": "2023-11-05_oasst2_ready.trees.jsonl.gz"
    },
    "orca-math": {
        "38513af71b04e2f710c6cd98f750bf72a87b7a4da1804caaa76f898585c1cfaf": "data/train-00000-of-00001.parquet"
    },
    "oss-instruct": {
        "7bd6092e9940aedebe31f7049c460ba1549a920de5cb4b9bb36b0093cd51fc93": "data/train-00000-of-00001.parquet"
    },
    "pg19": {
        "646d8e8dbe535cbdbab611463a446c32852ee570731635a7109232d34c702bcf": "data/train-00012-of-00023-78d820574bddc6bb.parquet"
    },
    "qasper": {
        "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a": "qasper-train-dev-v0.3.tgz"
    },
    "swe-rebench": {
        "14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1": "trajectories.parquet"
    },
    "toolace": {"ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e": "data.json"},
    "wildchat": {
        "8cafa7a6d3387f8f15edc77b98108cbd8dedca5a927dbdb626ec720a718bfb2b": "data/train-00002-of-00086.parquet",
        "b09ef3afceb329a0ff6696cda9312ed9b2a4cf5c7d2e0cb72829a3a2c14f101a": "data/train-00011-of-00086.parquet",
    },
}

COMPANIONS: dict[str, tuple[str, str]] = {
    "swe-rebench": (
        "tools.json",
        "d13c473da05d5cd18f6d2fb23146015585f4159fb64cb819fdc9dd8948caae9d",
    ),
    "oasst2-trees": (
        "train.parquet",
        "9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1",
    ),
}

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
SHAREGPT_ROLES = {"system": "system", "human": "user", "user": "user", "gpt": "assistant"}
TOOLS_BLOCK = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)
AGENT_CONTEXT_CHARACTERS = (8000, 70000)
OASST2_AMBIGUOUS_PII: ContextVar[int] = ContextVar("oasst2_ambiguous_pii", default=0)


def _unique_pairs(pairs: list[tuple[str, object]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def _reject_constant(token: str) -> object:
    raise ValueError("nonfinite JSON constant: " + token)


def approved_file(kind: str, digest: str) -> str:
    name = TRAINING_FILES.get(kind, {}).get(digest)
    if name is None:
        raise ValueError("unapproved training file or split for " + kind)
    return name


def verify_companion(kind: str, folder: Path) -> None:
    if kind in COMPANIONS:
        name, digest = COMPANIONS[kind]
        target = folder / name
        if not target.is_file() or sha256_file(target) != digest:
            raise ValueError("unapproved training companion for " + kind)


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
        "id": source + "-" + canonical_identity({"key": key})[:24],
        "source": source,
        "source_key": key,
        "group": source + ":" + group,
        "category": category,
        "subtype": subtype,
        "messages": messages,
        "tools": tools or [],
        "prior_use": "unknown",
    }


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


def glaive(path: Path) -> Iterator[Record]:
    decoder = json.JSONDecoder()
    rows = sequence(parse_json(path.read_text(encoding="utf-8")))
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
                        record(parse_json(arguments))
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
            bucket = int(canonical_identity({"group": index, "seed": 8101})[:8], 16) % 10
            subtype = (
                "tool_request" if bucket < 7 else "tool_result" if bucket < 9 else "tool_abstention"
            )
            if not prefixes[subtype]:
                subtype = available[0]
            yield candidate(
                "glaive",
                str(index),
                str(index),
                "structured",
                subtype,
                prefixes[subtype][-1],
                tools,
            )


def qasper(path: Path) -> Iterator[Record]:
    with tarfile.open(path, "r:gz") as archive:
        member = archive.getmember("qasper-train-v0.3.json")
        source = archive.extractfile(member)
        if source is None:
            raise ValueError("missing QASPER training member")
        papers = record(parse_json(source.read().decode("utf-8")))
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
        yield candidate(
            "qasper", key, key, "documents", "paper_qa", [{"role": "user", "content": content}]
        )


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


def pii_flagged(value: object) -> bool:
    if isinstance(value, dict):
        value = record(value).get("value")
    if value is None:
        OASST2_AMBIGUOUS_PII.set(OASST2_AMBIGUOUS_PII.get() + 1)
        return True
    return number(value) > 0


OASST2_BLOCKED_LABELS = frozenset(
    {"pii", "spam", "hate_speech", "sexual_content", "not_appropriate", "lang_mismatch"}
)
OASST2_LIKERT_LABELS = frozenset({"toxicity", "violence"})
OASST2_MIN_PII_VOTES = 2


def _label_score(value: object) -> float | None:
    if isinstance(value, dict):
        raw = record(value).get("value")
        return None if raw is None else number(raw)
    if value is None:
        return None
    return number(value)


def oasst2_flagged(row: Record) -> bool:
    if row.get("labels") is not None:
        labels = record(row["labels"])
        if "pii" in labels and pii_flagged(labels["pii"]):
            return True
        for name in OASST2_BLOCKED_LABELS - {"pii"}:
            if name in labels:
                score = _label_score(labels[name])
                if score is not None and score > 0:
                    return True
        for name in OASST2_LIKERT_LABELS:
            if name in labels:
                score = _label_score(labels[name])
                if score is not None and score > 0.5:
                    return True
        names, values = sequence(labels.get("name") or []), sequence(labels.get("value") or [])
        if len(names) != len(values) and "pii" in names:
            return pii_flagged(None)
        for label_name, value in zip(names, values, strict=True):
            if label_name == "pii" and pii_flagged(value):
                return True
            if label_name in OASST2_BLOCKED_LABELS - {"pii"}:
                score = _label_score(value)
                if score is not None and score > 0:
                    return True
            if label_name in OASST2_LIKERT_LABELS:
                score = _label_score(value)
                if score is not None and score > 0.5:
                    return True
    if row.get("detoxify") is not None:
        toxicity = record(row["detoxify"]).get("toxicity")
        return toxicity is not None and number(toxicity) > 0.5
    return False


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


def _pii_consensus_clear(node: Record) -> bool:
    pii = record(record(node.get("labels") or {}).get("pii") or {})
    return pii.get("value") == 0 and number(pii.get("count", 0)) >= OASST2_MIN_PII_VOTES


def oasst2_trees(path: Path) -> Iterator[Record]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            tree = record(parse_json(line))
            prompt = record(tree["prompt"])
            if (
                flagged_tree(prompt)
                or prompt.get("review_result") is not True
                or prompt.get("deleted") is True
                or not _pii_consensus_clear(prompt)
            ):
                continue
            text = text_field(prompt.get("text")).strip()
            if not text:
                continue
            language = text_field(prompt.get("lang"))
            category, subtype = chat_label(text) if language == "en" else ("multilingual", language)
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


def _reviewed_human(node: Record, role: str, parent: str | None) -> bool:
    labels = record(node.get("labels") or {})
    fails_score = _label_score(labels["fails_task"]) if "fails_task" in labels else None
    return (
        node.get("parent_id") == parent
        and node.get("role") == role
        and node.get("synthetic") is False
        and node.get("model_name") is None
        and node.get("review_result") is True
        and node.get("deleted") is False
        and _pii_consensus_clear(node)
        and (fails_score is None or fails_score <= 0)
        and bool(text_field(node.get("text")).strip())
    )


def reviewed_branches(path: Path, roots: dict[str, Record]) -> Iterator[Record]:
    kind = "oasst2-trees"
    approved_file(kind, sha256_file(path))
    verify_companion(kind, path.parent)
    members = {
        string(r["message_id"]): string(r["message_tree_id"])
        for r in parquet_rows(path.parent / "train.parquet", ["message_id", "message_tree_id"])
    }
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in stream:
            tree = record(parse_json(line))
            key = string(tree["message_tree_id"])
            if key not in roots:
                continue
            root = record(tree["prompt"])
            if flagged_tree(root) or not _reviewed_human(root, "prompter", None):
                continue
            for value in sequence(root["replies"]):
                reply = record(value)
                if (
                    not _reviewed_human(reply, "assistant", string(root["message_id"]))
                    or reply.get("rank") != 0
                ):
                    continue
                for child in sequence(reply["replies"]):
                    follow = record(child)
                    if not _reviewed_human(follow, "prompter", string(reply["message_id"])):
                        continue
                    ids = [string(n["message_id"]) for n in (root, reply, follow)]
                    if len(set(ids)) != 3 or not all(members.get(i) == key for i in ids):
                        continue
                    row = roots[key]
                    messages = [
                        {"role": role, "content": string(n["text"]).strip()}
                        for role, n in (("user", root), ("assistant", reply), ("user", follow))
                    ]
                    if (
                        row["messages"] != messages[:1]
                        or row["source_key"] != key
                        or row["source"] != "oasst2"
                    ):
                        raise ValueError("wrong OpenAssistant branch root")
                    yield row | {"branch": ids, "aliases": ids, "messages": messages}
    verify_companion(kind, path.parent)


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
        key = canonical_identity({"aya": text})
        yield candidate(
            "aya", key, key, "multilingual", language.lower(), [{"role": "user", "content": text}]
        )


def gsm8k(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["question"]).strip()
        key = canonical_identity({"gsm8k": text})
        yield candidate(
            "gsm8k", key, key, "reasoning", "arithmetic", [{"role": "user", "content": text}]
        )


def orca_math(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["question"]).strip()
        if not text:
            continue
        key = canonical_identity({"orca-math": text})
        yield candidate(
            "orca-math", key, key, "reasoning", "arithmetic", [{"role": "user", "content": text}]
        )


def oss_instruct(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["instruction"]).strip()
        if not text:
            continue
        key = canonical_identity({"oss-instruct": text})
        yield candidate(
            "oss-instruct", key, key, "code", "generation", [{"role": "user", "content": text}]
        )


def pg19(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["text"])
        book = text_field(row.get("short_book_title")) or canonical_identity({"pg19": text[:200]})
        start = len(text) // 3
        lengths = [length for length in PG19_CHARACTERS if length <= len(text) - start]
        if not lengths:
            if len(text) - start < PG19_CHARACTERS[0] // 2:
                continue
            lengths = [PG19_CHARACTERS[0]]
        index = int(canonical_identity({"book": book})[:8], 16) % len(lengths)
        characters = lengths[index]
        excerpt = text[start : start + characters]
        category, subtype, instruction = PG19_TASKS[
            int(canonical_identity({"book": book, "length": characters})[:4], 16) % len(PG19_TASKS)
        ]
        yield candidate(
            "pg19",
            book + ":" + str(index),
            book,
            category,
            subtype,
            [{"role": "user", "content": instruction + excerpt}],
        )


def govreport(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        report = text_field(row["report"])
        key = canonical_identity({"govreport": report[:2000]})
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
    decoder = json.JSONDecoder(object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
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
        key = canonical_identity({source: messages, "tools": tools})
        item = candidate(source, key, key, "tools", "tool_request", messages, tools)
        families = tool_families(tools)
        item["split"] = families[0]
        item["aliases"] = families
        yield item


def json_list(path: Path) -> list[Record]:
    return [record(v) for v in sequence(parse_json(path.read_text(encoding="utf-8")))]


def hermes(path: Path) -> Iterator[Record]:
    yield from sharegpt_tools("hermes", json_list(path))


def toolace(path: Path) -> Iterator[Record]:
    yield from sharegpt_tools("toolace", json_list(path))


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


def swe_rebench(path: Path, *, require_history: bool = False) -> Iterator[Record]:
    tools = json_list(path.parent / "tools.json")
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
                if AGENT_CONTEXT_CHARACTERS[0] <= size <= AGENT_CONTEXT_CHARACTERS[1] and (
                    not require_history or len(messages) > 2
                ):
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
        cut = cuts[int(canonical_identity({"cut": instance})[:4], 16) % len(cuts)]
        candidate_row = candidate(
            "swe-rebench", instance, instance, "agentic", "session_turn", messages[:cut], tools
        )
        candidate_row["aliases"] = ["repository:" + repository.lower()]
        candidate_row["split"] = "repository:" + repository.lower()
        yield candidate_row


def swe_rebench_training(path: Path) -> Iterator[Record]:
    yield from swe_rebench(path, require_history=True)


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
        swe_rebench_training,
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
