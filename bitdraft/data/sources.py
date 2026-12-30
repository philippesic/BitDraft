import ast
import gzip
import json
import math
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
    "oasst1": {
        "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e": "data/train-00000-of-00001-b42a775f407cee45.parquet"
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
    "swe-hero": {
        "5149ba06dc7bcfe2fc01a20036e35cd535fde91840253c15bc070d95cf217be6": "data/train-00000-of-00014.parquet",
        "93eea922fc3b77176541ff51e4a7774a910332008c99a885ec9dfe6c3a501803": "data/train-00001-of-00014.parquet",
        "82fa1c11dcb959bf7442a013202a0e2d0e13b010fa8f43a8374961734759fc59": "data/train-00002-of-00014.parquet",
        "8951f4d4d2e3fc4c3355fbce296a774320be92d9a1a06fc4fe40ed5c9efca58a": "data/train-00003-of-00014.parquet",
        "a086aea4c6e1336612cbe33ed381913aa2b3af8833b8f6880fc6b10f3f8c7f3f": "data/train-00004-of-00014.parquet",
        "368086731fbc2be0325504dea98b2da246748a741bf7407c14a469334365519b": "data/train-00005-of-00014.parquet",
        "a74b60b8eacdf5fe57b77dc90bcaf7498fc936d762c73e741d681e4c5089eaff": "data/train-00006-of-00014.parquet",
        "c4cbe1709237ba81499de533b90d0007578797bebf61be571eba42f7bd88d123": "data/train-00007-of-00014.parquet",
        "b523c6f9db86fc289d872558210db619b2ab3736f0592fdb4c56449efb4adc26": "data/train-00008-of-00014.parquet",
        "e608a33f616ce1c5322c6e72981fc78cf9eb4e56ac3ccf8950099e2bfac299d3": "data/train-00009-of-00014.parquet",
        "bf5e920077bf721832ab9fc34d1ea9275ed4cb8b5a2355bff2b6b2f598c199de": "data/train-00010-of-00014.parquet",
        "2f80d4bdba8ca57af6f8740ebc6185c1d691afd39c92430a2cc18cadb58f0f8e": "data/train-00011-of-00014.parquet",
        "529244ce0c3465c022565e8c6eeb3ef3d6b2981cabfb76dbed4f02c4f782722d": "data/train-00012-of-00014.parquet",
        "936b195ed11b2b9be2e60cf9cb274dfc2f31d07745cbd6144658da988ce295a9": "data/train-00013-of-00014.parquet",
    },
    "swe-rebench": {
        "14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1": "trajectories.parquet"
    },
    "toolace": {"ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e": "data.json"},
    "toolace-multiturn": {
        "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e": "data.json"
    },
    "wildchat": {
        "8cafa7a6d3387f8f15edc77b98108cbd8dedca5a927dbdb626ec720a718bfb2b": "data/train-00002-of-00086.parquet",
        "b09ef3afceb329a0ff6696cda9312ed9b2a4cf5c7d2e0cb72829a3a2c14f101a": "data/train-00011-of-00086.parquet",
    },
}

COMPANIONS: dict[str, tuple[str, str]] = {
    "swe-hero": (
        "tools.json",
        "d0f46e87e8d6b6d4eef8c01d6add2674ecaaff1260e08df5a4c2b162824c593c",
    ),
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
CANONICAL_NEMOTRON_LICENSES: dict[str, str] = {
    "cc by 4.0": "cc-by-4.0",
    "cc-by-4.0": "cc-by-4.0",
    "odc-by": "odc-by",
    "odc by": "odc-by",
}
EXCLUDED_13_TRAIN_SOURCES = frozenset({"wildchat", "commitpack", "commitpackft"})
EXCLUDED_13_TRAIN_REPOSITORIES = frozenset({"allenai/wildchat-4.8m", "bigcode/commitpackft"})


def is_excluded_13_train_source(source: object, repository: object = None) -> bool:
    if isinstance(source, str) and source.strip().lower() in EXCLUDED_13_TRAIN_SOURCES:
        return True
    return (
        isinstance(repository, str) and repository.strip().lower() in EXCLUDED_13_TRAIN_REPOSITORIES
    )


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
        "Summarize the following excerpt from a book. Cover the main topics, events, and themes.\n\n",
    ),
    (
        "documents",
        "question",
        "Read the following excerpt from a book and explain its main subject, key arguments or developments, and supporting details.\n\n",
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
SHAREGPT_MULTITURN_ROLES = SHAREGPT_ROLES | {"assistant": "assistant", "tool": "tool"}
TOOLS_BLOCK = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)
AGENT_CONTEXT_CHARACTERS = (8000, 70000)
CONTROL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
CLOSED_MODEL_GENERATORS = re.compile(
    r"\b(?:claude|gpt-[345]|openai|anthropic|gemini|o1|o3|o4)\b", re.IGNORECASE
)
OASST2_AMBIGUOUS_PII: ContextVar[int] = ContextVar("oasst2_ambiguous_pii", default=0)


def has_control_tokens(messages: list[Record], tools: list[Record] | None = None) -> bool:
    for message in messages:
        for field in ("content", "name"):
            value = message.get(field)
            if isinstance(value, str) and any(token in value for token in CONTROL_TOKENS):
                return True
        if message.get("tool_calls"):
            serialized = json.dumps(message["tool_calls"], ensure_ascii=False)
            if any(token in serialized for token in CONTROL_TOKENS):
                return True
    if tools:
        serialized_tools = json.dumps(tools, ensure_ascii=False)
        if any(token in serialized_tools for token in CONTROL_TOKENS):
            return True
    return False


def _has_control_tokens(messages: list[Record]) -> bool:
    return has_control_tokens(messages)


_SENTENCE_END = re.compile(r"[.!?][\"'\)\]]*(?=\s)")


def _snap_excerpt(text: str, start: int, length: int) -> str:
    n = len(text)
    if start < 0 or start >= n or length <= 0:
        return ""
    s = start
    if s > 0:
        search_end = min(n, s + max(256, length // 10))
        window = text[s:search_end]
        para = window.find("\n\n")
        if para >= 0:
            s = s + para + 2
        else:
            sent = _SENTENCE_END.search(window)
            if sent is not None:
                s = s + sent.end()
            else:
                nl = window.find("\n")
                if nl >= 0:
                    s = s + nl + 1
                elif not text[s - 1].isspace():
                    while s < n and not text[s].isspace():
                        s += 1
        while s < n and text[s].isspace():
            s += 1
    if s >= n:
        return ""
    raw_end = min(n, s + length)
    e = raw_end
    if e < n:
        min_end = max(s + max(1, length // 2), raw_end - max(512, length // 5))
        tail = text[min_end:raw_end]
        para_idx = tail.rfind("\n\n")
        if para_idx >= 0:
            e = min_end + para_idx
        else:
            sent_matches = list(_SENTENCE_END.finditer(tail))
            if sent_matches:
                e = min_end + sent_matches[-1].end()
            else:
                nl_idx = tail.rfind("\n")
                if nl_idx >= 0:
                    e = min_end + nl_idx
                elif not text[e].isspace():
                    back = e
                    while back > s and not text[back - 1].isspace():
                        back -= 1
                    e = back
    return text[s:e].strip()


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
    *,
    source_license: str | None = None,
) -> Record:
    row: Record = {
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
    if source_license is not None:
        row["source_license"] = source_license
    return row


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
                source_license="apache-2.0",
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
            "qasper",
            key,
            key,
            "documents",
            "paper_qa",
            [{"role": "user", "content": content}],
            source_license="cc-by-4.0",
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
        row_license = string(row["license"])
        result["source_license"] = row_license
        result["repository_license"] = row_license
        result["repo_name"] = names[0]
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
        canonical_license = CANONICAL_NEMOTRON_LICENSES.get(string(row["license"]).strip().lower())
        if canonical_license is None:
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
        yield candidate(
            "nemotron-" + split,
            key,
            key,
            category,
            subtype,
            messages,
            source_license=canonical_license,
        )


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
            "wildchat",
            key,
            key,
            category,
            subtype,
            [{"role": "user", "content": first}],
            source_license="odc-by",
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


def _oasst_label_entry(node: Record, label: str) -> tuple[float | None, int | None]:
    raw_labels = node.get("labels")
    if not isinstance(raw_labels, dict):
        return None, None
    labels = record(raw_labels)
    if label in labels:
        entry = labels[label]
        if isinstance(entry, dict):
            item = record(entry)
            raw_val = item.get("value")
            raw_cnt = item.get("count")
            return (
                None if raw_val is None else number(raw_val),
                None if raw_cnt is None else int(number(raw_cnt)),
            )
        return (None if entry is None else number(entry)), None
    names = sequence(labels.get("name") or [])
    values = sequence(labels.get("value") or [])
    counts = sequence(labels.get("count") or [])
    for index, name in enumerate(names):
        if name == label:
            raw_val = values[index] if index < len(values) else None
            raw_cnt = counts[index] if index < len(counts) else None
            return (
                None if raw_val is None else number(raw_val),
                None if raw_cnt is None else int(number(raw_cnt)),
            )
    return None, None


def _pii_consensus_clear(node: Record) -> bool:
    value, count = _oasst_label_entry(node, "pii")
    return value == 0 and count is not None and count >= OASST2_MIN_PII_VOTES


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
                "oasst2",
                key,
                key,
                category,
                subtype,
                [{"role": "user", "content": text}],
                source_license="apache-2.0",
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
    fails_score, _ = _oasst_label_entry(node, "fails_task")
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


def _oasst_trees_from_parquet(path: Path) -> Iterator[tuple[str, Record]]:
    grouped: dict[str, list[Record]] = {}
    for row in parquet_rows(path):
        tree_id = string(row["message_tree_id"]).strip()
        if tree_id:
            grouped.setdefault(tree_id, []).append(row)
    for tree_id in sorted(grouped):
        rows = grouped[tree_id]
        if any(row.get("tree_state") not in (None, "ready_for_export") for row in rows):
            continue
        nodes: dict[str, Record] = {}
        roots: list[Record] = []
        valid = True
        for row in rows:
            msg_id = string(row["message_id"]).strip()
            if not msg_id or msg_id in nodes:
                valid = False
                break
            node: Record = dict(row) | {"replies": []}
            nodes[msg_id] = node
            if node.get("parent_id") is None:
                roots.append(node)
        if not valid or len(roots) != 1:
            continue
        for node in nodes.values():
            parent_id = node.get("parent_id")
            if parent_id is None:
                continue
            parent = nodes.get(string(parent_id))
            if parent is None:
                valid = False
                break
            cast(list[Record], parent["replies"]).append(node)
        if not valid:
            continue
        root = roots[0]
        visited: set[str] = set()
        pending = [root]
        while pending:
            current = pending.pop()
            cid = string(current["message_id"])
            if cid in visited:
                valid = False
                break
            visited.add(cid)
            pending.extend(cast(list[Record], current["replies"]))
        if valid and len(visited) == len(nodes):
            yield tree_id, root


def _best_human_branch(prompter: Record, language: str) -> list[Record] | None:
    best: list[Record] | None = None
    prompter_id = string(prompter["message_id"])
    replies = sorted(
        (record(v) for v in sequence(prompter.get("replies") or [])),
        key=lambda n: string(n.get("message_id", "")),
    )
    for reply in replies:
        if (
            not _reviewed_human(reply, "assistant", prompter_id)
            or reply.get("rank") != 0
            or text_field(reply.get("lang")).strip().lower() != language
        ):
            continue
        reply_id = string(reply["message_id"])
        followups = sorted(
            (record(v) for v in sequence(reply.get("replies") or [])),
            key=lambda n: string(n.get("message_id", "")),
        )
        for follow in followups:
            if (
                not _reviewed_human(follow, "prompter", reply_id)
                or text_field(follow.get("lang")).strip().lower() != language
            ):
                continue
            deeper = _best_human_branch(follow, language)
            branch = [prompter, reply, *(deeper if deeper is not None else [follow])]
            if best is None or len(branch) > len(best):
                best = branch
    return best


def _oasst_trees_from_gzip(path: Path) -> Iterator[tuple[str, Record]]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            tree = record(parse_json(line))
            yield string(tree["message_tree_id"]), record(tree["prompt"])


def oasst1(
    path: Path, *, require_multi_turn: bool = False, english_only: bool = False
) -> Iterator[Record]:
    trees = (
        _oasst_trees_from_gzip(path) if path.suffix == ".gz" else _oasst_trees_from_parquet(path)
    )
    for tree_id, root in trees:
        if flagged_tree(root) or not _reviewed_human(root, "prompter", None):
            continue
        language = text_field(root.get("lang")).strip().lower()
        if not language or (english_only and language != "en"):
            continue
        root_text = text_field(root.get("text")).strip()
        if not root_text:
            continue
        category, subtype = (
            chat_label(root_text) if language == "en" else ("multilingual", language)
        )
        branch = _best_human_branch(root, language)
        if branch is not None:
            ids = [string(node["message_id"]) for node in branch]
            if len(set(ids)) != len(ids):
                continue
            messages: list[Record] = [
                {
                    "role": "user" if node.get("role") == "prompter" else "assistant",
                    "content": text_field(node.get("text")).strip(),
                }
                for node in branch
            ]
            if _has_control_tokens(messages):
                continue
            row = candidate(
                "oasst1",
                tree_id,
                tree_id,
                category,
                subtype,
                messages,
                source_license="apache-2.0",
            )
            row["branch"] = ids
            row["aliases"] = ids
            yield row
        elif not require_multi_turn:
            single_messages: list[Record] = [{"role": "user", "content": root_text}]
            if _has_control_tokens(single_messages):
                continue
            row = candidate(
                "oasst1",
                tree_id,
                tree_id,
                category,
                subtype,
                single_messages,
                source_license="apache-2.0",
            )
            row["aliases"] = [string(root["message_id"])]
            yield row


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
            "aya",
            key,
            key,
            "multilingual",
            language.lower(),
            [{"role": "user", "content": text}],
            source_license="apache-2.0",
        )


def gsm8k(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["question"]).strip()
        key = canonical_identity({"gsm8k": text})
        yield candidate(
            "gsm8k",
            key,
            key,
            "reasoning",
            "arithmetic",
            [{"role": "user", "content": text}],
            source_license="mit",
        )


def orca_math(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["question"]).strip()
        if not text:
            continue
        key = canonical_identity({"orca-math": text})
        yield candidate(
            "orca-math",
            key,
            key,
            "reasoning",
            "arithmetic",
            [{"role": "user", "content": text}],
            source_license="mit",
        )


def oss_instruct(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        text = text_field(row["instruction"]).strip()
        if not text:
            continue
        key = canonical_identity({"oss-instruct": text})
        yield candidate(
            "oss-instruct",
            key,
            key,
            "code",
            "generation",
            [{"role": "user", "content": text}],
            source_license="odc-by",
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
        excerpt = _snap_excerpt(text, start, characters)
        if len(excerpt) < PG19_CHARACTERS[0] // 3:
            continue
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
            source_license="apache-2.0; public-domain texts",
        )


def govreport(path: Path) -> Iterator[Record]:
    for row in parquet_rows(path):
        report = text_field(row["report"])
        key = canonical_identity({"govreport": report[:2000]})
        choice = int(key[:4], 16)
        characters = GOVREPORT_CHARACTERS[choice % len(GOVREPORT_CHARACTERS)]
        category, subtype, instruction = GOVREPORT_TASKS[(choice // 7) % len(GOVREPORT_TASKS)]
        excerpt = _snap_excerpt(report, 0, characters)
        if len(excerpt) < 4000:
            continue
        yield candidate(
            "govreport",
            key,
            key,
            category,
            subtype,
            [{"role": "user", "content": instruction + excerpt}],
            source_license="US government works",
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


def _is_json_value(value: object) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json_value(v) for k, v in value.items())
    return False


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    quote: str | None = None
    escaped = False
    for ch in text:
        if escaped:
            current.append(ch)
            escaped = False
        elif quote is not None:
            current.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        else:
            if ch in ('"', "'"):
                quote = ch
                current.append(ch)
            elif ch in "([{":
                depth += 1
                current.append(ch)
            elif ch in ")]}":
                depth -= 1
                current.append(ch)
            elif ch == sep and depth == 0:
                parts.append("".join(current).strip())
                current = []
            else:
                current.append(ch)
    if quote is not None or depth != 0:
        raise ValueError("unbalanced delimiters")
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_toolace_literal(raw: str) -> object:
    try:
        value = cast(object, json.loads(raw, parse_constant=_reject_constant))
    except ValueError:
        value = cast(object, ast.literal_eval(raw))
    if not _is_json_value(value):
        raise ValueError("unsupported tool argument literal")
    return value


def _parse_toolace_calls(text: str, tool_names: list[str]) -> list[tuple[str, Record]] | None:
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    inner = stripped[1:-1].strip()
    if not inner:
        return None
    ordered = sorted(tool_names, key=len, reverse=True)
    calls: list[tuple[str, Record]] = []
    pos = 0
    length = len(inner)
    while pos < length:
        while pos < length and inner[pos] in " \t\r\n,":
            pos += 1
        if pos >= length:
            break
        matched: tuple[str, int] | None = None
        for name in ordered:
            if inner.startswith(name, pos):
                after = pos + len(name)
                while after < length and inner[after] in " \t":
                    after += 1
                if after < length and inner[after] == "(":
                    matched = (name, after)
                    break
        if matched is None:
            return None
        name, lparen = matched
        depth = 0
        quote: str | None = None
        escaped = False
        idx = lparen
        while idx < length:
            ch = inner[idx]
            if escaped:
                escaped = False
            elif quote is not None:
                if ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            else:
                if ch in ('"', "'"):
                    quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
            idx += 1
        if depth != 0 or idx >= length or inner[idx] != ")":
            return None
        arg_str = inner[lparen + 1 : idx].strip()
        args: Record = {}
        if arg_str:
            try:
                items = _split_top_level(arg_str, ",")
            except ValueError:
                return None
            for item in items:
                eq = item.find("=")
                if eq <= 0:
                    return None
                key = item[:eq].strip()
                val_raw = item[eq + 1 :].strip()
                try:
                    args[key] = _parse_toolace_literal(val_raw)
                except (ValueError, SyntaxError):
                    return None
        calls.append((name, args))
        pos = idx + 1
    return calls or None


def _parse_toolace_multiturn(
    turns: list[Record], tools: list[Record]
) -> dict[str, list[list[Record]]]:
    tool_names = [string(record(tool["function"])["name"]) for tool in tools]
    messages: list[Record] = []
    prefixes: dict[str, list[list[Record]]] = {"tool_result": [], "tool_followup": []}
    calls = 0
    for turn in turns:
        role = SHAREGPT_MULTITURN_ROLES.get(string(turn.get("from", "")))
        if role is None or role == "system":
            continue
        content = text_field(turn.get("value")).strip()
        if not content:
            continue
        if role == "user":
            messages.append({"role": "user", "content": content})
            if len(messages) > 1:
                prefixes["tool_followup"].append(list(messages))
        elif role == "assistant":
            if not messages or messages[-1]["role"] not in {"user", "tool"}:
                return {}
            parsed_calls = _parse_toolace_calls(content, tool_names)
            if parsed_calls is not None:
                turn_calls: list[Record] = []
                for name, arguments in parsed_calls:
                    calls += 1
                    turn_calls.append(
                        {
                            "id": "call_" + str(calls),
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    )
                messages.append({"role": "assistant", "content": "", "tool_calls": turn_calls})
            else:
                messages.append({"role": "assistant", "content": content})
        elif role == "tool":
            if (
                not messages
                or messages[-1]["role"] != "assistant"
                or not messages[-1].get("tool_calls")
            ):
                return {}
            pending_calls = [record(c) for c in sequence(messages[-1]["tool_calls"])]
            try:
                raw_results = parse_json(content)
            except ValueError:
                return {}
            result_items = sequence(raw_results) if isinstance(raw_results, list) else [raw_results]
            if len(result_items) != len(pending_calls):
                return {}
            for call_entry, result_item in zip(pending_calls, result_items, strict=True):
                result_text = (
                    result_item
                    if isinstance(result_item, str)
                    else json.dumps(result_item, ensure_ascii=False)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": string(call_entry["id"]),
                        "content": result_text,
                    }
                )
            prefixes["tool_result"].append(list(messages))
    return prefixes


def sharegpt_tools(
    source: str, rows: list[Record], *, multi_turn: bool = False
) -> Iterator[Record]:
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
        first_key = canonical_identity({source: messages, "tools": tools})
        families = tool_families(tools)
        if not multi_turn:
            item = candidate(
                source,
                first_key,
                first_key,
                "tools",
                "tool_request",
                messages,
                tools,
                source_license="apache-2.0",
            )
            item["split"] = families[0]
            item["aliases"] = families
            yield item
            continue
        chosen_messages: list[Record] | None = None
        subtype = "tool_request"
        if len(turns) > 2:
            prefixes = _parse_toolace_multiturn(turns, tools)
            available = [name for name, values in prefixes.items() if values]
            if available:
                bucket = int(canonical_identity({"group": first_key, "seed": 8101})[:8], 16) % 10
                preferred = "tool_result" if bucket < 7 else "tool_followup"
                subtype = preferred if prefixes.get(preferred) else available[0]
                candidate_messages = prefixes[subtype][-1]
                if not has_control_tokens(candidate_messages, tools):
                    chosen_messages = candidate_messages
        if chosen_messages is not None and len(chosen_messages) > 1:
            first_id = source + "-" + canonical_identity({"key": first_key})[:24]
            key = canonical_identity({source: chosen_messages, "tools": tools})
            item = candidate(
                source,
                key,
                first_key,
                "tools",
                subtype,
                chosen_messages,
                tools,
                source_license="apache-2.0",
            )
            item["split"] = families[0]
            item["aliases"] = [*families, first_id, first_key]
            item["turn_count"] = len(chosen_messages)
            yield item
        else:
            item = candidate(
                source,
                first_key,
                first_key,
                "tools",
                "tool_request",
                messages,
                tools,
                source_license="apache-2.0",
            )
            item["split"] = families[0]
            item["aliases"] = families
            item["turn_count"] = 1
            yield item


def json_list(path: Path) -> list[Record]:
    return [record(v) for v in sequence(parse_json(path.read_text(encoding="utf-8")))]


def hermes(path: Path) -> Iterator[Record]:
    yield from sharegpt_tools("hermes", json_list(path))


def toolace(path: Path, *, multi_turn: bool = False) -> Iterator[Record]:
    yield from sharegpt_tools("toolace", json_list(path), multi_turn=multi_turn)


def toolace_multiturn(path: Path) -> Iterator[Record]:
    yield from toolace(path, multi_turn=True)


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


def _parse_openhands_tools(raw: object) -> list[Record]:
    if isinstance(raw, str):
        raw = parse_json(raw)
    return [record(v) for v in sequence(raw)]


def _openhands_trajectories(
    path: Path,
    source: str,
    *,
    require_history: bool = False,
    issue_alias: bool = False,
    reject_control_tokens: bool = False,
    reject_closed_generators: bool = False,
) -> Iterator[Record]:
    tools_path = path.parent / "tools.json"
    default_tools = json_list(tools_path) if tools_path.is_file() else None
    for row in parquet_rows(path):
        if reject_closed_generators:
            generator = " ".join(
                text_field(row.get(field))
                for field in ("generator", "model", "model_name")
                if row.get(field) is not None
            )
            if generator and CLOSED_MODEL_GENERATORS.search(generator):
                continue
        row_tools = row.get("tools")
        tools = _parse_openhands_tools(row_tools) if row_tools else default_tools
        if not tools:
            raise ValueError("missing OpenHands tools definition for " + source)
        raw_repo = row.get("repo") if row.get("repo") is not None else row.get("repository")
        repository = string(raw_repo).strip()
        if not repository:
            continue
        raw_steps = (
            row.get("trajectory") if row.get("trajectory") is not None else row.get("messages")
        )
        if isinstance(raw_steps, str):
            raw_steps = parse_json(raw_steps)
        steps = [record(v) for v in sequence(raw_steps)]
        messages: list[Record] = []
        cuts: list[int] = []
        pending_calls: list[str] = []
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
                if isinstance(calls, str) and calls.strip():
                    calls = parse_json(calls)
                if calls:
                    parsed_calls = [openhands_call(v) for v in sequence(calls)]
                    message["tool_calls"] = parsed_calls
                    pending_calls = [string(call["id"]) for call in parsed_calls]
                else:
                    pending_calls.clear()
                messages.append(message)
            elif role == "tool":
                call_id = text_field(step.get("tool_call_id"))
                if not call_id and pending_calls:
                    call_id = pending_calls.pop(0)
                messages.append(
                    {
                        "role": "tool",
                        "content": content,
                        "tool_call_id": call_id,
                    }
                )
            elif role in {"system", "user"}:
                pending_calls.clear()
                messages.append({"role": role, "content": content})
            size += len(content)
        if not cuts:
            continue
        instance = string(row["instance_id"]).strip()
        if not instance:
            continue
        cut = cuts[int(canonical_identity({"cut": instance})[:4], 16) % len(cuts)]
        trimmed = messages[:cut]
        if reject_control_tokens and has_control_tokens(trimmed, tools):
            continue
        candidate_row = candidate(
            source,
            instance,
            instance,
            "agentic",
            "session_turn",
            trimmed,
            tools,
            source_license="cc-by-4.0",
        )
        repo_alias = "repository:" + repository.lower()
        candidate_row["aliases"] = (
            [repo_alias, "issue:" + instance.lower()] if issue_alias else [repo_alias]
        )
        candidate_row["split"] = repo_alias
        candidate_row["repo_name"] = repository
        candidate_row["trajectory_sha256"] = canonical_identity(steps)
        candidate_row["cut"] = cut
        if row.get("license") is not None:
            candidate_row["repository_license"] = string(row["license"])
        yield candidate_row


def swe_rebench(path: Path, *, require_history: bool = False) -> Iterator[Record]:
    yield from _openhands_trajectories(
        path,
        "swe-rebench",
        require_history=require_history,
        issue_alias=require_history,
    )


def swe_rebench_training(path: Path) -> Iterator[Record]:
    yield from swe_rebench(path, require_history=True)


def swe_hero(path: Path, *, require_history: bool = False) -> Iterator[Record]:
    yield from _openhands_trajectories(
        path,
        "swe-hero",
        require_history=require_history,
        issue_alias=True,
        reject_control_tokens=True,
        reject_closed_generators=True,
    )


def swe_hero_training(path: Path) -> Iterator[Record]:
    yield from swe_hero(path, require_history=True)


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
    "oasst1": (
        "OpenAssistant/oasst1",
        "apache-2.0",
        "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        oasst1,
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
    "swe-hero": (
        "nvidia/SWE-Hero-openhands-trajectories",
        "cc-by-4.0",
        "150bc119e52c647216fce285fd801f16b6fd745b",
        swe_hero_training,
    ),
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
    "toolace-multiturn": (
        "Team-ACE/ToolACE",
        "apache-2.0",
        "6bda777c88d21e5a204703c1ee45597a8fa4f734",
        toolace_multiturn,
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
