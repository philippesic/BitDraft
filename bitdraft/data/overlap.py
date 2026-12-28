import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import lru_cache

from bitdraft.data.protection import canonical_identity, code_tokens, tool_families
from bitdraft.io import Record, canonical_json, record, sequence, sha256_bytes, string

OPENHANDS = "306a37cab04b93bcc62841c2e2b80443924644572059bb949764d5af55a70ef4"
FAMILY = (
    "id",
    "group",
    "split",
    "source_key",
    "message_tree_id",
    "tree_id",
    "message_id",
    "parent_id",
    "root_id",
    "conversation_root",
    "conversation_tree_id",
    "branch_id",
    "document_key",
    "issue_key",
    "split_family",
    "conversation_id",
    "document_id",
    "doc_id",
    "paper_id",
    "issue_id",
    "instance_id",
    "repo",
    "repository_id",
    "trajectory_sha256",
    "token_sha256",
)
STOP = frozenset(
    "about after before could create explain following given have into make please should that their there these this what when where which will with would write your".split()
)


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def aliases(value: str) -> set[str]:
    key = normalize(value)
    names = {key}
    if key.startswith(
        ("repository:", "commitpack:", "swe-rebench:", "document:", "issue:", "tree:")
    ):
        key = key.split(":", 1)[1]
        names.add(key)
    key = re.sub(r"^(?:https?://)?(?:www\.)?github\.com/", "", key).rstrip("/").removesuffix(".git")
    issue = re.fullmatch(r"([\w.-]+?)(?:__|/)([\w.-]+?)(?:-|#|/issues/|/pull/)(\d+)", key)
    if issue:
        repo = issue[1] + "/" + issue[2]
        names.update({repo, repo + "#" + issue[3]})
    names.add(key)
    return names


def identities(row: Record) -> set[str]:
    names: set[str] = set()
    for fields in (row, row.get("ancestry"), row.get("source_row")):
        if not isinstance(fields, dict):
            continue
        data = record(fields)
        for field in FAMILY:
            if data.get(field) is not None:
                names.update(aliases(string(data[field])))
        for field in (
            "aliases",
            "branch",
            "message_ids",
            "ancestors",
            "parents",
            "repository_aliases",
            "document_ids",
        ):
            for item in sequence(data.get(field, [])):
                names.update(aliases(string(item)))
        if "repository" in data and "source_sha256" not in data:
            names.update(aliases(string(data["repository"])))
    for v in sequence(row.get("messages", [])):
        message = record(v)
        for k in ("message_id", "parent_id", "message_tree_id", "conversation_id", "tree_id", "id"):
            if message.get(k) is not None:
                names.update(aliases(string(message[k])))
    tools = [record(v) for v in sequence(row.get("tools", []))]
    if tools and canonical_identity(tools) != OPENHANDS:
        names.update(tool_families(tools))
        for tool in tools:
            function = record(tool.get("function", tool))
            if "name" in function:
                names.add("function:" + normalize(string(function["name"])))
                names.add(
                    "function-schema:"
                    + canonical_identity(
                        [normalize(string(function["name"])), function.get("parameters")]
                    )
                )
    if "messages" in row:
        names.add(canonical_identity(row["messages"]))
    if "tokens" in row:
        names.add(canonical_identity({"tokens": row["tokens"]}))
    return names


def fragments(value: object) -> Iterable[str]:
    if isinstance(value, str) and value.strip():
        yield value
    if isinstance(value, dict):
        for item in record(value).values():
            yield from fragments(item)
    if isinstance(value, list):
        for item in sequence(value):
            yield from fragments(item)


def passages(row: Record) -> set[str]:
    parts: list[str] = []
    turns: set[str] = set()
    for value in sequence(row.get("messages", [])):
        message = record(value)
        for text in fragments(message.get("content")):
            parts.append(text)
            turns.add(text)
            turns.update(re.findall(r"<issue_description>(.*?)</issue_description>", text, re.S))
        if message.get("tool_calls"):
            turns.add(canonical_json(message["tool_calls"]).decode())
            turns.update(fragments(message["tool_calls"]))
    for key in (
        "text",
        "context",
        "document",
        "fixture",
        "followup",
        "answer",
        "response",
        "generated",
        "prompt",
        "passage",
        "contexts",
        "references",
        "documents",
    ):
        for text in fragments(row.get(key)):
            turns.add(text)
            parts.append(text)
    if row.get("tools") and canonical_identity(row["tools"]) != OPENHANDS:
        for raw in sequence(row["tools"]):
            function = record(record(raw).get("function", raw))
            if function.get("description"):
                turns.add(string(function["description"]))
    if len(parts) > 1:
        turns.add("\n".join(parts))
    if not turns:
        raise ValueError("empty isolation input")
    return turns


def exact(text: str, words: list[str]) -> bool:
    return len(words) >= 4 or len(text) >= 24 or (len(text) >= 12 and len(words) >= 2)


def grams(tokens: list[str], width: int) -> set[int]:
    return {hash(tuple(tokens[i : i + width])) for i in range(len(tokens) - width + 1)}


@lru_cache(maxsize=1024)
def spans(text: str) -> set[int]:
    return grams(code_tokens(text), 24)


def topics(words: list[str]) -> set[str]:
    if len(words) > 160:
        return set()
    return {w for w in words if len(w) >= 4 and w.isalpha() and w not in STOP}


class Index:
    def __init__(self) -> None:
        self.names: dict[str, set[str]] = defaultdict(set)
        self.docs: dict[str, int] = {}
        self.owners: list[set[str]] = []
        self.texts: list[str] = []
        self.sizes: list[tuple[int, int, int, int]] = []
        self.postings: dict[int, int | list[int]] = {}
        self.terms: dict[str, list[int]] = defaultdict(list)

    def add(self, label: str, row: Record) -> None:
        for name in identities(row):
            self.names[name].add(label)
        for raw in passages(row):
            text = normalize(raw)
            if text in self.docs:
                self.owners[self.docs[text]].add(label)
                continue
            words = code_tokens(text)
            if not words:
                continue
            pos = len(self.texts)
            self.texts.append(text)
            self.docs[text] = pos
            self.owners.append({label})
            keywords = topics(words)
            if len(keywords) >= 4:
                for word in keywords:
                    self.terms[word].append(pos)
            small = grams(words, 5)
            large = grams(words, 13)
            self.sizes.append((len(words), len(small), len(large), len(keywords)))
            for group in (small, large):
                for key in group:
                    old = self.postings.setdefault(key, pos)
                    if isinstance(old, list):
                        old.append(pos)
                    elif old != pos:
                        self.postings[key] = [old, pos]

    def matches(self, row: Record) -> dict[str, set[str]]:
        hits: dict[str, set[str]] = defaultdict(set)
        for name in identities(row):
            for other in self.names.get(name, ()):
                hits[other].add("function-name" if name.startswith("function:") else "identity")
        for raw in passages(row):
            for variant in (raw, " ".join(raw.split())):
                for other in self.names.get(sha256_bytes(variant.encode()), ()):
                    hits[other].add("fingerprint")
            text = normalize(raw)
            words = code_tokens(text)
            if text in self.docs and exact(text, words):
                for other in self.owners[self.docs[text]]:
                    hits[other].add("exact")
            keywords = topics(words)
            if len(keywords) >= 4:
                votes = Counter(p for w in keywords for p in self.terms.get(w, ()))
                for pos, n in votes.items():
                    size = self.sizes[pos][3]
                    if (
                        n >= 4
                        and n >= 0.75 * min(size, len(keywords))
                        and max(size, len(keywords)) <= 3 * min(size, len(keywords))
                    ):
                        for other in self.owners[pos]:
                            hits[other].add("topic")
            if len(words) < 8:
                continue
            for width in (5, 13):
                shared: Counter[int] = Counter()
                group = grams(words, width)
                for key in group:
                    entry = self.postings.get(key)
                    if isinstance(entry, int):
                        shared[entry] += 1
                    elif entry:
                        shared.update(entry)
                for pos, count in shared.items():
                    if count < 4:
                        continue
                    length, small, large, _ = self.sizes[pos]
                    short = width == 5 and min(length, len(words)) < 24
                    if count < (4 if short else 12):
                        continue
                    threshold = 0.35 if width == 13 else (0.8 if short else 0.65)
                    if count >= threshold * min(len(group), large if width == 13 else small):
                        reason = "near"
                    elif width == 13 and not spans(text).isdisjoint(spans(self.texts[pos])):
                        reason = "embedded"
                    else:
                        continue
                    for other in self.owners[pos]:
                        hits[other].add(reason)
        return hits
