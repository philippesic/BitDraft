import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from bitdraft.io import (
    Record,
    canonical_json,
    read_json,
    record,
    sequence,
    sha256_bytes,
    string,
)

SHINGLE = 13
SHARED_SHINGLES = 12
CONTAINMENT = 0.35
EXACT_TOKENS = 25
HELDOUT_MARKER = "heldout24"
HELDOUT_ALIAS = re.compile(r"(?<![^\W_])" + r"[\W_]*".join(HELDOUT_MARKER) + r"(?![^\W_])")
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
CODE_TOKEN = re.compile(r"\w+|[^\w\s]")
CONTACT = re.compile(
    r"[\w.+-]{1,64}@[\w.-]{1,255}\.[a-zA-Z]{2,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"
    r"|\b(?:sk-|ghp_|github_pat_|AKIA)[a-zA-Z0-9_-]{16,}"
)
AGENTIC_REPO_SOURCES = frozenset({"swe-rebench", "swe-hero", "open-swe-traces"})
REPOSITORY_SPLIT_SOURCES = AGENTIC_REPO_SOURCES | frozenset({"commitpack"})
TOOL_SCHEMA_SOURCES = frozenset({"hermes", "toolace", "glaive", "nemotron-agentic", "toucan"})


def is_agentic_repo_source(source: object) -> bool:
    return isinstance(source, str) and source in AGENTIC_REPO_SOURCES


def canonical_identity(value: object) -> str:
    return sha256_bytes(canonical_json(value)[:-1])


def protected_names(path: Path) -> set[str]:
    values = read_json(path)
    names = {string(v).strip() for v in sequence(values["identities"])}
    if values.get("schema") != "bank-protection-v1" or not names or "" in names:
        raise ValueError("invalid prompt bank protection")
    return names


def bank_names(row: Record) -> set[str]:
    return {
        string(row["id"]).strip(),
        string(row["group"]).strip(),
        *(string(v).strip() for v in sequence(row.get("aliases", []))),
    }


def tool_families(tools: list[Record]) -> list[str]:
    return [
        "tool-schema:" + canonical_identity({"tools": sorted(tools, key=canonical_identity)}),
        *sorted({"tool-function:" + canonical_identity(tool) for tool in tools}),
    ]


def check_tool_families(row: Record) -> None:
    aliases = {string(v).strip() for v in sequence(row.get("aliases", []))}
    split = string(row.get("split", ""))
    if (
        not re.fullmatch(r"tool-schema:[0-9a-f]{64}", split)
        or split not in aliases
        or not any(re.fullmatch(r"tool-function:[0-9a-f]{64}", name) for name in aliases)
    ):
        raise ValueError("missing tool bundle or function identities")
    tools = [record(v) for v in sequence(row.get("tools", []))]
    source_tools = [record(v) for v in sequence(row.get("source_tools", []))]
    effective_tools = tools or source_tools
    if effective_tools or row.get("convention") == "native":
        expected = tool_families(effective_tools)
        if not effective_tools or split != expected[0] or not aliases.issuperset(expected):
            raise ValueError("native tool identities disagree with the bank")


def is_family_alias(source: str, alias: str, aliases: Sequence[str]) -> bool:
    if alias.startswith("repository:"):
        return True
    return (
        source in TOOL_SCHEMA_SOURCES
        and re.fullmatch(r"tool-function:[0-9a-f]{64}", alias) is not None
        and any(re.fullmatch(r"tool-schema:[0-9a-f]{64}", a.strip()) for a in aliases)
    )


def admit_same_purpose_identities(
    row: Record,
    prompt: str,
    identities: dict[str, tuple[str, bool]],
    seen_ids: set[str],
    protected: set[str],
    *,
    include_messages: bool = False,
) -> set[str]:
    row_id = string(row["id"]).strip()
    source = string(row["source"])
    aliases = [string(v).strip() for v in sequence(row.get("aliases", []))]
    prompt_key = prompt.strip()
    strict: set[str] = {row_id, prompt_key}
    for key in ("group", "source_key", "token_sha256"):
        if key in row:
            strict.add(string(row[key]).strip())
    if include_messages and "messages" in row:
        strict.add(canonical_identity(row["messages"]))
    candidate_family: set[str] = set(aliases)
    if "split" in row:
        candidate_family.add(string(row["split"]).strip())
    all_names = strict | candidate_family
    if (
        all_names & protected
        or has_heldout_identity(all_names | {source})
        or has_heldout_record_identity(row)
    ):
        raise ValueError("protected or heldout identity in same-purpose admission: " + row_id)
    if row_id in seen_ids:
        raise ValueError("duplicate training identity: " + row_id)
    for name in strict:
        prev = identities.get(name)
        if prev is not None and prev[0] != row_id:
            raise ValueError(f"duplicate training identity or prompt: {prev[0]} and {row_id}")
    for name in candidate_family - strict:
        shareable = is_family_alias(source, name, aliases)
        prev = identities.get(name)
        if prev is not None and prev[0] != row_id and not (shareable and prev[1]):
            raise ValueError(f"duplicate training identity or alias: {prev[0]} and {row_id}")
    seen_ids.add(row_id)
    for name in strict:
        identities[name] = (row_id, False)
    for name in candidate_family - strict:
        shareable = is_family_alias(source, name, aliases)
        identities.setdefault(name, (row_id, shareable))
    return all_names


def source_names(row: Record, rendered: str | None = None) -> set[str]:
    names = bank_names(row) | {string(row.get("source_key")).strip()}
    if "split" in row:
        names.add(string(row["split"]).strip())
    if "messages" in row:
        names.add(canonical_identity(row["messages"]))
    if rendered is not None:
        names.update(
            (
                sha256_bytes(rendered.encode("utf-8")),
                sha256_bytes(" ".join(rendered.split()).encode("utf-8")),
                canonical_identity({"text": rendered}),
            )
        )
    return names


def is_heldout_identity(name: str) -> bool:
    normalized = unicodedata.normalize("NFKC", name).casefold()
    return HELDOUT_MARKER in normalized or HELDOUT_ALIAS.search(normalized) is not None


def has_heldout_identity(names: Iterable[str]) -> bool:
    return any(is_heldout_identity(name) for name in names)


def family_identifiers(row: Record) -> Iterable[str]:
    for fields in (row, row.get("ancestry"), row.get("source_row")):
        if not isinstance(fields, dict):
            continue
        data = record(fields)
        for field in FAMILY:
            if data.get(field) is not None:
                yield string(data[field])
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
                yield string(item)
        if "repository" in data and "source_sha256" not in data:
            yield string(data["repository"])
    for v in sequence(row.get("messages", [])):
        message = record(v)
        for k in ("message_id", "parent_id", "message_tree_id", "conversation_id", "tree_id", "id"):
            if message.get(k) is not None:
                yield string(message[k])


def has_heldout_record_identity(row: Record) -> bool:
    if has_heldout_identity(family_identifiers(row)):
        return True
    for field in ("source", "role_origin", "prior_use", "repository", "family"):
        if row.get(field) is not None and is_heldout_identity(string(row[field])):
            return True
    for field in ("project", "question_id", "src_id"):
        value = row.get(field)
        if isinstance(value, str) and is_heldout_identity(value):
            return True
    for tool in sequence(row.get("tools") or row.get("source_tools") or []):
        function = record(record(tool).get("function", tool))
        if "name" in function and is_heldout_identity(string(function["name"])):
            return True
    return any(
        has_heldout_record_identity(record(value))
        for value in (row.get("ancestry"), row.get("source_row"))
        if isinstance(value, dict)
    )


def bind_bank_role(row: Record, roles: dict[str, str]) -> None:
    role = string(row["role"])
    if row.get("source") in TOOL_SCHEMA_SOURCES:
        check_tool_families(row)
    names = source_names(row)
    names.add(string(row["token_sha256"]).strip())
    if (
        has_heldout_identity(names)
        or has_heldout_record_identity(row)
        or role not in {"train", "dev"}
    ):
        raise ValueError("protected identity or unsupported bank role")
    if any(roles.setdefault(name, role) != role for name in names):
        raise ValueError("bank identity crosses TRAIN and DEV")


def _is_escaped_decorator(text: str, start: int, matched: str) -> bool:
    if not matched.startswith(("n@", "r@", "t@")):
        return False
    backslashes = 0
    index = start - 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _sensitive_string(text: str, *, allow_openhands: bool = False) -> bool:
    for match in CONTACT.finditer(text):
        matched = match.group()
        if allow_openhands and matched == "openhands@all-hands.dev":
            continue
        if _is_escaped_decorator(text, match.start(), matched):
            continue
        return True
    return False


def _sensitive_value(value: object, *, allow_openhands: bool = False) -> bool:
    if isinstance(value, str):
        return _sensitive_string(value, allow_openhands=allow_openhands)
    if isinstance(value, dict):
        return any(
            _sensitive_value(k, allow_openhands=allow_openhands)
            or _sensitive_value(v, allow_openhands=allow_openhands)
            for k, v in record(value).items()
        )
    if isinstance(value, list):
        return any(_sensitive_value(v, allow_openhands=allow_openhands) for v in sequence(value))
    return False


def sensitive_field(value: object) -> bool:
    return _sensitive_value(value, allow_openhands=False)


def sensitive_text(row: Record) -> bool:
    if sensitive_field(row.get("tools")) or sensitive_field(row.get("source_tools")):
        return True
    is_agentic = is_agentic_repo_source(row.get("source"))
    for item in sequence(row["messages"]):
        message = record(item)
        allow_openhands = is_agentic and message.get("role") == "system"
        for key, val in message.items():
            if key == "content":
                if _sensitive_value(val, allow_openhands=allow_openhands):
                    return True
            elif sensitive_field(val):
                return True
    return False


def code_tokens(text: str) -> list[str]:
    return [match.group(0) for match in CODE_TOKEN.finditer(text)]


def shingles(tokens: list[str]) -> set[int]:
    return {hash(tuple(tokens[index : index + SHINGLE])) for index in range(len(tokens) - 12)}


class ProtectedCode:
    def __init__(self, texts: list[str]) -> None:
        self.index: dict[int, list[int]] = {}
        self.sizes: list[int] = []
        self.exact: set[str] = set()
        for text in texts:
            self.add(text)

    def add(self, text: str) -> None:
        number = len(self.sizes)
        tokens = code_tokens(text)
        values = shingles(tokens)
        self.sizes.append(len(values))
        for value in values:
            self.index.setdefault(value, []).append(number)
        if len(tokens) >= EXACT_TOKENS:
            self.exact.add(canonical_identity({"tokens": tokens}))

    def matches(self, text: str) -> bool:
        tokens = code_tokens(text)
        if len(tokens) >= EXACT_TOKENS and canonical_identity({"tokens": tokens}) in self.exact:
            return True
        values = shingles(tokens)
        shared: Counter[int] = Counter()
        for value in values:
            shared.update(self.index.get(value, ()))
        return any(
            count >= SHARED_SHINGLES and count >= CONTAINMENT * min(len(values), self.sizes[number])
            for number, count in shared.items()
        )
