import hashlib
import re
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Iterator

from benchmarks.conventions import CONVENTIONS, apply
from benchmarks.long_projects import ProtectedCode
from benchmarks.native import file_reference
from benchmarks.protection import bind_bank_role, source_names
from benchmarks.retrain_sources import validate_source
from benchmarks.sources import OASST2_AMBIGUOUS_PII
from benchmarks.training_files import approved_file, verify_companion
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, number, record, sequence, string
from bitdraft.identity import freeze_source, source_identity
from bitdraft.numerical.prompting import TemplateRefused, Tokenizer, json_rows
from bitdraft.records import artifact, canonical, identity, read

FIELDS = {
    "schema",
    "target",
    "tokenizer",
    "seed",
    "sources",
    "exclusions",
    "gate",
    "dev_permille",
    "quotas",
    "dev_quotas",
    "thinking",
    "sampled",
    "output_caps",
    "conventions",
    "maximum_input_tokens",
}
SOURCE_FIELDS = {"kind", "artifact", "repository", "revision", "license", "limit"}


CONTACT = re.compile(
    r"[\w.+-]{1,64}@[\w.-]{1,255}\.[a-zA-Z]{2,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"
    r"|\b(?:sk-|ghp_|github_pat_|AKIA)[a-zA-Z0-9_-]{16,}"
)


def sensitive_field(value: object) -> bool:
    if isinstance(value, str):
        return CONTACT.search(value) is not None
    if isinstance(value, dict):
        return any(sensitive_field(k) or sensitive_field(v) for k, v in record(value).items())
    if isinstance(value, list):
        return any(sensitive_field(v) for v in sequence(value))
    return False


def sensitive_text(row: Record) -> bool:
    if sensitive_field(row.get("tools")):
        return True
    for item in sequence(row["messages"]):
        message = record(item)
        if sensitive_field(message.get("tool_calls")):
            return True
        text = message.get("content")
        if not isinstance(text, str):
            continue
        for match in CONTACT.finditer(text):
            if (
                row.get("source") == "swe-rebench"
                and message.get("role") == "system"
                and match.group() == "openhands@all-hands.dev"
            ):
                continue
            return True
    return False


def text_of(row: Record) -> str:
    parts: list[str] = []
    for value in sequence(row["messages"]):
        content = record(value).get("content")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def gate_index(paths: list[Path]) -> tuple[ProtectedCode, set[str]]:
    texts: list[str] = []
    for path in paths:
        texts.extend(string(row["text"]) for row in json_rows(path))
    return ProtectedCode(texts), {normalized(text) for text in texts}


def user_turns(row: Record) -> list[str]:
    return [
        string(message["content"])
        for message in (record(value) for value in sequence(row["messages"]))
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ]


def comparison_texts(row: Record) -> set[str]:
    if row.get("source") != "swe-rebench":
        return {text_of(row), *user_turns(row)}
    parts: list[str] = []
    turns: set[str] = set()
    for item in sequence(row["messages"]):
        message = record(item)
        if message["role"] == "system":
            continue
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            continue
        if message["role"] == "user":
            _, start, remainder = content.partition("<issue_description>")
            issue, end, _ = remainder.partition("</issue_description>")
            if start and end and issue.strip():
                content = issue.strip()
            turns.add(content)
        parts.append(content)
    return {"\n".join(parts), *turns}


def text_fingerprints(row: Record) -> set[str]:
    return {
        hashlib.sha256(variant.encode()).hexdigest()
        for text in [text_of(row), *user_turns(row)]
        for variant in (text, " ".join(text.split()))
    }


def normalized(text: str) -> str:
    return identity({"text": " ".join(text.lower().split())})


def seeded_value(value: object, seed: int) -> int:
    return int(identity({"value": value, "seed": seed})[:8], 16)


def bucket(value: object, seed: int) -> int:
    return seeded_value(value, seed) % 1000


def cell_of(row: Record) -> str:
    return string(row["category"]) + "/" + string(row["subtype"])


def quota_cells(quotas: Record) -> dict[str, int]:
    cells = {string(key): integer(value) for key, value in quotas.items()}
    if any(count < 0 for count in cells.values()):
        raise ValueError("negative retrain quota")
    return cells


def matching_quota(cell: str, quotas: dict[str, int]) -> str | None:
    if cell in quotas:
        return cell
    wildcard = cell.split("/", 1)[0] + "/*"
    return wildcard if wildcard in quotas else None


def finalize(
    row: Record,
    raw: Record,
    seed: int,
    tokenizer: Tokenizer,
    maximum: int,
    protected: set[str],
    seen: set[str],
    rejected: Counter[str],
) -> Record | None:
    category = string(row["category"])
    thinking_share = number(record(raw["thinking"]).get(category, 0))
    thinking = bucket(["thinking", row["id"]], seed) < 1000 * thinking_share
    caps = record(raw["output_caps"])
    cap = integer(caps.get(category + ("/thinking" if thinking else ""), caps["default"]))
    if cap < 1:
        raise ValueError("positive output cap required")
    messages = [record(v) for v in sequence(row["messages"])]
    tools = [record(v) for v in sequence(row["tools"])]
    names = source_names(row) | text_fingerprints(row)
    convention = "native"
    if tools:
        choices = [string(v) for v in sequence(raw["conventions"])]
        if not choices or any(choice not in CONVENTIONS or choice == "react" for choice in choices):
            raise ValueError("TRAIN conventions exclude the held-out ReAct convention")
        convention = choices[bucket(["convention", row["id"]], seed) % len(choices)]
    if convention != "native" or thinking:
        try:
            original = tokenizer.render(messages, tools, thinking=False)
            names.update(source_names(row, original))
            names.add(identity({"tokens": list(tokenizer.tokenize(original))}))
        except TemplateRefused:
            pass
    if tools:
        messages, tools = apply(convention, messages, tools)
    try:
        rendered = tokenizer.render(messages, tools, thinking=thinking)
        tokens = tokenizer.tokenize(rendered)
    except TemplateRefused:
        rejected["template_or_length"] += 1
        return None
    if not 1 <= len(tokens) <= maximum:
        rejected["template_or_length"] += 1
        return None
    digest = identity({"tokens": list(tokens)})
    names.update(source_names(row | {"messages": messages}, rendered))
    names.add(digest)
    if names & protected:
        rejected["protected"] += 1
        return None
    if digest in seen:
        rejected["duplicate_tokens"] += 1
        return None
    seen.add(digest)
    sampled = record(raw["sampled"])
    sampling: Record | None = None
    if bucket(["sampled", row["id"]], seed) < 1000 * number(sampled["share"]):
        sampling = {
            "temperature": sampled["temperature"],
            "top_p": sampled["top_p"],
            "seed": seeded_value(["sampling-seed", row["id"]], seed) & 0x7FFFFFFF,
        }
    result = dict(row) | {
        "aliases": sorted(
            names - {string(row["id"]), string(row["group"]), string(row["source_key"])}
        ),
        "messages": messages,
        "tools": tools,
        "convention": convention,
        "thinking": thinking,
        "output_cap": cap,
        "input_tokens": len(tokens),
        "token_sha256": digest,
        "template_sha256": tokenizer.template_sha256,
    }
    if sampling is not None:
        result["sampling"] = sampling
    return result


def candidates(raw: Record, root: Path) -> Iterator[tuple[Record, Record]]:
    for value in sequence(raw["sources"]):
        source = record(value)
        if set(source) != SOURCE_FIELDS:
            raise ValueError("unsupported retrain source fields")
        adapter = validate_source(source)
        ref = artifact(source["artifact"], root)
        kind = string(source["kind"])
        approved_file(kind, ref.sha256)
        ref.verify()
        verify_companion(kind, ref.path.parent)
        limit = integer(source["limit"])
        if limit < 1:
            raise ValueError("positive retrain source limit required")
        for row in islice(adapter(ref.path), limit):
            yield source, row
        verify_companion(kind, ref.path.parent)


def first(item: tuple[str, Record]) -> str:
    return item[0]


def select_retrain(specification: Path, output: Path) -> Record:
    raw = read(specification)
    if set(raw) != FIELDS or raw["schema"] != "retrain-bank-v1":
        raise ValueError("unsupported retrain bank specification")
    if output.exists():
        raise ValueError("retrain bank output must be new")
    root = specification.resolve().parent
    target, binary = artifact(raw["target"], root), artifact(raw["tokenizer"], root)
    target.verify()
    binary.verify()
    seed = integer(raw["seed"])
    dev_permille = integer(raw["dev_permille"])
    maximum = integer(raw["maximum_input_tokens"])
    if not 0 <= number(record(raw["sampled"])["share"]) <= 1 or any(
        not 0 <= number(value) <= 1 for value in record(raw["thinking"]).values()
    ):
        raise ValueError("invalid thinking or sampling share")
    if not 0 < dev_permille < 500 or not 1024 <= maximum <= 32768:
        raise ValueError("invalid DEV share or input bound")
    protected: set[str] = {"heldout24"}
    for value in sequence(raw["exclusions"]):
        ref = artifact(value, root)
        ref.verify()
        protected.update(
            string(v).strip() for v in sequence(read(ref.path, 256 * 1024 * 1024)["identities"])
        )
    gate_paths: list[Path] = []
    for value in sequence(raw["gate"]):
        ref = artifact(value, root)
        ref.verify()
        gate_paths.append(ref.path)
    gate, gate_exact = gate_index(gate_paths)
    if not gate_exact or len(protected) == 1:
        raise ValueError("retrain requires nonempty gate and exclusion identities")
    quotas = {
        "train": quota_cells(record(raw["quotas"])),
        "dev": quota_cells(record(raw["dev_quotas"])),
    }
    if not sum(quotas["train"].values()):
        raise ValueError("empty TRAIN quota")
    store = Store(output)
    code_root = Path(__file__).resolve().parents[1]
    freeze_source(code_root, store.root / "sources", source_identity(code_root), 0)
    store.atomic(store.root / "specification.json", specification.read_bytes())
    pools: dict[tuple[str, str], list[tuple[str, Record]]] = {}
    groups: set[str] = set()
    texts: set[str] = set()
    rejected: Counter[str] = Counter()
    offered: Counter[str] = Counter()
    available: Counter[str] = Counter()
    pii_before = OASST2_AMBIGUOUS_PII.get()
    for source, row in candidates(raw, root):
        offered[string(source["kind"])] += 1
        names = source_names(row) | text_fingerprints(row)
        if names & protected:
            rejected["protected"] += 1
            continue
        group = string(row["group"])
        if group in groups:
            rejected["related_group"] += 1
            continue
        text = text_of(row)
        comparisons = comparison_texts(row)
        keys = {normalized(t) for t in [text, *user_turns(row), *comparisons]}
        if keys & texts:
            rejected["duplicate_text"] += 1
            continue
        if sensitive_text(row):
            rejected["contact_or_secret"] += 1
            continue
        if keys & gate_exact or any(gate.matches(t) for t in {text, *comparisons}):
            rejected["gate_overlap"] += 1
            continue
        split = string(row.get("split", group))
        role = "dev" if bucket(["role", split], seed) < dev_permille else "train"
        if row.get("inherited_role") == "dev":
            role = "dev"
        cell = matching_quota(cell_of(row), quotas[role])
        if cell is None:
            rejected["no_quota_" + role] += 1
            continue
        groups.add(group)
        texts.update(keys)
        row = dict(row) | {
            "role": role,
            "ancestry": "verified",
            "source_sha256": record(source["artifact"])["sha256"],
            "license": source["license"],
            "repository": source["repository"],
            "revision": source["revision"],
        }
        pool = pools.setdefault((role, cell), [])
        pool.append((identity({"id": row["id"], "seed": seed}), row))
        available[role + ":" + cell] += 1
        bound = 2 * quotas[role][cell] + 100
        if len(pool) > 2 * bound:
            pool.sort(key=first)
            del pool[bound:]
    tokenizer = Tokenizer(binary.path, target.path, store.root / "tokenizer.log")
    selected: list[Record] = []
    filled: dict[str, Record] = {}
    seen: set[str] = set()
    try:
        reserved_families: set[str] = set()
        withheld = ProtectedCode([])
        for role in ("dev", "train"):
            for cell, quota in sorted(quotas[role].items()):
                pool = sorted(pools.get((role, cell), []), key=first)
                taken = 0
                for _, row in pool:
                    if taken >= quota:
                        break
                    family = string(row.get("split", row["group"]))
                    families = {family} | {
                        name
                        for name in source_names(row)
                        if name.startswith(("tool-function:", "repository:"))
                    }
                    if families & reserved_families:
                        rejected["reserved_family"] += 1
                        continue
                    comparisons = comparison_texts(row)
                    if any(withheld.matches(t) for t in comparisons):
                        rejected["dev_overlap"] += 1
                        continue
                    final = finalize(row, raw, seed, tokenizer, maximum, protected, seen, rejected)
                    if final is None:
                        continue
                    final["order"] = taken
                    if role == "dev":
                        reserved_families.update(families)
                        for content in comparisons:
                            withheld.add(content)
                    elif family.startswith("tool-schema:"):
                        reserved_families.add(family)
                    selected.append(final)
                    taken += 1
                filled[role + ":" + cell] = {
                    "quota": quota,
                    "selected": taken,
                    "available": available[role + ":" + cell],
                }
    finally:
        tokenizer.close()
    missing = {key: value for key, value in filled.items() if value["quota"] != value["selected"]}
    if missing:
        raise ValueError("unfilled retrain quotas: " + str(missing))
    roles: dict[str, str] = {}
    for row in selected:
        bind_bank_role(row, roles)
    protected.update(key for key, role in roles.items() if role == "dev")
    protection = store.root / "protection.json"
    store.atomic(
        protection, canonical({"schema": "bank-protection-v1", "identities": sorted(protected)})
    )
    binding = file_reference(protection) | {"path": protection.name}
    bank = store.root / "bank.jsonl"
    with bank.open("wb") as sink:
        for row in selected:
            sink.write(canonical(row | {"protection": binding}) + b"\n")
    summary: Record = {
        "schema": "retrain-bank-result-v1",
        "records": len(selected),
        "train": sum(row["role"] == "train" for row in selected),
        "dev": sum(row["role"] == "dev" for row in selected),
        "offered": dict(offered),
        "ambiguous_pii_trees": OASST2_AMBIGUOUS_PII.get() - pii_before,
        "rejected": dict(rejected),
        "cells": filled,
        "thinking": sum(row["thinking"] is True for row in selected),
        "sampled": sum("sampling" in row for row in selected),
        "conventions": dict(Counter(string(row["convention"]) for row in selected)),
        "bank": file_reference(bank),
        "protection": file_reference(protection),
        "code_sha256": source_identity(code_root),
    }
    store.atomic(store.root / "result.json", canonical(summary))
    return summary
