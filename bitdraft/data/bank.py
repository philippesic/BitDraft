from collections import Counter
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import bitdraft.data.isolation as isolation
from bitdraft.data.conventions import CONVENTIONS, apply
from bitdraft.data.protection import (
    ProtectedCode,
    bind_bank_role,
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    is_agentic_repo_source,
    sensitive_text,
    source_names,
)
from bitdraft.data.sources import (
    OASST2_AMBIGUOUS_PII,
    approved_file,
    validate_source,
    verify_companion,
)
from bitdraft.data.tokenizer import TemplateRefused, Tokenizer, json_rows
from bitdraft.data.writer import screen_row
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    integer,
    number,
    read_json,
    rebase_ref,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)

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


def text_of(row: Record) -> str:
    parts: list[str] = []
    for value in sequence(row["messages"]):
        content = record(value).get("content")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def user_turns(row: Record) -> list[str]:
    return [
        string(message["content"])
        for message in (record(value) for value in sequence(row["messages"]))
        if message.get("role") == "user" and isinstance(message.get("content"), str)
    ]


def comparison_texts(row: Record) -> set[str]:
    if not is_agentic_repo_source(row.get("source")):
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
        sha256_bytes(variant.encode("utf-8"))
        for text in [text_of(row), *user_turns(row)]
        for variant in (text, " ".join(text.split()))
    }


def normalized(text: str) -> str:
    return canonical_identity({"text": " ".join(text.lower().split())})


def gate_index(paths: list[Path]) -> tuple[ProtectedCode, set[str]]:
    texts: list[str] = []
    for path in paths:
        texts.extend(string(row["text"]) for row in json_rows(path))
    return ProtectedCode(texts), {normalized(text) for text in texts}


def seeded_value(value: object, seed: int) -> int:
    return int(canonical_identity({"value": value, "seed": seed})[:8], 16)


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
    if tools and not is_agentic_repo_source(row.get("source")):
        choices = [string(v) for v in sequence(raw["conventions"])]
        if not choices or any(choice not in CONVENTIONS or choice == "react" for choice in choices):
            raise ValueError("TRAIN conventions exclude the held-out ReAct convention")
        convention = choices[bucket(["convention", row["id"]], seed) % len(choices)]
    if convention != "native" or thinking:
        try:
            original = tokenizer.render(messages, tools, thinking=False)
            names.update(source_names(row, original))
            names.add(canonical_identity({"tokens": list(tokenizer.tokenize(original))}))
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
    digest = canonical_identity({"tokens": list(tokens)})
    names.update(source_names(row | {"messages": messages}, rendered))
    names.add(digest)
    if names & protected or has_heldout_identity(names) or has_heldout_record_identity(row):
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


def candidates(raw: Record, root: Path) -> Iterator[tuple[Record, str, Record]]:
    for value in sequence(raw["sources"]):
        source = record(value)
        if set(source) != SOURCE_FIELDS:
            raise ValueError("unsupported retrain source fields")
        adapter = validate_source(source)
        path = resolve_ref(source["artifact"], root, verify=True)
        digest = sha256_file(path)
        kind = string(source["kind"])
        approved_file(kind, digest)
        verify_companion(kind, path.parent)
        limit = integer(source["limit"])
        if limit < 1:
            raise ValueError("positive retrain source limit required")
        for row in islice(adapter(path), limit):
            yield source, digest, row
        verify_companion(kind, path.parent)


def _sort_key(item: tuple[str, Record]) -> str:
    return item[0]


def select_retrain(specification: Path, output: Path) -> Record:
    raw = read_json(specification)
    if set(raw) != FIELDS or raw["schema"] != "retrain-bank-v1":
        raise ValueError("unsupported retrain bank specification")
    if output.exists():
        raise ValueError("retrain bank output must be new")
    root = specification.resolve().parent
    target = resolve_ref(raw["target"], root, verify=True)
    binary = resolve_ref(raw["tokenizer"], root, verify=True)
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
        path = resolve_ref(value, root, verify=True)
        protected.update(string(v).strip() for v in sequence(read_json(path)["identities"]))
    gate_paths = [resolve_ref(value, root, verify=True) for value in sequence(raw["gate"])]
    teacher = sha256_file(target)
    if teacher == isolation.TARGET:
        isolation.selection_inputs(raw, root)
    gate, gate_exact = gate_index(gate_paths)
    if not gate_exact or len(protected) == 1:
        raise ValueError("retrain requires nonempty gate and exclusion identities")
    quotas = {
        "train": quota_cells(record(raw["quotas"])),
        "dev": quota_cells(record(raw["dev_quotas"])),
    }
    if not sum(quotas["train"].values()):
        raise ValueError("empty TRAIN quota")
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_bytes(output / "specification.json", specification.read_bytes())
    pools: dict[tuple[str, str], list[tuple[str, Record]]] = {}
    groups: set[str] = set()
    texts: set[str] = set()
    rejected: Counter[str] = Counter()
    offered: Counter[str] = Counter()
    available: Counter[str] = Counter()
    pii_before = OASST2_AMBIGUOUS_PII.get()
    for source, source_digest, row in candidates(raw, root):
        offered[string(source["kind"])] += 1
        names = source_names(row) | text_fingerprints(row)
        if names & protected or has_heldout_identity(names) or has_heldout_record_identity(row):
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
            "source_sha256": source_digest,
            "license": source["license"],
            "repository": source["repository"],
            "revision": source["revision"],
        }
        pool = pools.setdefault((role, cell), [])
        pool.append((canonical_identity({"id": row["id"], "seed": seed}), row))
        available[role + ":" + cell] += 1
        bound = 2 * quotas[role][cell] + 100
        if len(pool) > 2 * bound:
            pool.sort(key=_sort_key)
            del pool[bound:]
    selected: list[Record] = []
    filled: dict[str, Record] = {}
    seen: set[str] = set()
    with Tokenizer(binary, target, output / "tokenizer.log") as tokenizer:
        reserved_families: set[str] = set()
        withheld = ProtectedCode([])
        for role in ("dev", "train"):
            for cell, quota in sorted(quotas[role].items()):
                pool = sorted(pools.get((role, cell), []), key=_sort_key)
                taken = 0
                for _, row in pool:
                    if taken >= quota:
                        break
                    family = string(row.get("split", row["group"]))
                    families = {family} | {
                        name
                        for name in source_names(row)
                        if name.startswith(("tool-function:", "repository:", "issue:"))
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
                    else:
                        if family.startswith("tool-schema:"):
                            reserved_families.add(family)
                        reserved_families.update(
                            name for name in families if name.startswith("issue:")
                        )
                    selected.append(final)
                    taken += 1
                filled[role + ":" + cell] = {
                    "quota": quota,
                    "selected": taken,
                    "available": available[role + ":" + cell],
                }
    missing = {key: value for key, value in filled.items() if value["quota"] != value["selected"]}
    if missing:
        raise ValueError("unfilled retrain quotas: " + str(missing))
    roles: dict[str, str] = {}
    for row in selected:
        bind_bank_role(row, roles)
    protected.update(key for key, role in roles.items() if role == "dev")
    protection = output / "protection.json"
    atomic_write_bytes(
        protection,
        canonical_json({"schema": "bank-protection-v1", "identities": sorted(protected)}),
    )
    binding = file_ref(protection, output)
    bank = output / "bank.jsonl"
    bank_payload = b"".join(canonical_json(row | {"protection": binding}) for row in selected)
    atomic_write_bytes(bank, bank_payload)
    if teacher == isolation.TARGET:
        protection_id = canonical_identity(sorted(protected))
        for role in ("train", "dev"):
            rows = (row | {"protection": binding} for row in selected if row["role"] == role)
            payload = b"".join(
                canonical_json(
                    screen_row(row, teacher, protection_id, "fit") if role == "train" else row
                )
                for row in rows
            )
            if payload:
                atomic_write_bytes(output / (role + ".jsonl"), payload)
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
        "bank": file_ref(bank),
        "protection": file_ref(protection),
    }
    write_json(
        output / "result.json",
        summary
        | {
            "bank": rebase_ref(summary["bank"], output),
            "protection": binding,
        },
    )
    return summary
