import json
import math
from collections import Counter
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import BinaryIO

import bitdraft.data.isolation as isolation
from bitdraft.data.conventions import CONVENTIONS, apply
from bitdraft.data.overlap import aliases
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
    has_control_tokens,
    is_excluded_13_train_source,
    validate_source,
    verify_companion,
)
from bitdraft.data.tokenizer import TemplateRefused, Tokenizer, json_rows
from bitdraft.data.writer import MAX_REPLAY_CONTEXT, screen_row
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    atomic_write_jsonl,
    canonical_json,
    file_ref,
    integer,
    number,
    parse_json,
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
FIELDS_V2 = FIELDS | {"production"}
PRODUCTION_FIELDS = {"stages", "stage_size", "thinking_per_stage", "calibration_quotas"}
PRODUCTION_OPTIONAL = {"thinking_output_cap", "reserve_per_quota", "max_total_tokens"}
SOURCE_FIELDS = {"kind", "artifact", "repository", "revision", "license", "limit"}
AMBIGUOUS_LICENSES = frozenset(
    {
        "cc-by-4.0/odc-by rows",
        "cc-by-4.0/odc-by-1.0 rows",
        "per-row permissive (cc-by/cc0/pd)",
    }
)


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


def _extract_issue_body(content: str) -> str:
    _, start, remainder = content.partition("<issue_description>")
    issue, end, _ = remainder.partition("</issue_description>")
    if start and end and issue.strip():
        return issue.strip()
    _, b_start, b_rem = content.partition("--- BEGIN ISSUE ---")
    b_issue, b_end, _ = b_rem.partition("--- END ISSUE ---")
    if b_start and b_end and b_issue.strip():
        return b_issue.strip()
    return content


def comparison_texts(row: Record) -> set[str]:
    source = row.get("source")
    if source == "nemotron-terminal":
        parts: list[str] = []
        turns: set[str] = set()
        first_user = True
        for item in sequence(row["messages"]):
            message = record(item)
            if message["role"] == "system":
                continue
            content = message["content"]
            if not isinstance(content, str) or not content.strip():
                continue
            if message["role"] == "user":
                if first_user:
                    first_user = False
                    _, t_start, t_rem = content.partition("Task Description:")
                    if t_start:
                        body, _, _ = t_rem.partition("Current terminal state:")
                        extracted = _extract_issue_body(body.strip())
                        if extracted:
                            content = extracted
                    turns.add(content)
                    parts.append(content)
                else:
                    cleaned = content.split("Are you sure you want to mark the task as complete?")[
                        0
                    ].strip()
                    if cleaned:
                        parts.append(cleaned)
            else:
                parts.append(content)
        return {"\n".join(parts), *turns} if parts else {text_of(row)}
    if not is_agentic_repo_source(source):
        return {text_of(row), *user_turns(row)}
    parts = []
    turns = set()
    for item in sequence(row["messages"]):
        message = record(item)
        if message["role"] == "system":
            continue
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            continue
        if message["role"] == "user":
            content = _extract_issue_body(content)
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
    *,
    force_thinking: bool | None = None,
    thinking_cap_default: int | None = None,
    max_total_tokens: int | None = None,
    protected_keys: set[str] | None = None,
) -> Record | None:
    category = string(row["category"])
    thinking_share = number(record(raw["thinking"]).get(category, 0))
    thinking = (
        force_thinking
        if force_thinking is not None
        else bucket(["thinking", row["id"]], seed) < 1000 * thinking_share
    )
    caps = record(raw["output_caps"])
    if thinking:
        default_cap = (
            thinking_cap_default if thinking_cap_default is not None else integer(caps["default"])
        )
        override = caps.get(category + "/thinking")
        if override is not None:
            override_cap = integer(override)
            cap = (
                max(override_cap, thinking_cap_default)
                if thinking_cap_default is not None
                else override_cap
            )
        else:
            cap = default_cap
    else:
        cap = integer(caps.get(category, caps["default"]))
    if cap < 1:
        raise ValueError("positive output cap required")
    messages = [record(v) for v in sequence(row["messages"])]
    original_tools = [record(v) for v in sequence(row["tools"])]
    if has_control_tokens(messages, original_tools):
        rejected["control_tokens"] += 1
        return None
    tools = list(original_tools)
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
        if sensitive_text(
            {
                "source": row.get("source"),
                "messages": messages,
                "tools": tools,
                "source_tools": original_tools,
            }
        ):
            rejected["contact_or_secret"] += 1
            return None
    try:
        rendered = tokenizer.render(messages, tools, thinking=thinking)
        tokens = tokenizer.tokenize(rendered)
    except TemplateRefused:
        rejected["template_or_length"] += 1
        return None
    if not 1 <= len(tokens) <= maximum:
        rejected["template_or_length"] += 1
        return None
    if max_total_tokens is not None and len(tokens) + cap > max_total_tokens:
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
    if original_tools and not tools:
        result["source_tools"] = original_tools
    if protected_keys is not None and (isolation.identity_keys(result) & protected_keys):
        seen.discard(digest)
        rejected["protected"] += 1
        return None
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


def _check_13_sources(raw: Record) -> None:
    for value in sequence(raw["sources"]):
        source = record(value)
        kind = string(source["kind"])
        if is_excluded_13_train_source(kind, source.get("repository")):
            raise ValueError(f"source {kind} is excluded from BitDraft 1.3 TRAIN admission")


def _sort_key(item: tuple[str, Record]) -> str:
    return item[0]


def _staged_sort_key(item: tuple[str, int, int]) -> str:
    return item[0]


def _read_staged(handle: BinaryIO, offset: int, length: int) -> Record:
    handle.seek(offset)
    data = handle.read(length)
    if len(data) != length:
        raise ValueError("staged candidate truncated")
    return record(parse_json(data.decode("utf-8")))


def _row_families(row: Record) -> tuple[str, set[str]]:
    family = string(row.get("split", row["group"]))
    families = {family} | {
        name
        for name in source_names(row)
        if name.startswith(("tool-function:", "repository:", "issue:"))
    }
    return family, families


def _apportion_thinking(
    stage_quotas: dict[str, int],
    thinking_weights: dict[str, float],
    thinking_per_stage: int,
    seed: int,
) -> dict[str, int]:
    result = {cell: 0 for cell in stage_quotas}
    if thinking_per_stage == 0:
        return result
    capacities: dict[str, int] = {}
    weights: dict[str, float] = {}
    for cell, quota in sorted(stage_quotas.items()):
        cat = cell.split("/", 1)[0]
        weight = thinking_weights.get(cat, 0.0)
        if quota > 0 and weight > 0.0:
            capacities[cell] = quota
            weights[cell] = quota * weight
    if sum(capacities.values()) < thinking_per_stage:
        raise ValueError(
            f"insufficient thinking-eligible quota ({sum(capacities.values())}) "
            f"for thinking_per_stage ({thinking_per_stage})"
        )
    remaining = thinking_per_stage
    active = set(capacities)
    while remaining > 0 and active:
        total_weight = sum(weights[c] for c in active)
        exact = {c: remaining * weights[c] / total_weight for c in active}
        capped = [c for c in sorted(active) if result[c] + math.floor(exact[c]) >= capacities[c]]
        if capped:
            for c in capped:
                take = capacities[c] - result[c]
                result[c] += take
                remaining -= take
                active.remove(c)
            continue
        floors = {c: math.floor(exact[c]) for c in active}
        for c, amt in floors.items():
            result[c] += amt
            remaining -= amt
        if remaining > 0:
            remainders = sorted(
                active,
                key=lambda c: (
                    -(exact[c] - floors[c]),
                    canonical_identity({"thinking-tie": c, "seed": seed}),
                ),
            )
            for c in remainders:
                if remaining == 0:
                    break
                if result[c] < capacities[c]:
                    result[c] += 1
                    remaining -= 1
        break
    if sum(result.values()) != thinking_per_stage:
        raise ValueError("failed to apportion exact thinking_per_stage")
    return result


def _stratified_stage_order(rows: list[Record], seed: int, stage_index: int) -> list[Record]:
    strata: dict[tuple[str, bool], list[tuple[str, int]]] = {}
    for index, row in enumerate(rows):
        key = (cell_of(row), row["thinking"] is True)
        strata.setdefault(key, []).append(
            (canonical_identity({"id": row["id"], "stage": stage_index, "seed": seed}), index)
        )
    placed: list[tuple[float, str, int]] = []
    for members in strata.values():
        members.sort()
        offset = int(members[0][0][:8], 16) / 16**8
        for rank, (digest, index) in enumerate(members):
            placed.append(((rank + offset) / len(members), digest, index))
    ordered = [rows[index] for _, _, index in sorted(placed)]
    for pos, row in enumerate(ordered):
        row["stage"] = stage_index
        row["order"] = pos
    return ordered


def _require_canonical_license(row: Record, source: Record) -> str:
    raw_lic = row.get("source_license")
    if isinstance(raw_lic, str) and raw_lic.strip() and raw_lic.strip() not in AMBIGUOUS_LICENSES:
        return raw_lic.strip()
    fallback = string(source["license"]).strip()
    if fallback in AMBIGUOUS_LICENSES:
        raise ValueError(
            f"ambiguous or missing per-row source_license for {row.get('source')}:{row.get('id')}"
        )
    return fallback


def select_production_bank(specification: Path, output: Path) -> Record:
    raw = read_json(specification)
    if set(raw) != FIELDS_V2 or raw["schema"] != "retrain-bank-v2":
        raise ValueError("unsupported production bank specification")
    if output.exists():
        raise ValueError("retrain bank output must be new")
    prod = record(raw["production"])
    if not PRODUCTION_FIELDS <= set(prod) <= PRODUCTION_FIELDS | PRODUCTION_OPTIONAL:
        raise ValueError("unsupported production section fields")
    stages = integer(prod["stages"])
    stage_size = integer(prod["stage_size"])
    thinking_per_stage = integer(prod["thinking_per_stage"])
    thinking_output_cap = integer(prod.get("thinking_output_cap", 2048))
    max_total_tokens = integer(prod.get("max_total_tokens", MAX_REPLAY_CONTEXT))
    if (
        stages < 1
        or stage_size < 1
        or not 0 <= thinking_per_stage <= stage_size
        or thinking_output_cap < 1
        or not 1024 <= max_total_tokens <= MAX_REPLAY_CONTEXT
    ):
        raise ValueError("invalid production stage, thinking or token bounds")
    root = specification.resolve().parent
    target = resolve_ref(raw["target"], root, verify=True)
    binary = resolve_ref(raw["tokenizer"], root, verify=True)
    seed = integer(raw["seed"])
    dev_permille = integer(raw["dev_permille"])
    maximum = integer(raw["maximum_input_tokens"])
    thinking_weights = {string(k): number(v) for k, v in record(raw["thinking"]).items()}
    if not 0 <= number(record(raw["sampled"])["share"]) <= 1 or any(
        not 0 <= weight <= 1 for weight in thinking_weights.values()
    ):
        raise ValueError("invalid thinking or sampling share")
    if not 1024 <= maximum <= max_total_tokens:
        raise ValueError("invalid input bound")
    dev_quotas = quota_cells(record(raw["dev_quotas"]))
    if dev_permille == 0:
        if dev_quotas:
            raise ValueError("dev_permille == 0 requires empty dev_quotas")
    elif not 0 < dev_permille < 500:
        raise ValueError("invalid DEV share")
    cal_quotas = quota_cells(record(prod["calibration_quotas"]))
    raw_train_quotas = quota_cells(record(raw["quotas"]))
    total_raw_train = sum(raw_train_quotas.values())
    if total_raw_train == stage_size:
        stage_quotas = raw_train_quotas
    elif total_raw_train == stages * stage_size and all(
        count % stages == 0 for count in raw_train_quotas.values()
    ):
        stage_quotas = {cell: count // stages for cell, count in raw_train_quotas.items()}
    else:
        raise ValueError(
            "production quotas must sum to stage_size or evenly divide stages * stage_size"
        )
    if not sum(stage_quotas.values()):
        raise ValueError("empty TRAIN quota")
    raw_reserve = prod.get("reserve_per_quota", 0)
    if type(raw_reserve) is int:
        if raw_reserve < 0:
            raise ValueError("negative reserve_per_quota")
        reserve_quotas = {cell: raw_reserve for cell in stage_quotas}
    else:
        parsed_reserve = quota_cells(record(raw_reserve))
        unknown_reserve = sorted(set(parsed_reserve) - set(stage_quotas))
        if unknown_reserve:
            raise ValueError(
                "reserve_per_quota references unknown cells: " + ", ".join(unknown_reserve)
            )
        reserve_quotas = {cell: parsed_reserve.get(cell, 0) for cell in stage_quotas}
    stage_thinking_targets = _apportion_thinking(
        stage_quotas, thinking_weights, thinking_per_stage, seed
    )
    protected: set[str] = {"heldout24"}
    for value in sequence(raw["exclusions"]):
        path = resolve_ref(value, root, verify=True)
        protected.update(string(v).strip() for v in sequence(read_json(path)["identities"]))
    protected_keys = {key for name in protected for key in aliases(name)}
    gate_paths = [resolve_ref(value, root, verify=True) for value in sequence(raw["gate"])]
    teacher = sha256_file(target)
    _check_13_sources(raw)
    if teacher == isolation.TARGET:
        isolation.selection_inputs(raw, root)
    gate, gate_exact = gate_index(gate_paths)
    if not gate_exact or len(protected) == 1:
        raise ValueError("retrain requires nonempty gate and exclusion identities")

    train_cells = set(stage_quotas) | set(cal_quotas)
    train_match_quotas = {cell: 1 for cell in train_cells}
    total_train_need = {
        cell: cal_quotas.get(cell, 0)
        + stages * stage_quotas.get(cell, 0)
        + reserve_quotas.get(cell, 0)
        for cell in train_cells
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_bytes(output / "specification.json", specification.read_bytes())

    candidates_path = output / ".candidates.jsonl"
    staged_files: list[Path] = [candidates_path]
    pools: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    groups: set[str] = set()
    texts: set[str] = set()
    rejected: Counter[str] = Counter()
    offered: Counter[str] = Counter()
    available: Counter[str] = Counter()
    pii_before = OASST2_AMBIGUOUS_PII.get()
    try:
        with candidates_path.open("wb") as sink:
            for source, source_digest, row in candidates(raw, root):
                kind = string(source["kind"])
                offered[kind] += 1
                if is_excluded_13_train_source(row.get("source"), source.get("repository")):
                    raise ValueError(
                        f"source {row['source']} is excluded from BitDraft 1.3 TRAIN admission"
                    )
                source_license = _require_canonical_license(row, source)
                raw_messages = [record(v) for v in sequence(row["messages"])]
                raw_tools = [record(v) for v in sequence(row["tools"])]
                if has_control_tokens(raw_messages, raw_tools):
                    rejected["control_tokens"] += 1
                    continue
                names = source_names(row) | text_fingerprints(row)
                if (
                    names & protected
                    or has_heldout_identity(names)
                    or has_heldout_record_identity(row)
                ):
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
                role = (
                    "dev"
                    if (dev_permille > 0 and bucket(["role", split], seed) < dev_permille)
                    else "train"
                )
                if row.get("inherited_role") == "dev":
                    role = "dev"
                active_quotas = dev_quotas if role == "dev" else train_match_quotas
                cell = matching_quota(cell_of(row), active_quotas)
                if cell is None:
                    rejected["no_quota_" + role] += 1
                    continue
                groups.add(group)
                texts.update(keys)
                stamped = dict(row) | {
                    "role": role,
                    "ancestry": "verified",
                    "source_sha256": source_digest,
                    "source_license": source_license,
                    "source_revision": source["revision"],
                    "license": source["license"],
                    "repository": source["repository"],
                    "revision": source["revision"],
                }
                encoded = canonical_json(stamped)
                offset = sink.tell()
                sink.write(encoded)
                pool = pools.setdefault((role, cell), [])
                pool.append(
                    (canonical_identity({"id": stamped["id"], "seed": seed}), offset, len(encoded))
                )
                available[role + ":" + cell] += 1
                needed = dev_quotas[cell] if role == "dev" else total_train_need[cell]
                bound = max(2 * needed + 200, 500)
                if len(pool) > 2 * bound:
                    pool.sort(key=_staged_sort_key)
                    del pool[bound:]

        del groups
        del texts
        for key in list(pools):
            pools[key].sort(key=_staged_sort_key)

        seen: set[str] = set()
        reserved_families: set[str] = set()
        withheld = ProtectedCode([])
        dev_identities: set[str] = set()
        cal_identities: set[str] = set()
        fit_identities: set[str] = set()
        reserve_identities: set[str] = set()
        dev_fit_roles: dict[str, str] = {}
        dev_cal_roles: dict[str, str] = {}
        conventions_count: Counter[str] = Counter()
        thinking_total = 0
        sampled_total = 0

        staged_dev = output / ".staged-dev.jsonl"
        staged_cal = output / ".staged-cal.jsonl"
        staged_reserve = output / ".staged-reserve.jsonl"
        staged_files.extend((staged_dev, staged_cal, staged_reserve))
        stage_width = max(3, len(str(stages - 1)))
        staged_stages = [
            output / f".staged-stage-{str(s).zfill(stage_width)}.jsonl" for s in range(stages)
        ]
        staged_files.extend(staged_stages)

        dev_filled: dict[str, Record] = {}
        cal_filled: dict[str, Record] = {}
        fit_filled_counts: Counter[str] = Counter()
        reserve_filled: dict[str, Record] = {}
        stage_meta_counts: list[dict[str, object]] = []
        train_cursors: dict[str, int] = {cell: 0 for cell in train_cells}

        with (
            candidates_path.open("rb") as reader,
            Tokenizer(binary, target, output / "tokenizer.log") as tokenizer,
        ):

            def _take_next(
                role: str,
                cell: str,
                *,
                reserve_all_families: bool,
                force_thinking: bool | None,
            ) -> Record | None:
                pool = pools.get((role, cell), [])
                pos = 0 if role == "dev" else train_cursors.get(cell, 0)
                while pos < len(pool):
                    _, offset, length = pool[pos]
                    pos += 1
                    row = _read_staged(reader, offset, length)
                    family, families = _row_families(row)
                    if families & reserved_families:
                        rejected["reserved_family"] += 1
                        continue
                    comparisons = comparison_texts(row)
                    if any(withheld.matches(t) for t in comparisons):
                        rejected["dev_overlap"] += 1
                        continue
                    final = finalize(
                        row,
                        raw,
                        seed,
                        tokenizer,
                        maximum,
                        protected,
                        seen,
                        rejected,
                        force_thinking=force_thinking,
                        thinking_cap_default=thinking_output_cap,
                        max_total_tokens=max_total_tokens,
                        protected_keys=protected_keys,
                    )
                    if final is None:
                        continue
                    if reserve_all_families:
                        reserved_families.update(families)
                        for content in comparisons:
                            withheld.add(content)
                    else:
                        if family.startswith("tool-schema:"):
                            reserved_families.add(family)
                        reserved_families.update(
                            name for name in families if name.startswith("issue:")
                        )
                    if role != "dev":
                        train_cursors[cell] = pos
                    else:
                        del pool[:pos]
                    return final
                if role != "dev":
                    train_cursors[cell] = pos
                else:
                    pool.clear()
                return None

            # 1. DEV rows first (if any)
            dev_rows_count = 0
            with staged_dev.open("wb") as dev_sink:
                for cell, quota in sorted(dev_quotas.items()):
                    taken = 0
                    while taken < quota:
                        final = _take_next(
                            "dev", cell, reserve_all_families=True, force_thinking=None
                        )
                        if final is None:
                            break
                        final["order"] = taken
                        bind_bank_role(final, dev_fit_roles)
                        bind_bank_role(final, dev_cal_roles)
                        row_names = source_names(final) | {string(final["token_sha256"])}
                        dev_identities.update(row_names)
                        conventions_count[string(final["convention"])] += 1
                        thinking_total += int(final["thinking"] is True)
                        sampled_total += int("sampling" in final)
                        dev_sink.write(canonical_json(final))
                        taken += 1
                        dev_rows_count += 1
                    pools.pop(("dev", cell), None)
                    dev_filled["dev:" + cell] = {
                        "quota": quota,
                        "selected": taken,
                        "available": available["dev:" + cell],
                    }

            # 2. Disjoint CALIBRATION families next
            cal_rows_count = 0
            with staged_cal.open("wb") as cal_sink:
                for cell, quota in sorted(cal_quotas.items()):
                    taken = 0
                    while taken < quota:
                        final = _take_next(
                            "train", cell, reserve_all_families=True, force_thinking=None
                        )
                        if final is None:
                            break
                        final["order"] = taken
                        bind_bank_role(final, dev_cal_roles)
                        row_names = source_names(final) | {string(final["token_sha256"])}
                        cal_identities.update(row_names)
                        cal_sink.write(canonical_json(final))
                        taken += 1
                        cal_rows_count += 1
                    cal_filled["calibration:" + cell] = {
                        "quota": quota,
                        "selected": taken,
                        "available": available["train:" + cell],
                    }

            # 3. Ordered balanced FIT stages
            fit_rows_count = 0
            unfilled_stages: dict[str, Record] = {}
            for s in range(stages):
                stage_rows: list[Record] = []
                stage_cells: dict[str, int] = {}
                for cell, quota in sorted(stage_quotas.items()):
                    think_need = stage_thinking_targets[cell]
                    non_think_need = quota - think_need
                    taken_think = 0
                    taken_non_think = 0
                    while taken_think < think_need:
                        final = _take_next(
                            "train", cell, reserve_all_families=False, force_thinking=True
                        )
                        if final is None:
                            break
                        stage_rows.append(final)
                        taken_think += 1
                    while taken_non_think < non_think_need:
                        final = _take_next(
                            "train", cell, reserve_all_families=False, force_thinking=False
                        )
                        if final is None:
                            break
                        stage_rows.append(final)
                        taken_non_think += 1
                    taken_cell = taken_think + taken_non_think
                    stage_cells[cell] = taken_cell
                    fit_filled_counts[cell] += taken_cell
                    if taken_cell != quota:
                        unfilled_stages[f"stage-{s}:{cell}"] = {
                            "quota": quota,
                            "selected": taken_cell,
                            "thinking_quota": think_need,
                            "thinking_selected": taken_think,
                            "available": available["train:" + cell],
                        }
                ordered_stage = _stratified_stage_order(stage_rows, seed, s)
                with staged_stages[s].open("wb") as stage_sink:
                    for row in ordered_stage:
                        bind_bank_role(row, dev_fit_roles)
                        row_names = source_names(row) | {string(row["token_sha256"])}
                        fit_identities.update(row_names)
                        conventions_count[string(row["convention"])] += 1
                        thinking_total += int(row["thinking"] is True)
                        sampled_total += int("sampling" in row)
                        stage_sink.write(canonical_json(row))
                        fit_rows_count += 1
                stage_meta_counts.append(
                    {
                        "stage": s,
                        "records": len(ordered_stage),
                        "thinking": sum(r["thinking"] is True for r in ordered_stage),
                        "cells": stage_cells,
                    }
                )

            # 4. Deterministic overflow/replacement RESERVE rows
            reserve_rows_count = 0
            with staged_reserve.open("wb") as reserve_sink:
                for cell, quota in sorted(reserve_quotas.items()):
                    if quota == 0:
                        reserve_filled["reserve:" + cell] = {
                            "quota": 0,
                            "selected": 0,
                            "available": available["train:" + cell],
                        }
                        pools.pop(("train", cell), None)
                        continue
                    cell_stage_quota = stage_quotas.get(cell, 0)
                    think_ratio = (
                        stage_thinking_targets.get(cell, 0) / cell_stage_quota
                        if cell_stage_quota > 0
                        else 0.0
                    )
                    think_need = round(quota * think_ratio)
                    non_think_need = quota - think_need
                    taken = 0
                    for force_flag, need in ((True, think_need), (False, non_think_need)):
                        got = 0
                        while got < need:
                            final = _take_next(
                                "train",
                                cell,
                                reserve_all_families=False,
                                force_thinking=force_flag,
                            )
                            if final is None:
                                break
                            final["reserve"] = True
                            final["order"] = taken
                            bind_bank_role(final, dev_fit_roles)
                            row_names = source_names(final) | {string(final["token_sha256"])}
                            reserve_identities.update(row_names)
                            reserve_sink.write(canonical_json(final))
                            got += 1
                            taken += 1
                            reserve_rows_count += 1
                    pools.pop(("train", cell), None)
                    reserve_filled["reserve:" + cell] = {
                        "quota": quota,
                        "selected": taken,
                        "available": available["train:" + cell],
                    }

        fit_filled: dict[str, Record] = {
            "train:" + cell: {
                "quota": stages * quota,
                "selected": fit_filled_counts[cell],
                "available": available["train:" + cell],
            }
            for cell, quota in sorted(stage_quotas.items())
        }
        all_filled: dict[str, Record] = dev_filled | cal_filled | fit_filled | reserve_filled
        unfilled: dict[str, Record] = {
            k: v for k, v in all_filled.items() if v["quota"] != v["selected"]
        } | unfilled_stages
        if unfilled:
            diag = {
                "unfilled": unfilled,
                "offered_by_source": dict(offered),
                "rejected_by_reason": dict(rejected),
            }
            raise ValueError(
                "insufficient supply for production bank: " + json.dumps(diag, sort_keys=True)
            )

        # 5. Mutual protection & streaming publication
        base_protected = protected | dev_identities
        fit_protected = base_protected | cal_identities
        cal_protected = base_protected | fit_identities | reserve_identities
        if fit_identities & cal_identities or reserve_identities & cal_identities:
            raise ValueError("calibration and fit/reserve identities overlap")
        protection_path = output / "protection.json"
        atomic_write_bytes(
            protection_path,
            canonical_json({"schema": "bank-protection-v1", "identities": sorted(fit_protected)}),
        )
        fit_protection_id = canonical_identity(sorted(fit_protected))
        root_binding = file_ref(protection_path, output)
        screened_13 = teacher == isolation.TARGET

        stages_dir = output / "stages"
        stages_dir.mkdir(parents=True, exist_ok=True)
        stage_binding = file_ref(protection_path, stages_dir)
        stage_refs: list[Record] = []

        def _decorated(path: Path, binding: Record, *, purpose: str | None) -> Iterator[Record]:
            for row in json_rows(path):
                bound = row | {"protection": binding}
                if screened_13 and purpose is not None:
                    yield screen_row(
                        bound,
                        teacher,
                        cal_protection_id if purpose == "calibration" else fit_protection_id,
                        purpose,
                    )
                else:
                    yield bound

        cal_protection_id = canonical_identity(sorted(cal_protected))
        for s in range(stages):
            stage_file = stages_dir / f"stage-{str(s).zfill(stage_width)}.jsonl"
            atomic_write_jsonl(
                stage_file, _decorated(staged_stages[s], stage_binding, purpose="fit")
            )
            stage_refs.append(stage_meta_counts[s] | {"file": file_ref(stage_file, output)})

        def _all_fit_rows() -> Iterator[Record]:
            for s in range(stages):
                yield from _decorated(staged_stages[s], root_binding, purpose="fit")

        train_path = output / "train.jsonl"
        atomic_write_jsonl(train_path, _all_fit_rows())

        def _bank_rows() -> Iterator[Record]:
            if dev_rows_count:
                yield from _decorated(staged_dev, root_binding, purpose=None)
            yield from _all_fit_rows()

        bank_path = output / "bank.jsonl"
        atomic_write_jsonl(bank_path, _bank_rows())

        dev_ref: Record | None = None
        if dev_rows_count:
            dev_path = output / "dev.jsonl"
            atomic_write_jsonl(dev_path, _decorated(staged_dev, root_binding, purpose=None))
            dev_ref = file_ref(dev_path)

        cal_ref: Record | None = None
        cal_prot_ref: Record | None = None
        if cal_rows_count:
            cal_protection_path = output / "calibration-protection.json"
            atomic_write_bytes(
                cal_protection_path,
                canonical_json(
                    {"schema": "bank-protection-v1", "identities": sorted(cal_protected)}
                ),
            )
            cal_binding = file_ref(cal_protection_path, output)
            cal_path = output / "calibration.jsonl"
            atomic_write_jsonl(cal_path, _decorated(staged_cal, cal_binding, purpose="calibration"))
            cal_ref = file_ref(cal_path)
            cal_prot_ref = file_ref(cal_protection_path)

        reserve_ref: Record | None = None
        if reserve_rows_count:
            reserve_path = output / "reserve.jsonl"
            atomic_write_jsonl(
                reserve_path, _decorated(staged_reserve, root_binding, purpose="fit")
            )
            reserve_ref = file_ref(reserve_path)

        summary: Record = {
            "schema": "retrain-bank-result-v2",
            "records": dev_rows_count + fit_rows_count,
            "train": fit_rows_count,
            "dev": dev_rows_count,
            "calibration": cal_rows_count,
            "reserve": reserve_rows_count,
            "stages": stages,
            "stage_size": stage_size,
            "thinking_per_stage": thinking_per_stage,
            "stage_files": stage_refs,
            "offered": dict(offered),
            "ambiguous_pii_trees": OASST2_AMBIGUOUS_PII.get() - pii_before,
            "rejected": dict(rejected),
            "cells": all_filled,
            "thinking": thinking_total,
            "sampled": sampled_total,
            "conventions": dict(conventions_count),
            "bank": file_ref(bank_path),
            "train_file": file_ref(train_path),
            "protection": file_ref(protection_path),
        }
        if dev_ref is not None:
            summary["dev_file"] = dev_ref
        if cal_ref is not None:
            summary["calibration_file"] = cal_ref
        if cal_prot_ref is not None:
            summary["calibration_protection"] = cal_prot_ref
        if reserve_ref is not None:
            summary["reserve_file"] = reserve_ref
        disk_summary: Record = dict(summary) | {
            "bank": rebase_ref(summary["bank"], output),
            "train_file": rebase_ref(summary["train_file"], output),
            "protection": root_binding,
        }
        if dev_ref is not None:
            disk_summary["dev_file"] = rebase_ref(dev_ref, output)
        if cal_ref is not None:
            disk_summary["calibration_file"] = rebase_ref(cal_ref, output)
        if cal_prot_ref is not None:
            disk_summary["calibration_protection"] = rebase_ref(cal_prot_ref, output)
        if reserve_ref is not None:
            disk_summary["reserve_file"] = rebase_ref(reserve_ref, output)
        write_json(output / "result.json", disk_summary)
        return summary
    finally:
        for temp in staged_files:
            temp.unlink(missing_ok=True)


def select_retrain(specification: Path, output: Path) -> Record:
    raw = read_json(specification)
    if raw.get("schema") == "retrain-bank-v2":
        return select_production_bank(specification, output)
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
    protected_keys = {key for name in protected for key in aliases(name)}
    gate_paths = [resolve_ref(value, root, verify=True) for value in sequence(raw["gate"])]
    teacher = sha256_file(target)
    if teacher == isolation.TARGET:
        isolation.selection_inputs(raw, root)
        _check_13_sources(raw)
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
        if teacher == isolation.TARGET and is_excluded_13_train_source(
            row.get("source"), source.get("repository")
        ):
            raise ValueError(
                f"source {row['source']} is excluded from BitDraft 1.3 TRAIN admission"
            )
        raw_messages = [record(v) for v in sequence(row["messages"])]
        raw_tools = [record(v) for v in sequence(row["tools"])]
        if has_control_tokens(raw_messages, raw_tools):
            rejected["control_tokens"] += 1
            continue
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
            "source_license": row.get("source_license", source["license"]),
            "source_revision": source["revision"],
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
                pool = sorted(pools.pop((role, cell), []), key=_sort_key)
                taken = 0
                for _, row in pool:
                    if taken >= quota:
                        break
                    family, families = _row_families(row)
                    if families & reserved_families:
                        rejected["reserved_family"] += 1
                        continue
                    comparisons = comparison_texts(row)
                    if any(withheld.matches(t) for t in comparisons):
                        rejected["dev_overlap"] += 1
                        continue
                    final = finalize(
                        row,
                        raw,
                        seed,
                        tokenizer,
                        maximum,
                        protected,
                        seen,
                        rejected,
                        protected_keys=protected_keys,
                    )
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
        diag = {
            "unfilled": missing,
            "offered_by_source": dict(offered),
            "rejected_by_reason": dict(rejected),
        }
        raise ValueError("unfilled retrain quotas: " + json.dumps(diag, sort_keys=True))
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
    atomic_write_jsonl(bank, (row | {"protection": binding} for row in selected))
    if teacher == isolation.TARGET:
        protection_id = canonical_identity(sorted(protected))
        for role in ("train", "dev"):
            role_rows = [row for row in selected if row["role"] == role]
            if role_rows:
                atomic_write_jsonl(
                    output / (role + ".jsonl"),
                    (
                        screen_row(row | {"protection": binding}, teacher, protection_id, "fit")
                        if role == "train"
                        else row | {"protection": binding}
                        for row in role_rows
                    ),
                )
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
