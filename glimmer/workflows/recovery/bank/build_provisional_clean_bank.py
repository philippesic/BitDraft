from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import BinaryIO

ROOT = Path("/home/philip/BitDraft")
sys.path.insert(0, str(ROOT))

import bitdraft.data.isolation as isolation
from bitdraft.data import sources
from bitdraft.data.bank import (
    AMBIGUOUS_LICENSES,
    _apportion_thinking,
    _read_staged,
    _require_canonical_license,
    _row_families,
    _staged_sort_key,
    _stratified_stage_order,
    bucket,
    cell_of,
    comparison_texts,
    gate_index,
    matching_quota,
    normalized,
    seeded_value,
    text_fingerprints,
    text_of,
    user_turns,
)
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
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    atomic_write_jsonl,
    canonical_json,
    file_ref,
    integer,
    number,
    read_json,
    record,
    sequence,
    sha256_file,
    string,
    write_json,
)

ARTIFACTS = ROOT / "artifacts"
PROT_DIR = ARTIFACTS / "recovery/bank/provisional-protection"
OUT_DIR = ARTIFACTS / "recovery/bank/provisional-500k"
TEMPLATE_NO_GSM8K = ARTIFACTS / "recovery/bank/reconstructed-500k-spec-no-gsm8k-template.json"

# Conservative target-independent character cap (~16,384 tokens at ~3.5 chars/tok;
# exact target tokenization will be applied per-target before answer generation).
MAX_PROMPT_CHARS = 58000


def prompt_chars(messages: list[Record], tools: list[Record]) -> int:
    total = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        if m.get("tool_calls"):
            total += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    if tools:
        total += len(json.dumps(tools, ensure_ascii=False))
    return total


def finalize_target_independent(
    row: Record,
    spec: Record,
    seed: int,
    protected: set[str],
    protected_keys: set[str],
    seen_digests: set[str],
    rejected: Counter[str],
    *,
    force_thinking: bool | None,
    thinking_cap_default: int,
) -> Record | None:
    category = string(row["category"])
    thinking_share = number(record(spec["thinking"]).get(category, 0))
    thinking = (
        force_thinking
        if force_thinking is not None
        else bucket(["thinking", row["id"]], seed) < 1000 * thinking_share
    )
    caps = record(spec["output_caps"])
    cap = thinking_cap_default if thinking else integer(caps.get(category, caps["default"]))
    messages = [record(v) for v in sequence(row["messages"])]
    original_tools = [record(v) for v in sequence(row["tools"])]
    if sources.has_control_tokens(messages, original_tools):
        rejected["control_tokens"] += 1
        return None
    tools = list(original_tools)
    names = source_names(row) | text_fingerprints(row)
    convention = "native"
    if tools and not is_agentic_repo_source(row.get("source")):
        choices = [string(v) for v in sequence(spec["conventions"])]
        if not choices or any(c not in CONVENTIONS or c == "react" for c in choices):
            raise ValueError("TRAIN conventions exclude the held-out ReAct convention")
        convention = choices[bucket(["convention", row["id"]], seed) % len(choices)]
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
    n_chars = prompt_chars(messages, tools)
    if not 1 <= n_chars <= MAX_PROMPT_CHARS:
        rejected["length_chars"] += 1
        return None
    prompt_digest = canonical_identity(
        {"messages": messages, "tools": tools, "convention": convention, "thinking": thinking}
    )
    names.update(source_names(row | {"messages": messages}))
    names.add(prompt_digest)
    if names & protected or has_heldout_identity(names) or has_heldout_record_identity(row):
        rejected["protected"] += 1
        return None
    if prompt_digest in seen_digests:
        rejected["duplicate_prompt"] += 1
        return None
    sampled = record(spec["sampled"])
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
        "prompt_chars": n_chars,
        "prompt_sha256": prompt_digest,
        "tokenization": "target-independent-provisional",
    }
    if original_tools and not tools:
        result["source_tools"] = original_tools
    if isolation.identity_keys(result) & protected_keys:
        rejected["protected"] += 1
        return None
    seen_digests.add(prompt_digest)
    if sampling is not None:
        result["sampling"] = sampling
    return result


def audit_provisional(
    paths: list[Path],
    protected: set[str],
    protected_keys: set[str],
    gate_shingles: ProtectedCode,
    gate_exact: set[str],
    out_path: Path,
) -> Record:
    total = 0
    seen_ids: set[str] = set()
    seen_groups: set[str] = set()
    seen_prompts: set[str] = set()
    seen_texts: set[str] = set()
    dup_ids = dup_prompts = dup_texts = 0
    categories: Counter[str] = Counter()
    cells: Counter[str] = Counter()
    src_counts: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    conventions: Counter[str] = Counter()
    thinking = sampled = multi_turn = 0
    ctrl_hits = sens_hits = heldout_hits = excl_src_hits = gsm8k_hits = missing_lic = 0
    prot_id_hits = gate_exact_hits = gate_shingle_hits = 0

    for p in paths:
        with p.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                total += 1
                rid = row["id"]
                if rid in seen_ids:
                    dup_ids += 1
                seen_ids.add(rid)
                seen_groups.add(row["group"])
                pd = row["prompt_sha256"]
                if pd in seen_prompts:
                    dup_prompts += 1
                seen_prompts.add(pd)
                txt = text_of(row)
                nt = normalized(txt)
                if nt in seen_texts:
                    dup_texts += 1
                seen_texts.add(nt)

                categories[row["category"]] += 1
                cells[cell_of(row)] += 1
                src = row["source"]
                src_counts[src] += 1
                conventions[row["convention"]] += 1
                if row.get("thinking") is True:
                    thinking += 1
                if row.get("sampling") is not None:
                    sampled += 1
                if sum(m.get("role") != "system" for m in row["messages"]) > 1:
                    multi_turn += 1
                lic = row.get("source_license")
                if not isinstance(lic, str) or not lic.strip() or lic.strip() in AMBIGUOUS_LICENSES:
                    missing_lic += 1
                else:
                    licenses[lic.strip()] += 1
                if sources.is_excluded_13_train_source(src, row.get("repository")):
                    excl_src_hits += 1
                if src == "gsm8k":
                    gsm8k_hits += 1
                if sources.has_control_tokens(row["messages"], row.get("tools") or row.get("source_tools")):
                    ctrl_hits += 1
                if sensitive_text(row):
                    sens_hits += 1
                names = source_names(row) | text_fingerprints(row)
                if has_heldout_identity(names) or has_heldout_record_identity(row):
                    heldout_hits += 1
                if (names & protected) or (isolation.identity_keys(row) & protected_keys):
                    prot_id_hits += 1
                comps = comparison_texts(row)
                keys = {normalized(t) for t in [txt, *user_turns(row), *comps]}
                if keys & gate_exact:
                    gate_exact_hits += 1
                if any(gate_shingles.matches(t) for t in {txt, *comps}):
                    gate_shingle_hits += 1

    issues = (
        dup_ids
        + dup_prompts
        + dup_texts
        + ctrl_hits
        + sens_hits
        + heldout_hits
        + excl_src_hits
        + gsm8k_hits
        + missing_lic
        + prot_id_hits
        + gate_exact_hits
        + gate_shingle_hits
    )
    report: Record = {
        "schema": "provisional-bank-audit-v1",
        "status": "passed_provisional" if issues == 0 else "failed",
        "isolation_certified": False,
        "isolation_certification_note": (
            "NOT certified against missing historical heldout24 opaque digests, "
            "split-audit-1227, suite13, or frozen isolation SNAPSHOT; gsm8k is excluded "
            "conservatively to prevent heldout24 upstream overlap."
        ),
        "records": total,
        "unique_ids": len(seen_ids),
        "unique_groups": len(seen_groups),
        "unique_prompts": len(seen_prompts),
        "unique_texts": len(seen_texts),
        "duplicate_ids": dup_ids,
        "duplicate_prompts": dup_prompts,
        "duplicate_texts": dup_texts,
        "control_tokens": ctrl_hits,
        "sensitive_rows": sens_hits,
        "heldout_rows": heldout_hits,
        "excluded_13_sources": excl_src_hits,
        "gsm8k_rows": gsm8k_hits,
        "missing_source_license": missing_lic,
        "provisional_protected_id_hits": prot_id_hits,
        "provisional_gate_exact_hits": gate_exact_hits,
        "provisional_gate_shingle_hits": gate_shingle_hits,
        "thinking": thinking,
        "thinking_share": round(thinking / total, 4) if total else 0.0,
        "sampled": sampled,
        "multi_turn": multi_turn,
        "categories": dict(sorted(categories.items())),
        "sources": dict(sorted(src_counts.items())),
        "licenses": dict(sorted(licenses.items())),
        "conventions": dict(sorted(conventions.items())),
        "cells": dict(sorted(cells.items())),
    }
    write_json(out_path, report)
    return report


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {OUT_DIR}")
    t0 = time.monotonic()
    spec = read_json(TEMPLATE_NO_GSM8K)
    prot_ids_data = read_json(PROT_DIR / "identities.json")
    protected: set[str] = {"heldout24"} | {
        string(v).strip() for v in sequence(prot_ids_data["identities"])
    }
    protected_keys = {key for name in protected for key in aliases(name)}
    gate_shingles, gate_exact = gate_index([PROT_DIR / "texts.jsonl"])
    print(
        f"Loaded provisional protection in {time.monotonic()-t0:.1f}s: "
        f"identities={len(protected)} keys={len(protected_keys)} gate_exact={len(gate_exact)}",
        flush=True,
    )

    seed = integer(spec["seed"])
    prod = record(spec["production"])
    stages = integer(prod["stages"])
    stage_size = integer(prod["stage_size"])
    thinking_per_stage = integer(prod["thinking_per_stage"])
    thinking_output_cap = integer(prod.get("thinking_output_cap", 2048))
    stage_quotas = {string(k): integer(v) for k, v in record(spec["quotas"]).items()}
    cal_quotas = {string(k): integer(v) for k, v in record(prod["calibration_quotas"]).items()}
    thinking_weights = {string(k): number(v) for k, v in record(spec["thinking"]).items()}
    stage_thinking_targets = _apportion_thinking(
        stage_quotas, thinking_weights, thinking_per_stage, seed
    )

    train_cells = set(stage_quotas) | set(cal_quotas)
    train_match_quotas = {cell: 1 for cell in train_cells}
    total_train_need = {
        cell: cal_quotas.get(cell, 0) + stages * stage_quotas.get(cell, 0)
        for cell in train_cells
    }

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    candidates_path = OUT_DIR / ".candidates.jsonl"
    pools: dict[str, list[tuple[str, int, int]]] = {}
    groups: set[str] = set()
    texts: set[str] = set()
    rejected: Counter[str] = Counter()
    offered: Counter[str] = Counter()
    available: Counter[str] = Counter()

    try:
        t_scan = time.monotonic()
        with candidates_path.open("wb") as sink:
            src_list = sequence(spec["sources"])
            for idx, src_val in enumerate(src_list, 1):
                src = record(src_val)
                kind = string(src["kind"])
                adapter = sources.validate_source(src)
                art_rel = string(record(src["artifact"])["path"])
                path = (ARTIFACTS / art_rel).resolve()
                digest = sha256_file(path)
                if digest != string(record(src["artifact"])["sha256"]):
                    raise ValueError(f"source sha256 mismatch: {path}")
                sources.approved_file(kind, digest)
                sources.verify_companion(kind, path.parent)
                limit = integer(src["limit"])
                for row in islice(adapter(path), limit):
                    offered[kind] += 1
                    if sources.is_excluded_13_train_source(row.get("source"), src.get("repository")):
                        raise ValueError(f"excluded 1.3 source {row['source']}")
                    if row.get("source") == "gsm8k":
                        raise ValueError("gsm8k must not enter provisional heldout24-safe bank")
                    source_license = _require_canonical_license(row, src)
                    raw_messages = [record(v) for v in sequence(row["messages"])]
                    raw_tools = [record(v) for v in sequence(row["tools"])]
                    if sources.has_control_tokens(raw_messages, raw_tools):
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
                    comps = comparison_texts(row)
                    keys = {normalized(t) for t in [text, *user_turns(row), *comps]}
                    if keys & texts:
                        rejected["duplicate_text"] += 1
                        continue
                    if sensitive_text(row):
                        rejected["contact_or_secret"] += 1
                        continue
                    if keys & gate_exact or any(gate_shingles.matches(t) for t in {text, *comps}):
                        rejected["gate_overlap"] += 1
                        continue
                    cell = matching_quota(cell_of(row), train_match_quotas)
                    if cell is None:
                        rejected["no_quota_train"] += 1
                        continue
                    groups.add(group)
                    texts.update(keys)
                    stamped = dict(row) | {
                        "role": "train",
                        "ancestry": "verified",
                        "source_sha256": digest,
                        "source_license": source_license,
                        "source_revision": src["revision"],
                        "license": src["license"],
                        "repository": src["repository"],
                        "revision": src["revision"],
                    }
                    encoded = canonical_json(stamped)
                    offset = sink.tell()
                    sink.write(encoded)
                    pool = pools.setdefault(cell, [])
                    pool.append(
                        (canonical_identity({"id": stamped["id"], "seed": seed}), offset, len(encoded))
                    )
                    available[cell] += 1
                    needed = total_train_need[cell]
                    bound = max(2 * needed + 200, 500)
                    if len(pool) > 2 * bound:
                        pool.sort(key=_staged_sort_key)
                        del pool[bound:]
                if idx % 15 == 0 or idx == len(src_list):
                    print(
                        f"SCAN shards={idx}/{len(src_list)} offered={sum(offered.values())} "
                        f"available={sum(available.values())} elapsed_s={time.monotonic()-t_scan:.1f}",
                        flush=True,
                    )

        del groups
        del texts
        for cell in list(pools):
            pools[cell].sort(key=_staged_sort_key)

        seen_digests: set[str] = set()
        reserved_families: set[str] = set()
        withheld = ProtectedCode([])
        cal_identities: set[str] = set()
        fit_identities: set[str] = set()
        conventions_count: Counter[str] = Counter()
        thinking_total = 0
        sampled_total = 0
        train_cursors: dict[str, int] = {cell: 0 for cell in train_cells}
        stages_dir = OUT_DIR / "stages"
        stages_dir.mkdir(parents=True, exist_ok=True)
        cal_rows: list[Record] = []

        with candidates_path.open("rb") as reader:
            def _take_next(cell: str, *, reserve_all: bool, force_thinking: bool | None) -> Record | None:
                pool = pools.get(cell, [])
                pos = train_cursors.get(cell, 0)
                while pos < len(pool):
                    _, offset, length = pool[pos]
                    pos += 1
                    row = _read_staged(reader, offset, length)
                    family, families = _row_families(row)
                    if families & reserved_families:
                        rejected["reserved_family"] += 1
                        continue
                    comps = comparison_texts(row)
                    if any(withheld.matches(t) for t in comps):
                        rejected["dev_overlap"] += 1
                        continue
                    final = finalize_target_independent(
                        row,
                        spec,
                        seed,
                        protected,
                        protected_keys,
                        seen_digests,
                        rejected,
                        force_thinking=force_thinking,
                        thinking_cap_default=thinking_output_cap,
                    )
                    if final is None:
                        continue
                    if reserve_all:
                        reserved_families.update(families)
                        for content in comps:
                            withheld.add(content)
                    else:
                        if family.startswith("tool-schema:"):
                            reserved_families.add(family)
                        reserved_families.update(
                            name for name in families if name.startswith("issue:")
                        )
                    train_cursors[cell] = pos
                    return final
                train_cursors[cell] = pos
                return None

            # 1. Calibration rows
            cal_filled: dict[str, Record] = {}
            for cell, quota in sorted(cal_quotas.items()):
                taken = 0
                while taken < quota:
                    final = _take_next(cell, reserve_all=True, force_thinking=None)
                    if final is None:
                        break
                    final["order"] = taken
                    cal_identities.update(source_names(final) | {string(final["prompt_sha256"])})
                    cal_rows.append(final)
                    taken += 1
                cal_filled["calibration:" + cell] = {
                    "quota": quota,
                    "selected": taken,
                    "available": available[cell],
                }

            # 2. 500 balanced FIT stages
            fit_filled_counts: Counter[str] = Counter()
            unfilled_stages: dict[str, Record] = {}
            stage_paths: list[Path] = []
            train_path = OUT_DIR / "train.jsonl"
            train_100k_path = OUT_DIR / "train-100k.jsonl"
            with (
                train_path.open("wb") as train_sink,
                train_100k_path.open("wb") as train100k_sink,
            ):
                for s in range(stages):
                    stage_rows: list[Record] = []
                    for cell, quota in sorted(stage_quotas.items()):
                        think_need = stage_thinking_targets[cell]
                        non_think_need = quota - think_need
                        t_got = nt_got = 0
                        while t_got < think_need:
                            final = _take_next(cell, reserve_all=False, force_thinking=True)
                            if final is None:
                                break
                            stage_rows.append(final)
                            t_got += 1
                        while nt_got < non_think_need:
                            final = _take_next(cell, reserve_all=False, force_thinking=False)
                            if final is None:
                                break
                            stage_rows.append(final)
                            nt_got += 1
                        got = t_got + nt_got
                        fit_filled_counts[cell] += got
                        if got != quota:
                            unfilled_stages[f"stage-{s}:{cell}"] = {
                                "quota": quota,
                                "selected": got,
                                "available": available[cell],
                            }
                    ordered = _stratified_stage_order(stage_rows, seed, s)
                    stage_file = stages_dir / f"stage-{s:03d}.jsonl"
                    stage_paths.append(stage_file)
                    with stage_file.open("wb") as st_sink:
                        for row in ordered:
                            fit_identities.update(source_names(row) | {string(row["prompt_sha256"])})
                            conventions_count[string(row["convention"])] += 1
                            thinking_total += int(row["thinking"] is True)
                            sampled_total += int("sampling" in row)
                            line_bytes = canonical_json(row)
                            st_sink.write(line_bytes)
                            train_sink.write(line_bytes)
                            if s < 100:
                                train100k_sink.write(line_bytes)
                    if (s + 1) % 100 == 0:
                        print(
                            f"SELECT stages={s+1}/{stages} fit_rows={sum(fit_filled_counts.values())} "
                            f"elapsed_s={time.monotonic()-t0:.1f}",
                            flush=True,
                        )

        fit_filled: dict[str, Record] = {
            "train:" + cell: {
                "quota": stages * quota,
                "selected": fit_filled_counts[cell],
                "available": available[cell],
            }
            for cell, quota in sorted(stage_quotas.items())
        }
        all_filled = cal_filled | fit_filled
        unfilled = {k: v for k, v in all_filled.items() if v["quota"] != v["selected"]} | unfilled_stages
        if unfilled:
            raise ValueError(
                "insufficient supply: "
                + json.dumps(
                    {
                        "unfilled": unfilled,
                        "offered": dict(offered),
                        "rejected": dict(rejected),
                    },
                    sort_keys=True,
                )
            )
        if fit_identities & cal_identities:
            raise ValueError("calibration and fit identities overlap")

        atomic_write_jsonl(OUT_DIR / "calibration.jsonl", cal_rows)
        atomic_write_bytes(
            OUT_DIR / "protection.json",
            canonical_json(
                {
                    "schema": "provisional-bank-protection-v1",
                    "isolation_certified": False,
                    "identities": sorted(protected | cal_identities),
                }
            ),
        )
        atomic_write_bytes(
            OUT_DIR / "calibration-protection.json",
            canonical_json(
                {
                    "schema": "provisional-bank-protection-v1",
                    "isolation_certified": False,
                    "identities": sorted(protected | fit_identities),
                }
            ),
        )

        print("Running 100K prefix audit...", flush=True)
        audit_100k = audit_provisional(
            [train_100k_path],
            protected,
            protected_keys,
            gate_shingles,
            gate_exact,
            OUT_DIR / "audit-100k.json",
        )
        print(f"100K audit: status={audit_100k['status']} records={audit_100k['records']}", flush=True)

        print("Running 500K full audit...", flush=True)
        audit_500k = audit_provisional(
            stage_paths,
            protected,
            protected_keys,
            gate_shingles,
            gate_exact,
            OUT_DIR / "audit-500k.json",
        )
        print(f"500K audit: status={audit_500k['status']} records={audit_500k['records']}", flush=True)

        summary: Record = {
            "schema": "provisional-bank-result-v1",
            "isolation_certified": False,
            "gsm8k_excluded_for_heldout24_safety": True,
            "tokenization": "target-independent-provisional",
            "train": sum(fit_filled_counts.values()),
            "calibration": len(cal_rows),
            "stages": stages,
            "stage_size": stage_size,
            "thinking": thinking_total,
            "sampled": sampled_total,
            "offered": dict(offered),
            "rejected": dict(rejected),
            "cells": all_filled,
            "conventions": dict(conventions_count),
            "audit_100k_status": audit_100k["status"],
            "audit_500k_status": audit_500k["status"],
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        write_json(OUT_DIR / "result.json", summary)
        if audit_100k["status"] != "passed_provisional" or audit_500k["status"] != "passed_provisional":
            raise SystemExit(1)
        print("PROVISIONAL_500K_BANK_COMPLETE", flush=True)
    finally:
        candidates_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
