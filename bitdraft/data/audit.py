import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import gguf
import pyarrow as pa
import pyarrow.parquet as pq

from bitdraft.data.bank import AMBIGUOUS_LICENSES, cell_of, normalized, text_of
from bitdraft.data.protection import (
    CONTACT,
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    sensitive_text,
    source_names,
)
from bitdraft.data.sources import has_control_tokens, is_excluded_13_train_source
from bitdraft.data.streams import check_shard_provenance, shard_binding, verified_shard
from bitdraft.data.tokenizer import json_rows
from bitdraft.data.writer import MAX_REPLAY_CONTEXT
from bitdraft.io import (
    Record,
    atomic_write_jsonl,
    file_ref,
    fsync_dir,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    string,
    write_json,
)
from bitdraft.supervision import capture_supervision, span_supervision

_THINK_TAG = re.compile(r"</?think>")


class VocabDecoder:
    def __init__(self, vocab: Sequence[object]) -> None:
        visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
        reverse = {chr(b): b for b in visible}
        reverse.update({chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - visible))})
        self.pieces: list[bytes] = []
        for raw_piece in vocab:
            piece = raw_piece if isinstance(raw_piece, str) else string(raw_piece)
            buf = bytearray()
            for ch in piece:
                mapped = reverse.get(ch)
                if mapped is not None:
                    buf.append(mapped)
                else:
                    buf.extend(ch.encode("utf-8"))
            self.pieces.append(bytes(buf))

    def decode(self, ids: Sequence[int]) -> str:
        n = len(self.pieces)
        for tok in ids:
            if not 0 <= tok < n:
                raise ValueError(f"token id {tok} outside vocabulary of size {n}")
        return b"".join(self.pieces[tok] for tok in ids).decode("utf-8", errors="replace")


def load_vocab_decoder(vocab_gguf: Path) -> VocabDecoder:
    reader = gguf.GGUFReader(str(vocab_gguf))
    fields = reader.fields
    if "tokenizer.ggml.tokens" not in fields:
        raise ValueError("GGUF file lacks tokenizer.ggml.tokens")
    tokens = sequence(fields["tokenizer.ggml.tokens"].contents())
    if not tokens:
        raise ValueError("empty GGUF vocabulary")
    return VocabDecoder(tokens)


def _expand_bank_paths(bank_or_stages: Path | Sequence[Path]) -> list[Path]:
    raw_items = [bank_or_stages] if isinstance(bank_or_stages, Path) else list(bank_or_stages)
    resolved: list[Path] = []
    for item in raw_items:
        path = item.resolve()
        if path.is_file():
            resolved.append(path)
        elif path.is_dir():
            stages_dir = path / "stages"
            stage_files = sorted(stages_dir.glob("stage-*.jsonl")) if stages_dir.is_dir() else []
            if stage_files:
                resolved.extend(stage_files)
            elif (path / "train.jsonl").is_file():
                resolved.append(path / "train.jsonl")
            elif (path / "bank.jsonl").is_file():
                resolved.append(path / "bank.jsonl")
            else:
                raise ValueError("no bank JSONL files found in " + str(path))
        else:
            raise ValueError("missing bank path: " + str(path))
    if not resolved:
        raise ValueError("no bank files supplied")
    return resolved


def _expand_shard_paths(writer_dirs: Path | Sequence[Path]) -> list[Path]:
    raw_items = [writer_dirs] if isinstance(writer_dirs, Path) else list(writer_dirs)
    shards: list[Path] = []
    for item in raw_items:
        path = item.resolve()
        if path.is_file():
            shards.append(path)
        elif path.is_dir():
            result_path = path / "result.json"
            if result_path.is_file():
                res = read_json(result_path)
                shards.extend(
                    resolve_ref(ref, path, verify=True) for ref in sequence(res["shards"])
                )
            else:
                found = sorted((path / "shards").glob("streams-*.json"))
                if not found:
                    found = sorted(path.glob("streams-*.json"))
                if not found:
                    raise ValueError("no writer shards found in " + str(path))
                shards.extend(found)
        else:
            raise ValueError("missing writer path: " + str(path))
    if not shards:
        raise ValueError("no writer shards supplied")
    return shards


def _expand_replay_corpora(replay_dirs: Path | Sequence[Path]) -> list[Path]:
    raw_items = [replay_dirs] if isinstance(replay_dirs, Path) else list(replay_dirs)
    corpora: list[Path] = []
    for item in raw_items:
        path = item.resolve()
        if path.is_dir():
            if (path / "mixture.json").is_file():
                path = path / "mixture.json"
            elif (path / "corpus.json").is_file():
                path = path / "corpus.json"
            else:
                raise ValueError("no replay corpus or mixture manifest in " + str(path))
        if not path.is_file():
            raise ValueError("missing replay manifest: " + str(path))
        raw = read_json(path)
        schema = raw.get("schema")
        if schema in ("fused-mixture-v1", "corpus-mixture-v1"):
            for comp in sequence(raw["components"]):
                corpora.append(resolve_ref(record(comp)["source"], path.parent, verify=True))
        elif schema in (1, "fused-corpus-v1"):
            corpora.append(path)
        else:
            raise ValueError("unsupported replay manifest schema: " + str(schema))
    if not corpora:
        raise ValueError("no replay corpora supplied")
    return corpora


def _percentile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    idx = min(len(sorted_values) - 1, max(0, int(round((len(sorted_values) - 1) * q))))
    return sorted_values[idx]


def audit_bank(
    bank_path: Path,
    output: Path | None = None,
    *,
    strict_13: bool = True,
) -> Record:
    files = _expand_bank_paths(bank_path)
    total = 0
    seen_ids: set[str] = set()
    seen_groups: set[str] = set()
    seen_prompts: set[str] = set()
    seen_texts: set[str] = set()
    duplicate_ids = 0
    duplicate_prompts = 0
    duplicate_texts = 0
    invalid_lengths = 0
    roles: Counter[str] = Counter()
    cells: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    conventions: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    output_caps: Counter[str] = Counter()
    multi_turn_by_source: Counter[str] = Counter()
    turn_counts: Counter[str] = Counter()
    thinking_count = 0
    sampled_count = 0
    multi_turn_count = 0
    missing_license_ids: list[str] = []
    excluded_13_ids: list[str] = []
    control_token_ids: list[str] = []
    sensitive_ids: list[str] = []
    heldout_ids: list[str] = []
    exceeds_32768 = 0
    input_lengths: list[int] = []
    max_total_tokens = 0
    samples_by_source: dict[str, tuple[str, Record]] = {}

    for path in files:
        for row in json_rows(path):
            total += 1
            rid = string(row["id"])
            if rid in seen_ids:
                duplicate_ids += 1
            seen_ids.add(rid)
            seen_groups.add(string(row["group"]))
            tok_sha = string(row["token_sha256"])
            if tok_sha in seen_prompts:
                duplicate_prompts += 1
            seen_prompts.add(tok_sha)
            norm_text = normalized(text_of(row))
            if norm_text in seen_texts:
                duplicate_texts += 1
            seen_texts.add(norm_text)

            role = string(row.get("role", "unknown"))
            roles[role] += 1
            cat = string(row["category"])
            sub = string(row["subtype"])
            categories[cat] += 1
            cells[cell_of(row)] += 1
            src = string(row["source"])
            sources[src] += 1
            if cat == "multilingual":
                languages[sub] += 1
            conv = string(row.get("convention", "native"))
            conventions[conv] += 1
            if row.get("thinking") is True:
                thinking_count += 1
            if row.get("sampling") is not None:
                sampled_count += 1

            raw_messages = [record(v) for v in sequence(row["messages"])]
            raw_tools = [record(v) for v in sequence(row.get("tools", []))]
            raw_source_tools = [record(v) for v in sequence(row.get("source_tools", []))]
            non_system_turns = sum(m.get("role") != "system" for m in raw_messages)
            turn_counts[str(non_system_turns)] += 1
            if non_system_turns > 1:
                multi_turn_count += 1
                multi_turn_by_source[src] += 1

            in_tok = integer(row["input_tokens"])
            out_cap = integer(row["output_cap"])
            invalid_lengths += int(in_tok <= 0 or out_cap <= 0)
            input_lengths.append(in_tok)
            output_caps[str(out_cap)] += 1
            total_len = in_tok + out_cap
            if total_len > max_total_tokens:
                max_total_tokens = total_len
            if total_len > MAX_REPLAY_CONTEXT:
                exceeds_32768 += 1

            if has_control_tokens(raw_messages, raw_tools or raw_source_tools):
                control_token_ids.append(rid)
            is_sensitive = sensitive_text(row)
            if is_sensitive:
                sensitive_ids.append(rid)
            role_norm = unicodedata.normalize("NFKC", role).casefold()
            is_heldout = (
                "heldout" in role_norm
                or has_heldout_record_identity(row)
                or has_heldout_identity(source_names(row))
            )
            if is_heldout:
                heldout_ids.append(rid)
            if is_excluded_13_train_source(src, row.get("repository")):
                excluded_13_ids.append(rid)

            src_lic = row.get("source_license")
            if (
                not isinstance(src_lic, str)
                or not src_lic.strip()
                or src_lic.strip() in AMBIGUOUS_LICENSES
            ):
                missing_license_ids.append(rid)
                licenses["<missing>"] += 1
            else:
                licenses[src_lic.strip()] += 1

            if not is_sensitive and not is_heldout:
                sample_rank = canonical_identity({"sample": rid})
                prev = samples_by_source.get(src)
                if prev is None or sample_rank < prev[0]:
                    first_msg = raw_messages[0].get("content", "") if raw_messages else ""
                    last_msg = raw_messages[-1].get("content", "") if raw_messages else ""
                    samples_by_source[src] = (
                        sample_rank,
                        {
                            "id": rid,
                            "source": src,
                            "category": cat,
                            "subtype": sub,
                            "convention": conv,
                            "thinking": row.get("thinking") is True,
                            "input_tokens": in_tok,
                            "output_cap": out_cap,
                            "non_system_turns": non_system_turns,
                            "source_license": src_lic if isinstance(src_lic, str) else None,
                            "first_message_preview": str(first_msg)[:240],
                            "last_message_preview": str(last_msg)[:240],
                        },
                    )

    input_lengths.sort()
    length_stats: Record = {
        "min": input_lengths[0] if input_lengths else 0,
        "max": input_lengths[-1] if input_lengths else 0,
        "mean": (sum(input_lengths) / len(input_lengths)) if input_lengths else 0.0,
        "p50": _percentile(input_lengths, 0.50),
        "p90": _percentile(input_lengths, 0.90),
        "p99": _percentile(input_lengths, 0.99),
        "max_total_tokens": max_total_tokens,
        "exceeds_32768": exceeds_32768,
    }
    has_issues = bool(
        not total
        or invalid_lengths
        or duplicate_ids
        or duplicate_prompts
        or duplicate_texts
        or exceeds_32768
        or missing_license_ids
        or excluded_13_ids
        or control_token_ids
        or sensitive_ids
        or heldout_ids
    )
    report: Record = {
        "schema": "bank-quality-audit-v1",
        "status": "rejected" if has_issues else "passed",
        "files": [str(p) for p in files],
        "records": total,
        "unique_ids": len(seen_ids),
        "unique_groups": len(seen_groups),
        "unique_prompts": len(seen_prompts),
        "unique_texts": len(seen_texts),
        "duplicate_ids": duplicate_ids,
        "duplicate_prompts": duplicate_prompts,
        "duplicate_texts": duplicate_texts,
        "invalid_lengths": invalid_lengths,
        "roles": dict(roles),
        "categories": dict(categories),
        "cells": dict(cells),
        "sources": dict(sources),
        "languages": dict(languages),
        "conventions": dict(conventions),
        "thinking": thinking_count,
        "thinking_share": (thinking_count / total) if total else 0.0,
        "sampled": sampled_count,
        "multi_turn": {
            "count": multi_turn_count,
            "by_source": dict(multi_turn_by_source),
            "turn_distribution": dict(turn_counts),
        },
        "input_tokens": length_stats,
        "output_caps": dict(output_caps),
        "licenses": dict(licenses),
        "missing_source_license": len(missing_license_ids),
        "missing_source_license_ids": missing_license_ids[:50],
        "excluded_13_sources": len(excluded_13_ids),
        "excluded_13_source_ids": excluded_13_ids[:50],
        "control_tokens": len(control_token_ids),
        "control_token_ids": control_token_ids[:50],
        "sensitive_rows": len(sensitive_ids),
        "sensitive_row_ids": sensitive_ids[:50],
        "heldout_rows": len(heldout_ids),
        "samples": [entry[1] for _, entry in sorted(samples_by_source.items())],
    }
    if output is not None:
        write_json(output, report)
    if strict_13 and excluded_13_ids:
        raise ValueError(
            f"1.3 bank audit refuses {len(excluded_13_ids)} row(s) from excluded TRAIN sources: "
            + ", ".join(excluded_13_ids[:5])
        )
    return report


def _think_tags_balanced(text: str) -> bool:
    depth = 0
    for match in _THINK_TAG.finditer(text):
        tag = match.group(0)
        if tag == "<think>":
            depth += 1
        else:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _stream_min3_windows(
    record_id: str,
    tokens: tuple[int, ...],
    prompt_tokens: int,
    spans: tuple[tuple[int, int], ...],
    stop_type: str,
    eog: frozenset[int],
) -> int:
    positions = tuple(pos for first, last in spans for pos in range(first, last + 1))
    eog_token = min(eog) if eog else 0
    non_eog_sentinel = max(max(tokens, default=0), max(eog, default=0)) + 1
    labels: list[int] = []
    for pos in positions:
        if pos + 1 < len(tokens):
            labels.append(tokens[pos + 1])
        else:
            labels.append(eog_token if stop_type == "eos" else non_eog_sentinel)
    windows = span_supervision(
        record_id,
        tokens,
        spans,
        positions,
        tuple(labels),
        eog,
        min_labels=3,
        open_end=True,
    )
    return len(windows)


def audit_streams(
    writer_dir: Path,
    vocab_gguf: Path,
    output: Path | None = None,
    *,
    reserve_bank: Path | None = None,
    replacement_output: Path | None = None,
) -> Record:
    decoder = load_vocab_decoder(vocab_gguf)
    shards = _expand_shard_paths(writer_dir)
    writer_root = writer_dir.resolve()
    spec_path = (
        writer_root / "specification.json"
        if writer_root.is_dir()
        else writer_root.parent.parent / "specification.json"
    )
    writer_spec: Record | None = read_json(spec_path) if spec_path.is_file() else None
    eog: frozenset[int] = (
        frozenset(integer(v) for v in sequence(writer_spec["eog_ids"]))
        if writer_spec is not None and "eog_ids" in writer_spec
        else frozenset()
    )

    total = 0
    skipped_records = 0
    skipped_shards: list[str] = []
    empty_shards: list[str] = []
    stop_reasons: Counter[str] = Counter()
    cap_hits = 0
    empty_outputs: list[str] = []
    zero_window_rows: list[str] = []
    sensitive_answers: list[str] = []
    unbalanced_think_eos: list[str] = []
    unbalanced_think_limit: list[str] = []
    non_thinking_with_think: list[str] = []
    thinking_rows = 0
    balanced_think_rows = 0
    total_min3_windows = 0
    answer_lengths: list[int] = []
    rejection_reasons: dict[str, list[str]] = {}
    row_meta: dict[str, tuple[str, str, bool | None]] = {}
    used_ids: set[str] = set()
    used_groups: set[str] = set()
    used_prompts: set[str] = set()

    for shard_path in shards:
        shard = read_json(shard_path)
        if shard.get("schema") != "token-stream-bank-v1":
            raise ValueError("unsupported shard schema: " + str(shard_path))
        shard_skipped = sequence(shard.get("skipped", []))
        if shard_skipped:
            skipped_records += len(shard_skipped)
            skipped_shards.append(str(shard_path))
        rows = [record(v) for v in sequence(shard["records"])]
        if not rows:
            empty_shards.append(str(shard_path))
        if writer_spec is not None and shard_path.with_suffix(".receipt").is_file():
            verified_shard(shard_path, shard_binding(writer_spec, [string(r["id"]) for r in rows]))
        check_shard_provenance(shard, rows)
        prov_map = record(shard.get("provenance", {}))
        for row in rows:
            total += 1
            rid = string(row["id"])
            used_ids.add(rid)
            used_groups.add(string(row["group"]))
            stream = record(row["stream"])
            tokens = tuple(integer(v) for v in sequence(stream["tokens"]))
            prompt_tokens = integer(stream["prompt_tokens"])
            used_prompts.add(canonical_identity({"tokens": list(tokens[:prompt_tokens])}))
            answer_ids = tokens[prompt_tokens:]
            answer_lengths.append(len(answer_ids))
            origin = record(stream["origin"])
            stop_type = string(origin["stop_type"])
            stop_reasons[stop_type] += 1
            output_cap = integer(origin.get("output_cap", len(answer_ids)))
            if stop_type == "limit" or (output_cap > 0 and len(answer_ids) >= output_cap):
                cap_hits += 1

            spans = tuple(
                (integer(sequence(s)[0]), integer(sequence(s)[1]))
                for s in sequence(stream["supervised_spans"])
            )
            min3_count = _stream_min3_windows(rid, tokens, prompt_tokens, spans, stop_type, eog)
            total_min3_windows += min3_count

            answer_text = decoder.decode(answer_ids)
            reasons: list[str] = []
            if len(answer_ids) == 0:
                empty_outputs.append(rid)
                reasons.append("empty_output")
            if min3_count == 0:
                zero_window_rows.append(rid)
                reasons.append("zero_min3_windows")
            if CONTACT.search(answer_text) is not None or sensitive_text(
                {
                    "source": row["source"],
                    "messages": [{"role": "assistant", "content": answer_text}],
                    "tools": [],
                }
            ):
                sensitive_answers.append(rid)
                reasons.append("sensitive_answer")

            raw_thinking = stream.get("thinking")
            thinking_flag: bool | None = raw_thinking if type(raw_thinking) is bool else None
            if row.get("source_row") is not None:
                source_row = record(row["source_row"])
                if "thinking" in source_row:
                    src_thinking = source_row["thinking"]
                    if type(src_thinking) is not bool or src_thinking is not thinking_flag:
                        thinking_flag = None
            prov_entry = record(prov_map[rid]) if rid in prov_map else {}
            if "thinking" in prov_entry:
                prov_thinking = prov_entry["thinking"]
                if type(prov_thinking) is not bool or prov_thinking is not thinking_flag:
                    thinking_flag = None
            if thinking_flag is None:
                reasons.append("invalid_thinking")
            is_thinking = thinking_flag is True
            has_think_tags = "<think>" in answer_text or "</think>" in answer_text
            if is_thinking:
                thinking_rows += 1
                if _think_tags_balanced(answer_text):
                    balanced_think_rows += 1
                elif stop_type == "eos":
                    unbalanced_think_eos.append(rid)
                else:
                    unbalanced_think_limit.append(rid)
            elif has_think_tags:
                non_thinking_with_think.append(rid)

            cat = string(prov_entry.get("category", row.get("topic", "unknown")))
            sub = string(prov_entry.get("subtype", "default"))
            row_meta[rid] = (cat, sub, thinking_flag)
            if reasons:
                rejection_reasons[rid] = reasons

    rejected_ids = sorted(rejection_reasons)
    admitted_ids = sorted(used_ids - set(rejected_ids))
    replacements: list[Record] = []
    unreplaced_ids: list[str] = []
    selected_reserve_rows: list[Record] = []

    if reserve_bank is not None and rejected_ids:
        reserve_candidates = list(json_rows(reserve_bank))
        available_reserve: list[Record] = []
        for cand in reserve_candidates:
            cid = string(cand["id"])
            cgroup = string(cand["group"])
            cprompt = string(cand["token_sha256"])
            if (
                cand.get("role") != "train"
                or cid in used_ids
                or cgroup in used_groups
                or cprompt in used_prompts
                or is_excluded_13_train_source(cand.get("source"), cand.get("repository"))
                or has_heldout_record_identity(cand)
            ):
                continue
            available_reserve.append(cand)
        consumed_indices: set[int] = set()
        for bad_id in rejected_ids:
            cat, sub, bad_thinking = row_meta[bad_id]
            if type(bad_thinking) is not bool:
                unreplaced_ids.append(bad_id)
                continue
            picked_idx: int | None = None
            for tier in (0, 1):
                for idx, cand in enumerate(available_reserve):
                    if idx in consumed_indices or string(cand["category"]) != cat:
                        continue
                    cid = string(cand["id"])
                    cgroup = string(cand["group"])
                    cprompt = string(cand["token_sha256"])
                    if cid in used_ids or cgroup in used_groups or cprompt in used_prompts:
                        continue
                    cand_thinking = cand.get("thinking")
                    if type(cand_thinking) is not bool or cand_thinking is not bad_thinking:
                        continue
                    if tier == 0 and string(cand["subtype"]) != sub:
                        continue
                    picked_idx = idx
                    break
                if picked_idx is not None:
                    break
            if picked_idx is None:
                unreplaced_ids.append(bad_id)
                continue
            consumed_indices.add(picked_idx)
            chosen = available_reserve[picked_idx]
            used_ids.add(string(chosen["id"]))
            used_groups.add(string(chosen["group"]))
            used_prompts.add(string(chosen["token_sha256"]))
            selected_reserve_rows.append(chosen)
            replacements.append(
                {
                    "replaced_id": bad_id,
                    "reasons": rejection_reasons[bad_id],
                    "replacement_id": string(chosen["id"]),
                }
            )
        if replacement_output is not None and selected_reserve_rows:
            atomic_write_jsonl(replacement_output, selected_reserve_rows)

    answer_lengths.sort()
    passed = (
        not rejected_ids
        and skipped_records == 0
        and not empty_shards
        and total > 0
        and len(admitted_ids) > 0
    )
    report: Record = {
        "schema": "stream-quality-audit-v1",
        "status": "passed" if passed else "rejected",
        "shards": [str(p) for p in shards],
        "records": total,
        "admitted": len(admitted_ids),
        "rejected": len(rejected_ids),
        "skipped_records": skipped_records,
        "skipped_shards": skipped_shards,
        "empty_shards": empty_shards,
        "rejected_ids": rejected_ids,
        "rejection_reasons": rejection_reasons,
        "empty_outputs": len(empty_outputs),
        "empty_output_ids": empty_outputs,
        "zero_window_rows": len(zero_window_rows),
        "zero_window_ids": zero_window_rows,
        "sensitive_answers": len(sensitive_answers),
        "sensitive_answer_ids": sensitive_answers,
        "cap_hits": cap_hits,
        "stop_reasons": dict(stop_reasons),
        "estimated_min3_windows": total_min3_windows,
        "is_estimate": True,
        "total_min3_windows": total_min3_windows,
        "answer_tokens": {
            "min": answer_lengths[0] if answer_lengths else 0,
            "max": answer_lengths[-1] if answer_lengths else 0,
            "mean": (sum(answer_lengths) / len(answer_lengths)) if answer_lengths else 0.0,
            "p50": _percentile(answer_lengths, 0.50),
            "p90": _percentile(answer_lengths, 0.90),
            "p99": _percentile(answer_lengths, 0.99),
        },
        "think_balance": {
            "thinking_rows": thinking_rows,
            "balanced": balanced_think_rows,
            "unbalanced_eos": len(unbalanced_think_eos),
            "unbalanced_eos_ids": unbalanced_think_eos,
            "unbalanced_limit": len(unbalanced_think_limit),
            "unbalanced_limit_ids": unbalanced_think_limit,
            "non_thinking_with_think_tag": len(non_thinking_with_think),
        },
    }
    if reserve_bank is not None:
        report["replacements"] = replacements
        report["unreplaced_ids"] = unreplaced_ids
        if replacement_output is not None and selected_reserve_rows:
            report["replacement_bank"] = file_ref(replacement_output)
    if output is not None:
        write_json(output, report)
    return report


def export_option_a_dataset(
    bank_or_stages: Path | Sequence[Path],
    writer_dirs: Path | Sequence[Path],
    replay_dirs: Path | Sequence[Path],
    vocab_gguf: Path,
    output: Path,
    *,
    format: str | None = None,
) -> Record:
    out_format = (
        format if format is not None else ("parquet" if output.suffix == ".parquet" else "jsonl")
    )
    if out_format not in {"jsonl", "parquet"}:
        raise ValueError("export format must be jsonl or parquet")
    decoder = load_vocab_decoder(vocab_gguf)

    # 1. Load & validate final admitted fit bank rows
    bank_rows: dict[str, Record] = {}
    bank_order: list[str] = []
    seen_prompts: set[str] = set()
    for path in _expand_bank_paths(bank_or_stages):
        for row in json_rows(path):
            rid = string(row["id"])
            if row.get("role") != "train":
                raise ValueError("Option A export refuses non-train row: " + rid)
            if "screen" in row and record(row["screen"]).get("purpose") != "fit":
                raise ValueError("Option A export excludes non-fit/calibration row: " + rid)
            if has_heldout_record_identity(row) or has_heldout_identity(source_names(row)):
                raise ValueError("Option A export refuses protected/heldout row: " + rid)
            if is_excluded_13_train_source(row.get("source"), row.get("repository")):
                raise ValueError(
                    f"Option A export refuses excluded 1.3 TRAIN source {row.get('source')} for {rid}"
                )
            if rid in bank_rows:
                raise ValueError("duplicate bank row in Option A export: " + rid)
            tok_sha = string(row["token_sha256"])
            if tok_sha in seen_prompts:
                raise ValueError("duplicate prompt in Option A export: " + rid)
            seen_prompts.add(tok_sha)
            bank_rows[rid] = row
            bank_order.append(rid)
    if not bank_rows:
        raise ValueError("Option A export requires at least one admitted fit row")

    # 2. Load & verify writer records
    writer_rows: dict[str, Record] = {}
    for shard_path in _expand_shard_paths(writer_dirs):
        shard = read_json(shard_path)
        if shard.get("schema") != "token-stream-bank-v1":
            raise ValueError("unsupported writer shard schema: " + str(shard_path))
        if sequence(shard.get("skipped", [])):
            raise ValueError("Option A export refuses shard with skipped records")
        entries = [record(v) for v in sequence(shard["records"])]
        spec_path = shard_path.parent.parent / "specification.json"
        if spec_path.is_file() and shard_path.with_suffix(".receipt").is_file():
            verified_shard(
                shard_path,
                shard_binding(read_json(spec_path), [string(r["id"]) for r in entries]),
            )
        check_shard_provenance(shard, entries)
        for entry in entries:
            rid = string(entry["id"])
            if entry.get("role") != "train":
                raise ValueError("Option A export refuses non-train writer row: " + rid)
            if "screen" in entry and record(entry["screen"]).get("purpose") != "fit":
                raise ValueError("Option A export excludes non-fit/calibration writer row: " + rid)
            if is_excluded_13_train_source(entry.get("source"), entry.get("repository")):
                raise ValueError(
                    f"Option A export refuses excluded 1.3 TRAIN writer source {entry.get('source')} for {rid}"
                )
            if rid in writer_rows:
                raise ValueError("duplicate writer row in Option A export: " + rid)
            writer_rows[rid] = entry

    # 3. Load & verify replay records
    replay_meta_by_id: dict[str, Record] = {}
    replay_row_by_id: dict[str, Record] = {}
    for corpus_path in _expand_replay_corpora(replay_dirs):
        manifest = read_json(corpus_path)
        for item in sequence(manifest["records"]):
            rrow = record(item)
            rid = string(rrow["id"])
            if rrow.get("role") != "train":
                raise ValueError("Option A export refuses non-train replay row: " + rid)
            if "screen" in rrow and record(rrow["screen"]).get("purpose") != "fit":
                raise ValueError("Option A export excludes non-fit/calibration replay row: " + rid)
            if is_excluded_13_train_source(rrow.get("source"), rrow.get("repository")):
                raise ValueError(
                    f"Option A export refuses excluded 1.3 TRAIN replay source {rrow.get('source')} for {rid}"
                )
            if rid in replay_meta_by_id:
                raise ValueError("duplicate replay row in Option A export: " + rid)
            meta_path = resolve_ref(rrow["metadata"], corpus_path.parent, verify=True)
            replay_meta_by_id[rid] = read_json(meta_path)
            replay_row_by_id[rid] = rrow

    # 4. Require exact 1-to-1 join across bank, writer, and replay
    bank_ids = set(bank_rows)
    if set(writer_rows) != bank_ids:
        missing_w = sorted(bank_ids - set(writer_rows))[:5]
        extra_w = sorted(set(writer_rows) - bank_ids)[:5]
        raise ValueError(f"Option A writer/bank mismatch (missing={missing_w}, extra={extra_w})")
    if set(replay_meta_by_id) != bank_ids:
        missing_r = sorted(bank_ids - set(replay_meta_by_id))[:5]
        extra_r = sorted(set(replay_meta_by_id) - bank_ids)[:5]
        raise ValueError(f"Option A replay/bank mismatch (missing={missing_r}, extra={extra_r})")

    # 5. Join, verify cryptographic & content consistency, and build public rows
    exported: list[Record] = []
    license_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    total_min3_windows = 0
    target_sha: str | None = None

    for rid in bank_order:
        brow = bank_rows[rid]
        wrow = writer_rows[rid]
        rmeta = replay_meta_by_id[rid]
        rrow = replay_row_by_id[rid]

        src_lic = brow.get("source_license")
        if (
            not isinstance(src_lic, str)
            or not src_lic.strip()
            or src_lic.strip() in AMBIGUOUS_LICENSES
        ):
            raise ValueError("missing or ambiguous source_license for " + rid)
        clean_license = src_lic.strip()

        wstream = record(wrow["stream"])
        wsource = record(wrow["source_row"])
        worigin = record(wstream["origin"])
        if wsource.get("bank_row_sha256") != canonical_identity(brow):
            raise ValueError("writer bank_row_sha256 disagrees with bank row for " + rid)
        wtokens = tuple(integer(v) for v in sequence(wstream["tokens"]))
        rtokens = tuple(integer(v) for v in sequence(rmeta["input_tokens"]))
        prompt_len = integer(brow["input_tokens"])
        if (
            wtokens != rtokens
            or integer(wstream["prompt_tokens"]) != prompt_len
            or integer(rmeta["prompt_tokens"]) != prompt_len
            or canonical_identity({"tokens": list(wtokens[:prompt_len])}) != brow["token_sha256"]
        ):
            raise ValueError("tokenization or stream mismatch across bank/writer/replay for " + rid)

        row_target = string(rmeta["target_sha256"])
        if string(wstream["target_sha256"]) != row_target:
            raise ValueError("writer and replay target_sha256 disagree for " + rid)
        if target_sha is None:
            target_sha = row_target
        elif row_target != target_sha:
            raise ValueError("mixed target_sha256 across Option A export")

        if "screen" in brow:
            bscreen = brow["screen"]
            if wrow.get("screen") != bscreen or rrow.get("screen") != bscreen:
                raise ValueError("screen mismatch across bank/writer/replay for " + rid)
            if rmeta.get("screen_sha256") != canonical_identity(bscreen):
                raise ValueError("replay metadata screen_sha256 mismatch for " + rid)

        windows = capture_supervision(rid, rmeta, min_labels=3)
        if not windows:
            raise ValueError("Option A export refuses 0-window row: " + rid)
        total_min3_windows += len(windows)

        prompt_ids = list(wtokens[:prompt_len])
        answer_ids = list(wtokens[prompt_len:])
        prompt_text = decoder.decode(prompt_ids)
        answer_text = decoder.decode(answer_ids)
        if CONTACT.search(answer_text) is not None or sensitive_text(
            {
                "source": brow["source"],
                "messages": [{"role": "assistant", "content": answer_text}],
                "tools": [],
            }
        ):
            raise ValueError("Option A export refuses sensitive answer text for " + rid)

        spans = [
            [integer(sequence(s)[0]), integer(sequence(s)[1])]
            for s in sequence(rmeta.get("supervised_spans", [[prompt_len - 1, len(wtokens) - 1]]))
        ]
        exported_row: Record = {
            "id": rid,
            "source": string(brow["source"]),
            "source_key": string(brow["source_key"]),
            "source_revision": brow.get("source_revision", brow.get("revision")),
            "source_sha256": brow.get("source_sha256"),
            "source_license": clean_license,
            "repository": brow.get("repository"),
            "repository_license": brow.get("repository_license"),
            "repo_name": brow.get("repo_name"),
            "category": string(brow["category"]),
            "subtype": string(brow["subtype"]),
            "convention": string(brow.get("convention", "native")),
            "thinking": brow.get("thinking") is True,
            "messages": brow["messages"],
            "tools": brow.get("tools", []),
            "source_tools": brow.get("source_tools", []),
            "prompt_text": prompt_text,
            "answer_text": answer_text,
            "prompt_token_ids": prompt_ids,
            "answer_token_ids": answer_ids,
            "prompt_tokens": prompt_len,
            "answer_tokens": len(answer_ids),
            "supervised_spans": spans,
            "logit_positions": [integer(v) for v in sequence(rmeta["logit_positions"])],
            "greedy_ids": [integer(v) for v in sequence(rmeta["greedy_ids"])],
            "eog_ids": [integer(v) for v in sequence(rmeta["eog_ids"])],
            "min3_windows": len(windows),
            "output_cap": integer(brow["output_cap"]),
            "stop_type": worigin.get("stop_type"),
            "temperature": worigin.get("temperature", 0.0),
            "top_p": worigin.get("top_p", 1.0),
            "seed": worigin.get("seed"),
            "target_sha256": row_target,
            "template_sha256": brow.get("template_sha256"),
            "token_sha256": string(brow["token_sha256"]),
            "tokens_sha256": string(wstream["tokens_sha256"]),
            "trajectory_sha256": brow.get("trajectory_sha256"),
            "cut": brow.get("cut"),
            "stage": brow.get("stage"),
        }
        exported.append(exported_row)
        license_counts[clean_license] += 1
        source_counts[string(brow["source"])] += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    if out_format == "jsonl":
        atomic_write_jsonl(output, exported)
    else:
        columns: dict[str, list[object]] = {
            "id": [],
            "source": [],
            "source_key": [],
            "source_revision": [],
            "source_sha256": [],
            "source_license": [],
            "repository": [],
            "repository_license": [],
            "repo_name": [],
            "category": [],
            "subtype": [],
            "convention": [],
            "thinking": [],
            "messages_json": [],
            "tools_json": [],
            "source_tools_json": [],
            "prompt_text": [],
            "answer_text": [],
            "prompt_token_ids": [],
            "answer_token_ids": [],
            "prompt_tokens": [],
            "answer_tokens": [],
            "supervised_spans": [],
            "logit_positions": [],
            "greedy_ids": [],
            "eog_ids": [],
            "min3_windows": [],
            "output_cap": [],
            "stop_type": [],
            "temperature": [],
            "top_p": [],
            "seed": [],
            "target_sha256": [],
            "template_sha256": [],
            "token_sha256": [],
            "tokens_sha256": [],
            "trajectory_sha256": [],
            "cut": [],
            "stage": [],
        }
        for row in exported:
            for col in columns:
                if col == "messages_json":
                    columns[col].append(json.dumps(row["messages"], ensure_ascii=False))
                elif col == "tools_json":
                    columns[col].append(json.dumps(row["tools"], ensure_ascii=False))
                elif col == "source_tools_json":
                    columns[col].append(json.dumps(row["source_tools"], ensure_ascii=False))
                else:
                    columns[col].append(row[col])
        tbl = pa.table(columns)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".parquet", dir=output.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            pq.write_table(tbl, tmp)
            with tmp.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp, output)
            fsync_dir(output.parent)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    return {
        "schema": "option-a-export-v1",
        "format": out_format,
        "records": len(exported),
        "output": file_ref(output),
        "licenses": dict(license_counts),
        "sources": dict(source_counts),
        "total_min3_windows": total_min3_windows,
        "target_sha256": target_sha,
    }
