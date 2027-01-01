from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

from bitdraft.data import overlap, protection
from bitdraft.glimmer.data.spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_INTERIOR_CONTROL_IDS,
    GLIMMER_VOCAB_SIZE,
)
from bitdraft.io import (
    canonical_json,
    integer,
    parse_json,
    record,
    sequence,
    sha256_bytes,
    sha256_file,
)

from .glimmer_bank import (
    MANIFEST,
    QUALIFIED,
    TRAIN_COUNT,
    TRAIN_PIN,
    check_indices,
    identity_set,
    train_lines,
)
from .glimmer_parity import TARGET_PIN
from .glimmer_review import AUDIT, REPORT, WRAPPERS, Row, check_pin, require
from .glimmer_tokens import BANK, TOKENIZER, TRAIN, backend

SCHEMA = "glimmer-train-answers-v2"
Decode = Callable[[list[int]], str]


def protected_texts(files: Row) -> Iterable[str]:
    report = AUDIT / "report.json"
    check_pin(report, REPORT)
    pins = json.loads(report.read_bytes())
    for name, digest in pins["pins"].items():
        path = Path("artifacts") / name
        if name.endswith("texts.jsonl"):
            check_pin(path, digest)
            with path.open() as source:
                for line in source:
                    yield json.loads(line)["text"]
        elif name.startswith("suite13-public/suite13-"):
            check_pin(path, digest)
            suite = json.loads(path.read_bytes())
            for task in suite["tasks"]:
                yield from overlap.passages(task)
            for dialogue in suite.get("authored_dev_dialogues", []):
                yield dialogue["first_user"]
                yield dialogue["second_user"]
    for folder, manifest in [(BANK, pins["bank"]), (QUALIFIED, files)]:
        path = folder / "calibration.jsonl"
        check_pin(path, manifest[path.name])
        with path.open() as source:
            for line in source:
                yield from overlap.passages(json.loads(line))


def spans(text: str) -> Iterable[int]:
    parts = text.split()
    for i in range(len(parts) - 23):
        yield hash(tuple(parts[i : i + 24]))


class Exclusions:
    def __init__(self, texts: Iterable[str]):
        self.exact: set[str] = set()
        self.passages: set[int] = set()
        for text in texts:
            value = overlap.normalize(text)
            if value and value not in self.exact:
                self.exact.add(value)
                self.passages.update(spans(value))

    def matches(self, value: str) -> bool:
        return (len(value) >= 32 and value in self.exact) or not self.passages.isdisjoint(
            spans(value)
        )


def qualified(indices: list[int]) -> tuple[list[Row], Row]:
    check_indices(indices)
    manifest = QUALIFIED / "manifest.json"
    check_pin(manifest, MANIFEST)
    files: Row = json.loads(manifest.read_bytes())["files"]
    data = train_lines(max(indices) >= 3000)
    path = QUALIFIED / "train-protection.json"
    check_pin(path, files[path.name])
    blocked = protection.protected_names(path)
    rows = [json.loads(data[i]) for i in indices]
    for i, row in zip(indices, rows, strict=True):
        require(row["stage"] * 1000 + row["order"] == i, "wrong TRAIN position")
        require(row["role"] == "train" and blocked.isdisjoint(identity_set(row)), "excluded source")
    return rows, files


class RowError(ValueError):
    pass


def check(ok: object, issue: str) -> None:
    if not ok:
        raise RowError(issue)


def tokens(raw: object) -> list[int]:
    values = [integer(v) for v in sequence(raw)]
    check(all(0 <= t < GLIMMER_VOCAB_SIZE for t in values), "token_range")
    return values


def validate(row: Row, source: Row, decode: Decode) -> tuple[list[int], int]:
    for key in ("id", "group", "category", "thinking", "sampling", "output_cap"):
        check(canonical_json(row[key]) == canonical_json(source.get(key)), "source_" + key)
    for key in ("role", "order", "stage", "token_sha256"):
        if key in row:
            check(canonical_json(row[key]) == canonical_json(source[key]), "source_" + key)
    if any(key in row for key in ("schema_capture", "target", "bank")):
        check(
            row.get("schema_capture") == "unsloth-v1"
            and row.get("target") == TARGET_PIN
            and row.get("bank") == MANIFEST,
            "provenance",
        )
    if "settings" in row:
        check(
            record(row["settings"])["sampling"]
            == source.get("sampling", "raw_argmax_lowest_id_tie"),
            "sampler",
        )
    p = integer(row["prompt_tokens"])
    inputs = tokens(row["input_tokens"])
    answer = tokens(row["generated_tokens"])
    n = len(answer)
    check(p == source["input_tokens"] and len(inputs) == p + n, "length")
    check(
        protection.canonical_identity({"tokens": inputs[:p]}) == source["token_sha256"],
        "prompt_hash",
    )
    check(inputs[p:] == answer, "answer_suffix")
    check(all(t < 200000 or t in GLIMMER_INTERIOR_CONTROL_IDS for t in answer), "answer_control")
    positions = [integer(t) for t in sequence(row["logit_positions"])]
    greedy = tokens(row["greedy_ids"])
    check(positions == list(range(p - 1, p + n)) and len(greedy) == n + 1, "logit_alignment")
    sampled = row["sampling"] is not None
    differences = sum(a != b for a, b in zip(answer, greedy[:-1], strict=True))
    check(sampled or not differences, "greedy_mismatch")
    cap = row["output_cap"]
    stop = row["stop_type"]
    check(stop in ("eos", "limit") and n <= cap and (stop == "eos" or n == cap), "stop_length")
    if "eog_ids" in row:
        check(set(tokens(row["eog_ids"])) == GLIMMER_EOG_IDS, "eog_ids")
    if not sampled or "next_id" in row:
        last = tokens([row.get("next_id", greedy[-1])])[0]
        check(sampled or last == greedy[-1], "lookahead")
        check((last in GLIMMER_EOG_IDS) == (stop == "eos"), "stop_token")
    check(isinstance(row["text"], str) and row["text"] == decode(answer), "detokenization")
    return answer, differences


def repetitive(ids: list[int]) -> bool:
    if len(ids) < 32:
        return False
    grams = Counter(tuple(ids[i : i + 8]) for i in range(len(ids) - 7))
    return len(grams) < 0.4 * grams.total() or any(
        ids[-width:] * 4 == ids[-4 * width :] for width in range(8, min(len(ids) // 4, 128) + 1)
    )


def structured(source: Row, final: str) -> bool:
    try:
        data = parse_json(final)
    except (ValueError, RecursionError):
        return False
    wrapper = WRAPPERS.get(source["source"])
    if not wrapper:
        return True
    keys = re.findall(r'"(\w+)"', wrapper)
    return (
        isinstance(data, dict)
        and set(data) == set(keys)
        and all(
            isinstance(data[k], str)
            if k == "topic"
            else isinstance(data[k], list) and all(isinstance(item, str) for item in data[k])
            for k in keys
        )
    )


def inspect_answer(
    row: Row, source: Row, ids: list[int], exclude: Exclusions, seen: set[str]
) -> tuple[list[str], list[str], Counter[str]]:
    text = row["text"]
    bad: list[str] = []
    flags: list[str] = []
    counts: Counter[str] = Counter()
    if not text.strip():
        return ["empty"], flags, counts
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]", text):
        bad.append("invalid_text")
    if repetitive(ids):
        bad.append("repetition")
    if row["stop_type"] == "limit":
        flags.append("at_limit")
    final = ""
    start = 0
    for i, part in enumerate(text.split("<|eom|>")):
        prefix = "" if not i else "<|start|>assistant"
        header, sep, body = part.removeprefix(prefix).partition("<|message|>")
        if (
            not part.startswith(prefix)
            or not sep
            or not re.fullmatch(r" to=[^\s<>|=]+", header)
            or "<|" in body
        ):
            bad.append("malformed_route")
            break
        recipient = header[4:]
        kind = {"self": "reasoning", "user": "user", "commentary": "commentary"}.get(
            recipient, "tool"
        )
        try:
            body_start = ids.index(200023, start) + 1
            end = ids.index(200007, start) if 200007 in ids[start:] else len(ids)
        except ValueError:
            bad.append("malformed_route")
            break
        if body_start > end or any(t >= 200000 for t in ids[body_start:end]):
            bad.append("malformed_route")
            break
        counts[kind + "_tokens"] += end - body_start
        start = end + 1
        value = overlap.normalize(body)
        if value and exclude.matches(value):
            bad.append("protected_text")
        counts[kind + "_segments"] += 1
        final = value if kind in ("user", "tool") else ""
        if kind == "tool":
            names = {t.get("function", t).get("name") for t in source["tools"]}
            if recipient not in names:
                bad.append("unknown_tool")
            if "<atem:function_calls>" not in body or "</atem:function_calls>" not in body:
                flags.append("tool_format")
        if kind == "user" and source["category"] == "structured" and not structured(source, body):
            bad.append("invalid_json")
    counts["routing_tokens"] = len(ids) - sum(v for k, v in counts.items() if k.endswith("_tokens"))
    if not final:
        if "malformed_route" not in bad:
            bad.append("no_final_answer")
    elif not any(c.isalnum() for c in final):
        if len(final) >= 12 and len(set(final)) <= 2:
            bad.append("degenerate")
        else:
            flags.append("no_alphanumeric")
    if len(final) >= 64:
        if final in seen:
            bad.append("duplicate_final")
        elif not bad and len(ids) >= 4:
            seen.add(final)
        if any(
            overlap.normalize(m["content"]) == final
            for m in source["messages"]
            if isinstance(m.get("content"), str)
        ):
            flags.append("prompt_echo")
    if source["thinking"] and not counts["reasoning_tokens"]:
        flags.append("no_reasoning")
    if re.match(r"(?:i (?:cannot|can't|am unable to)|i['’]m sorry|as an ai)\b", final):
        flags.append("possible_refusal")
    if text.count("```") % 2:
        flags.append("open_code_fence")
    return sorted(set(bad)), sorted(set(flags)), counts


def measure(source: Row, row: Row, differences: int, counts: Counter[str]) -> Counter[str]:
    n = len(row["generated_tokens"])
    windows = max(0, n - 3)
    answer, greedy = row["generated_tokens"], row["greedy_ids"]
    matching = sum(answer[a + 1 : a + 4] == greedy[a + 1 : a + 4] for a in range(windows))
    counts.update(
        rows=1,
        prompt_tokens=source["input_tokens"],
        cap=source["output_cap"],
        generated=n,
        eos=int(row["stop_type"] == "eos"),
        limit=int(row["stop_type"] == "limit"),
        early_eos=int(row["stop_type"] == "eos" and n < source["output_cap"]),
        d3_windows=windows,
        d3_labels=3 * windows,
        d3_greedy_matching_windows=matching,
        d3_masked_anchors=n - windows,
        d3_groups64=(windows + 63) // 64,
        greedy_differences=differences,
        reasoning_rows=int(counts["reasoning_tokens"] > 0),
        sampled_stop_unverified=int(row["sampling"] is not None and "next_id" not in row),
    )
    return counts


def groups(source: Row) -> list[str]:
    mode = "sampled" if source.get("sampling") else "greedy"
    effort = "thinking" if source["thinking"] else "direct"
    domain = source["category"]
    return ["all", domain, mode, effort, f"{mode}/{effort}", f"{domain}/{mode}/{effort}"]


def summarize(rows: list[Row], metrics: dict[int, Counter[str]]) -> Row:
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    lengths: dict[str, list[int]] = defaultdict(list)
    for i, source in enumerate(rows):
        for group in groups(source):
            totals[group].update(expected_rows=1, expected_cap=source["output_cap"])
            if i in metrics:
                totals[group].update(metrics[i])
                lengths[group].append(metrics[i]["generated"])
    result: Row = {}
    for name, counts in totals.items():
        sizes = sorted(lengths[name])
        group_stats: Row = dict(
            counts,
            rows=len(sizes),
            generated=counts["generated"],
            d3_windows=counts["d3_windows"],
            median=sizes[len(sizes) // 2] if sizes else None,
            p95=sizes[95 * len(sizes) // 100] if sizes else None,
        )
        for key in ("expected_cap", "cap", "generated", "d3_windows", "d3_groups64"):
            total = totals["all"][key]
            group_stats[key + "_share"] = counts[key] / total if total else None
        group_stats["cap_utilization"] = (
            counts["generated"] / counts["cap"] if counts["cap"] else None
        )
        for key in ("generated", "d3_windows", "d3_groups64"):
            share = group_stats[key + "_share"]
            group_stats[key + "_vs_cap_pp"] = (
                100 * (share - group_stats["cap_share"]) if share is not None else None
            )
        result[name] = group_stats
    return result


def read_row(folder: Path) -> tuple[Row, str]:
    path = folder / "row.json"
    seal = folder / "row.sha256"
    check(not any(p.is_symlink() for p in (folder, path, seal)), "symlink")
    check(path.is_file() and path.stat().st_size <= 4 << 20, "row_file")
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    check(
        seal.is_file()
        and seal.stat().st_size <= 128
        and seal.read_bytes().strip() == digest.encode(),
        "checksum",
    )
    return record(parse_json(raw.decode())), digest


def audit(
    root: Path,
    rows: list[Row],
    decode: Decode,
    exclude: Exclusions,
    *,
    verify_features: bool = False,
    indices: list[int] | None = None,
) -> Row:
    runtime = ""
    max_error = 0.0
    if verify_features:
        from bitdraft.glimmer.data.codec import encoded_byte_size

        from .glimmer_capture import TAPS, WIDTH
        from .glimmer_capture import validate as capture_check
    require(root.is_dir() and rows, "expected answer directory and nonempty bank")
    seen: set[str] = set()
    issues: list[Row] = []
    missing: list[int] = []
    invalid: list[int] = []
    quarantine: list[int] = []
    draft_only: list[int] = []
    metrics: dict[int, Counter[str]] = {}
    pins: dict[str, str] = {}
    if indices is None:
        indices = list(range(len(rows)))
    check_indices(indices)
    for i, (source, index) in enumerate(zip(rows, indices, strict=True)):
        folder = root / f"{index:06d}"
        if not folder.exists() and not folder.is_symlink():
            missing.append(i)
            continue
        try:
            row, pins[folder.name] = read_row(folder)
            if verify_features:
                capture_check(row, source)
                key = sha256_bytes(canonical_json(row["provenance"]))
                check(not runtime or key == runtime, "mixed_runtime")
                runtime = key
                n = len(row["input_tokens"])
                for layer in TAPS:
                    path = folder / f"{layer}.i8"
                    meta = row["int8"][str(layer)]
                    check(
                        meta["scale_rows"] == row["prompt_tokens"] and 0 <= meta["rel_l2"] < 0.03,
                        "tap_error",
                    )
                    check(
                        not path.is_symlink()
                        and path.stat().st_size == encoded_byte_size(n, WIDTH)
                        and sha256_file(path) == meta["sha256"],
                        "tap_integrity",
                    )
                    max_error = max(max_error, meta["rel_l2"])
                    if index < 8:
                        bf = folder / f"{layer}.bf16"
                        check(
                            bf.stat().st_size == n * WIDTH * 2 and sha256_file(bf) == meta["bf16"],
                            "bf16_integrity",
                        )
                if i % 100 == 99:
                    print(f"checked={i + 1}", flush=True)
            ids, diff = validate(row, source, decode)
            bad, flags, counts = inspect_answer(row, source, ids, exclude, seen)
            if len(ids) < 4:
                bad.append("no_d3_window")
            if (
                bad == ["no_final_answer"]
                and row["stop_type"] == "limit"
                and (row["sampling"] is None or "next_id" in row)
                and counts["reasoning_segments"] == 1
                and row["text"].startswith(" to=self<|message|>")
                and "<|eom|>" not in row["text"]
                and any(c.isalnum() for c in row["text"].partition("<|message|>")[2])
            ):
                draft_only.append(i)
                flags.extend(bad)
                bad = []
            metrics[i] = measure(source, row, diff, counts)
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            invalid.append(i)
            bad = [str(exc) if isinstance(exc, RowError) else "malformed_record"]
            flags = []
        if bad:
            quarantine.append(i)
        if bad or flags:
            issues.append(dict(index=i, quarantine=bad, flags=flags))
    rejected = set(quarantine)
    kept = {i: m for i, m in metrics.items() if i not in rejected}
    last = max((*metrics, *invalid), default=-1)
    holes = [i for i in missing if i < last]
    return dict(
        schema=SCHEMA,
        train_indices=indices,
        selection_sha256=sha256_bytes(canonical_json([indices, quarantine, draft_only])),
        draft_only=draft_only,
        answer_quarantine=sorted(quarantine + draft_only),
        feature_checks=verify_features,
        runtime_digest=runtime,
        max_tap_error=max_error,
        historical_isolation=False,
        semantic_quality_verified=False,
        expected=len(rows),
        sealed=len(pins),
        complete=len(pins) == len(rows),
        d3_policy=(
            "Each generated anchor has three following generated labels. Exclude EOG and "
            "lookahead. Greedy matching requires agreement on all three labels. Groups64 "
            "assumes equal weight per group of up to 64 windows."
        ),
        missing=missing,
        holes=holes,
        invalid=invalid,
        quarantine=quarantine,
        retained=len(kept),
        sealed_rows_sha256=sha256_bytes(canonical_json(pins)),
        issue_counts=dict(
            Counter(code for issue in issues for code in issue["quarantine"] + issue["flags"])
        ),
        issues=issues,
        observed=summarize(rows, metrics),
        usable=summarize(rows, kept),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit sealed Glimmer TRAIN answers in bank order."
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path, help="new JSON report")
    parser.add_argument("--count", type=int, default=3000, help="expected bank prefix")
    parser.add_argument("--indices", type=Path, help="ordered zero-based qualified TRAIN indices")
    parser.add_argument("--allow-partial", action="store_true", help="allow an unfinished suffix")
    args = parser.parse_args()
    require(
        args.root.is_dir() and not args.out.exists(), "expected input directory and fresh output"
    )
    require(1 <= args.count <= TRAIN_COUNT, "invalid TRAIN count")
    indices = list(range(args.count))
    if args.indices:
        indices = [integer(v) for v in sequence(parse_json(args.indices.read_text()))]
        require(len(indices) == args.count, "selection length")
    rows, files = qualified(indices)
    _, tokenizer = backend()
    exclude = Exclusions(protected_texts(files))
    report = audit(
        args.root,
        rows,
        lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        exclude,
        verify_features=True,
        indices=indices,
    )
    report.update(
        manifest=MANIFEST,
        train_sha256=TRAIN_PIN,
        pool_sha256=TRAIN,
        tokenizer_sha256=TOKENIZER,
        exclusion_report=REPORT,
        protected_text_count=len(exclude.exact),
        protected_text_check="normalized exact >=32 characters or 24 consecutive words",
    )
    report["draft_only_count"] = len(report["draft_only"])
    with args.out.open("xb") as f:
        f.write(canonical_json(report))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "expected",
                    "sealed",
                    "retained",
                    "draft_only_count",
                    "complete",
                    "issue_counts",
                )
            }
        )
    )
    return int(
        bool(
            report["quarantine"]
            or report["holes"]
            or not report["sealed"]
            or (not args.allow_partial and not report["complete"])
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
