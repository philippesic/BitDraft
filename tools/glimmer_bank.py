from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from bitdraft.data import bank, overlap, protection
from bitdraft.data.writer import stream_aliases
from bitdraft.glimmer.data.spec import GLIMMER_TEMPLATE_SHA256
from bitdraft.io import canonical_json, file_ref, sha256_bytes, sha256_file

from .glimmer_review import (
    REPORT,
    ROOT,
    SPEC,
    Row,
    body,
    check_pin,
    history,
    inputs,
    require,
    terminal_task,
    words,
)
from .glimmer_tokens import BANK, TOKENIZER, TRAIN

FROZEN = Path("artifacts/recovery/screen-tokenize/review-v1/protection.json")
PROTECTION = "461174fbba07d888346cfee549eff2451aa0dd71ae4e38cadca33295f5b4c0bc"
TOKEN_ROWS = "168f626cca2ad2519cb49f524024ea5df3aa4bd1fab8950ca2265d00205231d2"
LEDGER = "f347bf106aa49e0c2dced39186490f803464064db69cda56fe9335445a6f6487"
SOURCES = "aab466473f437db960a68e05c00ac7cf53d7ab354dbc9b71880efcdcffeb060f"
Cell = tuple[str, bool, bool]
QUALIFIED = ROOT / "qualified"
MANIFEST = "350516683877203d5bd8dd922eb5b1b3036f18ba48bd86bea17c59eefcde3489"
TRAIN_COUNT = 100000
TRAIN_PIN = "49cd1326fc80587a7cf205cd50aa5541b24bbe726af980c9fe099f86b48e9ebd"


def check_indices(indices: list[int]) -> None:
    require(
        bool(indices)
        and all(type(i) is int and 0 <= i < TRAIN_COUNT for i in indices)
        and len(set(indices)) == len(indices),
        "expected distinct qualified TRAIN indices",
    )


@lru_cache(maxsize=2)
def train_lines(full: bool) -> tuple[bytes, ...]:
    check_pin(QUALIFIED / "manifest.json", MANIFEST)
    manifest = json.loads((QUALIFIED / "manifest.json").read_bytes())
    name = "train.jsonl" if full else "screen-3000.jsonl"
    data = (QUALIFIED / name).read_bytes()
    require(
        manifest["train_input"] == TRAIN and manifest["files"]["train.jsonl"] == TRAIN_PIN,
        "TRAIN origin",
    )
    require(sha256_bytes(data) == manifest["files"][name], "TRAIN file pin")
    rows = tuple(data.splitlines())
    require(len(rows) == (TRAIN_COUNT if full else 3000), "TRAIN file length")
    return rows


class Candidate(NamedTuple):
    offset: int
    ordinal: int
    cell: Cell
    size: int
    rendered: str
    tokens: str
    rank: tuple[str, str, int, int, str]
    state: str


def quotas(spec: Row, n: int) -> dict[Cell, int]:
    result = {}
    prior = 0
    for key, prompts in sorted(spec["quotas"].items()):
        category = key.split("/")[0]
        total = prompts * n // 1000
        think = round(total * spec["thinking"][category])
        for flag, count in [(False, total - think), (True, think)]:
            sampled = (prior + count) // 4 - prior // 4
            result[category, flag, True] = sampled
            result[category, flag, False] = count - sampled
            prior += count
    require(prior == n, "incomplete quotas")
    return result


def nested(pool: list[Candidate], spec: Row, n: int) -> list[Candidate]:
    cells: dict[Cell, list[Candidate]] = defaultdict(list)
    for c in pool:
        cells[c.cell].append(c)
    result: list[Candidate] = []
    for k, count in quotas(spec, n).items():
        group = sorted(cells[k], key=lambda x: x.rank)
        require(len(group) >= count, f"shortfall {k} {len(group)} of {count}")
        result.extend(group[(2 * i + 1) * len(group) // (2 * count)] for i in range(count))
    require(len(result) == n and len(set(result)) == n, "screen size")
    return result


def order(pool: list[Candidate], spec: Row) -> list[Candidate]:
    sets = [pool]
    for n in [10000, 3000, 1000]:
        sets.append(nested(sets[-1], spec, n))
    result: list[Candidate] = []
    seen = set()
    for group in reversed(sets):
        result.extend(sorted((c for c in group if c not in seen), key=lambda c: c.rank[-1]))
        seen.update(group)
    return result


def task_texts(row: Row) -> set[str]:
    if row["category"] == "tools":
        return {t for t in bank.user_turns(row) if t.strip()}
    doc = body(row)
    if doc:
        return {doc}
    if row["source"] == "nemotron-terminal":
        task = terminal_task(row)
        return {task, bank._extract_issue_body(task)}
    return {t for t in bank.comparison_texts(row) if t.strip()}


def signatures(row: Row) -> set[int]:
    values = set()
    for text in task_texts(row):
        seq = words(text)
        if len(seq) >= 4:
            values.add(hash(tuple(seq)))
        for i in range(len(seq) - 23):
            values.add(hash(tuple(seq[i : i + 24])))
    if row["source"] == "nemotron-terminal":
        values.add(hash(history(row)))
    return values


def identity_set(r: Row) -> set[str]:
    return (
        protection.source_names(r)
        | overlap.identities(r)
        | {r["token_sha256"], r["prompt_sha256"], r["rendered_sha256"]}
    )


def annotate(row: Row, n: int, rendered: str, tokens: str) -> Row:
    return row | dict(
        input_tokens=n,
        rendered_sha256=rendered,
        token_sha256=tokens,
        template_sha256=GLIMMER_TEMPLATE_SHA256,
        tokenizer_sha256=TOKENIZER,
        tokenization="glimmer-prompt-v2",
        reasoning_effort="high" if row["thinking"] else "low",
        isolation_certified=False,
    )


def validate_settings(row: Row, spec: Row) -> None:
    caps = spec["output_caps"]
    cap = (
        spec["production"]["thinking_output_cap"]
        if row["thinking"]
        else caps.get(row["category"], caps["default"])
    )
    require(cap == row["output_cap"], "output cap drift")
    sample = spec["sampled"]
    seed = spec["seed"]
    should_sample = bank.bucket(["sampled", row["id"]], seed) < 1000 * sample["share"]
    expected = None
    if should_sample:
        expected = dict(
            temperature=sample["temperature"],
            top_p=sample["top_p"],
            seed=bank.seeded_value(["sampling-seed", row["id"]], seed) & 0x7FFFFFFF,
        )
    require(
        row.get("sampling") == expected and ("sampling" in row) == should_sample, "sampling drift"
    )


def select(spec: Row, blocked: set[str]) -> tuple[list[Candidate], list[Candidate], Row]:
    targets = quotas(spec, 100000)
    reserve = {k.split("/")[0]: v for k, v in spec["production"]["calibration_quotas"].items()}
    cal = []
    selected: list[Candidate] = []
    seen: set[str] = set()
    identities: dict[str, tuple[str, bool]] = {}
    families: set[str] = set()
    calibration_names: set[str] = set()
    reserve_index = overlap.Index()
    spans: set[int] = set()
    stats: Counter[str] = Counter()
    admitted: Counter[str] = Counter()
    offset = 0
    with (
        (BANK / "train.jsonl").open("rb") as train,
        (ROOT / "tokenized/tokens.jsonl").open() as tokenized,
        (ROOT / "review2/decisions.jsonl").open() as review,
    ):
        for ordinal, (raw, token, verdict) in enumerate(
            zip(train, tokenized, review, strict=True), 1
        ):
            pos = offset
            offset += len(raw)
            r = json.loads(raw)
            name, n, rh, th = json.loads(token)
            key, state = json.loads(verdict)
            require(name == key == r["id"], "row binding drift")
            if ordinal % 25000 == 0:
                print("scanned", ordinal, len(selected), dict(stats), flush=True)
            if state not in {"original", "terminal", "tool", "document"}:
                stats["quarantined"] += 1
                continue
            if (
                not 0 < n <= spec["maximum_input_tokens"]
                or n + r["output_cap"] > spec["production"]["max_total_tokens"]
            ):
                stats["length_or_render"] += 1
                continue
            category = r["category"]
            cell = (category, r["thinking"], "sampling" in r)
            to_cal = reserve[category] > 0
            if not to_cal and any(reserve.values()):
                stats["reserve_window"] += 1
                continue
            if not to_cal and not targets[cell]:
                stats["surplus"] += 1
                continue
            validate_settings(r, spec)
            row = annotate(r, n, rh, th)
            names = identity_set(row)
            if not names.isdisjoint(blocked):
                stats["protected"] += 1
                continue
            shared = names & families
            if shared and (
                to_cal
                or not names.isdisjoint(calibration_names)
                or not all(
                    n.startswith(("function:", "function-schema:"))
                    or protection.is_family_alias(row["source"], n, row["aliases"])
                    for n in shared
                )
            ):
                stats["related"] += 1
                continue
            if any(reserve_index.matches({"text": t}) for t in task_texts(row)):
                stats["reserve_similarity"] += 1
                continue
            sig = signatures(row)
            if not sig.isdisjoint(spans):
                stats["shared_task_span"] += 1
                continue
            protection.admit_same_purpose_identities(
                row | dict(aliases=stream_aliases(row)),
                th,
                identities,
                seen,
                blocked,
                include_messages=True,
            )
            spans.update(sig)
            families.update(names)
            messages = r["messages"]
            turns = sum(m["role"] == "assistant" for m in messages)
            tool = any(m["role"] == "tool" for m in messages)
            rank = (
                r["source"],
                r["subtype"] + ":" + r["convention"] + str(tool),
                min(4, turns),
                n,
                sha256_bytes(("glimmer-v2/" + key).encode()),
            )
            record = Candidate(pos, ordinal, cell, n, rh, th, rank, state)
            if to_cal:
                for t in task_texts(row):
                    reserve_index.add(name, {"text": t})
                calibration_names.update(names)
                cal.append(record)
                reserve[category] -= 1
            else:
                selected.append(record)
                targets[cell] -= 1
                admitted[state] += 1
    require(
        not sum(reserve.values()) and not sum(targets.values()),
        f"quota shortfall {reserve} {targets}",
    )
    return selected, cal, dict(status_counts=dict(stats), admitted=dict(admitted))


def source_inputs() -> set[str]:
    inputs()
    check_pin(ROOT / "tokenized/tokens.jsonl", TOKEN_ROWS)
    check_pin(ROOT / "review2/decisions.jsonl", LEDGER)
    check_pin(ROOT / "sources.json", SOURCES)
    check_pin(FROZEN, PROTECTION)
    return protection.protected_names(FROZEN)


def build(out: Path) -> None:
    blocked = source_inputs()
    spec = json.loads(SPEC.read_bytes())
    selected, cal, stats = select(spec, blocked)
    ordered = order(selected, spec)
    out.mkdir(parents=True, exist_ok=False)
    files = []
    with (BANK / "train.jsonl").open("rb") as train:

        def materialize(c: Candidate) -> Row:
            train.seek(c.offset)
            raw = json.loads(train.readline())
            return annotate(raw, c.size, c.rendered, c.tokens) | dict(
                bank_ordinal=c.ordinal,
                bank_stage=raw["stage"],
                bank_order=raw["order"],
                audit_path=c.state,
            )

        fit: set[str] = set()
        reserve: set[str] = set()
        for dest, records in [(reserve, cal), (fit, selected)]:
            for c in records:
                dest.update(identity_set(materialize(c)))
        require(fit.isdisjoint(reserve | blocked) and reserve.isdisjoint(blocked), "split overlap")
        for name, subset, extra in [("calibration", cal, fit), ("train", ordered, reserve)]:
            protection_file = out / (name + "-protection.json")
            protection_file.write_bytes(
                canonical_json(
                    dict(
                        schema="bank-protection-v1",
                        isolation_certified=False,
                        identities=sorted(blocked | extra),
                    )
                )
            )
            files.append(protection_file)
            pin = file_ref(protection_file, out)
            file = out / (name + ".jsonl")
            with file.open("xb") as sink:
                for i, c in enumerate(subset):
                    row = materialize(c) | dict(protection=pin, stage=i // 1000, order=i % 1000)
                    sink.write(canonical_json(row))
            files.append(file)
    for n in [1000, 3000, 10000]:
        path = out / f"screen-{n}.jsonl"
        with (out / "train.jsonl").open("rb") as f, path.open("xb") as sink:
            for _ in range(n):
                sink.write(f.readline())
        files.append(path)
    manifest = dict(
        schema="glimmer-candidates-v2",
        prior=REPORT,
        train_input=TRAIN,
        sources=SOURCES,
        token_rows=TOKEN_ROWS,
        decisions=LEDGER,
        protection=PROTECTION,
        historical_isolation=False,
        generated_answers=False,
        **stats,
        files={p.name: sha256_file(p) for p in files},
    )
    digest = canonical_json(manifest)
    (out / "manifest.json").write_bytes(digest)
    print("BANK_BUILT_REVIEW_PENDING", sha256_bytes(digest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
