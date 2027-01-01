from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import multiprocessing as mp
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from bitdraft.data import bank, isolation, overlap, protection, sources
from bitdraft.data.writer import validate_training_row
from bitdraft.io import canonical_json, sha256_bytes, sha256_file

from .glimmer_tokens import BANK, TRAIN

Row = dict[str, Any]
ROOT = Path("artifacts/glimmer/bank-v2")
AUDIT = Path("artifacts/recovery/screen-audit/provisional-v1")
REPORT = "b20ee79ed3456279131a08b93c3ae3fb8676859ac4e2cee1ba8e57f67bebc24e"
SPEC = BANK.parent / "reconstructed-500k-spec-no-gsm8k-template.json"
PREFIX = "1d7a49f7cbb0eaaea01c9c3fb16757c40c028c6a2d65f4a3bf205e92d0e406a6"
WRAPPERS = {
    "common-pile-news": sources.COMMON_PILE_NEWS_TASKS[-1][2],
    "common-pile-arxiv": sources.COMMON_PILE_PAPER_TASKS[-1][2],
    "common-pile-pes2o": sources.COMMON_PILE_PAPER_TASKS[-1][2],
    "govreport": sources.GOVREPORT_TASKS[-1][2],
    "pg19": sources.PG19_TASKS[-1][2],
}
RECHECK = {"embedded", "word_span", "near"}
TOOL_FLAGS = RECHECK | {"protected_identity", "topic", "exact", "template"}


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_pin(path: Path, expected: str) -> None:
    require(sha256_file(path) == expected, f"pin mismatch {path}")


def inputs() -> Row:
    check_pin(AUDIT / "report.json", REPORT)
    report: Row = json.loads((AUDIT / "report.json").read_bytes())
    require(report["bank"]["train.jsonl"] == TRAIN, "wrong candidate pool")
    for name, sha in report["bank"].items():
        check_pin(BANK / name, sha)
    for name, sha in report["pins"].items():
        check_pin(Path("artifacts") / name, sha)
    check_pin(AUDIT / "quarantine.jsonl", report["quarantine_sha256"])
    return report


def terminal_task(row: Row) -> str:
    messages = row["messages"]
    require(
        row["source"] == "nemotron-terminal"
        and row["category"] == "agentic"
        and not row["tools"]
        and not row.get("source_tools")
        and len(messages) >= 3
        and len(messages) % 2
        and all(
            set(m) == {"content", "role"}
            and m["role"] == ("assistant" if i % 2 else "user")
            and m["content"].strip()
            for i, m in enumerate(messages)
        ),
        "terminal layout",
    )
    text = messages[0]["content"]
    first = "Task Description:"
    second = "Current terminal state:"
    pre, _, rest = text.partition(first)
    task, _, state = rest.partition(second)
    require(
        text.count(first) == text.count(second) == 1
        and sha256_bytes(pre.encode()) == PREFIX
        and task.strip()
        and state.strip(),
        "unknown terminal wrapper",
    )
    return str(task).strip()


def body(row: Row) -> str | None:
    if row["category"] == "structured" and row["source"] in WRAPPERS:
        messages = row["messages"]
        prefix = WRAPPERS[row["source"]]
        require(
            len(messages) == 1
            and messages[0]["role"] == "user"
            and not row["tools"]
            and not row.get("source_tools")
            and messages[0]["content"].startswith(prefix),
            "unknown document wrapper",
        )
        content = str(messages[0]["content"])[len(prefix) :].strip()
        require(len(content) > 100, "empty structured task")
        return content
    return None


def tool_view(row: Row) -> tuple[Row, set[str]]:
    messages = []
    original = set()
    for msg in row["messages"]:
        if msg.get("tool_calls"):
            original.add(canonical_json(msg["tool_calls"]).decode())
            calls = []
            for call in msg["tool_calls"]:
                if call.get("type") == "function" and isinstance(call.get("function"), dict):
                    call = {k: v for k, v in call.items() if k != "type"}
                calls.append(call)
            msg = msg | {"tool_calls": calls}
        messages.append(msg)
    return row | {"messages": messages}, original


def content(row: Row) -> tuple[set[str], set[str]]:
    view, raw_calls = tool_view(row)
    texts = (
        overlap.passages(view) | bank.comparison_texts(row) | set(bank.user_turns(row)) | raw_calls
    )
    keys = (
        isolation.identity_keys(view)
        | overlap.identities(row)
        | bank.text_fingerprints(row)
        | {row["prompt_sha256"]}
    )
    for raw in raw_calls:
        keys.update(isolation.identity_keys({"text": raw}))
    for name in protection.family_identifiers(row):
        if name.startswith(("oasst1:", "oasst2:")):
            keys.add(overlap.normalize(name.split(":", 1)[1]))
    return {t for t in texts if t.strip()}, keys


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", re.sub(r"\d+", " NUM ", overlap.normalize(text)))


def shingles(tokens: list[str]) -> set[int]:
    return {hash(tuple(tokens[i : i + 16])) for i in range(len(tokens) - 15)}


class Reference:
    def __init__(self, names: set[str], texts: set[str], cal: list[Row]):
        self.terminal_refs = set()
        self.ids = {k for n in names for k in overlap.aliases(n)}
        self.index = overlap.Index()
        self.templates: set[tuple[str, ...]] = set()
        self.spans: set[int] = set()
        self.sessions = set()
        passages = set(texts)
        for r in cal:
            ts, keys = content(r)
            self.ids.update(keys | isolation.identity_keys(r))
            passages.update(ts)
            if r["source"] == "nemotron-terminal":
                self.terminal_refs.add("cal:" + sha256_bytes(r["id"].encode())[:16])
                passages.add(terminal_task(r))
                self.sessions.add(history(r))
            doc = body(r)
            if doc:
                passages.add(doc)
        for text in passages:
            self.index.add("protected", {"text": text})
            seq = words(text)
            if len(seq) >= 4:
                self.templates.add(tuple(seq))
            self.spans.update(shingles(seq))

    def hit(self, text: str, *, envelope: bool = False) -> bool:
        norm = overlap.normalize(text)
        if norm in self.index.docs or not self.ids.isdisjoint(
            isolation.identity_keys({"text": text})
        ):
            return True
        seq = words(text)
        if tuple(seq) in self.templates or not self.spans.isdisjoint(shingles(seq)):
            return True
        reasons = self.index.matches({"text": text}).get("protected", set())
        return bool(reasons - {"topic"} if envelope else reasons)


def tool_hit(row: Row, guard: Reference) -> bool:
    texts, keys = content(row)
    if not keys.isdisjoint(guard.ids):
        return True
    view, raw = tool_view(row)
    envelopes = raw | {
        canonical_json(m["tool_calls"]).decode() for m in view["messages"] if m.get("tool_calls")
    }
    for m in view["messages"]:
        if m.get("content"):
            envelopes.discard(m["content"])
        for call in m.get("tool_calls") or []:
            for atom in overlap.fragments(call):
                envelopes.discard(atom)
            args = call.get("function", {}).get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            require(isinstance(args, dict), "malformed arguments")
            texts.update(overlap.fragments(args))
    return any(guard.hit(t, envelope=t in envelopes) for t in sorted(texts))


def history(row: Row) -> str:
    return protection.canonical_identity(
        [overlap.normalize(m["content"]) for m in row["messages"][1:]]
    )


def protected(report: Row) -> Reference:
    names = set()
    texts: set[str] = set()
    for name in report["pins"]:
        path = Path("artifacts") / name
        if name.endswith(("identities.json", "exclusions.json")):
            names.update(json.loads(path.read_bytes())["identities"])
        elif name.endswith("texts.jsonl"):
            with path.open() as f:
                texts.update(json.loads(line)["text"] for line in f)
        elif name.endswith("_splits.json"):
            for p in json.loads(path.read_bytes())["probe"]:
                names.update(protection.family_identifiers(p["record"]))
                names.update([p["id"], p["group"]])
        elif name.startswith("suite13-public/suite13-"):
            data = json.loads(path.read_bytes())
            for task in data["tasks"]:
                names.update(isolation.identity_keys(task))
                texts.update(overlap.passages(task))
            for dialogue in data.get("authored_dev_dialogues", []):
                names.add(dialogue["id"])
                texts.update([dialogue["first_user"], dialogue["second_user"]])
    replay = Path("glimmer/workflows/recovery/screen-audit/audit.py")
    check_pin(replay, report["code"])
    archived, _, removed = importlib.import_module(
        "glimmer.workflows.recovery.screen-audit.audit"
    ).archive_names(Path("artifacts/minimal/research.tar.gz"))
    names.update(archived)
    coverage = report["coverage"]
    require(
        len(names) == coverage["union_names"]
        and len(texts) == coverage["union_texts"]
        and removed == coverage["removed_dev"],
        "incomplete recovered references",
    )
    names.update(json.loads((BANK / "protection.json").read_bytes())["identities"])
    cal = [json.loads(line) for line in (BANK / "calibration.jsonl").read_bytes().splitlines()]
    require(len(cal) == 64, "calibration drift")
    return Reference(names, texts, cal)


def decision(row: Row, flags: set[str], refs: set[str], guard: Reference) -> str:
    category = row["category"]
    if not flags:
        return "original"
    if category == "agentic" and row["source"] == "nemotron-terminal" and flags == RECHECK:
        if not guard.terminal_refs or refs != guard.terminal_refs or len(refs) >= 8:
            return "blocked"
        if row.get("repo_name") or not sources.approved_file(
            row["source"], row["source_sha256"]
        ).startswith("synthetic_tasks/"):
            return "blocked"
        task = terminal_task(row)
        if history(row) in guard.sessions or any(
            guard.hit(t) for t in {task, bank._extract_issue_body(task)}
        ):
            return "blocked"
        return "terminal"
    if category == "structured" and flags <= RECHECK:
        doc = body(row)
        if doc and not guard.hit(doc):
            return "document"
    if (
        category == "tools"
        and flags <= TOOL_FLAGS
        and {"protected_identity", "exact"} <= flags
        and any(m["role"] == "tool" for m in row["messages"])
    ):
        if not tool_hit(row, guard):
            return "tool"
    return "blocked"


REFERENCE: Reference
ISSUES: dict[int, tuple[set[str], set[str]]] = {}


def inspect(stage: int) -> tuple[bytes, str, Counter[str]]:
    stats: Counter[str] = Counter()
    ledger = []
    data = (BANK / "stages" / f"stage-{stage:03d}.jsonl").read_bytes()
    for offset, line in enumerate(data.splitlines(), 1):
        row = json.loads(line)
        sources.validate_source(row)
        validate_training_row(row)
        require(row["stage"] == stage and row["order"] == offset - 1, "row order")
        require(
            protection.canonical_identity(
                {k: row[k] for k in ("messages", "tools", "convention", "thinking")}
            )
            == row["prompt_sha256"],
            "prompt identity",
        )
        idx = 1000 * stage + offset
        flags, refs = ISSUES.get(idx, (set(), set()))
        try:
            state = decision(row, flags, refs, REFERENCE)
        except ValueError:
            state = "layout"
        if state not in {"layout", "blocked"} and (
            protection.has_heldout_record_identity(row)
            or sources.is_excluded_13_train_source(row["source"], row["repository"])
        ):
            raise ValueError("protected source admitted")
        stats[state] += 1
        ledger.append(canonical_json([row["id"], state]))
    require(len(ledger) == 1000, "stage length")
    return b"".join(ledger), sha256_bytes(data), stats


def run(out: Path, workers: int) -> None:
    global REFERENCE
    out.mkdir(parents=True, exist_ok=False)
    report = inputs()
    with (AUDIT / "quarantine.jsonl").open() as f:
        for q in map(json.loads, f):
            if q["role"] == "train":
                ISSUES[q["ordinal"]] = (set(q["flags"]), set(q["refs"]))
    require(len(ISSUES) == 143003, "quarantine ledger")
    print("verified v1 audit and candidate inputs", flush=True)
    REFERENCE = protected(report)
    print("loaded references", len(REFERENCE.ids), len(REFERENCE.index.docs), flush=True)
    counts: Counter[str] = Counter()
    full = hashlib.sha256()
    ledger = out / "decisions.jsonl"
    with (
        (BANK / "train.jsonl").open("rb") as train,
        ledger.open("xb") as sink,
        ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool,
    ):
        for stage, (chunk, digest, stats) in enumerate(pool.map(inspect, range(500)), 1):
            raw = b"".join(train.readline() for _ in range(1000))
            require(sha256_bytes(raw) == digest, "row order mismatch")
            full.update(raw)
            counts.update(stats)
            sink.write(chunk)
            if stage % 10 == 0:
                print("rows", stage * 1000, dict(counts), flush=True)
        require(
            not train.read(1) and full.hexdigest() == TRAIN and counts["original"] == 356997,
            "review mismatch",
        )
    receipt = {
        "prior": REPORT,
        "ledger": sha256_file(ledger),
        "counts": dict(counts),
        "historical_isolation": False,
    }
    (out / "receipt.json").write_bytes(canonical_json(receipt))
    print("REVIEW_COMPLETE", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(args.out, args.workers)
