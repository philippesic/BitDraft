from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from benchmarks.measurement import now, request
from benchmarks.replay import located
from benchmarks.runtime_policy import payload
from benchmarks.serving import native_server
from benchmarks.token_streams import answer_tokens, token_stream
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, sequence, string
from bitdraft.data import Artifact
from bitdraft.device import device_lease
from bitdraft.identity import freeze_source, source_identity
from bitdraft.records import artifact, canonical, identity, read, reference

FIELDS = {"schema", "binary", "target", "corpora", "ids", "concurrency", "slot_context", "seed"}
ROW_FIELDS = ("id", "source", "group", "topic", "aliases", "role", "ancestry", "prior_use")


@dataclass(frozen=True)
class Prompt:
    row: Record
    metadata: Artifact
    prompt: tuple[int, ...]
    reference: tuple[int, ...]
    stopped: bool
    cap: int
    source: Record | None
    target: str
    eog: frozenset[int]
    policy: str


def prompts(
    corpora: tuple[Artifact, ...], selected: tuple[str, ...]
) -> tuple[dict[str, Prompt], set[str]]:
    streams, protected = located(corpora, selected)
    found: dict[str, Prompt] = {}
    for name, item in streams.items():
        metadata = read(item.metadata.path)
        if "supervised_spans" in metadata:
            raise ValueError("batched writing measures single-answer records")
        cap = integer(metadata["output_cap"])
        eog = frozenset(integer(v) for v in sequence(metadata["eog_ids"]))
        answer, stopped = answer_tokens(
            {"tokens": metadata["generated_tokens"], "stop_type": metadata["stop_type"]}, eog, cap
        )
        if item.tokens[item.prompt_tokens :] != answer or not answer:
            raise ValueError("reference answer differs from its recorded token stream")
        found[name] = Prompt(
            item.row,
            item.metadata,
            item.tokens[: item.prompt_tokens],
            answer,
            stopped,
            cap,
            item.source,
            item.target,
            eog,
            item.policy,
        )
    return found, protected


def divergence(answer: tuple[int, ...], expected: tuple[int, ...]) -> int | None:
    for index, (left, right) in enumerate(zip(answer, expected, strict=False)):
        if left != right:
            return index
    return None if len(answer) == len(expected) else min(len(answer), len(expected))


def answer_row(
    name: str, item: Prompt, answer: tuple[int, ...], stopped: bool, seconds: float
) -> Record:
    first = divergence(answer, item.reference)
    return {
        "id": name,
        "prompt_tokens": len(item.prompt),
        "generated": len(answer),
        "reference_generated": len(item.reference),
        "first_divergence": first,
        "identical": first is None and stopped == item.stopped,
        "share_before_divergence": 1.0 if first is None else first / max(1, len(item.reference)),
        "stop_type": "eos" if stopped else "limit",
        "request_seconds": seconds,
    }


def level(
    raw: Record,
    store: Store,
    items: dict[str, Prompt],
    order: tuple[str, ...],
    protected: set[str],
    concurrency: int,
    binary: Artifact,
    target: Artifact,
    answers: dict[str, tuple[int, ...]],
    single: dict[str, tuple[int, ...]] | None,
) -> Record:
    cell = Store(store.root / f"concurrency-{concurrency}")
    slot_context = integer(raw["slot_context"])
    seed = integer(raw["seed"])
    with native_server(
        binary, target, None, slot_context * concurrency, 1, cell, parallel=concurrency
    ) as port:
        warm = items[order[0]]
        request(port, "completion", payload(list(warm.prompt), 8, 0.0, 1.0, 0, 0.0, seed))

        def run(name: str) -> tuple[str, Record, float]:
            item = items[name]
            began = now()
            response = request(
                port,
                "completion",
                payload(list(item.prompt), item.cap, 0.0, 1.0, 0, 0.0, seed),
            )
            return name, response, now() - began

        began = now()
        with ThreadPoolExecutor(concurrency) as pool:
            completed = list(pool.map(run, order))
        wall = now() - began
    rows = []
    streams = []
    for name, response, seconds in completed:
        item = items[name]
        answer, stopped = answer_tokens(response, item.eog, item.cap)
        row = answer_row(name, item, answer, stopped, seconds)
        if single is not None:
            first = divergence(answer, single[name])
            row["first_divergence_from_single_slot"] = first
            row["identical_to_single_slot"] = first is None
        rows.append(row)
        answers[name] = answer
        tokens = item.prompt + answer
        streams.append(
            {key: item.row[key] for key in ROW_FIELDS if key in item.row}
            | {
                "window_policy": item.policy,
                "source_row": item.source,
                "stream": token_stream(
                    name,
                    tokens,
                    ((len(item.prompt) - 1, len(tokens) - 1),),
                    len(item.prompt),
                    target.sha256,
                    item.source,
                    {
                        "route": "batched-writing-v1",
                        "concurrency": concurrency,
                        "stop_type": "eos" if stopped else "limit",
                        "output_cap": item.cap,
                        "truncated": False,
                        "reference_metadata": reference(item.metadata),
                    },
                ),
            }
        )
    cell.atomic(cell.root / "answers.json", canonical({"records": rows}))
    cell.atomic(
        cell.root / "streams.json",
        canonical(
            {
                "schema": "token-stream-bank-v1",
                "target_sha256": target.sha256,
                "protected": sorted(protected),
                "records": streams,
            }
        ),
    )
    total = sum(integer(row["generated"]) for row in rows)
    identical = sum(row["identical"] is True for row in rows)
    shares = [float(cast(float, row["share_before_divergence"])) for row in rows]
    return {
        "concurrency": concurrency,
        "answers": len(rows),
        "generated_tokens": total,
        "wall_seconds": wall,
        "generated_tokens_per_second": total / wall if wall > 0 else 0.0,
        "identical_answers": identical,
        "diverged_answers": len(rows) - identical,
        "mean_share_before_divergence": sum(shares) / len(shares),
        "minimum_share_before_divergence": min(shares),
        "streams": reference(Artifact.capture(cell.root / "streams.json")),
        "identical_to_single_slot": None
        if single is None
        else sum(row.get("identical_to_single_slot") is True for row in rows),
    }


def write_batched(specification: Path, output: Path) -> Record:
    raw = read(specification)
    if set(raw) != FIELDS or raw["schema"] != "batched-writing-v1":
        raise ValueError("unsupported batched writing specification")
    root = specification.resolve().parent
    binary, target = artifact(raw["binary"], root), artifact(raw["target"], root)
    binary.verify()
    target.verify()
    order = tuple(string(v) for v in sequence(raw["ids"]))
    levels = tuple(integer(v) for v in sequence(raw["concurrency"]))
    if (
        not order
        or len(set(order)) != len(order)
        or not levels
        or len(set(levels)) != len(levels)
        or any(not 1 <= value <= 64 for value in levels)
        or not 1024 <= integer(raw["slot_context"]) <= 32768
    ):
        raise ValueError("unique prompts, concurrency 1 to 64 and a bounded slot context required")
    items, protected = prompts(tuple(artifact(v, root) for v in sequence(raw["corpora"])), order)
    if any(item.target != target.sha256 for item in items.values()):
        raise ValueError("batched writing target differs from the reference captures")
    if any(len(item.prompt) + item.cap > integer(raw["slot_context"]) for item in items.values()):
        raise ValueError("a prompt and its cap exceed the slot context")
    if output.exists():
        raise ValueError("batched writing requires a new output root")
    store = Store(output)
    code_root = Path(__file__).resolve().parents[1]
    code = source_identity(code_root)
    freeze_source(code_root, store.root / "sources", code, 0)
    store.atomic(store.root / "specification.json", canonical(raw))
    with device_lease("cuda"):
        measured = []
        single: dict[str, tuple[int, ...]] | None = None
        for value in sorted(levels):
            answers: dict[str, tuple[int, ...]] = {}
            measured.append(
                level(raw, store, items, order, protected, value, binary, target, answers, single)
            )
            if value == 1:
                single = answers
    result: Record = {
        "status": "measured",
        "levels": measured,
        "reference": "one-at-a-time native capture answers of the same TRAIN prompts",
        "rule": "diverged text is a different data recipe, not a faster equivalent",
        "prompts_sha256": identity(list(order)),
        "code_sha256": code,
    }
    store.atomic(store.root / "result.json", canonical(result))
    return result
