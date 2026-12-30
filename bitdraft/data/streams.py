from pathlib import Path
from typing import TypeAlias

from bitdraft.data.protection import canonical_identity, has_heldout_record_identity
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    integer,
    read_json,
    record,
    sequence,
    sha256_bytes,
    string,
)

Spans: TypeAlias = tuple[tuple[int, int], ...]

PROVENANCE = (
    "source_key",
    "source_sha256",
    "source_license",
    "source_revision",
    "repository_license",
    "repo_name",
    "category",
    "subtype",
    "convention",
    "thinking",
    "sampling",
    "license",
    "repository",
    "revision",
    "branch",
    "trajectory_sha256",
    "cut",
    "parent_id",
)


def provenance(row: Record) -> Record:
    return {key: row[key] for key in PROVENANCE if key in row}


def check_shard_provenance(shard: Record, rows: list[Record]) -> None:
    fields = record(shard.get("provenance", {}))
    screened = any("screen" in row for row in rows)
    if screened and set(fields) != {string(row["id"]) for row in rows}:
        raise ValueError("writer provenance differs from shard records")
    for row in rows:
        name = string(row["id"])
        if name not in fields:
            continue
        source = record(fields[name])
        if has_heldout_record_identity(source):
            raise ValueError("protected writer provenance")
        if (
            screened
            and canonical_identity(source) != record(row.get("screen"))["provenance_sha256"]
        ):
            raise ValueError("writer provenance differs from screen")


def shard_binding(specification: Record, ids: list[str]) -> str:
    return canonical_identity({"specification": specification, "ids": ids})


def publish_shard(path: Path, payload: bytes, binding: str) -> Record:
    shard_ref: Record = {
        "path": path.name,
        "sha256": sha256_bytes(payload),
        "bytes": len(payload),
    }
    atomic_write_bytes(
        path.with_suffix(".receipt"),
        canonical_json({"binding": binding, "shard": shard_ref}),
    )
    atomic_write_bytes(path, payload)
    return shard_ref | {"path": str(path.resolve())}


def verified_shard(path: Path, binding: str) -> Record:
    receipt = path.with_suffix(".receipt")
    if not receipt.exists():
        raise ValueError("missing shard receipt: " + str(path))
    raw = read_json(receipt)
    actual = file_ref(path)
    if raw.get("binding") != binding or raw.get("shard") not in (
        actual,
        actual | {"path": path.name},
    ):
        raise ValueError("shard differs from its bank slice, specification or writer")
    return actual


def replay_spans(metadata: Record) -> tuple[tuple[int, ...], Spans]:
    tokens = tuple(integer(value) for value in sequence(metadata["input_tokens"]))
    positions = tuple(integer(value) for value in sequence(metadata["logit_positions"]))
    spans: Spans
    if "supervised_spans" in metadata:
        ranges: list[tuple[int, int]] = []
        previous = -1
        for value in sequence(metadata["supervised_spans"]):
            first, last = (integer(v) for v in sequence(value))
            if not previous < first <= last < len(tokens):
                raise ValueError("invalid replay spans")
            ranges.append((first, last))
            previous = last
        spans = tuple(ranges)
    else:
        prompt = integer(metadata["prompt_tokens"])
        if not 1 <= prompt <= len(tokens):
            raise ValueError("source record prompt length outside its token stream")
        spans = ((prompt - 1, len(tokens) - 1),)
    covered = tuple(position for first, last in spans for position in range(first, last + 1))
    if not covered or positions != covered or spans[0][0] + 1 != integer(metadata["prompt_tokens"]):
        raise ValueError("source record logit positions do not form its replay spans")
    return tokens, spans


def verify_tokenization(tokens: tuple[int, ...], source: Record | None) -> None:
    if source is None or "token_sha256" not in source:
        return
    count = integer(source["input_tokens"])
    if not 1 <= count <= len(tokens) or canonical_identity(
        {"tokens": list(tokens[:count])}
    ) != string(source["token_sha256"]):
        raise ValueError(
            "token stream differs from its recorded tokenization; replay never retokenises"
        )


def token_stream(
    name: str,
    tokens: tuple[int, ...],
    spans: Spans,
    prompt_tokens: int,
    target_sha256: str,
    source: Record | None,
    origin: Record,
) -> Record:
    return {
        "schema": "token-stream-v1",
        "id": name,
        "target_sha256": target_sha256,
        "template_sha256": None if source is None else source.get("template_sha256"),
        "thinking": None if source is None else source.get("thinking", False) is True,
        "tokens": list(tokens),
        "tokens_sha256": canonical_identity({"tokens": list(tokens)}),
        "prompt_tokens": prompt_tokens,
        "supervised_spans": [list(span) for span in spans],
        "origin": origin,
    }


def answer_tokens(
    response: Record,
    eog: frozenset[int],
    cap: int,
    *,
    forbidden: frozenset[int] = frozenset(),
) -> tuple[tuple[int, ...], bool]:
    tokens = tuple(integer(value) for value in sequence(response["tokens"]))
    stop = string(response.get("stop_type"))
    terminal = bool(tokens and tokens[-1] in eog)
    predicted = integer(response.get("tokens_predicted", len(tokens)))
    if (
        stop not in {"eos", "limit"}
        or not eog
        or min(eog) < 0
        or not len(tokens) <= predicted <= cap
        or predicted > len(tokens) + int(stop == "eos" and not terminal)
        or response.get("truncated", False) is not False
        or cap < 1
        or (stop == "limit" and (terminal or len(tokens) != cap))
        or any(token < 0 for token in tokens)
        or not eog.isdisjoint(tokens[:-1])
    ):
        raise ValueError("invalid answer tokens, stop reason or truncation")
    answer = tokens[:-1] if terminal else tokens
    if forbidden and not forbidden.isdisjoint(answer):
        raise ValueError("unexpected control token in answer")
    return answer, stop == "eos"
