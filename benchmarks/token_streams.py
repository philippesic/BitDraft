import hashlib
from pathlib import Path

from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, sequence, string
from bitdraft.data import Artifact
from bitdraft.records import artifact, canonical, identity, read, reference

Spans = tuple[tuple[int, int], ...]


def shard_binding(specification: Record, code: str, ids: list[str]) -> str:
    return identity({"specification": specification, "code_sha256": code, "ids": ids})


def publish_shard(store: Store, path: Path, payload: bytes, binding: str) -> None:
    ref = Artifact(path, hashlib.sha256(payload).hexdigest(), len(payload))
    store.atomic(
        path.with_suffix(".receipt"), canonical({"binding": binding, "shard": reference(ref)})
    )
    store.atomic(path, payload)


def verified_shard(path: Path, binding: str) -> Record:
    receipt = path.with_suffix(".receipt")
    if not receipt.exists():
        raise ValueError("missing shard receipt: " + str(path))
    raw = read(receipt)
    ref = artifact(raw["shard"], path.parent)
    if raw["binding"] != binding or ref.path != path.resolve():
        raise ValueError("shard differs from its bank slice, specification or writer")
    ref.verify()
    return reference(ref)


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
    if (
        not covered
        or positions != covered
        or (len(spans) == 1 and spans[0][0] + 1 != integer(metadata["prompt_tokens"]))
    ):
        raise ValueError("source record logit positions do not form its replay spans")
    return tokens, spans


def verify_tokenization(tokens: tuple[int, ...], source: Record | None) -> None:
    if source is None or "token_sha256" not in source:
        return
    count = integer(source["input_tokens"])
    if not 1 <= count <= len(tokens) or identity({"tokens": list(tokens[:count])}) != string(
        source["token_sha256"]
    ):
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
        "tokens_sha256": identity({"tokens": list(tokens)}),
        "prompt_tokens": prompt_tokens,
        "supervised_spans": [list(span) for span in spans],
        "origin": origin,
    }


def answer_tokens(response: Record, eog: frozenset[int], cap: int) -> tuple[tuple[int, ...], bool]:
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
    return (tokens[:-1] if terminal else tokens), stop == "eos"
