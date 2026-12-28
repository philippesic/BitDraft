from collections import Counter
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import gguf

from bitdraft.data.isolation import SNAPSHOT, TEXTS
from bitdraft.data.protection import canonical_identity, protected_names
from bitdraft.data.sources import swe_rebench
from bitdraft.data.tokenizer import json_rows, parquet_rows
from bitdraft.eval.gate import WORKLOADS
from bitdraft.eval.suite13 import MODELS, Row, pins, require, verify_files
from bitdraft.eval.suite13_data import KINDS, QUAL, REVIEW_PINS, raw_tools, retained, speed_row
from bitdraft.eval.suite13_roster import roster
from bitdraft.io import canonical_json, parse_json, read_json, record, sequence, sha256_file, string

ARCHIVE = WORKLOADS | {
    "general-0": "eb663ebf973d14397a3bbc9c8c59028200a83ab1a33d057c5c32dcec8bd98262",
    "general-1": "a0d07038f5c74dbbb85de4ae6f8f80c38bce4ab15609d105b5286681d13f869b",
}
OLD_TARGET = "3874209241c9a397e2f62cd3f70f80fd2dfbf0dfccb6838416bdb48a714e8630"
PILOT_TARGET = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
PILOT_SHARDS = "020fd5467cf1e39d21a5cecdeff288d38f80b905210fb8a6e5df7c93ef9b8751"


def vocabulary(path: Path) -> list[str]:
    fields = gguf.GGUFReader(str(path)).fields
    require(fields["tokenizer.ggml.model"].contents() == "gpt2", "expected byte BPE")
    return [string(v) for v in sequence(fields["tokenizer.ggml.tokens"].contents())]


def suite_sources(root: Path, banks: list[Row], gate: list[Row]) -> Iterator[Row]:
    yield from banks
    yield from gate
    for row in parquet_rows(root / QUAL):
        yield speed_row(row) | {"source_key": row["src_id"]}
    for kind in KINDS:
        yield from raw_tools(root, kind)
    for value in sequence(parse_json((root / "suite13/history.json").read_text())):
        yield record(value)
    yield from islice(swe_rebench(root / "update-gate/inputs/trajectories.parquet"), 2500)


def snapshot(root: Path, output: Path) -> Row:
    root = root.resolve()
    suite = root / "suite13"
    tasks = roster(suite)
    files = [
        k
        for k in pins()
        if k.startswith(
            (
                "broad-",
                "data-",
                "datasets/",
                "overnight-",
                "split-",
                "update-",
                "wsp-clean/cache/",
                "wsp-clean/qualified/",
            )
        )
    ]
    verify_files(root, files + [MODELS["target"]])
    old = root / "models/qwen35-4b-q4km.gguf"
    require(sha256_file(old) == OLD_TARGET, "legacy vocabulary pin")
    vocab = vocabulary(root / MODELS["target"])
    require(vocabulary(old) == vocab, "legacy vocabulary differs")
    pilot = root / "models/unsloth-current/Qwen3.5-4B-Q4_K_M.gguf"
    require(
        sha256_file(pilot) == PILOT_TARGET and vocabulary(pilot) == vocab,
        "pilot vocabulary differs",
    )
    shards = sorted(
        f
        for n in ("broad-1227", "overnight-1226")
        for f in (root / n).rglob("shards/streams-*.json")
    )
    require(
        canonical_identity({str(f.relative_to(root)): sha256_file(f) for f in shards})
        == PILOT_SHARDS,
        "historical shards changed",
    )
    _, banks = retained(root)
    gate: list[Row] = []
    for name, digest in ARCHIVE.items():
        path = root / f"update-gate/frozen/workloads/{name}.json"
        require(sha256_file(path) == digest, "archived gate changed")
        gate.extend(record(v) for v in sequence(read_json(path)["tasks"]))
    excluded = protected_names(root / "split-audit-1227/train-exclusions.json")
    shield = protected_names(suite / "exclusions.json")
    counts: Counter[str] = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as sink:
        output.chmod(0o600)

        def emit(role: str, row: Row) -> None:
            counts[role] += 1
            sink.write(canonical_json({"role": role, "row": row}))

        emit("policy", dict(vocab=vocab, excluded=sorted(excluded), suite=sorted(shield)))
        for name, digest in TEXTS.items():
            require(sha256_file(root / name) == digest, "prior text changed")
            for row in json_rows(root / name):
                emit("protected", row)
        for row in json_rows(suite / "texts.jsonl"):
            emit("suite-text", row)
        for row in gate:
            emit("gate", row)
        for name in sorted(files):
            if name.endswith(".jsonl") and not name.endswith("/train.jsonl"):
                for row in json_rows(root / name):
                    emit("dev" if row["role"] == "dev" else "prior-bank", row)
            if name.startswith("datasets/"):
                for value in sequence(read_json(root / name)["records"]):
                    row = record(value)
                    stream = record(row["stream"])
                    require(stream["target_sha256"] == OLD_TARGET, "unknown historical teacher")
                    emit("prior-stream", row)
        for path in shards:
            for value in sequence(read_json(path)["records"]):
                row = record(value)
                require(
                    record(row["stream"])["target_sha256"] == PILOT_TARGET, "wrong pilot teacher"
                )
                emit("prior-stream", row)
        for kind, digest in REVIEW_PINS.items():
            path = root / "dataset-review-1227/review" / kind / "train.jsonl"
            require(sha256_file(path) == digest, "review changed")
            for row in json_rows(path):
                emit("review", row)
        missing = {t["content"]: t for t in tasks}
        for row in suite_sources(root, banks, gate):
            key = canonical_identity([row["messages"], row.get("tools", [])])
            if key in missing:
                task = missing.pop(key)
                emit(
                    "suite-" + task["part"],
                    row
                    | dict(
                        id=task["id"],
                        group=task["group"],
                        token_sha256=canonical_identity({"tokens": task["tokens"]}),
                    ),
                )
                if not missing:
                    break
        require(
            not missing
            and sum(counts["suite-" + k] for k in ("dev", "public", "reference", "batch"))
            == len(tasks),
            f"missing suite inputs {Counter(t['scenario'] for t in missing.values())}",
        )
    require(sha256_file(output) == SNAPSHOT, "reconstructed isolation snapshot changed")
    return dict(counts=dict(counts), sha256=SNAPSHOT)
