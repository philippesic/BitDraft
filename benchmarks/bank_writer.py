import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import cast

from benchmarks.measurement import now, request
from benchmarks.metrics import verify_generation
from benchmarks.protection import bind_bank_role, protected_names
from benchmarks.retrain_sources import validate_source
from benchmarks.runtime_policy import payload
from benchmarks.serving import native_server
from benchmarks.token_streams import (
    answer_tokens,
    publish_shard,
    shard_binding,
    token_stream,
    verified_shard,
)
from bitdraft.checkpoints.store import Store
from bitdraft.contracts import Record, integer, number, record, sequence, string
from bitdraft.data import Artifact, Ledger, Prompt, prior_use
from bitdraft.device import device_lease
from bitdraft.identity import freeze_source, source_identity
from bitdraft.json_stream import invalid_constant, unique
from bitdraft.numerical.prompting import Tokenizer
from bitdraft.records import artifact, canonical, identity, read, reference

FIELDS = {
    "schema",
    "binary",
    "tokenizer",
    "target",
    "bank",
    "eog_ids",
    "role",
    "first",
    "count",
    "seed",
    "concurrency",
    "slot_context",
    "shard_records",
}
OPTIONAL = {
    "decode_consistent",
    "unified_cache",
    "server_context",
    "order_seed",
    "batch",
    "context_checkpoints",
}
BANDS = (2048, 8192)
PROVENANCE = (
    "source_key",
    "source_sha256",
    "source_license",
    "category",
    "subtype",
    "convention",
    "thinking",
    "sampling",
    "license",
    "repository",
    "revision",
)


@dataclass(frozen=True)
class Item:
    row: Record
    prompt: tuple[int, ...]
    cap: int
    temperature: float
    top_p: float
    seed: int


def band(row: Record) -> int:
    length = integer(row["input_tokens"]) + integer(row["output_cap"])
    return sum(length > edge for edge in BANDS)


def balanced(rows: list[Record], seed: int) -> list[Record]:
    strata: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for index, row in enumerate(rows):
        key = (string(row["category"]), band(row))
        strata.setdefault(key, []).append((identity({"id": row["id"], "seed": seed}), index))
    placed: list[tuple[float, str, int]] = []
    for members in strata.values():
        members.sort()
        offset = int(members[0][0][:8], 16) / 16**8
        for rank, (digest, index) in enumerate(members):
            placed.append(((rank + offset) / len(members), digest, index))
    return [rows[index] for _, _, index in sorted(placed)]


def stream_aliases(row: Record) -> list[str]:
    aliases = [string(value).strip() for value in sequence(row.get("aliases", []))]
    key = string(row["source_key"]).strip()
    if key not in aliases:
        aliases.append(key)
    return aliases


def bank_rows(bank: Artifact, role: str, seed: int, order_seed: int | None = None) -> list[Record]:
    return load_bank(bank, role, seed, order_seed)[0]


def load_bank(
    bank: Artifact, role: str, seed: int, order_seed: int | None
) -> tuple[list[Record], set[str]]:
    bank.verify()
    rows: list[Record] = []
    seen: set[str] = set()
    roles: dict[str, str] = {}
    protection: Record | None = None
    with bank.path.open() as source:
        for line in source:
            row = record(
                cast(
                    object,
                    json.loads(line, object_pairs_hook=unique, parse_constant=invalid_constant),
                )
            )
            name = string(row["id"])
            bind_bank_role(row, roles)
            declared = record(row["protection"]) if "protection" in row else None
            if not seen:
                protection = declared
            elif protection != declared:
                raise ValueError("bank rows disagree on protection")
            if name in seen:
                raise ValueError("invalid or duplicate bank identity")
            seen.add(name)
            if row["role"] == "train":
                validate_training_row(row)
            if row["role"] == role:
                rows.append(row)
    protected = {"heldout24"} | {name for name, origin in roles.items() if origin == "dev"}
    if protection is not None:
        external = protected_names(artifact(protection, bank.path.parent))
        if not protected <= external or any(roles.get(name) == "train" for name in external):
            raise ValueError("bank roles disagree with selection protection")
        protected.update(external)
    if role == "train" and rows:
        prompts = tuple(
            Prompt(
                string(row["id"]),
                string(row["source"]),
                string(row["group"]),
                None,
                tuple(stream_aliases(row)),
                "train",
                string(row["ancestry"]),
                prior_use(row.get("prior_use", "unknown")),
            )
            for row in rows
        )
        Ledger(prompts, frozenset(protected)).admit_training(len(prompts))
    if order_seed is not None:
        return balanced(rows, order_seed), protected
    keyed = [(identity({"id": row["id"], "seed": seed}), index) for index, row in enumerate(rows)]
    return [rows[index] for _, index in sorted(keyed)], protected


def validate_training_row(row: Record) -> None:
    if (
        row["role"] != "train"
        or row.get("inherited_role", "train") != "train"
        or row.get("ancestry") != "verified"
        or (
            row.get("source") in {"swe-rebench", "commitpack"}
            and (
                not string(row.get("split")).startswith("repository:")
                or row["split"] not in sequence(row.get("aliases", []))
            )
        )
    ):
        raise ValueError("invalid TRAIN bank row")


def prepared(row: Record, tokenizer: Tokenizer, default_seed: int) -> Item:
    bind_bank_role(row, {})
    validate_training_row(row)
    validate_source(row)
    if type(row["thinking"]) is not bool or integer(row["output_cap"]) < 1:
        raise ValueError("invalid TRAIN bank row")
    messages = [record(v) for v in sequence(row["messages"])]
    tools = [record(v) for v in sequence(row["tools"])]
    rendered = tokenizer.render(messages, tools, thinking=row["thinking"] is True)
    tokens = tokenizer.tokenize(rendered)
    if (
        not tokens
        or len(tokens) != integer(row["input_tokens"])
        or identity({"tokens": list(tokens)}) != row["token_sha256"]
        or tokenizer.template_sha256 != row["template_sha256"]
    ):
        raise ValueError("bank prompt no longer tokenizes to its recorded tokens")
    sampling = row.get("sampling")
    if sampling is None:
        return Item(row, tokens, integer(row["output_cap"]), 0.0, 1.0, default_seed)
    chosen = record(sampling)
    if number(chosen["temperature"]) <= 0 or not 0 < number(chosen["top_p"]) <= 1:
        raise ValueError("invalid sampling parameters")
    return Item(
        row,
        tokens,
        integer(row["output_cap"]),
        number(chosen["temperature"]),
        number(chosen["top_p"]),
        integer(chosen["seed"]),
    )


def stream_row(item: Item, response: Record, eog: frozenset[int], target: str) -> Record:
    bind_bank_role(item.row, {})
    validate_training_row(item.row)
    answer, stopped = answer_tokens(response, eog, item.cap)
    tokens = item.prompt + answer
    row = item.row
    source: Record = {
        "input_tokens": len(item.prompt),
        "token_sha256": row["token_sha256"],
        "template_sha256": row["template_sha256"],
        "bank_row_sha256": identity(row),
        "thinking": row["thinking"] is True,
    }
    return {
        "id": row["id"],
        "source": row["source"],
        "group": row["group"],
        "topic": row["category"],
        "aliases": stream_aliases(row),
        "role": row["role"],
        "ancestry": row["ancestry"],
        "prior_use": prior_use(row.get("prior_use", "unknown")),
        "window_policy": "full15",
        "source_row": source,
        "stream": token_stream(
            string(row["id"]),
            tokens,
            ((len(item.prompt) - 1, len(tokens) - 1),),
            len(item.prompt),
            target,
            source,
            {
                "route": "bank-writing-v1",
                "stop_type": "eos" if stopped else "limit",
                "truncated": False,
                "output_cap": item.cap,
                "temperature": item.temperature,
                "top_p": item.top_p,
                "seed": item.seed,
            },
        ),
    }


def provenance(row: Record) -> Record:
    return {key: row[key] for key in PROVENANCE if key in row}


def write_bank(specification: Path, output: Path) -> Record:
    began = now()
    raw = read(specification)
    if not FIELDS <= set(raw) <= FIELDS | OPTIONAL or raw["schema"] != "bank-writing-v1":
        raise ValueError("unsupported bank writing specification")
    for setting in ("decode_consistent", "unified_cache", "context_checkpoints"):
        if setting in raw and type(raw[setting]) is not bool:
            raise ValueError("boolean writer option required: " + setting)
    root = specification.resolve().parent
    binary, helper = artifact(raw["binary"], root), artifact(raw["tokenizer"], root)
    target, bank = artifact(raw["target"], root), artifact(raw["bank"], root)
    for ref in (binary, helper, target, bank):
        ref.verify()
    role, seed = string(raw["role"]), integer(raw["seed"])
    first, count = integer(raw["first"]), integer(raw["count"])
    concurrency, slot_context = integer(raw["concurrency"]), integer(raw["slot_context"])
    shard_records = integer(raw["shard_records"])
    eog = frozenset(integer(v) for v in sequence(raw["eog_ids"]))
    if (
        role != "train"
        or first < 0
        or count < 1
        or not 1 <= concurrency <= 64
        or not 1024 <= slot_context <= 65536
        or not 1 <= shard_records <= 4096
        or not eog
        or min(eog) < 0
    ):
        raise ValueError("bank writing generates bounded TRAIN slices only")
    order_seed = integer(raw["order_seed"]) if "order_seed" in raw else None
    rows, protected = load_bank(bank, role, seed, order_seed)
    rows = rows[first : first + count]
    if len(rows) != count:
        raise ValueError("bank slice extends past the TRAIN rows")
    if output.exists() and read(output / "specification.json") != raw:
        raise ValueError("bank writing output belongs to a different specification")
    store = Store(output)
    code_root = Path(__file__).resolve().parents[1]
    code = source_identity(code_root)
    if not (store.root / "specification.json").exists():
        freeze_source(code_root, store.root / "sources", code, 0)
        store.atomic(store.root / "specification.json", canonical(raw))
    shards = Store(store.root / "shards")
    protection = store.root / "protection.json"
    payload_bytes = canonical({"schema": "bank-protection-v1", "identities": sorted(protected)})
    if protection.exists():
        if protection.read_bytes() != payload_bytes:
            raise ValueError("writer protection differs from its bank")
    else:
        store.atomic(protection, payload_bytes)
    protection_ref = reference(Artifact.capture(protection))
    bindings: dict[Path, str] = {}
    pending: list[tuple[int, Path, list[Record]]] = []
    for index, start in enumerate(range(0, count, shard_records)):
        path = shards.root / ("streams-" + str(index).zfill(5) + ".json")
        batch = rows[start : start + shard_records]
        bindings[path] = shard_binding(raw, code, [string(row["id"]) for row in batch])
        if path.exists():
            verified_shard(path, bindings[path])
        else:
            pending.append((index, path, batch))
    if set(shards.root.glob("streams-*.json")) - set(bindings):
        raise ValueError("unexpected shards in writer output")
    if (store.root / "result.json").exists():
        result = read(store.root / "result.json")
        if (
            result.get("schema") != "bank-writing-result-v2"
            or pending
            or result["shards"]
            != [verified_shard(path, binding) for path, binding in bindings.items()]
            or result["row_ids"] != [row["id"] for row in rows]
            or result["rows_sha256"] != identity(result["row_ids"])
            or result["code_sha256"] != code
            or result["status"] != "complete"
        ):
            raise ValueError("writer result differs from its recorded shards")
        return result
    tokenizer = Tokenizer(helper.path, target.path, store.root / "tokenizer.log")
    measured: list[Record] = []
    try:
        with (
            device_lease("cuda"),
            native_server(
                binary,
                target,
                None,
                integer(raw.get("server_context", slot_context * concurrency)),
                1,
                Store(store.root / "server"),
                consistent=raw.get("decode_consistent", True) is True,
                parallel=concurrency,
                unified_cache=raw.get("unified_cache", False) is True,
                batch=integer(raw.get("batch", 512)),
                context_checkpoints=raw.get("context_checkpoints", True) is True,
            ) as port,
        ):

            def prepare(row: Record) -> Item:
                item = prepared(row, tokenizer, seed)
                if len(item.prompt) + item.cap > slot_context:
                    raise ValueError("prompt and output cap exceed writer context")
                return item

            def run(item: Item) -> Record:
                query = payload(
                    list(item.prompt), item.cap, item.temperature, item.top_p, 0, 0.0, item.seed
                )
                response = request(port, "completion", query)
                verify_generation(response, query, False)
                return stream_row(item, response, eog, target.sha256)

            with ThreadPoolExecutor(concurrency) as pool:

                def submit(batch: list[Record]) -> list[Future[Record]]:
                    return [pool.submit(run, prepare(row)) for row in batch]

                ahead = max(2, (2 * concurrency + shard_records - 1) // shard_records)
                batches = (submit(batch) for _, _, batch in pending)
                queue = deque(islice(batches, ahead))
                for index, path, batch in pending:
                    records = [future.result() for future in queue.popleft()]
                    finished = now()
                    wall = finished - began
                    generated = sum(
                        len(sequence(record(row["stream"])["tokens"]))
                        - integer(item["input_tokens"])
                        for row, item in zip(records, batch, strict=True)
                    )
                    publish_shard(
                        shards,
                        path,
                        canonical(
                            {
                                "schema": "token-stream-bank-v1",
                                "target_sha256": target.sha256,
                                "protected": ["heldout24"],
                                "protection": protection_ref,
                                "records": records,
                                "provenance": {
                                    string(item["id"]): provenance(item) for item in batch
                                },
                                "skipped": [],
                                "session_elapsed_seconds": wall,
                                "generated_tokens": generated,
                                "code_sha256": code,
                            }
                        ),
                        bindings[path],
                    )
                    measured.append(
                        {
                            "shard": index,
                            "records": len(records),
                            "skipped": 0,
                            "generated_tokens": generated,
                            "session_elapsed_seconds": wall,
                        }
                    )
                    next_batch = next(batches, None)
                    if next_batch is not None:
                        queue.append(next_batch)
    finally:
        tokenizer.close()
    files = [verified_shard(path, binding) for path, binding in bindings.items()]
    wall = now() - began
    generated = sum(integer(shard["generated_tokens"]) for shard in measured)
    result = {
        "schema": "bank-writing-result-v2",
        "status": "complete",
        "shards": files,
        "session_seconds": wall,
        "session_generated_tokens_per_second": generated / wall if wall > 0 else 0.0,
        "this_session": measured,
        "rows_sha256": identity([string(row["id"]) for row in rows]),
        "row_ids": [string(row["id"]) for row in rows],
        "rule": "batched and sampled answers are a different data recipe from one-at-a-time greedy capture",
        "code_sha256": code,
    }
    store.atomic(store.root / "result.json", canonical(result))
    return result
