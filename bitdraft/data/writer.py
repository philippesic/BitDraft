from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import bitdraft.data.isolation as isolation
from bitdraft.clock import now
from bitdraft.data.protection import (
    bind_bank_role,
    canonical_identity,
    is_family_alias,
    protected_names,
    source_names,
)
from bitdraft.data.screen import admission, check_train_protection
from bitdraft.data.sources import validate_source
from bitdraft.data.streams import (
    answer_tokens,
    publish_shard,
    shard_binding,
    token_stream,
    verified_shard,
)
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    boolean,
    canonical_json,
    file_ref,
    integer,
    number,
    parse_json,
    read_json,
    rebase_ref,
    record,
    resolve_ref,
    sequence,
    sha256_file,
    string,
    write_json,
)
from bitdraft.runtime.server import (
    DEFAULT_SPECULATION,
    completion_payload,
    launch_server,
    port_number,
    request,
    server_argv,
)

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
    "branch",
    "trajectory_sha256",
    "cut",
    "parent_id",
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
        strata.setdefault(key, []).append(
            (canonical_identity({"id": row["id"], "seed": seed}), index)
        )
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


def screen_row(row: Record, target: str, protection: str, purpose: str) -> Record:
    bare = {k: value for k, value in row.items() if k != "screen"}
    fields = bare | {"aliases": stream_aliases(bare), "topic": bare["category"]}
    screen = admission(
        fields,
        string(row["token_sha256"]),
        target,
        protection,
        purpose,
        canonical_identity(bare),
        canonical_identity(provenance(bare)),
    )
    return bare | {"screen": screen}


def validate_training_row(row: Record) -> None:
    if row.get("source") == "wildchat" and [
        record(v)["role"] for v in sequence(row["messages"])
    ] != ["user"]:
        raise ValueError("WildChat admits only the first user turn")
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


def _admit_train_rows(rows: list[Record], protected: set[str]) -> None:
    identities: dict[str, tuple[str, bool]] = {}
    prompts: set[str] = set()
    for row in rows:
        name = string(row["id"]).strip()
        prompt = string(row["token_sha256"]).strip()
        if prompt in prompts:
            raise ValueError("duplicate TRAIN prompt: " + name)
        prompts.add(prompt)
        group = string(row["group"]).strip()
        source = string(row["source"])
        aliases = stream_aliases(row)
        if any(item in protected for item in (name, group, *aliases)):
            raise ValueError("protected identity in TRAIN bank rows")
        if name in identities:
            raise ValueError("duplicate training identity: " + name)
        identities[name] = (name, False)
        for alias in aliases:
            family = is_family_alias(source, alias, aliases)
            previous, shared = identities.setdefault(alias, (name, family))
            if previous != name and not (family and shared):
                raise ValueError(f"duplicate training identity or alias: {previous} and {name}")


def load_bank(
    bank: Path,
    role: str,
    seed: int,
    order_seed: int | None = None,
    *,
    exclusions: Path | None = None,
) -> tuple[list[Record], set[str]]:
    rows: list[Record] = []
    seen: set[str] = set()
    roles: dict[str, str] = {}
    protection: Record | None = None
    with bank.open(encoding="utf-8") as source:
        for line in source:
            row = record(parse_json(line))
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
        if exclusions is not None and protection.get("sha256") == sha256_file(exclusions):
            protection = protection | {"path": str(exclusions.resolve())}
        external = protected_names(resolve_ref(protection, bank.parent, verify=True))
        if not protected <= external or any(roles.get(name) == "train" for name in external):
            raise ValueError("bank roles disagree with selection protection")
        protected.update(external)
    if role == "train" and rows:
        if exclusions is not None:
            extra = {string(v).strip() for v in sequence(read_json(exclusions)["identities"])}
            if any(roles.get(name) == "train" for name in extra):
                raise ValueError("protected identity in additional TRAIN exclusions")
            protected.update(extra)
        _admit_train_rows(rows, protected)
        if any("screen" in row for row in rows):
            if protection is None or "sha256" not in protection:
                raise ValueError("missing screen protection")
            policy = record(rows[0].get("screen"))
            target = string(policy["target_sha256"])
            purpose = string(policy["purpose"])
            digest = canonical_identity(sorted(protected))
            used: set[str] = set()
            for row in rows:
                validate_source(row)
                names = source_names(row) | {string(row["token_sha256"])}
                if names & used or row != screen_row(row, target, digest, purpose):
                    raise ValueError("screen bank identity, family or protection differs")
                used.update(names)
    if order_seed is not None:
        return balanced(rows, order_seed), protected
    keyed = [
        (canonical_identity({"id": row["id"], "seed": seed}), index)
        for index, row in enumerate(rows)
    ]
    return [rows[index] for _, index in sorted(keyed)], protected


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
        or canonical_identity({"tokens": list(tokens)}) != row["token_sha256"]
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


def _verify_generation(response: Record, body: Record) -> None:
    settings = record(response["generation_settings"])
    for key in ("seed", "top_k", "n_predict"):
        if integer(settings[key]) != integer(body[key]):
            raise ValueError("native generation setting differs from request: " + key)
    for key in ("temperature", "top_p", "min_p"):
        if abs(number(settings[key]) - number(body[key])) > 1e-6:
            raise ValueError("native sampling setting differs from request: " + key)
    if settings.get("ignore_eos") is not False or settings.get("grammar") != "":
        raise ValueError("native stopping/grammar settings differ from request policy")
    if any(
        number(settings[key]) != expected
        for key, expected in (
            ("repeat_penalty", 1.0),
            ("frequency_penalty", 0.0),
            ("presence_penalty", 0.0),
            ("dynatemp_range", 0.0),
        )
    ):
        raise ValueError("unrequested native penalty or dynamic temperature")
    if DEFAULT_SPECULATION in string(settings["speculative.types"]):
        raise ValueError("unexpected speculative mode during bank writing")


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
        "bank_row_sha256": canonical_identity(row),
        "thinking": row["thinking"] is True,
    }
    if "screen" in row:
        source["screen_sha256"] = canonical_identity(row["screen"])
    return {
        **({"screen": row["screen"]} if "screen" in row else {}),
        "id": row["id"],
        "source": row["source"],
        "group": row["group"],
        "topic": row["category"],
        "aliases": stream_aliases(row),
        "role": row["role"],
        "ancestry": row["ancestry"],
        "prior_use": string(row.get("prior_use", "unknown")),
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
    raw = read_json(specification)
    if not FIELDS <= set(raw) <= FIELDS | OPTIONAL or raw["schema"] != "bank-writing-v1":
        raise ValueError("unsupported bank writing specification")
    decode_consistent = boolean(raw["decode_consistent"]) if "decode_consistent" in raw else True
    unified_cache = boolean(raw["unified_cache"]) if "unified_cache" in raw else False
    context_checkpoints = (
        boolean(raw["context_checkpoints"]) if "context_checkpoints" in raw else True
    )
    root = specification.resolve().parent
    binary = resolve_ref(raw["binary"], root, verify=True)
    helper = resolve_ref(raw["tokenizer"], root, verify=True)
    target = resolve_ref(raw["target"], root, verify=True)
    bank = resolve_ref(raw["bank"], root, verify=True)
    target_sha = sha256_file(target)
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
    check_train_protection(protected)
    if rows and "screen" in rows[0] and record(rows[0]["screen"])["target_sha256"] != target_sha:
        raise ValueError("screen teacher differs from writer")
    if target_sha == isolation.TARGET:
        isolation.Clearance().require("banks", sha256_file(bank))
    rows = rows[first : first + count]
    if len(rows) != count:
        raise ValueError("bank slice extends past the TRAIN rows")
    if output.exists() and read_json(output / "specification.json") != raw:
        raise ValueError("bank writing output belongs to a different specification")
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "specification.json").exists():
        atomic_write_bytes(output / "specification.json", canonical_json(raw))
    shards_dir = output / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    protection = output / "protection.json"
    protection_bytes = canonical_json(
        {"schema": "bank-protection-v1", "identities": sorted(protected)}
    )
    if protection.exists():
        if protection.read_bytes() != protection_bytes:
            raise ValueError("writer protection differs from its bank")
    else:
        atomic_write_bytes(protection, protection_bytes)
    protection_ref = file_ref(protection, shards_dir)
    bindings: dict[Path, str] = {}
    pending: list[tuple[int, Path, list[Record]]] = []
    for index, start in enumerate(range(0, count, shard_records)):
        path = shards_dir / ("streams-" + str(index).zfill(5) + ".json")
        batch = rows[start : start + shard_records]
        bindings[path] = shard_binding(raw, [string(row["id"]) for row in batch])
        if path.exists():
            verified_shard(path, bindings[path])
            previous = read_json(path)
            saved_rows = [record(v) for v in sequence(previous["records"])]
            if "screen" in batch[0] and (
                previous.get("protection") != protection_ref
                or previous.get("provenance")
                != {string(item["id"]): provenance(item) for item in batch}
                or [v.get("screen") for v in saved_rows] != [r["screen"] for r in batch]
            ):
                raise ValueError("writer shard differs from screen")
            if previous.get("target_sha256") != target_sha or [
                (v["id"], record(v["source_row"])["bank_row_sha256"]) for v in saved_rows
            ] != [(row["id"], canonical_identity(row)) for row in batch]:
                raise ValueError("writer shard differs from the selected teacher or bank rows")
        else:
            pending.append((index, path, batch))
    if set(shards_dir.glob("streams-*.json")) - set(bindings):
        raise ValueError("unexpected shards in writer output")
    if (output / "result.json").exists():
        result = read_json(output / "result.json")
        saved = [
            record(v) | {"path": str(resolve_ref(v, output))} for v in sequence(result["shards"])
        ]
        if (
            result.get("schema") != "bank-writing-result-v2"
            or pending
            or saved != [verified_shard(path, binding) for path, binding in bindings.items()]
            or result["row_ids"] != [row["id"] for row in rows]
            or result["rows_sha256"] != canonical_identity(result["row_ids"])
            or result["status"] != "complete"
        ):
            raise ValueError("writer result differs from its recorded shards")
        return result | {"shards": saved}
    port = port_number()
    server_context = integer(raw.get("server_context", slot_context * concurrency))
    batch_size = integer(raw.get("batch", 512))
    argv = server_argv(
        binary,
        target,
        port,
        server_context,
        drafter=None,
        slots=concurrency,
        batch=batch_size,
        unified_cache=unified_cache,
        context_checkpoints=context_checkpoints,
    )
    write_json(output / "server" / "command.json", {"argv": argv, "consistent": decode_consistent})
    measured: list[Record] = []
    with (
        Tokenizer(helper, target, output / "tokenizer.log") as tokenizer,
        launch_server(
            argv,
            binary.parent,
            output / "server" / "server.log",
            port,
            device="cuda",
            consistent=32 if decode_consistent else 0,
        ) as active_port,
    ):

        def prepare(row: Record) -> Item:
            item = prepared(row, tokenizer, seed)
            if len(item.prompt) + item.cap > slot_context:
                raise ValueError("prompt and output cap exceed writer context")
            return item

        def run(item: Item) -> Record:
            body = completion_payload(
                list(item.prompt),
                item.cap,
                item.seed,
                temperature=item.temperature,
                top_p=item.top_p,
                top_k=0,
                min_p=0.0,
            )
            response = request(active_port, "completion", body, timeout=900.0)
            _verify_generation(response, body)
            return stream_row(item, response, eog, target_sha)

        with ThreadPoolExecutor(concurrency) as pool:

            def submit(batch: list[Record]) -> list[Future[Record]]:
                return [pool.submit(run, prepare(row)) for row in batch]

            ahead = max(2, (2 * concurrency + shard_records - 1) // shard_records)
            batches = (submit(batch) for _, _, batch in pending)
            queue: deque[list[Future[Record]]] = deque(islice(batches, ahead))
            for index, path, batch in pending:
                records = [future.result() for future in queue.popleft()]
                wall = now() - began
                generated = sum(
                    len(sequence(record(row["stream"])["tokens"])) - integer(item["input_tokens"])
                    for row, item in zip(records, batch, strict=True)
                )
                publish_shard(
                    path,
                    canonical_json(
                        {
                            "schema": "token-stream-bank-v1",
                            "target_sha256": target_sha,
                            "protected": ["heldout24"],
                            "protection": protection_ref,
                            "records": records,
                            "provenance": {string(item["id"]): provenance(item) for item in batch},
                            "skipped": [],
                            "session_elapsed_seconds": wall,
                            "generated_tokens": generated,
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
        "rows_sha256": canonical_identity([string(row["id"]) for row in rows]),
        "row_ids": [string(row["id"]) for row in rows],
    }
    write_json(output / "result.json", result | {"shards": [rebase_ref(v, output) for v in files]})
    return result
