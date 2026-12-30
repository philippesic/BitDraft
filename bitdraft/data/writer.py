from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import bitdraft.data.isolation as isolation
from bitdraft.clock import now
from bitdraft.config import fixed_slot_environment
from bitdraft.data.protection import (
    REPOSITORY_SPLIT_SOURCES,
    admit_same_purpose_identities,
    bind_bank_role,
    canonical_identity,
    is_agentic_repo_source,
    protected_names,
)
from bitdraft.data.screen import admission, check_train_protection
from bitdraft.data.sources import is_excluded_13_train_source, validate_source
from bitdraft.data.streams import (
    PROVENANCE as PROVENANCE,
)
from bitdraft.data.streams import (
    answer_tokens,
    publish_shard,
    shard_binding,
    token_stream,
    verified_shard,
)
from bitdraft.data.streams import (
    provenance as provenance,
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
    SPECULATION_TYPES,
    completion_payload,
    launch_server,
    native_counts,
    port_number,
    request,
    server_argv,
    verify_generation,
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
    "order",
    "batch",
    "context_checkpoints",
    "drafter",
    "depth",
    "shortlist",
    "speculation",
    "forbidden_ids",
    "clearance_bundle",
    "ids",
}
BANDS = (2048, 8192)
NVFP4_FORBIDDEN_IDS: frozenset[int] = frozenset({248045, 248066, 248067})
MAX_REPLAY_CONTEXT = 32768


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
            row.get("source") in REPOSITORY_SPLIT_SOURCES
            and (
                not string(row.get("split")).startswith("repository:")
                or row["split"] not in sequence(row.get("aliases", []))
            )
        )
        or (
            is_agentic_repo_source(row.get("source"))
            and row.get("convention", "native") != "native"
        )
    ):
        raise ValueError("invalid TRAIN bank row")


def _admit_train_rows(rows: list[Record], protected: set[str]) -> None:
    identities: dict[str, tuple[str, bool]] = {}
    seen_ids: set[str] = set()
    prompts: set[str] = set()
    for row in rows:
        name = string(row["id"]).strip()
        prompt = string(row["token_sha256"]).strip()
        if prompt in prompts:
            raise ValueError("duplicate TRAIN prompt: " + name)
        prompts.add(prompt)
        row_view = row | {"aliases": stream_aliases(row)}
        admit_same_purpose_identities(
            row_view,
            prompt,
            identities,
            seen_ids,
            protected,
            include_messages=False,
        )


def _is_production_bank(bank: Path, role: str) -> bool:
    with bank.open(encoding="utf-8") as source:
        for line in source:
            row = record(parse_json(line))
            if row.get("role") == role:
                return "stage" in row
    return False


def _resolve_clearance_bundle(
    raw: Record,
    root: Path,
    clearance_bundle: Path | None,
    clearance_bundle_sha256: str | None,
) -> tuple[Path | None, str | None]:
    if raw.get("clearance_bundle") is not None:
        cb_raw = record(raw["clearance_bundle"])
        if "sha256" not in cb_raw:
            raise ValueError("clearance_bundle must be a pinned file_ref with sha256")
        spec_path = resolve_ref(cb_raw, root, verify=True)
        spec_sha = string(cb_raw["sha256"])
        if clearance_bundle is not None and clearance_bundle.resolve() != spec_path.resolve():
            raise ValueError("clearance_bundle argument disagrees with specification")
        if clearance_bundle_sha256 is not None and clearance_bundle_sha256 != spec_sha:
            raise ValueError("clearance_bundle_sha256 argument disagrees with specification")
        return spec_path, spec_sha
    if clearance_bundle is None and clearance_bundle_sha256 is not None:
        raise ValueError("clearance_bundle_sha256 requires clearance_bundle")
    return clearance_bundle, clearance_bundle_sha256


def load_bank(
    bank: Path,
    role: str,
    seed: int,
    order_seed: int | None = None,
    *,
    exclusions: Path | None = None,
    order: str | None = None,
    first: int | None = None,
    count: int | None = None,
    ids: Sequence[str] | None = None,
) -> tuple[list[Record], set[str]]:
    if order not in (None, "seeded", "bank"):
        raise ValueError("bank order must be seeded or bank")
    if order == "bank" and order_seed is not None:
        raise ValueError("order='bank' cannot be combined with order_seed")
    if (first is None) != (count is None):
        raise ValueError("first and count must be supplied together")
    if first is not None and first < 0:
        raise ValueError("nonnegative bank slice start required")
    if count is not None and count < 1:
        raise ValueError("positive bank slice count required")
    if ids is not None and first is not None:
        raise ValueError("cannot combine ids with first/count bank slice")
    wanted_ids: set[str] | None = None
    if ids is not None:
        id_list = [string(v) for v in ids]
        if not id_list or len(set(id_list)) != len(id_list):
            raise ValueError("unique nonempty bank ids required")
        wanted_ids = set(id_list)

    production = _is_production_bank(bank, role)
    effective_order = (
        order
        if order is not None
        else ("bank" if (production and order_seed is None) else "seeded")
    )
    streaming_slice = (
        effective_order == "bank"
        and order_seed is None
        and (first is not None or wanted_ids is not None)
    )

    rows: list[Record] = []
    seen: set[str] = set()
    roles: dict[str, str] = {}
    protection: Record | None = None
    role_index = 0
    last_stage: int | None = None
    with bank.open(encoding="utf-8") as source:
        for line in source:
            row = record(parse_json(line))
            name = string(row["id"])
            declared = record(row["protection"]) if "protection" in row else None
            if not seen:
                protection = declared
            elif protection != declared:
                raise ValueError("bank rows disagree on protection")
            if name in seen:
                raise ValueError("invalid or duplicate bank identity")
            seen.add(name)
            row_role = string(row["role"])
            if production and row_role == "train" and "stage" in row:
                cur_stage = integer(row["stage"])
                if last_stage is not None and cur_stage < last_stage:
                    raise ValueError("production bank stages must remain non-decreasing")
                last_stage = cur_stage
            if streaming_slice:
                if row_role == role:
                    in_slice = (wanted_ids is not None and name in wanted_ids) or (
                        first is not None
                        and count is not None
                        and first <= role_index < first + count
                    )
                    role_index += 1
                    if in_slice:
                        bind_bank_role(row, roles)
                        if row_role == "train":
                            validate_training_row(row)
                        rows.append(row)
                    elif row_role == "dev":
                        bind_bank_role(row, roles)
                elif row_role == "dev":
                    bind_bank_role(row, roles)
            else:
                bind_bank_role(row, roles)
                if row_role == "train":
                    validate_training_row(row)
                if row_role == role:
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
            screen_identities: dict[str, tuple[str, bool]] = {}
            screen_seen_ids: set[str] = set()
            for row in rows:
                validate_source(row)
                if row != screen_row(row, target, digest, purpose):
                    raise ValueError("screen bank identity, family or protection differs")
                try:
                    admit_same_purpose_identities(
                        row,
                        string(row["token_sha256"]),
                        screen_identities,
                        screen_seen_ids,
                        protected,
                        include_messages=True,
                    )
                except ValueError as err:
                    raise ValueError(
                        "screen bank identity, family or protection differs: " + str(err)
                    ) from err
    if streaming_slice:
        if wanted_ids is not None and len(rows) != len(wanted_ids):
            raise ValueError("requested bank IDs missing from bank")
        if first is not None and count is not None and len(rows) != count:
            raise ValueError("bank slice extends past the TRAIN rows")
        return rows, protected
    if order_seed is not None:
        ordered = balanced(rows, order_seed)
    elif effective_order == "bank":
        ordered = rows
    else:
        keyed = [
            (canonical_identity({"id": row["id"], "seed": seed}), index)
            for index, row in enumerate(rows)
        ]
        ordered = [rows[index] for _, index in sorted(keyed)]
    if wanted_ids is not None:
        filtered = [r for r in ordered if string(r["id"]) in wanted_ids]
        if len(filtered) != len(wanted_ids):
            raise ValueError("requested bank IDs missing from bank")
        return filtered, protected
    if first is not None and count is not None:
        sliced = ordered[first : first + count]
        if len(sliced) != count:
            raise ValueError("bank slice extends past the TRAIN rows")
        return sliced, protected
    return ordered, protected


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


def stream_row(
    item: Item,
    response: Record,
    eog: frozenset[int],
    target: str,
    draft_origin: Record | None = None,
    forbidden: frozenset[int] = frozenset(),
) -> Record:
    bind_bank_role(item.row, {})
    validate_training_row(item.row)
    answer, stopped = answer_tokens(response, eog, item.cap, forbidden=forbidden)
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
    origin: Record = {
        "route": "bank-writing-v1",
        "stop_type": "eos" if stopped else "limit",
        "truncated": False,
        "output_cap": item.cap,
        "temperature": item.temperature,
        "top_p": item.top_p,
        "seed": item.seed,
    }
    if draft_origin is not None:
        origin.update(draft_origin)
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
            origin,
        ),
    }


def write_bank(
    specification: Path,
    output: Path,
    *,
    clearance_bundle: Path | None = None,
    clearance_bundle_sha256: str | None = None,
) -> Record:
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
    drafter_path: Path | None = None
    shortlist_path: Path | None = None
    speculation: str | None = None
    depth = 3
    draft_origin: Record | None = None
    if raw.get("drafter") is not None:
        if not decode_consistent:
            raise ValueError("speculative bank writing requires decode_consistent=true")
        drafter_path = resolve_ref(raw["drafter"], root, verify=True)
        speculation = string(raw["speculation"]) if "speculation" in raw else DEFAULT_SPECULATION
        if speculation not in SPECULATION_TYPES:
            raise ValueError("unsupported speculative mode: " + speculation)
        depth = integer(raw["depth"]) if "depth" in raw else 3
        if not 1 <= depth <= 15:
            raise ValueError("speculative bank writing depth must be between 1 and 15")
        draft_origin = {
            "drafter_sha256": sha256_file(drafter_path),
            "speculation": speculation,
            "depth": depth,
        }
        if raw.get("shortlist") is not None:
            shortlist_path = resolve_ref(raw["shortlist"], root, verify=True)
            draft_origin["shortlist_sha256"] = sha256_file(shortlist_path)
    elif any(raw.get(key) is not None for key in ("depth", "shortlist", "speculation")):
        raise ValueError("speculative writer options require a drafter")
    role, seed = string(raw["role"]), integer(raw["seed"])
    first, count = integer(raw["first"]), integer(raw["count"])
    concurrency, slot_context = integer(raw["concurrency"]), integer(raw["slot_context"])
    shard_records = integer(raw["shard_records"])
    eog = frozenset(integer(v) for v in sequence(raw["eog_ids"]))
    if "forbidden_ids" in raw:
        forbidden = frozenset(integer(v) for v in sequence(raw["forbidden_ids"]))
        if target_sha == isolation.TARGET and not NVFP4_FORBIDDEN_IDS <= forbidden:
            raise ValueError(
                "1.3 NVFP4 bank writing requires qualified forbidden_ids (248045, 248066, 248067)"
            )
    elif target_sha == isolation.TARGET:
        forbidden = NVFP4_FORBIDDEN_IDS
    else:
        forbidden = frozenset()
    if (
        role != "train"
        or first < 0
        or count < 1
        or not 1 <= concurrency <= 64
        or not 1024 <= slot_context <= 65536
        or not 1 <= shard_records <= 4096
        or not eog
        or min(eog) < 0
        or (forbidden and min(forbidden) < 0)
    ):
        raise ValueError("bank writing generates bounded TRAIN slices only")
    server_context = integer(raw.get("server_context", slot_context * concurrency))
    if not unified_cache and server_context < slot_context * concurrency:
        raise ValueError("server_context cannot fit the declared separate KV slots")
    slot_env = fixed_slot_environment()
    if target_sha == isolation.TARGET and concurrency > 1 and decode_consistent:
        if unified_cache or any(
            slot_env.get(key) != "1" for key in ("BITDRAFT_PREFILL", "BITDRAFT_VECTOR")
        ):
            raise ValueError(
                "exact multi-slot NVFP4 writing requires separate KV, "
                "BITDRAFT_PREFILL=1 and BITDRAFT_VECTOR=1"
            )
    order_seed = integer(raw["order_seed"]) if "order_seed" in raw else None
    order_mode = string(raw["order"]) if "order" in raw else None
    spec_ids = [string(v) for v in sequence(raw["ids"])] if "ids" in raw else None
    if spec_ids is not None:
        if first != 0 or count != len(spec_ids):
            raise ValueError("writer ids requires first=0 and count=len(ids)")
        rows, protected = load_bank(bank, role, seed, order_seed, order=order_mode, ids=spec_ids)
    else:
        rows, protected = load_bank(
            bank, role, seed, order_seed, order=order_mode, first=first, count=count
        )
    check_train_protection(protected)
    if rows and "screen" in rows[0] and record(rows[0]["screen"])["target_sha256"] != target_sha:
        raise ValueError("screen teacher differs from writer")
    eff_bundle, eff_bundle_sha256 = _resolve_clearance_bundle(
        raw, root, clearance_bundle, clearance_bundle_sha256
    )
    if target_sha == isolation.TARGET:
        for row in rows:
            if is_excluded_13_train_source(row.get("source"), row.get("repository")):
                raise ValueError(
                    f"source {row.get('source')} is excluded from BitDraft 1.3 TRAIN writing"
                )
        if eff_bundle is None:
            clearance = isolation.Clearance()
            if not rows or "screen" not in rows[0]:
                raise ValueError("1.3 bank writing requires screened TRAIN bank")
            purpose = string(record(rows[0]["screen"])["purpose"])
        else:
            if not rows or "screen" not in rows[0]:
                raise ValueError("1.3 bank writing requires screened TRAIN bank")
            purpose = string(record(rows[0]["screen"])["purpose"])
            clearance = isolation.Clearance(
                bundle=eff_bundle,
                expected_sha256=eff_bundle_sha256,
                phase="write",
                purpose=purpose,
            )
        protection_digest = canonical_identity(sorted(protected))
        clearance.require("banks", sha256_file(bank))
        clearance.check_screen(purpose, protection_digest)
    for row in rows:
        total_len = integer(row["input_tokens"]) + integer(row["output_cap"])
        if total_len > slot_context:
            raise ValueError(
                f"prompt and output cap ({total_len}) exceed writer context ({slot_context}) "
                f"for {row['id']}"
            )
        if total_len > MAX_REPLAY_CONTEXT:
            raise ValueError(
                f"prompt and output cap ({total_len}) exceed replay context "
                f"({MAX_REPLAY_CONTEXT}) for {row['id']}"
            )
    if drafter_path is not None and any(row.get("sampling") is not None for row in rows):
        raise ValueError("speculative bank writing supports greedy rows only")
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
    total_proposed = total_accepted = 0
    bindings: dict[Path, str] = {}
    pending: list[tuple[int, Path, list[Record]]] = []
    for index, start in enumerate(range(0, count, shard_records)):
        path = shards_dir / ("streams-" + str(index).zfill(5) + ".json")
        batch = rows[start : start + shard_records]
        bindings[path] = shard_binding(raw, [string(row["id"]) for row in batch])
        if path.exists():
            verified_shard(path, bindings[path])
            previous = read_json(path)
            if previous.get("slot_env", {}) != slot_env:
                raise ValueError("writer runtime environment differs from saved shard")
            if drafter_path is not None:
                total_proposed += integer(previous["draft_proposed"])
                total_accepted += integer(previous["draft_accepted"])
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
            or (
                drafter_path is not None
                and (
                    result.get("draft_proposed") != total_proposed
                    or result.get("draft_accepted") != total_accepted
                    or total_proposed == 0
                )
            )
        ):
            raise ValueError("writer result differs from its recorded shards")
        return result | {"shards": saved}

    measured: list[Record] = []

    def finish() -> Record:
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
        if drafter_path is not None:
            if not total_proposed:
                raise ValueError(
                    "no native draft proposals recorded during speculative bank writing"
                )
            result["draft_proposed"] = total_proposed
            result["draft_accepted"] = total_accepted
        write_json(
            output / "result.json", result | {"shards": [rebase_ref(v, output) for v in files]}
        )
        return result

    if not pending:
        return finish()
    port = port_number()
    batch_size = integer(raw.get("batch", 512))
    argv = server_argv(
        binary,
        target,
        port,
        server_context,
        drafter=drafter_path,
        depth=depth,
        speculation=speculation or DEFAULT_SPECULATION,
        shortlist=shortlist_path,
        slots=concurrency,
        batch=batch_size,
        unified_cache=unified_cache,
        context_checkpoints=context_checkpoints,
    )
    if concurrency > 1 and not unified_cache:
        argv.extend(["--cont-batching", "--no-kv-unified"])
    command_record: Record = {"argv": argv, "consistent": decode_consistent}
    if slot_env:
        command_record["env"] = slot_env
    session = output / "server"
    attempt = 0
    while session.exists():
        attempt += 1
        session = output / "server" / f"attempt-{attempt}"
    session.mkdir()
    write_json(session / "command.json", command_record)
    pool = ThreadPoolExecutor(concurrency)
    in_flight: deque[tuple[int, Future[tuple[Record, int, int]]]] = deque()
    failed = False
    try:
        with (
            Tokenizer(
                helper, target, (session if attempt else output) / "tokenizer.log"
            ) as tokenizer,
            launch_server(
                argv,
                binary.parent,
                session / "server.log",
                port,
                device="cuda",
                consistent=32 if decode_consistent else 0,
                extra_env=slot_env or None,
            ) as active_port,
        ):

            def prepare(row: Record) -> Item:
                item = prepared(row, tokenizer, seed)
                if len(item.prompt) + item.cap > slot_context:
                    raise ValueError("prompt and output cap exceed writer context")
                return item

            def run(item: Item) -> tuple[Record, int, int]:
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
                verify_generation(
                    response, body, speculation is not None, speculation or DEFAULT_SPECULATION
                )
                counts = native_counts(response, speculation is not None)
                if (
                    speculation is not None
                    and len(sequence(response["tokens"])) > 1
                    and "draft_n" not in record(response["timings"])
                ):
                    raise ValueError("missing native draft counters during bank writing")
                return (
                    stream_row(item, response, eog, target_sha, draft_origin, forbidden=forbidden),
                    integer(counts["proposed"]),
                    integer(counts["accepted"]),
                )

            max_in_flight = max(concurrency * 2, concurrency + 1)
            work_stream = iter(
                (shard_pos, row) for shard_pos, (_, _, batch) in enumerate(pending) for row in batch
            )
            shard_buffers: dict[int, list[tuple[Record, int, int]]] = {}

            def fill_window() -> None:
                while len(in_flight) < max_in_flight:
                    nxt = next(work_stream, None)
                    if nxt is None:
                        break
                    shard_pos, row = nxt
                    item = prepare(row)
                    in_flight.append((shard_pos, pool.submit(run, item)))

            fill_window()
            while in_flight:
                shard_pos, future = in_flight.popleft()
                outcome = future.result()
                fill_window()
                buf = shard_buffers.setdefault(shard_pos, [])
                buf.append(outcome)
                index, path, batch = pending[shard_pos]
                if len(buf) == len(batch):
                    outcomes = shard_buffers.pop(shard_pos)
                    records = [entry[0] for entry in outcomes]
                    proposed = sum(entry[1] for entry in outcomes)
                    accepted = sum(entry[2] for entry in outcomes)
                    draft_counts: Record = {}
                    if drafter_path is not None:
                        draft_counts = {"draft_proposed": proposed, "draft_accepted": accepted}
                        total_proposed += proposed
                        total_accepted += accepted
                    wall = now() - began
                    generated = sum(
                        len(sequence(record(row["stream"])["tokens"]))
                        - integer(item["input_tokens"])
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
                                "provenance": {
                                    string(item["id"]): provenance(item) for item in batch
                                },
                                "skipped": [],
                                "session_elapsed_seconds": wall,
                                "generated_tokens": generated,
                                **({"slot_env": slot_env} if slot_env else {}),
                                **draft_counts,
                            }
                        ),
                        bindings[path],
                    )
                    shard_summary: Record = {
                        "shard": index,
                        "records": len(records),
                        "skipped": 0,
                        "generated_tokens": generated,
                        "session_elapsed_seconds": wall,
                    }
                    shard_summary.update(draft_counts)
                    measured.append(shard_summary)
    except BaseException:
        failed = True
        for _, fut in in_flight:
            fut.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=failed)
    return finish()
