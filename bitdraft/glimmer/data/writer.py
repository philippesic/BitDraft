from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from bitdraft.clock import now
from bitdraft.config import fixed_slot_environment
from bitdraft.data.protection import (
    admit_same_purpose_identities,
    bind_bank_role,
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    source_names,
)
from bitdraft.data.streams import (
    PROVENANCE,
    publish_shard,
    shard_binding,
    token_stream,
    verified_shard,
)
from bitdraft.data.writer import load_bank, stream_aliases
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    boolean,
    canonical_json,
    file_ref,
    integer,
    number,
    read_json,
    rebase_ref,
    record,
    resolve_ref,
    sequence,
    string,
    write_json,
)
from bitdraft.runtime.server import (
    completion_payload,
    launch_server,
    native_counts,
    port_number,
    server_argv,
    verify_generation,
)
from bitdraft.runtime.server import (
    request as server_request,
)

from .spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_FORBIDDEN_ANSWER_IDS,
    GLIMMER_REASONING_EFFORTS,
    GLIMMER_TEMPLATE_SHA256,
    validate_non_iq3_target,
)
from .template import (
    GlimmerTemplateRenderer,
    GlimmerTokenizerProtocol,
    ServerGlimmerTokenizer,
    reasoning_effort_for_row,
    validate_glimmer_answer_tokens,
)

WRITER_SCHEMA = "glimmer-bank-writing-v1"
WRITER_RESULT_SCHEMA = "glimmer-bank-writing-result-v1"
MAX_GLIMMER_CONTEXT = 32768

REQUIRED_FIELDS = {
    "schema",
    "target",
    "target_precision",
    "bank",
    "role",
    "first",
    "count",
    "seed",
    "concurrency",
    "slot_context",
    "shard_records",
}
OPTIONAL_FIELDS = {
    "binary",
    "eog_ids",
    "forbidden_ids",
    "decode_consistent",
    "unified_cache",
    "server_context",
    "order_seed",
    "order",
    "batch",
    "context_checkpoints",
    "ids",
    "default_reasoning_effort",
    "thinking_reasoning_effort",
    "cutoff_date",
    "current_date",
    "allow_synthetic_target",
    "drafter",
    "depth",
    "speculation",
}


@dataclass(frozen=True)
class PreparedItem:
    row: Record
    prompt: tuple[int, ...]
    cap: int
    temperature: float
    top_p: float
    seed: int
    reasoning_effort: str


class CompletionBackend(Protocol):
    def tokenizer(self) -> GlimmerTokenizerProtocol: ...

    def complete(self, item: PreparedItem) -> Record: ...


def _provenance(row: Record) -> Record:
    out = {key: row[key] for key in PROVENANCE if key in row}
    if "reasoning_effort" in row:
        out["reasoning_effort"] = row["reasoning_effort"]
    return out


def prepare_glimmer_item(
    row: Record,
    tokenizer: GlimmerTokenizerProtocol,
    default_seed: int,
    *,
    default_non_thinking: str = "low",
    default_thinking: str = "high",
) -> PreparedItem:
    bind_bank_role(row, {})
    if row.get("role") != "train" or row.get("ancestry") != "verified":
        raise ValueError("Glimmer writer admits verified TRAIN rows only")
    cap = integer(row["output_cap"])
    if cap < 1:
        raise ValueError("positive output_cap required")
    effort = reasoning_effort_for_row(
        row,
        default_non_thinking=default_non_thinking,
        default_thinking=default_thinking,
    )
    messages = [record(v) for v in sequence(row["messages"])]
    tools = [record(v) for v in sequence(row.get("tools", []))]
    rendered = tokenizer.render(messages, tools, reasoning_effort=effort)
    tokens = tokenizer.tokenize(rendered)
    if (
        not tokens
        or len(tokens) != integer(row["input_tokens"])
        or canonical_identity({"tokens": list(tokens)}) != string(row["token_sha256"])
        or tokenizer.template_sha256 != string(row["template_sha256"])
    ):
        raise ValueError(
            f"bank prompt {row['id']} no longer tokenizes to its recorded Glimmer tokens/template"
        )
    sampling = row.get("sampling")
    if sampling is None:
        return PreparedItem(row, tokens, cap, 0.0, 1.0, default_seed, effort)
    chosen = record(sampling)
    temp = number(chosen["temperature"])
    top_p = number(chosen["top_p"])
    if temp <= 0.0 or not 0.0 < top_p <= 1.0:
        raise ValueError("invalid sampling parameters")
    return PreparedItem(row, tokens, cap, temp, top_p, integer(chosen["seed"]), effort)


def build_glimmer_stream_row(
    item: PreparedItem,
    response: Record,
    *,
    eog_ids: frozenset[int],
    forbidden_ids: frozenset[int],
    target_sha256: str,
    target_precision: str,
    draft_origin: Record | None = None,
) -> Record:
    raw_tokens = tuple(integer(v) for v in sequence(response["tokens"]))
    stop_type = string(response.get("stop_type"))
    if response.get("truncated", False) is not False:
        raise ValueError(f"truncated generation refused for {item.row['id']}")
    answer, stopped = validate_glimmer_answer_tokens(
        raw_tokens,
        stop_type=stop_type,
        cap=item.cap,
        eog_ids=eog_ids,
        forbidden_ids=forbidden_ids,
    )
    tokens = item.prompt + answer
    row = item.row
    source_meta: Record = {
        "input_tokens": len(item.prompt),
        "token_sha256": row["token_sha256"],
        "template_sha256": row["template_sha256"],
        "bank_row_sha256": canonical_identity(row),
        "thinking": row.get("thinking", False) is True,
        "reasoning_effort": item.reasoning_effort,
    }
    origin: Record = {
        "route": "bank-writing-v1",
        "glimmer_writer_schema": WRITER_SCHEMA,
        "target_precision": target_precision,
        "stop_type": "eos" if stopped else "limit",
        "truncated": False,
        "output_cap": item.cap,
        "temperature": item.temperature,
        "top_p": item.top_p,
        "seed": item.seed,
        "reasoning_effort": item.reasoning_effort,
    }
    if draft_origin is not None:
        origin.update(draft_origin)
    return {
        "id": row["id"],
        "source": row["source"],
        "group": row["group"],
        "topic": row.get("category", "general"),
        "aliases": stream_aliases(row),
        "role": row["role"],
        "ancestry": row["ancestry"],
        "prior_use": string(row.get("prior_use", "unknown")),
        "window_policy": "full15",
        "source_row": source_meta,
        "stream": token_stream(
            string(row["id"]),
            tokens,
            ((len(item.prompt) - 1, len(tokens) - 1),),
            len(item.prompt),
            target_sha256,
            source_meta,
            origin,
        ),
    }


def _glimmer_server_argv(
    binary: Path,
    target: Path,
    port: int,
    server_context: int,
    *,
    slots: int,
    batch: int,
    unified_cache: bool,
    context_checkpoints: bool,
    drafter: Path | None = None,
    depth: int = 3,
    speculation: str = "draft-dflash",
) -> list[str]:
    argv = server_argv(
        binary,
        target,
        port,
        server_context,
        drafter=drafter,
        depth=depth,
        speculation=speculation,
        slots=slots,
        batch=batch,
        unified_cache=unified_cache,
        context_checkpoints=context_checkpoints,
    )
    # Glimmer requires --fit off for explicit GPU placement (per archived glimmer-pilot/generation.py)
    # and does NOT want `--reasoning off` because reasoning is controlled via the template's reasoning_effort.
    filtered: list[str] = []
    skip_next = False
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        if tok == "--reasoning":
            skip_next = True
            continue
        filtered.append(tok)
    filtered.extend(["--fit", "off"])
    if slots > 1 and not unified_cache:
        filtered.extend(["--cont-batching", "--no-kv-unified"])
    return filtered


class _LlamaServerBackend:
    def __init__(
        self,
        port: int,
        *,
        renderer: GlimmerTemplateRenderer,
        speculative: bool,
        speculation: str,
    ) -> None:
        self.port = port
        self._tok = ServerGlimmerTokenizer(
            port,
            template_sha256=renderer.template_sha256,
            cutoff_date=renderer.cutoff_date,
            current_date=renderer.current_date,
            offline_renderer=renderer,
        )
        self.speculative = speculative
        self.speculation = speculation

    def tokenizer(self) -> GlimmerTokenizerProtocol:
        return self._tok

    def complete(self, item: PreparedItem) -> Record:
        body = completion_payload(
            list(item.prompt),
            item.cap,
            item.seed,
            temperature=item.temperature,
            top_p=item.top_p,
            top_k=0,
            min_p=0.0,
        )
        response = server_request(self.port, "completion", body, timeout=900.0)
        verify_generation(response, body, self.speculative, self.speculation)
        return response


def write_glimmer_bank(
    specification: Path,
    output: Path,
    *,
    backend: CompletionBackend | None = None,
    stop_after_shards: int | None = None,
) -> Record:
    """Write Glimmer NVFP4 token-stream-bank-v1 shards with receipts, guards, and crash-safe resume.

    If `backend` is None, launches native llama-server using `binary` and `target`.
    If `backend` is supplied (e.g. deterministic CPU synthetic backend), exercises the exact same
    validation, template/token checks, shard writing, receipt sealing, and resume verification.
    `stop_after_shards` is an optional test hook for simulating mid-run interruption before resume.
    """
    began = now()
    raw = read_json(specification)
    if (
        not REQUIRED_FIELDS <= set(raw) <= REQUIRED_FIELDS | OPTIONAL_FIELDS
        or raw["schema"] != WRITER_SCHEMA
    ):
        raise ValueError("unsupported Glimmer bank writing specification")

    root = specification.resolve().parent
    target = resolve_ref(raw["target"], root, verify=True)
    bank = resolve_ref(raw["bank"], root, verify=True)
    target_precision = string(raw["target_precision"])
    allow_synthetic = boolean(raw.get("allow_synthetic_target", False))
    target_sha = validate_non_iq3_target(
        target_path=target,
        target_precision=target_precision,
        allow_synthetic=allow_synthetic,
    )

    decode_consistent = boolean(raw.get("decode_consistent", True))
    unified_cache = boolean(raw.get("unified_cache", False))
    context_checkpoints = boolean(raw.get("context_checkpoints", False))
    role = string(raw["role"])
    seed = integer(raw["seed"])
    first = integer(raw["first"])
    count = integer(raw["count"])
    concurrency = integer(raw["concurrency"])
    slot_context = integer(raw["slot_context"])
    shard_records = integer(raw["shard_records"])
    default_effort = string(raw.get("default_reasoning_effort", "low"))
    thinking_effort = string(raw.get("thinking_reasoning_effort", "high"))
    if (
        default_effort not in GLIMMER_REASONING_EFFORTS
        or thinking_effort not in GLIMMER_REASONING_EFFORTS
    ):
        raise ValueError("invalid Glimmer reasoning_effort configuration")

    eog_ids = (
        frozenset(integer(v) for v in sequence(raw["eog_ids"]))
        if "eog_ids" in raw
        else GLIMMER_EOG_IDS
    )
    forbidden_ids = (
        frozenset(integer(v) for v in sequence(raw["forbidden_ids"]))
        if "forbidden_ids" in raw
        else GLIMMER_FORBIDDEN_ANSWER_IDS
    )
    if (
        role != "train"
        or first < 0
        or count < 1
        or not 1 <= concurrency <= 64
        or not 128 <= slot_context <= 65536
        or not 1 <= shard_records <= 4096
        or not eog_ids
        or min(eog_ids) < 0
        or (forbidden_ids and min(forbidden_ids) < 0)
    ):
        raise ValueError("invalid Glimmer writer bounds or role")

    server_context = integer(raw.get("server_context", slot_context * concurrency))
    if not unified_cache and server_context < slot_context * concurrency:
        raise ValueError("server_context cannot fit declared separate KV slots")

    order_seed = integer(raw["order_seed"]) if "order_seed" in raw else None
    order_mode = string(raw["order"]) if "order" in raw else "bank"
    spec_ids = [string(v) for v in sequence(raw["ids"])] if "ids" in raw else None
    if spec_ids is not None:
        if first != 0 or count != len(spec_ids):
            raise ValueError("writer ids requires first=0 and count=len(ids)")
        rows, protected = load_bank(bank, role, seed, order_seed, order=order_mode, ids=spec_ids)
    else:
        rows, protected = load_bank(
            bank, role, seed, order_seed, order=order_mode, first=first, count=count
        )

    # Extra heldout and same-purpose identity check across selected rows.
    identities: dict[str, tuple[str, bool]] = {}
    seen_ids: set[str] = set()
    for row in rows:
        names = source_names(row) | {string(row["token_sha256"]).strip()}
        if names & protected or has_heldout_identity(names) or has_heldout_record_identity(row):
            raise ValueError(
                f"protected or heldout identity refused by Glimmer writer: {row['id']}"
            )
        admit_same_purpose_identities(
            row | {"aliases": stream_aliases(row)},
            string(row["token_sha256"]).strip(),
            identities,
            seen_ids,
            protected,
            include_messages=False,
        )
        total_len = integer(row["input_tokens"]) + integer(row["output_cap"])
        if total_len > slot_context or total_len > MAX_GLIMMER_CONTEXT:
            raise ValueError(f"row {row['id']} length {total_len} exceeds context {slot_context}")

    slot_env = fixed_slot_environment()
    if output.exists() and (output / "specification.json").exists():
        if canonical_identity(read_json(output / "specification.json")) != canonical_identity(raw):
            raise ValueError("writer output belongs to a different specification")
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "specification.json").exists():
        atomic_write_bytes(output / "specification.json", canonical_json(raw))

    shards_dir = output / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    prot_path = output / "protection.json"
    prot_bytes = canonical_json({"schema": "bank-protection-v1", "identities": sorted(protected)})
    if prot_path.exists():
        if prot_path.read_bytes() != prot_bytes:
            raise ValueError("writer protection differs from its bank")
    else:
        atomic_write_bytes(prot_path, prot_bytes)
    prot_ref = file_ref(prot_path, shards_dir)

    bindings: dict[Path, str] = {}
    pending: list[tuple[int, Path, list[Record]]] = []
    for index, start in enumerate(range(0, count, shard_records)):
        path = shards_dir / f"streams-{str(index).zfill(5)}.json"
        batch = rows[start : start + shard_records]
        bindings[path] = shard_binding(raw, [string(r["id"]) for r in batch])
        if path.exists():
            verified_shard(path, bindings[path])
            previous = read_json(path)
            if previous.get("slot_env", {}) != slot_env:
                raise ValueError("writer runtime environment differs from saved shard")
            if previous.get("target_sha256") != target_sha:
                raise ValueError("writer shard target_sha256 differs from specification")
            if previous.get("target_precision") != target_precision:
                raise ValueError("writer shard target_precision differs from specification")
            saved_rows = [record(v) for v in sequence(previous["records"])]
            if [(v["id"], record(v["source_row"])["bank_row_sha256"]) for v in saved_rows] != [
                (r["id"], canonical_identity(r)) for r in batch
            ]:
                raise ValueError("writer shard differs from selected bank rows")
        else:
            pending.append((index, path, batch))

    if set(shards_dir.glob("streams-*.json")) - set(bindings):
        raise ValueError("unexpected extra shards in writer output")

    if (output / "result.json").exists():
        result = read_json(output / "result.json")
        saved = [
            record(v) | {"path": str(resolve_ref(v, output))} for v in sequence(result["shards"])
        ]
        if (
            result.get("schema") != WRITER_RESULT_SCHEMA
            or pending
            or saved != [verified_shard(path, binding) for path, binding in bindings.items()]
            or result["row_ids"] != [row["id"] for row in rows]
            or result["rows_sha256"] != canonical_identity(result["row_ids"])
            or result["status"] != "complete"
        ):
            raise ValueError("writer result.json differs from verified shards")
        return result | {"shards": saved}

    measured: list[Record] = []

    def _finish() -> Record:
        files = [verified_shard(path, binding) for path, binding in bindings.items()]
        wall = now() - began
        generated = sum(integer(s["generated_tokens"]) for s in measured)
        result: Record = {
            "schema": WRITER_RESULT_SCHEMA,
            "status": "complete",
            "target_sha256": target_sha,
            "target_precision": target_precision,
            "template_sha256": GLIMMER_TEMPLATE_SHA256,
            "shards": files,
            "session_seconds": wall,
            "session_generated_tokens_per_second": generated / wall if wall > 0 else 0.0,
            "this_session": measured,
            "rows_sha256": canonical_identity([string(r["id"]) for r in rows]),
            "row_ids": [string(r["id"]) for r in rows],
        }
        write_json(
            output / "result.json", result | {"shards": [rebase_ref(v, output) for v in files]}
        )
        return result

    if not pending:
        return _finish()

    def _execute_with_backend(active: CompletionBackend) -> Record:
        tok = active.tokenizer()
        written_this_session = 0
        pool = ThreadPoolExecutor(max_workers=concurrency)
        try:
            for shard_idx, path, batch in pending:
                t0 = now()
                prepared_items = [
                    prepare_glimmer_item(
                        row,
                        tok,
                        seed,
                        default_non_thinking=default_effort,
                        default_thinking=thinking_effort,
                    )
                    for row in batch
                ]
                in_flight: deque[tuple[PreparedItem, Future[Record]]] = deque()
                for item in prepared_items:
                    in_flight.append((item, pool.submit(active.complete, item)))
                shard_rows: list[Record] = []
                generated_tokens = 0
                prompt_tokens = 0
                while in_flight:
                    item, fut = in_flight.popleft()
                    response = fut.result()
                    native_counts(response, raw.get("drafter") is not None)
                    srow = build_glimmer_stream_row(
                        item,
                        response,
                        eog_ids=eog_ids,
                        forbidden_ids=forbidden_ids,
                        target_sha256=target_sha,
                        target_precision=target_precision,
                    )
                    s_tokens = sequence(record(srow["stream"])["tokens"])
                    prompt_tokens += len(item.prompt)
                    generated_tokens += len(s_tokens) - len(item.prompt)
                    shard_rows.append(srow)

                shard_payload: Record = {
                    "schema": "token-stream-bank-v1",
                    "glimmer_writer_schema": WRITER_SCHEMA,
                    "target_sha256": target_sha,
                    "target_precision": target_precision,
                    "template_sha256": tok.template_sha256,
                    "protection": prot_ref,
                    "protected": sorted(protected),
                    "slot_env": slot_env,
                    "provenance": {string(r["id"]): _provenance(r) for r in batch},
                    "records": shard_rows,
                    "skipped": [],
                }
                published = publish_shard(path, canonical_json(shard_payload), bindings[path])
                elapsed = now() - t0
                measured.append(
                    {
                        "shard": shard_idx,
                        "file": published["path"],
                        "records": len(shard_rows),
                        "prompt_tokens": prompt_tokens,
                        "generated_tokens": generated_tokens,
                        "seconds": elapsed,
                    }
                )
                written_this_session += 1
                if stop_after_shards is not None and written_this_session >= stop_after_shards:
                    raise InterruptedError(
                        f"simulated interruption after {written_this_session} shard(s)"
                    )
        finally:
            pool.shutdown(wait=True)
        return _finish()

    if backend is not None:
        return _execute_with_backend(backend)

    if "binary" not in raw or raw["binary"] is None:
        raise ValueError(
            "writer specification requires pinned 'binary' when no backend is injected"
        )
    binary = resolve_ref(raw["binary"], root, verify=True)
    drafter_path = resolve_ref(raw["drafter"], root, verify=True) if raw.get("drafter") else None
    speculation = string(raw.get("speculation", "draft-dflash"))
    depth = integer(raw.get("depth", 3))
    port = port_number()
    argv = _glimmer_server_argv(
        binary,
        target,
        port,
        server_context,
        slots=concurrency,
        batch=integer(raw.get("batch", 512)),
        unified_cache=unified_cache,
        context_checkpoints=context_checkpoints,
        drafter=drafter_path,
        depth=depth,
        speculation=speculation,
    )
    session = output / "server"
    attempt = 0
    while session.exists():
        attempt += 1
        session = output / "server" / f"attempt-{attempt}"
    session.mkdir(parents=True)
    write_json(
        session / "command.json",
        {"argv": argv, "consistent": decode_consistent, **({"env": slot_env} if slot_env else {})},
    )
    renderer = GlimmerTemplateRenderer(
        cutoff_date=string(raw.get("cutoff_date", "2026-02-28")),
        current_date=None if raw.get("current_date") is None else string(raw["current_date"]),
    )
    with launch_server(
        argv,
        binary.parent,
        session / "server.log",
        port,
        device="cuda",
        consistent=32 if decode_consistent else 0,
        extra_env=slot_env or None,
    ) as active_port:
        live_backend = _LlamaServerBackend(
            active_port,
            renderer=renderer,
            speculative=drafter_path is not None,
            speculation=speculation,
        )
        return _execute_with_backend(live_backend)
