import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from benchmarks.capture import CaptureProgress, Replies
from benchmarks.native import file_reference
from benchmarks.protection import bank_names, protected_names
from benchmarks.token_streams import Spans, replay_spans, token_stream, verify_tokenization
from bitdraft.checkpoints.store import Store
from bitdraft.config import native_environment
from bitdraft.contracts import Record, integer, record, sequence, string
from bitdraft.data import Artifact, Ledger, Prompt, optional_topic, prior_use
from bitdraft.device import device_lease
from bitdraft.identity import freeze_source, source_identity
from bitdraft.processes import ProcessIdentity
from bitdraft.records import artifact, canonical, identity, read, reference

FIELDS = {
    "schema",
    "source",
    "binary",
    "libraries",
    "target",
    "ids",
    "feature_dtype",
    "context",
    "chunk",
    "capture_limit_bytes",
}


@dataclass(frozen=True)
class Stream:
    row: Record
    metadata: Artifact
    tokens: tuple[int, ...]
    spans: Spans
    prompt_tokens: int
    policy: str
    source: Record | None
    target: str
    origin: Record | None = None


def located(
    corpora: tuple[Artifact, ...], selected: tuple[str, ...], banks: tuple[Artifact, ...] = ()
) -> tuple[dict[str, Stream], set[str]]:
    wanted = set(selected)
    if (
        not wanted
        or len(wanted) != len(selected)
        or any(name in {".", ".."} or Path(name).name != name for name in selected)
    ):
        raise ValueError("unique nonempty replay file identities required")
    protected = {"heldout24"}
    verified: set[Artifact] = set()
    rows: dict[str, tuple[Record, Artifact, str, bool]] = {}
    for refs, is_bank in ((corpora, False), (banks, True)):
        for ref in refs:
            ref.verify()
            manifest = read(ref.path, 1024 * 1024 * 1024 if is_bank else 64 * 1024 * 1024)
            if manifest.get("schema") != ("token-stream-bank-v1" if is_bank else 1):
                raise ValueError("unsupported replay input schema")
            if is_bank and sequence(manifest.get("skipped", [])):
                raise ValueError("replay refuses a shard with skipped records")
            if is_bank and "protection" in manifest:
                binding = artifact(manifest["protection"], ref.path.parent)
                if binding not in verified:
                    protected.update(protected_names(binding))
                    verified.add(binding)
            protected.update(string(v).strip() for v in sequence(manifest["protected"]))
            target = string(manifest["target_sha256"])
            for value in sequence(manifest["records"]):
                row = record(value)
                name = string(row["id"])
                if row["role"] != "train":
                    protected.update(bank_names(row))
                    if is_bank and row.get("source_row") is not None:
                        source = record(row["source_row"])
                        if "token_sha256" in source:
                            protected.add(string(source["token_sha256"]).strip())
                    if is_bank and "stream" in row:
                        saved = record(row["stream"])
                        tokens = sequence(saved["tokens"])
                        count = integer(saved["prompt_tokens"])
                        if not 1 <= count <= len(tokens):
                            raise ValueError("invalid non-TRAIN prompt length")
                        protected.add(identity({"tokens": tokens[:count]}))
                if name not in wanted:
                    continue
                if name in rows:
                    raise ValueError("replay selection is ambiguous across inputs")
                rows[name] = row, ref, target, is_bank
    if set(rows) != wanted:
        raise ValueError("replay selection missing from the authenticated inputs")
    found: dict[str, Stream] = {}
    prompts: list[Prompt] = []
    for name, (row, ref, target, is_bank) in rows.items():
        names = bank_names(row)
        if row["role"] != "train" or row["ancestry"] != "verified" or names & protected:
            raise ValueError("token replay admits unprotected verified TRAIN records only")
        item = banked_stream(row, ref) if is_bank else stream(row, ref.path.parent, target)
        if item.target != target:
            raise ValueError("replay target disagrees with its manifest")
        if identity({"tokens": list(item.tokens[: item.prompt_tokens])}) in protected:
            raise ValueError("protected tokenized TRAIN prompt")
        prompts.append(
            Prompt(
                name,
                string(row["source"]),
                string(row["group"]),
                optional_topic(row["topic"]),
                tuple(string(value) for value in sequence(row["aliases"])),
                "train",
                string(row["ancestry"]),
                prior_use(row.get("prior_use", "unknown")),
            )
        )
        found[name] = item
    Ledger(tuple(prompts), frozenset(protected)).admit_training(len(selected))
    return found, protected


def banked_stream(row: Record, bank: Artifact) -> Stream:
    value = record(row["stream"])
    tokens = tuple(integer(v) for v in sequence(value["tokens"]))
    prompt = integer(value["prompt_tokens"])
    source = record(row["source_row"]) if row.get("source_row") is not None else None
    spans = ((prompt - 1, len(tokens) - 1),)
    if (
        value.get("schema") != "token-stream-v1"
        or value.get("id") != row["id"]
        or identity({"tokens": list(tokens)}) != value.get("tokens_sha256")
        or not 1 <= prompt <= len(tokens)
        or value["supervised_spans"] != [list(span) for span in spans]
        or any(token < 0 for token in tokens)
        or (source is not None and integer(source["input_tokens"]) != prompt)
        or (source is not None and source.get("template_sha256") != value["template_sha256"])
        or (source is not None and (source.get("thinking") is True) != value["thinking"])
    ):
        raise ValueError("token stream record identity mismatch")
    origin = record(value["origin"])
    if origin.get("route") not in {"bank-writing-v1", "batched-writing-v1"}:
        raise ValueError("token stream origin identity mismatch")
    stop = origin.get("stop_type")
    cap = integer(origin.get("output_cap", len(tokens) - prompt))
    if (
        stop not in {"eos", "limit"}
        or origin.get("truncated", False) is not False
        or len(tokens) - prompt > cap
        or (stop == "limit" and len(tokens) - prompt != cap)
    ):
        raise ValueError("invalid recorded answer termination")
    verify_tokenization(tokens, source)
    return Stream(
        {
            key: item
            for key, item in row.items()
            if key not in {"stream", "source_row", "window_policy"}
        }
        | {"metadata": reference(bank), "files": []},
        bank,
        tokens,
        spans,
        prompt,
        string(row.get("window_policy", "full15")),
        source,
        string(value["target_sha256"]),
        origin,
    )


def stream(row: Record, root: Path, target: str) -> Stream:
    metadata_ref = artifact(row["metadata"], root)
    metadata_ref.verify()
    metadata = read(metadata_ref.path)
    tokens, spans = replay_spans(metadata)
    source: Record | None = None
    for value in sequence(row["files"]):
        ref = artifact(value, root)
        if ref.path.name == "source.json":
            if source is not None:
                raise ValueError("ambiguous replay source record")
            ref.verify()
            source = read(ref.path)
    if source is not None:
        if "supervised_spans" in source:
            if source["supervised_spans"] != metadata.get("supervised_spans") or integer(
                source["input_tokens"]
            ) != len(tokens):
                raise ValueError("session spans differ from source")
        elif "input_tokens" in source and integer(source["input_tokens"]) != spans[0][0] + 1:
            raise ValueError("prompt length differs from source")
    verify_tokenization(tokens, source)
    return Stream(
        row,
        metadata_ref,
        tokens,
        spans,
        spans[0][0] + 1,
        string(metadata.get("window_policy", "full15")),
        source,
        string(metadata.get("target_sha256", target)),
    )


def request(item: Stream, destination: Path, dtype: str, chunk: int, soft: int = 0) -> Record:
    return {
        "tokens": list(item.tokens),
        "output_cap": 0,
        "output": str(destination),
        "feature_dtype": dtype,
        "spans": [list(span) for span in item.spans],
        "replay": {"chunk": chunk, **({"soft": soft} if soft else {})},
    }


def checked_metadata(
    item: Stream,
    metadata: Record,
    dtype: str,
    chunk: int,
    target: str,
    raw: Record,
    soft: int = 0,
) -> Record:
    positions = tuple(position for first, last in item.spans for position in range(first, last + 1))
    if (
        tuple(integer(v) for v in sequence(metadata["input_tokens"])) != item.tokens
        or tuple(integer(v) for v in sequence(metadata["logit_positions"])) != positions
        or integer(metadata["prompt_tokens"]) != item.prompt_tokens
        or metadata.get("feature_dtype") != dtype
        or metadata.get("supervised_spans") != [list(span) for span in item.spans]
        or record(metadata.get("replay", {})).get("chunk") != chunk
        or len(sequence(metadata["greedy_ids"])) != len(positions)
        or ("soft_targets" in metadata) != bool(soft)
        or (
            bool(soft)
            and (
                record(metadata["soft_targets"]).get("k") != soft
                or record(metadata["soft_targets"]).get("positions") != len(positions)
            )
        )
    ):
        raise ValueError("replayed tokens, positions or storage differ from the request")
    provenance: Record = {
        "source_metadata": reference(item.metadata),
        "tokens_sha256": identity({"tokens": list(item.tokens)}),
    }
    if item.origin is not None:
        eog = {integer(value) for value in sequence(metadata["eog_ids"])}
        answer = item.tokens[item.prompt_tokens :]
        if not eog or min(eog) < 0 or not eog.isdisjoint(answer):
            raise ValueError("replayed writer answer has missing or interior EOG")
        greedy = [integer(v) for v in sequence(metadata["greedy_ids"])]
        provenance.update(
            writer=item.origin,
            differing_tokens=sum(x != y for x, y in zip(answer, greedy[:-1], strict=True)),
            eos_agreement=greedy[-1] in eog if item.origin["stop_type"] == "eos" else None,
        )
    return metadata | {
        "window_policy": item.policy,
        "raw_capture": raw,
        "target_sha256": target,
        "token_replay": provenance,
    }


def replay(specification: Path, output: Path) -> Record:
    from bitdraft.numerical.captures import CaptureSpec, validate_capture

    raw = read(specification)
    if (
        set(raw) - {"corpora", "streams", "soft_targets"} != FIELDS
        or not {"corpora", "streams"} & set(raw)
        or raw["schema"] != "token-replay-v1"
    ):
        raise ValueError("unsupported token replay specification")
    root = specification.resolve().parent
    refs = {key: artifact(raw[key], root) for key in ("source", "binary", "target")}
    libraries = tuple(artifact(value, root) for value in sequence(raw["libraries"]))
    for ref in (*refs.values(), *libraries):
        ref.verify()
    names = {ref.path.name.split(".so")[0]: ref for ref in libraries}
    if not {"libggml-cpu", "libggml-cuda"} <= set(names):
        raise ValueError("explicit CPU/CUDA backend identities required")
    selected = tuple(string(value) for value in sequence(raw["ids"]))
    dtype, context = string(raw["feature_dtype"]), integer(raw["context"])
    chunk, limit = integer(raw["chunk"]), integer(raw["capture_limit_bytes"])
    soft = integer(raw.get("soft_targets", 0))
    if not 0 <= soft <= 64:
        raise ValueError("soft targets take 0 to 64 entries")
    if dtype not in {"float16", "float32"} or not 1024 <= context <= 32768 or not 1 <= chunk <= 512:
        raise ValueError("invalid replay storage, context or chunk")
    streams, protected = located(
        tuple(artifact(v, root) for v in sequence(raw.get("corpora", []))),
        selected,
        tuple(artifact(v, root) for v in sequence(raw.get("streams", []))),
    )
    if any(item.target != refs["target"].sha256 for item in streams.values()):
        raise ValueError("replay target differs from the records' capture target")
    forecast = sum(
        len(streams[key].tokens) * 2560 * 8 * (2 if dtype == "float16" else 4) for key in selected
    )
    if forecast > limit:
        raise ValueError("replay payload exceeds the declared bound")
    if any(len(item.tokens) > context for item in streams.values()):
        raise ValueError("replay exceeds context; truncation is prohibited")
    store = Store(output)
    prior: list[Record] = []
    if (store.root / "specification.json").exists():
        if identity(read(store.root / "specification.json")) != identity(raw):
            raise ValueError("cannot resume replay with a changed specification")
        if (store.root / "progress.json").exists():
            prior = [
                record(v)
                for v in sequence(read(store.root / "progress.json", 64 * 1024 * 1024)["records"])
            ]
        if tuple(string(row["id"]) for row in prior) != selected[: len(prior)]:
            raise ValueError("replay progress differs from the selection")
        for row in prior:
            item = streams[string(row["id"])]
            if any(row.get(k) != v for k, v in item.row.items() if k not in {"metadata", "files"}):
                raise ValueError("replay progress differs from the selected record")
            for value in (row["metadata"], *sequence(row["files"])):
                artifact(value, store.root).verify()
            metadata = read(artifact(row["metadata"], store.root).path)
            if metadata != checked_metadata(
                item, metadata, dtype, chunk, item.target, record(metadata["raw_capture"]), soft
            ):
                raise ValueError("replay progress metadata differs from the selected record")
    else:
        store.atomic(store.root / "specification.json", canonical(raw))
    complete = {string(row["id"]) for row in prior}
    progress = CaptureProgress(store, prior)
    code_root = Path(__file__).resolve().parents[1]
    code = source_identity(code_root)
    freeze_source(code_root, store.root / "sources", code, 0)
    attempt_number = 0
    while (store.root / ("attempt-" + str(attempt_number))).exists():
        attempt_number += 1
    attempt = Store(store.root / ("attempt-" + str(attempt_number)))
    argv = [
        str(refs["binary"].path),
        str(refs["target"].path),
        str(names["libggml-cpu"].path),
        str(names["libggml-cuda"].path),
        str(context),
        "replay",
    ]
    attempt.atomic(attempt.root / "command.json", canonical({"argv": argv, "code_sha256": code}))
    try:
        with device_lease("cuda"), (attempt.root / "replay.log").open("wb") as log:
            process = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                env=native_environment(refs["binary"].path.parent),
                start_new_session=True,
            )
            try:
                if process.stdin is None or process.stdout is None:
                    raise ValueError("replay process pipes unavailable")
                replies = Replies(process.stdout)
                if replies.receive(180).get("ready") is not True:
                    raise ValueError("replay target did not initialize")
                owner = ProcessIdentity.read(process.pid)
                attempt.atomic(attempt.root / "owner.json", canonical(cast(Record, asdict(owner))))
                pending = [key for key in selected if key not in complete]
                stdin = process.stdin

                def send(key: str) -> None:
                    stdin.write(
                        canonical(request(streams[key], attempt.root / key, dtype, chunk, soft))
                        + b"\n"
                    )
                    stdin.flush()

                if pending:
                    send(pending[0])
                for position, key in enumerate(pending):
                    item = streams[key]
                    destination = attempt.root / key
                    response = replies.receive(1800)
                    if response.get("status") != "complete" or response.get("output") != str(
                        destination
                    ):
                        raise ValueError("native replay response disagrees with requested output")
                    if position + 1 < len(pending):
                        send(pending[position + 1])
                    cell = Store(destination)
                    derived = checked_metadata(
                        item,
                        read(cell.root / "capture.json"),
                        dtype,
                        chunk,
                        refs["target"].sha256,
                        file_reference(cell.root / "capture.json"),
                        soft,
                    )
                    if item.source is not None:
                        cell.atomic(cell.root / "source.json", canonical(item.source))
                    cell.atomic(
                        cell.root / "token-stream.json",
                        canonical(
                            token_stream(
                                key,
                                item.tokens,
                                item.spans,
                                item.prompt_tokens,
                                refs["target"].sha256,
                                item.source,
                                {
                                    "route": "token-replay-v1",
                                    "chunk": chunk,
                                    "source_metadata": reference(item.metadata),
                                },
                            )
                        ),
                    )
                    cell.atomic(cell.root / "training-metadata.json", canonical(derived))
                    files = [
                        file_reference(path)
                        for path in sorted(cell.root.iterdir())
                        if path.is_file() and path.name != "training-metadata.json"
                    ]
                    checked = validate_capture(
                        CaptureSpec(
                            key,
                            artifact(
                                file_reference(cell.root / "training-metadata.json"), cell.root
                            ),
                            tuple(artifact(value, cell.root) for value in files),
                        ),
                        8 * 1024**3,
                    )
                    cell.atomic(
                        cell.root / "validation.json", canonical({**checked, "code_sha256": code})
                    )
                    files.append(file_reference(cell.root / "validation.json"))
                    row = {
                        key: value
                        for key, value in item.row.items()
                        if key not in {"metadata", "files"}
                    }
                    progress.append(
                        row
                        | {
                            "metadata": file_reference(cell.root / "training-metadata.json"),
                            "files": files,
                        }
                    )
                    complete.add(key)
                process.stdin.close()
                if process.wait(timeout=30) != 0:
                    raise ValueError("native replay did not exit cleanly")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=15)
        progress.close()
        manifest: Record = {
            "schema": 1,
            "target_sha256": refs["target"].sha256,
            "protected": sorted(protected),
            "expected_train": len(progress.records),
            "records": progress.records,
        }
        store.atomic(store.root / "corpus.json", canonical(manifest))
        result: Record = {
            "status": "complete",
            "route": "token-replay-v1",
            "records": len(progress.records),
            "chunk": chunk,
            "dtype": dtype,
            "maximum_feature_bytes": forecast,
            "retokenised": False,
            "corpus": file_reference(store.root / "corpus.json"),
            "code_sha256": code,
        }
        store.atomic(store.root / "result.json", canonical(result))
        return result
    except BaseException as error:
        attempt.atomic(
            attempt.root / "failure.json",
            canonical({"error": str(error), "completed": len(progress.records)}),
        )
        raise
