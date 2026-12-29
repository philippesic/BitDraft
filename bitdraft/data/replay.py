import os
import selectors
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import IO, cast

import bitdraft.data.isolation as isolation
from bitdraft.clock import now
from bitdraft.config import native_environment
from bitdraft.data.protection import (
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    is_family_alias,
    protected_names,
    source_names,
)
from bitdraft.data.screen import ScreenGuard, capture_source, check_train_protection
from bitdraft.data.streams import (
    Spans,
    check_shard_provenance,
    replay_spans,
    shard_binding,
    token_stream,
    verified_shard,
    verify_tokenization,
)
from bitdraft.data.tokenizer import Tokenizer
from bitdraft.data.writer import load_bank, stream_aliases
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
from bitdraft.supervision import capture_supervision, prompt_identity, record_names

CAPTURE_FIELDS = {
    "schema",
    "binary",
    "target",
    "tokenizer",
    "bank",
    "ids",
    "feature_dtype",
    "context",
    "capture_limit_bytes",
    "exclusions",
    "window_policy",
}
CAPTURE_OPTIONAL = {"source", "libraries", "role", "heldout_exclusions", "token_streams"}
REPLAY_FIELDS = {
    "schema",
    "binary",
    "target",
    "ids",
    "feature_dtype",
    "context",
    "chunk",
    "capture_limit_bytes",
}
REPLAY_OPTIONAL = {"source", "libraries", "corpora", "streams", "soft_targets", "strict_greedy"}


class CaptureProgress:
    def __init__(self, root: Path, prior: list[Record]) -> None:
        self.root = root
        self.records: list[Record] = []
        self._encoded = BytesIO()
        self._encoded.write(b'{"records":[')
        for row in prior:
            self._encode(row)

    def _encode(self, row: Record) -> None:
        encoded = canonical_json(row)[:-1]
        if self.records:
            self._encoded.write(b",")
        self._encoded.write(encoded)
        self.records.append(row)

    def append(self, row: Record) -> None:
        self._encode(row)
        end = self._encoded.tell()
        self._encoded.write(b"]}")
        atomic_write_bytes(self.root / "progress.json", self._encoded.getvalue())
        self._encoded.seek(end)

    def close(self) -> None:
        self._encoded.close()


class Replies:
    def __init__(self, stream: IO[bytes]) -> None:
        self.stream = stream
        self.buffer = b""

    def receive(self, timeout: float) -> Record:
        deadline = now() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.stream, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                remaining = deadline - now()
                if remaining <= 0 or not bool(cast(object, selector.select(remaining))):
                    raise ValueError("native capture timed out; preserve partial attempt")
                block = os.read(self.stream.fileno(), 65536)
                if not block:
                    raise ValueError("native capture exited; inspect attempt log")
                self.buffer += block
                if len(self.buffer) > 2 * 1024 * 1024:
                    raise ValueError("capture reply exceeds bounded protocol")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return record(parse_json(line.decode("utf-8")))


@dataclass(frozen=True)
class Stream:
    row: Record
    metadata: Path
    tokens: tuple[int, ...]
    spans: Spans
    prompt_tokens: int
    policy: str
    source: Record | None
    target: str
    origin: Record | None = None


def _build_argv(
    binary: Path, target: Path, context: int, raw: Record, root: Path, replay: bool
) -> list[str]:
    argv = [str(binary), str(target)]
    if "libraries" in raw:
        libs = [resolve_ref(v, root, verify=True) for v in sequence(raw["libraries"])]
        by_name = {path.name.split(".so")[0]: path for path in libs}
        if not {"libggml-cpu", "libggml-cuda"} <= set(by_name):
            raise ValueError("explicit CPU/CUDA backend identities required")
        argv.extend([str(by_name["libggml-cpu"]), str(by_name["libggml-cuda"])])
    argv.append(str(context))
    if replay:
        argv.append("replay")
    return argv


@contextmanager
def _capture_process(
    argv: list[str], libraries: Path, log_path: Path
) -> Iterator[tuple[IO[bytes], Replies]]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=native_environment(libraries, device="cuda", consistent=32),
            start_new_session=True,
        )
        try:
            if process.stdin is None or process.stdout is None:
                raise ValueError("capture process pipes unavailable")
            replies = Replies(process.stdout)
            if replies.receive(180).get("ready") is not True:
                raise ValueError("capture target did not initialize")
            yield process.stdin, replies
            process.stdin.close()
            if process.wait(timeout=30) != 0:
                raise ValueError("native capture did not exit cleanly")
        finally:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()


def _publish_cell(record_id: str, root: Path, cell: Path, metadata: Record) -> Record:
    from bitdraft.train.dataset import load_capture

    meta_path = atomic_write_bytes(cell / "training-metadata.json", canonical_json(metadata))
    meta_ref = file_ref(meta_path, root)
    files = [
        file_ref(path, root)
        for path in sorted(cell.iterdir())
        if path.is_file() and path != meta_path
    ]
    checked = load_capture(
        {"id": record_id, "metadata": meta_ref, "files": files}, root, verify=True
    )
    validation = {
        "status": "passed",
        "supervision_windows": len(checked.windows),
        "materialized_bytes": checked.bytes,
    }
    path = atomic_write_bytes(cell / "validation.json", canonical_json(validation))
    files.append(file_ref(path, root))
    return {"metadata": meta_ref, "files": files}


def _next_attempt(root: Path) -> Path:
    attempt_number = 0
    while (root / f"attempt-{attempt_number}").exists():
        attempt_number += 1
    attempt = root / f"attempt-{attempt_number}"
    attempt.mkdir(parents=True, exist_ok=False)
    return attempt


def _banked_stream(row: Record, bank: Path) -> Stream:
    value = record(row["stream"])
    tokens = tuple(integer(v) for v in sequence(value["tokens"]))
    prompt = integer(value["prompt_tokens"])
    source = record(row["source_row"]) if row.get("source_row") is not None else None
    spans: Spans = ((prompt - 1, len(tokens) - 1),)
    if (
        value.get("schema") != "token-stream-v1"
        or value.get("id") != row["id"]
        or canonical_identity({"tokens": list(tokens)}) != value.get("tokens_sha256")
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
        {k: v for k, v in row.items() if k not in {"stream", "source_row", "window_policy"}}
        | {"metadata": file_ref(bank), "files": []},
        bank,
        tokens,
        spans,
        prompt,
        string(row.get("window_policy", "full15")),
        source,
        string(value["target_sha256"]),
        origin,
    )


def _corpus_stream(row: Record, root: Path, target: str) -> Stream:
    metadata_path = resolve_ref(row["metadata"], root, verify=True)
    metadata = read_json(metadata_path)
    tokens, spans = replay_spans(metadata)
    source = capture_source(row, root, verify_all=True)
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
        metadata_path,
        tokens,
        spans,
        spans[0][0] + 1,
        string(metadata.get("window_policy", "full15")),
        source,
        string(metadata.get("target_sha256", target)),
    )


def locate_streams(
    corpora: tuple[Path, ...], selected: tuple[str, ...], banks: tuple[Path, ...] = ()
) -> tuple[dict[str, Stream], set[str]]:
    wanted = set(selected)
    if (
        not wanted
        or len(wanted) != len(selected)
        or any(name in {".", ".."} or Path(name).name != name for name in selected)
    ):
        raise ValueError("unique nonempty replay file identities required")
    protected: set[str] = {"heldout24"}
    verified: set[Path] = set()
    rows: dict[str, tuple[Record, Path, str, bool]] = {}
    for paths, is_bank in ((corpora, False), (banks, True)):
        for path in paths:
            manifest = read_json(path)
            if manifest.get("schema") != ("token-stream-bank-v1" if is_bank else 1):
                raise ValueError("unsupported replay input schema")
            if is_bank and sequence(manifest.get("skipped", [])):
                raise ValueError("replay refuses a shard with skipped records")
            if is_bank and "protection" in manifest:
                binding = resolve_ref(manifest["protection"], path.parent, verify=True)
                if binding not in verified:
                    protected.update(protected_names(binding))
                    verified.add(binding)
            protected.update(string(v).strip() for v in sequence(manifest["protected"]))
            target = string(manifest["target_sha256"])
            entries = [record(v) for v in sequence(manifest["records"])]
            if is_bank:
                if any("screen" in row for row in entries):
                    spec = read_json(path.parent.parent / "specification.json")
                    ids = [string(row["id"]) for row in entries]
                    verified_shard(path, shard_binding(spec, ids))
                check_shard_provenance(manifest, entries)
            for row in entries:
                name = string(row["id"])
                if row["role"] != "train":
                    protected.update(record_names(row))
                    if not is_bank and "metadata" in row:
                        meta = resolve_ref(row["metadata"], path.parent, verify=True)
                        protected.add(prompt_identity(read_json(meta)))
                    if is_bank and row.get("source_row") is not None:
                        src = record(row["source_row"])
                        if "token_sha256" in src:
                            protected.add(string(src["token_sha256"]).strip())
                    if is_bank and "stream" in row:
                        saved = record(row["stream"])
                        tokens = sequence(saved["tokens"])
                        count = integer(saved["prompt_tokens"])
                        if not 1 <= count <= len(tokens):
                            raise ValueError("invalid non-TRAIN prompt length")
                        protected.add(canonical_identity({"tokens": tokens[:count]}))
                if name not in wanted:
                    continue
                if name in rows:
                    raise ValueError("replay selection is ambiguous across inputs")
                rows[name] = row, path, target, is_bank
    if set(rows) != wanted:
        raise ValueError("replay selection missing from the authenticated inputs")
    guard = ScreenGuard(protected)
    found: dict[str, Stream] = {}
    prompts: set[str] = set()
    identities: dict[str, tuple[str, bool]] = {}
    for name, (row, path, target, is_bank) in rows.items():
        names = record_names(row)
        if (
            row["role"] != "train"
            or row["ancestry"] != "verified"
            or names & protected
            or has_heldout_identity(names)
            or has_heldout_record_identity(row)
        ):
            raise ValueError("token replay admits unprotected verified TRAIN records only")
        item = _banked_stream(row, path) if is_bank else _corpus_stream(row, path.parent, target)
        if item.target != target:
            raise ValueError("replay target disagrees with its manifest")
        prompt = canonical_identity({"tokens": list(item.tokens[: item.prompt_tokens])})
        evidence = (item.source or {}) if is_bank else read_json(item.metadata)
        guard.check(
            row,
            prompt,
            target,
            evidence,
            source=item.source,
            stream_tokens=item.tokens if is_bank else None,
            metadata_root=None if is_bank else item.metadata.parent,
        )
        if prompt in protected:
            raise ValueError("protected tokenized TRAIN prompt")
        if prompt in prompts or name.strip() in identities:
            raise ValueError("duplicate replay prompt or identity: " + name)
        prompts.add(prompt)
        source_name = string(row["source"])
        aliases = [string(v).strip() for v in sequence(row.get("aliases", []))]
        identities[name.strip()] = (name, False)
        for alias in aliases:
            family = is_family_alias(source_name, alias, aliases)
            previous, shared = identities.setdefault(alias, (name, family))
            if previous != name and not (family and shared):
                raise ValueError(f"duplicate training identity or alias: {previous} and {name}")
        found[name] = item
    return found, protected


def checked_metadata(
    item: Stream,
    metadata: Record,
    dtype: str,
    chunk: int,
    target: str,
    raw_capture_ref: Record,
    soft: int = 0,
    directory: Path | None = None,
    strict_greedy: bool = False,
) -> Record:
    positions = tuple(pos for first, last in item.spans for pos in range(first, last + 1))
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
        "source_metadata": file_ref(item.metadata, directory),
        "tokens_sha256": canonical_identity({"tokens": list(item.tokens)}),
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
        if (
            strict_greedy
            and number(item.origin["temperature"]) == 0
            and (provenance["differing_tokens"] or provenance["eos_agreement"] is False)
        ):
            raise ValueError(f"greedy token or EOS disagreement for {item.row['id']}")
    return metadata | {
        **(
            {"screen_sha256": canonical_identity(item.row["screen"])}
            if "screen" in item.row
            else {}
        ),
        "window_policy": item.policy,
        "raw_capture": raw_capture_ref,
        "target_sha256": target,
        "token_replay": provenance,
    }


def capture(specification: Path, output: Path) -> Record:
    raw = read_json(specification)
    if (
        not CAPTURE_FIELDS <= set(raw) <= CAPTURE_FIELDS | CAPTURE_OPTIONAL
        or raw["schema"] != "native-hard-capture-v1"
    ):
        raise ValueError("unsupported native capture specification")
    root = specification.resolve().parent
    binary = resolve_ref(raw["binary"], root, verify=True)
    target = resolve_ref(raw["target"], root, verify=True)
    helper = resolve_ref(raw["tokenizer"], root, verify=True)
    bank_path = resolve_ref(raw["bank"], root, verify=True)
    exclusions = resolve_ref(raw["exclusions"], root, verify=True)
    target_sha = sha256_file(target)
    emit_streams = boolean(raw["token_streams"]) if "token_streams" in raw else False
    selected_role = string(raw.get("role", "train"))
    if selected_role not in {"train", "dev"}:
        raise ValueError("capture role must explicitly remain train or dev")
    if target_sha == isolation.TARGET:
        if selected_role == "train":
            raise ValueError("1.3 TRAIN requires screened writer replay")
        isolation.Clearance().require("dev", sha256_file(bank_path))
    heldout: set[str] = {"heldout24"}
    if "heldout_exclusions" in raw:
        excluded = resolve_ref(raw["heldout_exclusions"], root, verify=True)
        heldout.update(string(v).strip() for v in sequence(read_json(excluded)["identities"]))
    selected_ids = tuple(string(value) for value in sequence(raw["ids"]))
    if (
        not selected_ids
        or len(set(selected_ids)) != len(selected_ids)
        or any(not key.replace("-", "").replace("_", "").isalnum() for key in selected_ids)
    ):
        raise ValueError("unique nonempty capture selection required")
    rows, protected = load_bank(bank_path, selected_role, 0, exclusions=exclusions)
    if selected_role == "train":
        check_train_protection(protected)
    bank = {string(row["id"]): row for row in rows}
    if not set(selected_ids) <= set(bank):
        raise ValueError("capture selection missing from authenticated bank")
    dtype, policy = string(raw["feature_dtype"]), string(raw["window_policy"])
    context, limit = integer(raw["context"]), integer(raw["capture_limit_bytes"])
    if (
        dtype not in {"float16", "float32"}
        or policy not in {"full15", "up-to-15"}
        or not 1024 <= context <= 32768
        or limit < 1
    ):
        raise ValueError("invalid capture storage/context/objective bounds")
    protected.update(heldout)
    protected.update(string(v).strip() for v in sequence(read_json(exclusions)["identities"]))
    for key in selected_ids:
        row = bank[key]
        if "screen" in row:
            raise ValueError("screened rows require authenticated writer replay")
        aliases = source_names(row) | {string(row["token_sha256"]).strip()}
        if (
            row["role"] != selected_role
            or aliases & heldout
            or has_heldout_identity(aliases)
            or has_heldout_record_identity(row)
            or (selected_role == "train" and aliases & protected)
        ):
            raise ValueError("capture selection includes protected or non-training source")
    forecast = sum(
        (integer(bank[key]["input_tokens"]) + integer(bank[key]["output_cap"]))
        * 2560
        * 8
        * (2 if dtype == "float16" else 4)
        for key in selected_ids
    )
    if forecast > limit:
        raise ValueError("capture maximum payload exceeds declared budget")
    output.mkdir(parents=True, exist_ok=True)
    prior: list[Record] = []
    if (output / "specification.json").exists():
        if canonical_identity(read_json(output / "specification.json")) != canonical_identity(raw):
            raise ValueError("cannot resume capture with a changed specification")
        if (output / "progress.json").exists():
            prior = [record(v) for v in sequence(read_json(output / "progress.json")["records"])]
            if tuple(string(row["id"]) for row in prior) != selected_ids[: len(prior)]:
                raise ValueError("capture progress differs from the selection")
            for row in prior:
                metadata = read_json(resolve_ref(row["metadata"], output, verify=True))
                if metadata.get("target_sha256") != target_sha or row["role"] != selected_role:
                    raise ValueError("capture progress differs from the selected teacher or role")
                original = bank[string(row["id"])]
                files = [resolve_ref(v, output, verify=True) for v in sequence(row["files"])]
                if (
                    [read_json(p) for p in files if p.name == "source.json"] != [original]
                    or any(row[field] != original[field] for field in ("group", "source"))
                    or row["aliases"] not in (original.get("aliases", []), stream_aliases(original))
                    or prompt_identity(metadata) != original["token_sha256"]
                ):
                    raise ValueError("capture progress differs from the selected bank row")
                row["aliases"] = stream_aliases(original)
    else:
        atomic_write_bytes(output / "specification.json", canonical_json(raw))
    complete = {string(row["id"]) for row in prior}
    progress = CaptureProgress(output, prior)
    attempt = _next_attempt(output)
    argv = _build_argv(binary, target, context, raw, root, replay=False)
    write_json(attempt / "command.json", {"argv": argv})
    try:
        with (
            Tokenizer(helper, target, attempt / "tokenizer.log") as tokenizer,
            _capture_process(argv, binary.parent, attempt / "capture.log") as (stdin, replies),
        ):
            for key in selected_ids:
                if key in complete:
                    continue
                row = bank[key]
                rendered = tokenizer.render(
                    [record(v) for v in sequence(row["messages"])],
                    [record(v) for v in sequence(row["tools"])],
                    thinking=row.get("thinking", False) is True,
                )
                rendered_names = source_names(row, rendered)
                if (
                    rendered_names & heldout
                    or has_heldout_identity(rendered_names)
                    or has_heldout_record_identity(row)
                    or (selected_role == "train" and rendered_names & protected)
                ):
                    raise ValueError("rendered source matches a protected identity")
                tokens = tokenizer.tokenize(rendered)
                spans = row.get("supervised_spans")
                if spans is not None:
                    tokens = tokens[: integer(row["input_tokens"])]
                if (
                    len(tokens) != integer(row["input_tokens"])
                    or canonical_identity({"tokens": list(tokens)}) != row["token_sha256"]
                ):
                    raise ValueError("capture tokenizer/template differs from frozen bank")
                if len(tokens) + integer(row["output_cap"]) > context:
                    raise ValueError("capture exceeds context; truncation is prohibited")
                destination = attempt / key
                req: Record = {
                    "tokens": list(tokens),
                    "output_cap": row["output_cap"],
                    "output": str(destination),
                    "feature_dtype": dtype,
                }
                if spans is not None:
                    req["spans"] = spans
                stdin.write(canonical_json(req))
                stdin.flush()
                response = replies.receive(1800)
                if response.get("status") != "complete" or response.get("output") != str(
                    destination
                ):
                    raise ValueError("native capture response disagrees with requested output")
                metadata = read_json(destination / "capture.json")
                if (
                    tuple(integer(v) for v in sequence(metadata["input_tokens"])[: len(tokens)])
                    != tokens
                    or metadata.get("feature_dtype") != dtype
                    or metadata.get("supervised_spans") != spans
                ):
                    raise ValueError("capture prefix or storage precision mismatch")
                atomic_write_bytes(destination / "source.json", canonical_json(row))
                if emit_streams:
                    stream_tokens, stream_spans = replay_spans(metadata)
                    atomic_write_bytes(
                        destination / "token-stream.json",
                        canonical_json(
                            token_stream(
                                key,
                                stream_tokens,
                                stream_spans,
                                stream_spans[0][0] + 1,
                                target_sha,
                                row | {"template_sha256": tokenizer.template_sha256},
                                {"route": "native-hard-capture-v1"},
                            )
                        ),
                    )
                derived = metadata | {
                    "window_policy": policy,
                    "raw_capture": file_ref(destination / "capture.json", destination),
                    "target_sha256": target_sha,
                }
                cell = _publish_cell(key, output, destination, derived)
                progress.append(
                    {
                        "id": key,
                        "source": row["source"],
                        "group": row["group"],
                        "topic": row["category"],
                        "aliases": stream_aliases(row),
                        "role": selected_role,
                        "ancestry": "verified",
                        "prior_use": "historical-training"
                        if row.get("prior_use") == "historical_train"
                        else "unknown",
                        **cell,
                    }
                )
                complete.add(key)
        progress.close()
        manifest: Record = {
            "schema": 1,
            "target_sha256": target_sha,
            "protected": sorted(protected),
            "expected_train": len(progress.records) if selected_role == "train" else 0,
            "records": progress.records,
        }
        atomic_write_bytes(output / "corpus.json", canonical_json(manifest))
        result: Record = {
            "status": "complete",
            "captures": len(progress.records),
            "role": selected_role,
            "dtype": dtype,
            "window_policy": policy,
            "maximum_feature_bytes": forecast,
            "corpus": file_ref(output / "corpus.json"),
        }
        write_json(
            output / "result.json", result | {"corpus": rebase_ref(result["corpus"], output)}
        )
        return result
    except BaseException as error:
        write_json(
            attempt / "failure.json",
            {"error": str(error), "completed": len(progress.records)},
        )
        progress.close()
        raise


def _writer_agreement(records: list[Record], root: Path) -> Record | None:
    greedy_records = greedy_transitions = greedy_differing = 0
    greedy_eos_stops = greedy_eos_agreements = 0
    sampled_records = sampled_transitions = sampled_differing = 0
    sampled_eos_stops = sampled_eos_agreements = 0
    windows_full15 = windows_min3 = 0
    unclassified_records = 0
    for row in records:
        meta = read_json(resolve_ref(row["metadata"], root, verify=False))
        replay = record(meta.get("token_replay", {}))
        if "writer" not in replay:
            continue
        writer = record(replay["writer"])
        transitions = len(sequence(meta["input_tokens"])) - integer(meta["prompt_tokens"])
        differing = integer(replay["differing_tokens"])
        eos = replay.get("eos_agreement")
        name = string(row["id"])
        windows = capture_supervision(name, meta, min_labels=3)
        windows_full15 += sum(len(window.labels) == 15 for window in windows)
        windows_min3 += len(windows)
        if "temperature" not in writer:
            unclassified_records += 1
        elif number(writer["temperature"]) == 0.0:
            greedy_records += 1
            greedy_transitions += transitions
            greedy_differing += differing
            if eos is not None:
                greedy_eos_stops += 1
                greedy_eos_agreements += int(eos is True)
        else:
            sampled_records += 1
            sampled_transitions += transitions
            sampled_differing += differing
            if eos is not None:
                sampled_eos_stops += 1
                sampled_eos_agreements += int(eos is True)
    if not (greedy_records or sampled_records or unclassified_records):
        return None
    return {
        "unclassified_records": unclassified_records,
        "greedy_records": greedy_records,
        "greedy_transitions": greedy_transitions,
        "greedy_differing_tokens": greedy_differing,
        "greedy_disagreement_rate": greedy_differing / greedy_transitions
        if greedy_transitions
        else None,
        "greedy_eos_stops": greedy_eos_stops,
        "greedy_eos_agreements": greedy_eos_agreements,
        "sampled_records": sampled_records,
        "sampled_transitions": sampled_transitions,
        "sampled_differing_tokens": sampled_differing,
        "sampled_eos_stops": sampled_eos_stops,
        "sampled_eos_agreements": sampled_eos_agreements,
        "windows_full15": windows_full15,
        "windows_min3": windows_min3,
    }


def replay_tokens(
    specification: Path,
    output: Path,
    *,
    publish_cell: Callable[[str, Path, Path, Record], Record] | None = None,
    manifest_extra: Record | None = None,
    manifest_schema: int | str = 1,
    route: str = "token-replay-v1",
    discard_raw_forecast: bool = False,
) -> Record:
    raw = read_json(specification)
    if (
        not REPLAY_FIELDS <= set(raw) <= REPLAY_FIELDS | REPLAY_OPTIONAL
        or not {"corpora", "streams"} & set(raw)
        or raw["schema"] != "token-replay-v1"
    ):
        raise ValueError("unsupported token replay specification")
    root = specification.resolve().parent
    binary = resolve_ref(raw["binary"], root, verify=True)
    target = resolve_ref(raw["target"], root, verify=True)
    target_sha = sha256_file(target)
    selected = tuple(string(value) for value in sequence(raw["ids"]))
    dtype, context = string(raw["feature_dtype"]), integer(raw["context"])
    chunk, limit = integer(raw["chunk"]), integer(raw["capture_limit_bytes"])
    soft = integer(raw.get("soft_targets", 0))
    strict_greedy = boolean(raw.get("strict_greedy", False))
    if not 0 <= soft <= 64:
        raise ValueError("soft targets take 0 to 64 entries")
    if dtype not in {"float16", "float32"} or not 1024 <= context <= 32768 or not 1 <= chunk <= 512:
        raise ValueError("invalid replay storage, context or chunk")
    streams, protected = locate_streams(
        tuple(resolve_ref(v, root, verify=True) for v in sequence(raw.get("corpora", []))),
        selected,
        tuple(resolve_ref(v, root, verify=True) for v in sequence(raw.get("streams", []))),
    )
    if any(item.target != target_sha for item in streams.values()):
        raise ValueError("replay target differs from the records' capture target")
    if strict_greedy and any(
        item.origin is None or "temperature" not in item.origin for item in streams.values()
    ):
        raise ValueError("strict_greedy requires classified writer streams")
    token_width = 2 if dtype == "float16" else 4
    if discard_raw_forecast:
        max_raw = max(
            (len(streams[key].tokens) * 2560 * 8 * token_width for key in selected), default=0
        )
        total_fused = sum(len(streams[key].tokens) * 2560 * token_width for key in selected)
        forecast = max_raw + total_fused
    else:
        forecast = sum(len(streams[key].tokens) * 2560 * 8 * token_width for key in selected)
    if forecast > limit:
        raise ValueError("replay payload exceeds the declared bound")
    if any(len(item.tokens) > context for item in streams.values()):
        raise ValueError("replay exceeds context; truncation is prohibited")
    output.mkdir(parents=True, exist_ok=True)
    prior: list[Record] = []
    if (output / "specification.json").exists():
        if canonical_identity(read_json(output / "specification.json")) != canonical_identity(raw):
            raise ValueError("cannot resume replay with a changed specification")
        if (output / "progress.json").exists():
            prior = [record(v) for v in sequence(read_json(output / "progress.json")["records"])]
        if tuple(string(row["id"]) for row in prior) != selected[: len(prior)]:
            raise ValueError("replay progress differs from the selection")
        for row in prior:
            item = streams[string(row["id"])]
            if any(row.get(k) != v for k, v in item.row.items() if k not in {"metadata", "files"}):
                raise ValueError("replay progress differs from the selected record")
            for value in sequence(row["files"]):
                resolve_ref(value, output, verify=True)
            meta_path = resolve_ref(row["metadata"], output, verify=True)
            metadata = read_json(meta_path)
            if manifest_schema == "fused-corpus-v1":
                expected_fusion = record((manifest_extra or {}).get("fusion", {})).get("sha256")
                if (
                    metadata.get("feature_semantics") != "fused_pre_encoder_norm_v1"
                    or metadata.get("fusion_sha256") != expected_fusion
                    or tuple(integer(v) for v in sequence(metadata["input_tokens"])) != item.tokens
                    or integer(metadata["prompt_tokens"]) != item.prompt_tokens
                    or metadata.get("target_sha256") != item.target
                    or record(metadata.get("fused_source", {})).get("feature_dtype") != dtype
                ):
                    raise ValueError("fused replay progress metadata differs from fusion pin")
            else:
                source_ref = record(record(metadata["token_replay"])["source_metadata"])
                directory = (
                    None if Path(string(source_ref["path"])).is_absolute() else meta_path.parent
                )
                if metadata != checked_metadata(
                    item,
                    metadata,
                    dtype,
                    chunk,
                    item.target,
                    record(metadata["raw_capture"]),
                    soft,
                    directory,
                    strict_greedy,
                ):
                    raise ValueError("replay progress metadata differs from the selected record")
    else:
        atomic_write_bytes(output / "specification.json", canonical_json(raw))
    complete = {string(row["id"]) for row in prior}
    progress = CaptureProgress(output, prior)
    attempt = _next_attempt(output)
    argv = _build_argv(binary, target, context, raw, root, replay=True)
    write_json(attempt / "command.json", {"argv": argv})
    try:
        with _capture_process(argv, binary.parent, attempt / "replay.log") as (stdin, replies):
            pending = [key for key in selected if key not in complete]

            def send(key: str) -> None:
                item = streams[key]
                req: Record = {
                    "tokens": list(item.tokens),
                    "output_cap": 0,
                    "output": str(attempt / key),
                    "feature_dtype": dtype,
                    "spans": [list(span) for span in item.spans],
                    "replay": {"chunk": chunk, **({"soft": soft} if soft else {})},
                }
                stdin.write(canonical_json(req))
                stdin.flush()

            if pending:
                send(pending[0])
            for position, key in enumerate(pending):
                item = streams[key]
                destination = attempt / key
                response = replies.receive(1800)
                if response.get("status") != "complete" or response.get("output") != str(
                    destination
                ):
                    raise ValueError("native replay response disagrees with requested output")
                if position + 1 < len(pending):
                    send(pending[position + 1])
                derived = checked_metadata(
                    item,
                    read_json(destination / "capture.json"),
                    dtype,
                    chunk,
                    target_sha,
                    file_ref(destination / "capture.json", destination),
                    soft,
                    destination,
                    strict_greedy,
                )
                if item.source is not None:
                    atomic_write_bytes(destination / "source.json", canonical_json(item.source))
                atomic_write_bytes(
                    destination / "token-stream.json",
                    canonical_json(
                        token_stream(
                            key,
                            item.tokens,
                            item.spans,
                            item.prompt_tokens,
                            target_sha,
                            item.source,
                            {
                                "route": "token-replay-v1",
                                "chunk": chunk,
                                "source_metadata": file_ref(item.metadata, destination),
                            },
                        )
                    ),
                )
                cell = (
                    publish_cell(key, output, destination, derived)
                    if publish_cell is not None
                    else _publish_cell(key, output, destination, derived)
                )
                row = {k: v for k, v in item.row.items() if k not in {"metadata", "files"}}
                progress.append(row | cell)
                complete.add(key)
        progress.close()
        manifest: Record = {
            "schema": manifest_schema,
            "target_sha256": target_sha,
            "protected": sorted(protected),
            "expected_train": len(progress.records),
            **(manifest_extra or {}),
            "records": progress.records,
        }
        agreement = _writer_agreement(progress.records, output)
        atomic_write_bytes(output / "corpus.json", canonical_json(manifest))
        result: Record = {
            "status": "complete",
            "route": route,
            "records": len(progress.records),
            "chunk": chunk,
            "dtype": dtype,
            "maximum_feature_bytes": forecast,
            "retokenised": False,
            "corpus": file_ref(output / "corpus.json"),
        }
        if agreement is not None:
            result["writer_agreement"] = agreement
        write_json(
            output / "result.json", result | {"corpus": rebase_ref(result["corpus"], output)}
        )
        return result
    except BaseException as error:
        write_json(
            attempt / "failure.json",
            {"error": str(error), "completed": len(progress.records)},
        )
        progress.close()
        raise


def replay_and_fuse(
    specification: Path,
    baseline_path: Path,
    output_dir: Path,
    dtype: str = "f16",
    rows: int = 1024,
    device: str = "cuda",
    geometry: object | None = None,
    discard_raw: bool = True,
) -> Record:
    from bitdraft.model.w1m import Geometry
    from bitdraft.model.weights import load_fc
    from bitdraft.train.fusing import fuse_stream_cell

    if dtype not in ("f16", "float16", "f32", "float32"):
        raise ValueError("fused dtype must be f16/float16 or f32/float32")
    if not 1 <= rows <= 8192 or device not in ("cpu", "cuda"):
        raise ValueError("invalid chunk rows or device")
    out_half = dtype in ("f16", "float16")
    cfg = Geometry() if geometry is None else cast(Geometry, geometry)
    operand, fusion_sha256 = load_fc(baseline_path, cfg)
    operand = operand.to(device).float()
    fusion_desc: Record = {
        "sha256": fusion_sha256,
        "operand": "fusion.operand",
        "shape": list(operand.shape),
        "frozen_format": "baseline-k",
        "frozen_baseline": file_ref(baseline_path),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    portable_fusion = fusion_desc | {
        "frozen_baseline": rebase_ref(fusion_desc["frozen_baseline"], output_dir)
    }

    def publish(record_id: str, root: Path, raw_dir: Path, derived: Record) -> Record:
        cell, _measurement = fuse_stream_cell(
            record_id,
            root,
            raw_dir,
            derived,
            operand,
            fusion_sha256,
            cfg.hidden,
            out_half,
            rows,
            discard_raw=discard_raw,
        )
        return cell

    replayed = replay_tokens(
        specification,
        output_dir,
        publish_cell=publish,
        manifest_extra={"fusion": portable_fusion},
        manifest_schema="fused-corpus-v1",
        route="token-replay-fuse-v1",
        discard_raw_forecast=discard_raw,
    )
    corpus = read_json(output_dir / "corpus.json")
    expected_out_dtype = "float16" if out_half else "float32"
    measurements: list[Record] = []
    for item in sequence(corpus["records"]):
        meta_path = resolve_ref(record(item)["metadata"], output_dir, verify=True)
        if read_json(meta_path).get("feature_dtype") != expected_out_dtype:
            raise ValueError("resumed fused record dtype differs from requested output dtype")
        cell_dir = meta_path.parent
        meas = read_json(cell_dir / "fusion-measurement.json")
        measurements.append(
            meas | {"converted": rebase_ref(meas["converted"], output_dir, source=cell_dir)}
        )
    write_json(output_dir / "measurements.json", {"arrays": measurements})
    max_rel_l2 = max((float(cast(float, m["relative_l2"])) for m in measurements), default=0.0)
    total_bytes = sum(int(cast(int, record(m["converted"])["bytes"])) for m in measurements)
    summary: Record = replayed | {
        "corpus_format": "fused-corpus-v1",
        "fusion": fusion_desc,
        "fused_dtype": expected_out_dtype,
        "device": device,
        "rows": rows,
        "discard_raw": discard_raw,
        "arrays": len(measurements),
        "feature_bytes": total_bytes,
        "maximum_relative_l2": max_rel_l2,
    }
    write_json(
        output_dir / "result.json",
        summary
        | {
            "corpus": rebase_ref(summary["corpus"], output_dir),
            "fusion": portable_fusion,
        },
    )
    return summary
