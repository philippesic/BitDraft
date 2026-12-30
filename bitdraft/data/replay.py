import os
import re
import selectors
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import IO, cast

import bitdraft.data.isolation as isolation
from bitdraft.clock import now
from bitdraft.config import native_environment
from bitdraft.data.protection import (
    admit_same_purpose_identities,
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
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
from bitdraft.data.writer import _resolve_clearance_bundle, load_bank, stream_aliases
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
REPLAY_OPTIONAL = {
    "source",
    "libraries",
    "corpora",
    "streams",
    "soft_targets",
    "strict_greedy",
    "clearance_bundle",
}
_ATTEMPT_DIR_RE = re.compile(r"^attempt-[0-9]+$")
_DISPOSABLE_TAP_RE = re.compile(r"^layer-[0-9]+\.(?:f16|f32)$")
_DISPOSABLE_CELL_FILES = frozenset(
    {
        "capture.json",
        "source.json",
        "token-stream.json",
        "training-metadata.json",
        "validation.json",
        "soft.bin",
    }
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ROW_IDENTITY_FIELDS = (
    "id",
    "role",
    "group",
    "source",
    "source_key",
    "split",
    "aliases",
    "repository",
    "family",
    "subject",
    "ancestry",
    "screen",
    "prior_use",
    "source_sha256",
    "source_license",
    "repository_license",
)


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
            [sys.executable, "-B", "-m", "bitdraft.runtime.child", str(os.getpid()), *argv],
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


def _publish_cell(
    record_id: str, root: Path, cell: Path, metadata: Record, *, hidden: int = 2560
) -> Record:
    from bitdraft.train.dataset import load_capture

    meta_path = atomic_write_bytes(cell / "training-metadata.json", canonical_json(metadata))
    meta_ref = file_ref(meta_path, root)
    files = [
        file_ref(path, root)
        for path in sorted(cell.iterdir())
        if path.is_file() and path != meta_path
    ]
    checked = load_capture(
        {"id": record_id, "metadata": meta_ref, "files": files},
        root,
        hidden=hidden,
        verify=True,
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
    corpora: tuple[Path, ...],
    selected: tuple[str, ...],
    banks: tuple[Path, ...] = (),
    *,
    clearance_bundle: Path | None = None,
    clearance_bundle_sha256: str | None = None,
    clearance_phase: str | None = "replay",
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
    seen_input_ids: set[str] = set()
    for paths, is_bank in ((corpora, False), (banks, True)):
        for path in paths:
            manifest = read_json(path)
            if manifest.get("schema") != ("token-stream-bank-v1" if is_bank else 1):
                raise ValueError("unsupported replay input schema")
            if is_bank and sequence(manifest.get("skipped", [])):
                raise ValueError("replay refuses a shard with skipped records")
            if is_bank and "protection" in manifest:
                binding = _resolve_pinned_ref(
                    manifest["protection"], path.parent, label="shard protection"
                )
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
                norm_name = name.strip()
                if norm_name in seen_input_ids:
                    raise ValueError("duplicate record id across replay inputs: " + name)
                seen_input_ids.add(norm_name)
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
    guard = ScreenGuard(
        protected,
        clearance_bundle=clearance_bundle,
        clearance_bundle_sha256=clearance_bundle_sha256,
        clearance_phase=clearance_phase if clearance_bundle is not None else None,
    )
    shard_digests: dict[Path, str] = {}
    found: dict[str, Stream] = {}
    prompts: set[str] = set()
    identities: dict[str, tuple[str, bool]] = {}
    seen_ids: set[str] = set()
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
        if target == isolation.TARGET and is_bank and guard.clearance is not None:
            digest = shard_digests.get(path)
            if digest is None:
                digest = sha256_file(path)
                shard_digests[path] = digest
            guard.clearance.require("streams", digest)
        if prompt in protected:
            raise ValueError("protected tokenized TRAIN prompt")
        if prompt in prompts or name.strip() in seen_ids:
            raise ValueError("duplicate replay prompt or identity: " + name)
        prompts.add(prompt)
        admit_same_purpose_identities(
            row,
            prompt,
            identities,
            seen_ids,
            protected,
            include_messages=False,
        )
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


def _supervised_positions(spans: Spans) -> int:
    return sum(last - first + 1 for first, last in spans)


def _forecast_bytes(
    streams: dict[str, Stream],
    selected: tuple[str, ...],
    *,
    raw_dtype: str,
    hidden: int,
    soft: int,
    fused_dtype: str | None,
    discard_raw: bool,
) -> int:
    raw_width = 2 if raw_dtype == "float16" else 4
    soft_bytes = (
        sum(_supervised_positions(streams[key].spans) * soft * 8 for key in selected)
        if soft > 0
        else 0
    )
    if fused_dtype is not None:
        fused_width = 2 if fused_dtype in ("f16", "float16") else 4
        total_fused = sum(len(streams[key].tokens) * hidden * fused_width for key in selected)
        if discard_raw:
            max_raw = max(
                (len(streams[key].tokens) * hidden * 8 * raw_width for key in selected),
                default=0,
            )
            return 2 * max_raw + total_fused + soft_bytes
        total_raw = sum(len(streams[key].tokens) * hidden * 8 * raw_width for key in selected)
        # Retaining raw captures keeps both raw soft.bin and its fused cell copy on disk.
        return total_raw + total_fused + 2 * soft_bytes
    total_raw = sum(len(streams[key].tokens) * hidden * 8 * raw_width for key in selected)
    return total_raw + soft_bytes


def _is_disposable_capture_cell(cell: Path, output_root: Path) -> bool:
    if cell.is_symlink():
        raise ValueError("refusing symlinked capture cell during scratch cleanup: " + str(cell))
    if not cell.is_dir():
        return False
    resolved = cell.resolve()
    if not resolved.is_relative_to(output_root):
        raise ValueError("refusing capture cell outside replay output directory: " + str(cell))
    entries = list(cell.iterdir())
    if not entries:
        return False
    has_artifact = False
    for entry in entries:
        if entry.is_symlink():
            raise ValueError("refusing symlink inside capture cell during cleanup: " + str(entry))
        if not entry.is_file():
            return False
        name = entry.name
        if _DISPOSABLE_TAP_RE.fullmatch(name) or name in _DISPOSABLE_CELL_FILES:
            has_artifact = True
        elif name.startswith(".tmp-"):
            continue
        else:
            return False
    return has_artifact


def _resolve_pinned_ref(raw: object, base: Path, *, label: str = "file reference") -> Path:
    if isinstance(raw, str):
        raise ValueError(f"unpinned {label}: expected digest-bearing file reference")
    ref = record(raw)
    sha = ref.get("sha256")
    if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha):
        raise ValueError(f"unpinned {label}: missing valid sha256 digest")
    return resolve_ref(ref, base, verify=True)


def _is_authenticated_replay_command(
    cmd_file: Path, expected_argv: list[str], max_pending: int
) -> bool:
    if cmd_file.is_symlink() or not cmd_file.is_file():
        return False
    try:
        data = read_json(cmd_file)
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    if set(data) != {"argv", "pending"}:
        return False
    argv = data.get("argv")
    pending = data.get("pending")
    return (
        isinstance(argv, list)
        and all(isinstance(arg, str) for arg in argv)
        and argv == expected_argv
        and type(pending) is int
        and 0 <= pending <= max_pending
    )


def _effective_min_labels(min_labels: int | None, target_sha: str, row: Record) -> int | None:
    if min_labels is not None and (type(min_labels) is not int or not 1 <= min_labels <= 15):
        raise ValueError("min_labels must be an integer between 1 and 15")
    if target_sha == isolation.TARGET or "screen" in row:
        if min_labels is not None and min_labels < 3:
            raise ValueError("production 1.3 and screened replay require min_labels >= 3")
        return 3 if min_labels is None else min_labels
    return min_labels


def _verify_saved_token_stream(ts_path: Path, row_id: str, item: Stream, chunk: int) -> None:
    saved = read_json(ts_path)
    expected_thinking = (
        None if item.source is None else (item.source.get("thinking", False) is True)
    )
    expected_template = None if item.source is None else item.source.get("template_sha256")
    saved_tokens = tuple(integer(v) for v in sequence(saved["tokens"]))
    if (
        saved.get("schema") != "token-stream-v1"
        or saved.get("id") != row_id
        or saved.get("target_sha256") != item.target
        or saved.get("template_sha256") != expected_template
        or saved.get("thinking") is not expected_thinking
        or saved_tokens != item.tokens
        or integer(saved["prompt_tokens"]) != item.prompt_tokens
        or saved.get("tokens_sha256") != canonical_identity({"tokens": list(item.tokens)})
        or saved.get("supervised_spans") != [list(span) for span in item.spans]
    ):
        raise ValueError("saved token-stream.json disagrees with selected input record")
    origin = record(saved["origin"])
    if origin.get("route") != "token-replay-v1" or origin.get("chunk") != chunk:
        raise ValueError("saved token-stream.json origin disagrees with replay specification")
    ts_source_path = _resolve_pinned_ref(
        origin.get("source_metadata"),
        ts_path.parent,
        label="saved token-stream source_metadata",
    )
    if ts_source_path.resolve() != item.metadata.resolve() and sha256_file(
        ts_source_path
    ) != sha256_file(item.metadata):
        raise ValueError("saved token-stream.json source_metadata disagrees with selected input")


@dataclass(frozen=True)
class _ReplaySpec:
    selected: tuple[str, ...]
    dtype: str
    context: int
    chunk: int
    limit: int
    soft: int
    strict_greedy: bool
    corpora_raw: tuple[object, ...]
    streams_raw: tuple[object, ...]
    libraries_raw: tuple[object, ...] = ()


def _require_pinned_ref_meta(raw: object, *, label: str) -> str:
    if isinstance(raw, str):
        raise ValueError(f"unpinned {label}: expected digest-bearing file reference")
    ref = record(raw)
    string(ref.get("path"))
    sha = ref.get("sha256")
    if not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha):
        raise ValueError(f"unpinned {label}: missing valid sha256 digest")
    return sha


def _parse_replay_spec(raw: Record) -> _ReplaySpec:
    if (
        not REPLAY_FIELDS <= set(raw) <= REPLAY_FIELDS | REPLAY_OPTIONAL
        or not {"corpora", "streams"} & set(raw)
        or raw.get("schema") != "token-replay-v1"
    ):
        raise ValueError("unsupported token replay specification")
    selected = tuple(string(value) for value in sequence(raw["ids"]))
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(name in {".", ".."} or Path(name).name != name for name in selected)
    ):
        raise ValueError("unique nonempty replay file identities required")
    dtype = string(raw["feature_dtype"])
    context = integer(raw["context"])
    chunk = integer(raw["chunk"])
    limit = integer(raw["capture_limit_bytes"])
    soft = integer(raw.get("soft_targets", 0))
    strict_greedy = boolean(raw.get("strict_greedy", False))
    if not 0 <= soft <= 64:
        raise ValueError("soft targets take 0 to 64 entries")
    if (
        dtype not in {"float16", "float32"}
        or not 1024 <= context <= 32768
        or not 1 <= chunk <= 512
        or limit < 1
    ):
        raise ValueError("invalid replay storage, context or chunk")
    corpora_raw = tuple(sequence(raw.get("corpora", [])))
    streams_raw = tuple(sequence(raw.get("streams", [])))
    libraries_raw = tuple(sequence(raw["libraries"])) if "libraries" in raw else ()
    if not corpora_raw and not streams_raw:
        raise ValueError("token replay specification missing streams or corpora")
    return _ReplaySpec(
        selected=selected,
        dtype=dtype,
        context=context,
        chunk=chunk,
        limit=limit,
        soft=soft,
        strict_greedy=strict_greedy,
        corpora_raw=corpora_raw,
        streams_raw=streams_raw,
        libraries_raw=libraries_raw,
    )


def _rebase_spec_ref(raw: object, target_dir: Path, source_dir: Path) -> object:
    if isinstance(raw, str):
        path = Path(raw)
        if path.is_absolute():
            return raw
        return os.path.relpath((source_dir.resolve() / path).resolve(), target_dir.resolve())
    ref = record(raw)
    path = Path(string(ref["path"]))
    if path.is_absolute():
        return ref
    return rebase_ref(ref, target_dir, source=source_dir)


def _rebase_replay_spec(raw: Record, source_dir: Path, target_dir: Path) -> Record:
    rebased = dict(raw)
    for key in ("binary", "target", "clearance_bundle"):
        if key in rebased and rebased[key] is not None:
            rebased[key] = _rebase_spec_ref(rebased[key], target_dir, source_dir)
    for key in ("libraries", "corpora", "streams"):
        if key in rebased and rebased[key] is not None:
            rebased[key] = [
                _rebase_spec_ref(item, target_dir, source_dir) for item in sequence(rebased[key])
            ]
    return rebased


def _resolve_replay_clearance_bundle(
    raw: Record,
    root: Path,
    clearance_bundle: Path | None,
    clearance_bundle_sha256: str | None,
    *,
    label: str = "clearance_bundle",
) -> tuple[Path | None, str | None]:
    if clearance_bundle is None and clearance_bundle_sha256 is not None:
        raise ValueError("clearance_bundle_sha256 requires clearance_bundle")
    if raw.get("clearance_bundle") is not None:
        spec_path = _resolve_pinned_ref(raw["clearance_bundle"], root, label=label)
        spec_sha = string(record(raw["clearance_bundle"])["sha256"])
        if clearance_bundle is not None and clearance_bundle.resolve() != spec_path.resolve():
            raise ValueError("clearance_bundle argument disagrees with specification")
        if clearance_bundle_sha256 is not None and clearance_bundle_sha256 != spec_sha:
            raise ValueError("clearance_bundle_sha256 argument disagrees with specification")
        return spec_path, spec_sha
    eff_bundle, eff_sha = _resolve_clearance_bundle(
        raw, root, clearance_bundle, clearance_bundle_sha256
    )
    if (eff_bundle is None) != (eff_sha is None):
        raise ValueError("clearance_bundle and clearance_bundle_sha256 must be supplied together")
    if eff_bundle is not None:
        assert eff_sha is not None
        if not _HEX64_RE.fullmatch(eff_sha) or sha256_file(eff_bundle) != eff_sha:
            raise ValueError("portable worker clearance bundle sha256 mismatch")
    return eff_bundle, eff_sha


def _effective_rebased_replay_spec(
    raw: Record,
    source_dir: Path,
    target_dir: Path,
    eff_bundle: Path | None,
) -> Record:
    rebased = _rebase_replay_spec(raw, source_dir, target_dir)
    if eff_bundle is not None and raw.get("clearance_bundle") is None:
        rebased["clearance_bundle"] = file_ref(eff_bundle, base=target_dir)
    return rebased


def _verify_replay_row_identity(
    row: Record,
    item: Stream,
    protected: set[str],
    *,
    context_label: str,
) -> None:
    expected_identity = {k: item.row[k] for k in _ROW_IDENTITY_FIELDS if k in item.row}
    actual_identity = {k: row[k] for k in _ROW_IDENTITY_FIELDS if k in row}
    if actual_identity != expected_identity:
        raise ValueError(f"{context_label} corpus row identity disagrees with selected input")
    expected_row = {k: v for k, v in item.row.items() if k not in {"metadata", "files"}}
    actual_row = {k: v for k, v in row.items() if k not in {"metadata", "files"}}
    if actual_row != expected_row:
        raise ValueError(f"{context_label} corpus row identity disagrees with selected input")
    row_names = record_names(row)
    if row_names & protected or has_heldout_identity(row_names) or has_heldout_record_identity(row):
        raise ValueError(f"{context_label} corpus row contains protected or heldout identity")
    prompt = canonical_identity({"tokens": list(item.tokens[: item.prompt_tokens])})
    admit_same_purpose_identities(
        row,
        prompt,
        {},
        set(),
        protected,
        include_messages=False,
    )


def _clean_uncommitted_attempts(
    output: Path,
    prior: list[Record],
    *,
    expected_argv: list[str],
    allowed_ids: frozenset[str],
) -> None:
    output_root = output.resolve()
    referenced_dirs: set[Path] = set()
    for row in prior:
        meta_path = resolve_ref(row["metadata"], output, verify=False)
        referenced_dirs.add(meta_path.parent.resolve())
        for ref in sequence(row.get("files", [])):
            referenced_dirs.add(resolve_ref(ref, output, verify=False).parent.resolve())
    for attempt_dir in sorted(output.iterdir()):
        if not _ATTEMPT_DIR_RE.fullmatch(attempt_dir.name):
            continue
        if attempt_dir.is_symlink():
            raise ValueError("refusing symlinked attempt directory: " + str(attempt_dir))
        if not attempt_dir.is_dir():
            continue
        if not _is_authenticated_replay_command(
            attempt_dir / "command.json", expected_argv, len(allowed_ids)
        ):
            continue
        for child in sorted(attempt_dir.iterdir()):
            if child.is_symlink():
                raise ValueError("refusing symlink inside replay attempt directory: " + str(child))
            if not child.is_dir() or child.name not in allowed_ids:
                continue
            if child.resolve() in referenced_dirs:
                continue
            if _is_disposable_capture_cell(child, output_root):
                shutil.rmtree(child)


def _verify_fused_replay_record(
    row: Record,
    root: Path,
    meta_path: Path,
    metadata: Record,
    *,
    item: Stream,
    protected: set[str],
    expected_fusion: object,
    expected_target: str,
    raw_dtype: str,
    fused_dtype: str,
    hidden: int,
    chunk: int,
    soft: int,
    strict_greedy: bool,
    discard_raw: bool,
    context_label: str,
    min_labels: int | None = None,
) -> None:
    from bitdraft.train.dataset import FUSED_SEMANTICS, TAP_SEMANTICS, TAPS

    row_id = string(row["id"])
    _verify_replay_row_identity(row, item, protected, context_label=context_label)
    expected_out_dtype = "float16" if fused_dtype in ("f16", "float16") else "float32"
    out_width = 2 if expected_out_dtype == "float16" else 4
    raw_width = 2 if raw_dtype == "float16" else 4
    out_name = "fused.f16" if expected_out_dtype == "float16" else "fused.f32"

    if (
        metadata.get("taps") != list(TAPS)
        or metadata.get("feature_semantics") != FUSED_SEMANTICS
        or metadata.get("fusion_sha256") != expected_fusion
        or metadata.get("feature_dtype") != expected_out_dtype
    ):
        raise ValueError(f"{context_label} record metadata disagrees with fused corpus")
    if metadata.get("target_sha256") != expected_target:
        raise ValueError(f"{context_label} record target_sha256 disagrees with chunk target")

    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    prompt_tokens = integer(metadata["prompt_tokens"])
    spans: Spans = tuple(
        (integer(sequence(s)[0]), integer(sequence(s)[1]))
        for s in sequence(metadata["supervised_spans"])
    )
    if (
        not 1 <= prompt_tokens <= len(tokens)
        or not spans
        or any(a < 0 or a > b or b >= len(tokens) for a, b in spans)
    ):
        raise ValueError(f"{context_label} record has invalid token or span geometry")
    positions = tuple(pos for first, last in spans for pos in range(first, last + 1))
    expected_tokens_sha = canonical_identity({"tokens": list(tokens)})
    if metadata.get("feature_shape") != [len(tokens), hidden]:
        raise ValueError(f"{context_label} record feature_shape disagrees with specification")

    by_name: dict[str, Path] = {}
    for file_item in sequence(row["files"]):
        path = _resolve_pinned_ref(file_item, root, label=f"{context_label} file")
        if path.name in by_name:
            raise ValueError(f"{context_label} cell has duplicate filename: " + path.name)
        by_name[path.name] = path

    if "raw_capture" not in metadata:
        raise ValueError(f"{context_label} cell missing raw_capture provenance")
    raw_cap_ref = record(metadata["raw_capture"])
    raw_cap_path = _resolve_pinned_ref(
        raw_cap_ref, meta_path.parent, label=f"{context_label} raw_capture"
    )
    raw_cap = read_json(raw_cap_path)
    if (
        raw_cap.get("taps") != list(TAPS)
        or raw_cap.get("feature_semantics") != TAP_SEMANTICS
        or raw_cap.get("feature_dtype") != raw_dtype
        or tuple(integer(v) for v in sequence(raw_cap["input_tokens"])) != tokens
        or integer(raw_cap["prompt_tokens"]) != prompt_tokens
        or tuple(integer(v) for v in sequence(raw_cap["logit_positions"])) != positions
        or tuple(integer(v) for v in sequence(metadata["logit_positions"])) != positions
        or raw_cap.get("supervised_spans") != [list(s) for s in spans]
        or [integer(v) for v in sequence(raw_cap["greedy_ids"])]
        != [integer(v) for v in sequence(metadata["greedy_ids"])]
    ):
        raise ValueError(f"{context_label} raw_capture disagrees with capture metadata")
    if "target_sha256" in raw_cap and raw_cap.get("target_sha256") != expected_target:
        raise ValueError(f"{context_label} raw_capture target_sha256 disagrees with chunk target")
    if "id" in raw_cap and raw_cap.get("id") != row_id:
        raise ValueError(f"{context_label} raw_capture id disagrees with record id")

    if "token_replay" not in metadata:
        raise ValueError(f"{context_label} cell missing token_replay provenance")
    replay_meta = record(metadata["token_replay"])
    if "source_metadata" not in replay_meta:
        raise ValueError(f"{context_label} cell missing token_replay.source_metadata provenance")
    source_ref = record(replay_meta["source_metadata"])
    source_path = _resolve_pinned_ref(
        source_ref, meta_path.parent, label=f"{context_label} source_metadata"
    )
    if replay_meta.get("tokens_sha256") != expected_tokens_sha:
        raise ValueError(f"{context_label} token_replay tokens_sha256 disagrees with input_tokens")

    if source_path.resolve() != item.metadata.resolve() and sha256_file(source_path) != sha256_file(
        item.metadata
    ):
        raise ValueError(f"{context_label} source_metadata disagrees with selected input")
    resolved_item = item

    directory = None if Path(string(source_ref["path"])).is_absolute() else meta_path.parent
    expected_derived = checked_metadata(
        resolved_item,
        raw_cap,
        raw_dtype,
        chunk,
        expected_target,
        raw_cap_ref,
        soft,
        directory,
        strict_greedy,
    )
    expected_keys = set(expected_derived) | {"feature_shape", "fusion_sha256", "fused_source"}
    if set(metadata) != expected_keys:
        raise ValueError(f"{context_label} cell metadata keys differ from expected provenance")
    for key, expected_val in expected_derived.items():
        if key in {"feature_semantics", "feature_dtype"}:
            continue
        if metadata.get(key) != expected_val:
            raise ValueError(f"{context_label} provenance mismatch on {key}")

    fused_source = record(metadata["fused_source"])
    raw_feats = [record(v) for v in sequence(fused_source.get("features", []))]
    expected_raw_bytes = len(resolved_item.tokens) * hidden * raw_width
    if (
        fused_source.get("feature_dtype") != raw_dtype
        or fused_source.get("discarded_raw") is not discard_raw
        or len(raw_feats) != len(TAPS)
        or any(
            not isinstance(feat.get("sha256"), str)
            or not _HEX64_RE.fullmatch(cast(str, feat.get("sha256")))
            or integer(feat.get("bytes", -1)) != expected_raw_bytes
            for feat in raw_feats
        )
    ):
        raise ValueError(f"{context_label} cell differs from fusion or replay specification")
    if not discard_raw:
        for feat in raw_feats:
            _resolve_pinned_ref(feat, meta_path.parent, label=f"{context_label} raw feature")

    if out_name not in by_name:
        raise ValueError(f"{context_label} cell missing required feature file: " + out_name)
    if "token-stream.json" not in by_name:
        raise ValueError(f"{context_label} cell missing required token-stream.json")
    fused_path = by_name[out_name]
    if fused_path.stat().st_size != len(resolved_item.tokens) * hidden * out_width:
        raise ValueError(f"{context_label} cell feature geometry mismatch")
    ts_path = by_name["token-stream.json"]
    if ts_path.resolve() != (meta_path.parent / "token-stream.json").resolve():
        raise ValueError(f"{context_label} token-stream.json path mismatch")
    _verify_saved_token_stream(ts_path, row_id, resolved_item, chunk)
    for ts_owner, ts_base, ts_label in (
        (row, root, f"{context_label} record token_stream"),
        (metadata, meta_path.parent, f"{context_label} metadata token_stream"),
        (replay_meta, meta_path.parent, f"{context_label} token_replay token_stream"),
    ):
        if "token_stream" in ts_owner and ts_owner["token_stream"] is not None:
            extra_ts = _resolve_pinned_ref(ts_owner["token_stream"], ts_base, label=ts_label)
            _verify_saved_token_stream(extra_ts, row_id, resolved_item, chunk)
    if soft > 0:
        st_file = string(record(metadata["soft_targets"]).get("file", "soft.bin"))
        if st_file not in by_name or by_name[st_file].stat().st_size != len(positions) * soft * 8:
            raise ValueError(f"{context_label} cell missing or truncated soft.bin")
    if resolved_item.source is not None:
        if (
            "source.json" not in by_name
            or read_json(by_name["source.json"]) != resolved_item.source
        ):
            raise ValueError(f"{context_label} cell source.json mismatch")
    if "fusion-measurement.json" not in by_name:
        raise ValueError(f"{context_label} cell missing pinned fusion-measurement.json")
    meas_path = by_name["fusion-measurement.json"]
    if meas_path.resolve() != (meta_path.parent / "fusion-measurement.json").resolve():
        raise ValueError(f"{context_label} fusion-measurement.json path mismatch")
    meas = read_json(meas_path)
    if meas.get("id") != row_id or integer(meas.get("tokens")) != len(resolved_item.tokens):
        raise ValueError(f"{context_label} measurement mismatch")
    converted = _resolve_pinned_ref(
        meas.get("converted"),
        meta_path.parent,
        label=f"{context_label} measurement converted",
    )
    if converted.resolve() != fused_path.resolve():
        raise ValueError(f"{context_label} measurement points to wrong feature file")
    if min_labels is not None and not capture_supervision(
        row_id,
        metadata,
        min_labels=min_labels,
        allow_tails=False,
        allow_legacy_fallback=False,
    ):
        raise ValueError(
            f"{context_label} record {row_id} yields zero supervision windows "
            f"(min_labels={min_labels})"
        )


def _verify_resumed_fused_cell(
    row: Record,
    item: Stream,
    output: Path,
    meta_path: Path,
    metadata: Record,
    *,
    protected: set[str],
    expected_fusion: object,
    raw_dtype: str,
    fused_dtype: str,
    hidden: int,
    chunk: int,
    soft: int,
    strict_greedy: bool,
    discard_raw: bool,
    min_labels: int | None = None,
) -> None:
    _verify_fused_replay_record(
        row,
        output,
        meta_path,
        metadata,
        expected_fusion=expected_fusion,
        expected_target=item.target,
        raw_dtype=raw_dtype,
        fused_dtype=fused_dtype,
        hidden=hidden,
        chunk=chunk,
        soft=soft,
        strict_greedy=strict_greedy,
        discard_raw=discard_raw,
        context_label="resumed fused replay",
        item=item,
        protected=protected,
        min_labels=min_labels,
    )


def replay_tokens(
    specification: Path,
    output: Path,
    *,
    publish_cell: Callable[[str, Path, Path, Record], Record] | None = None,
    manifest_extra: Record | None = None,
    manifest_schema: int | str = 1,
    route: str = "token-replay-v1",
    discard_raw_forecast: bool = False,
    hidden: int = 2560,
    fused_dtype: str | None = None,
    clearance_bundle: Path | None = None,
    clearance_bundle_sha256: str | None = None,
    min_labels: int | None = None,
) -> Record:
    from bitdraft.train.dataset import TAP_SEMANTICS, TAPS

    raw = read_json(specification)
    parsed = _parse_replay_spec(raw)
    root = specification.resolve().parent
    binary = resolve_ref(raw["binary"], root, verify=True)
    target = resolve_ref(raw["target"], root, verify=True)
    target_sha = sha256_file(target)
    selected = parsed.selected
    dtype, context = parsed.dtype, parsed.context
    chunk, limit = parsed.chunk, parsed.limit
    soft, strict_greedy = parsed.soft, parsed.strict_greedy
    eff_bundle, eff_bundle_sha256 = _resolve_replay_clearance_bundle(
        raw, root, clearance_bundle, clearance_bundle_sha256
    )
    streams, protected = locate_streams(
        tuple(resolve_ref(v, root, verify=True) for v in parsed.corpora_raw),
        selected,
        tuple(resolve_ref(v, root, verify=True) for v in parsed.streams_raw),
        clearance_bundle=eff_bundle,
        clearance_bundle_sha256=eff_bundle_sha256,
        clearance_phase="replay",
    )
    if any(item.target != target_sha for item in streams.values()):
        raise ValueError("replay target differs from the records' capture target")
    if min_labels is not None and (type(min_labels) is not int or not 1 <= min_labels <= 15):
        raise ValueError("min_labels must be an integer between 1 and 15")
    if (
        min_labels is not None
        and min_labels < 3
        and (
            target_sha == isolation.TARGET or any("screen" in item.row for item in streams.values())
        )
    ):
        raise ValueError("production 1.3 and screened replay require min_labels >= 3")
    if strict_greedy and any(
        item.origin is None or "temperature" not in item.origin for item in streams.values()
    ):
        raise ValueError("strict_greedy requires classified writer streams")
    effective_fused_dtype = (
        fused_dtype
        if fused_dtype is not None
        else (dtype if manifest_schema == "fused-corpus-v1" else None)
    )
    forecast = _forecast_bytes(
        streams,
        selected,
        raw_dtype=dtype,
        hidden=hidden,
        soft=soft,
        fused_dtype=effective_fused_dtype,
        discard_raw=discard_raw_forecast,
    )
    if forecast > limit:
        raise ValueError("replay payload exceeds the declared bound")
    if any(len(item.tokens) > context for item in streams.values()):
        raise ValueError("replay exceeds context; truncation is prohibited")
    if manifest_schema != "fused-corpus-v1" and (output / "fusion-specification.json").exists():
        raise ValueError("cannot resume fused replay directory with plain replay_tokens")
    if (output / "result.json").exists():
        saved_res = read_json(output / "result.json")
        if saved_res.get("route") != route:
            raise ValueError(
                f"cannot resume {saved_res.get('route')!r} replay directory with route {route!r}"
            )
    if (output / "corpus.json").exists():
        saved_corp = read_json(output / "corpus.json")
        if saved_corp.get("schema") != manifest_schema:
            raise ValueError("cannot resume replay directory with mismatched corpus schema")
    expected_argv = _build_argv(binary, target, context, raw, root, replay=True)
    output.mkdir(parents=True, exist_ok=True)
    rebased_raw = _effective_rebased_replay_spec(raw, root, output, eff_bundle)
    prior: list[Record] = []
    if (output / "specification.json").exists():
        if canonical_identity(read_json(output / "specification.json")) != canonical_identity(
            rebased_raw
        ):
            raise ValueError("cannot resume replay with a changed specification")
        if (output / "progress.json").exists():
            prior = [record(v) for v in sequence(read_json(output / "progress.json")["records"])]
        if tuple(string(row["id"]) for row in prior) != selected[: len(prior)]:
            raise ValueError("replay progress differs from the selection")
        for row in prior:
            item = streams[string(row["id"])]
            _verify_replay_row_identity(row, item, protected, context_label="resumed replay")
            by_name: dict[str, Path] = {}
            for value in sequence(row["files"]):
                file_path = _resolve_pinned_ref(value, output, label="resumed replay file")
                if file_path.name in by_name:
                    raise ValueError(
                        "resumed replay cell has duplicate filename: " + file_path.name
                    )
                by_name[file_path.name] = file_path
            meta_path = _resolve_pinned_ref(
                row["metadata"], output, label="resumed replay metadata"
            )
            metadata = read_json(meta_path)
            row_min_labels = _effective_min_labels(min_labels, target_sha, item.row)
            if manifest_schema == "fused-corpus-v1":
                expected_fusion = record((manifest_extra or {}).get("fusion", {})).get("sha256")
                _verify_resumed_fused_cell(
                    row,
                    item,
                    output,
                    meta_path,
                    metadata,
                    protected=protected,
                    expected_fusion=expected_fusion,
                    raw_dtype=dtype,
                    fused_dtype=effective_fused_dtype or dtype,
                    hidden=hidden,
                    chunk=chunk,
                    soft=soft,
                    strict_greedy=strict_greedy,
                    discard_raw=discard_raw_forecast,
                    min_labels=row_min_labels,
                )
            else:
                if (
                    metadata.get("feature_semantics") != TAP_SEMANTICS
                    or metadata.get("taps") != list(TAPS)
                    or "fusion_sha256" in metadata
                    or "fused_source" in metadata
                ):
                    raise ValueError("cannot resume fused replay progress with plain replay_tokens")
                if "raw_capture" not in metadata or "token_replay" not in metadata:
                    raise ValueError("resumed replay cell missing raw_capture or token_replay")
                raw_cap_ref = record(metadata["raw_capture"])
                raw_cap_path = _resolve_pinned_ref(
                    raw_cap_ref, meta_path.parent, label="resumed replay raw_capture"
                )
                raw_cap = read_json(raw_cap_path)
                replay_meta = record(metadata["token_replay"])
                source_ref = record(replay_meta["source_metadata"])
                source_path = _resolve_pinned_ref(
                    source_ref, meta_path.parent, label="resumed replay source_metadata"
                )
                if source_path.resolve() != item.metadata.resolve() and sha256_file(
                    source_path
                ) != sha256_file(item.metadata):
                    raise ValueError("resumed replay source_metadata disagrees with selected input")
                directory = (
                    None if Path(string(source_ref["path"])).is_absolute() else meta_path.parent
                )
                if metadata != checked_metadata(
                    item,
                    raw_cap,
                    dtype,
                    chunk,
                    item.target,
                    raw_cap_ref,
                    soft,
                    directory,
                    strict_greedy,
                ):
                    raise ValueError("replay progress metadata differs from the selected record")
                raw_width = 2 if dtype == "float16" else 4
                tap_suffix = "f16" if dtype == "float16" else "f32"
                expected_tap_bytes = len(item.tokens) * hidden * raw_width
                for tap in TAPS:
                    tap_name = f"layer-{tap}.{tap_suffix}"
                    if (
                        tap_name not in by_name
                        or by_name[tap_name].stat().st_size != expected_tap_bytes
                    ):
                        raise ValueError("resumed replay cell missing or truncated " + tap_name)
                if "token-stream.json" not in by_name:
                    raise ValueError("resumed replay cell missing token-stream.json")
                _verify_saved_token_stream(
                    by_name["token-stream.json"], string(row["id"]), item, chunk
                )
                if soft > 0:
                    positions = tuple(
                        pos for first, last in item.spans for pos in range(first, last + 1)
                    )
                    st_file = string(record(metadata["soft_targets"]).get("file", "soft.bin"))
                    if (
                        st_file not in by_name
                        or by_name[st_file].stat().st_size != len(positions) * soft * 8
                    ):
                        raise ValueError("resumed replay cell missing or truncated soft.bin")
                if item.source is not None:
                    if (
                        "source.json" not in by_name
                        or read_json(by_name["source.json"]) != item.source
                    ):
                        raise ValueError("resumed replay cell source.json mismatch")
                if row_min_labels is not None and not capture_supervision(
                    string(row["id"]),
                    metadata,
                    min_labels=row_min_labels,
                    allow_tails=False,
                    allow_legacy_fallback=False,
                ):
                    raise ValueError(
                        f"resumed replayed record {row['id']} yields zero supervision windows "
                        f"(min_labels={row_min_labels})"
                    )
        if discard_raw_forecast:
            _clean_uncommitted_attempts(
                output, prior, expected_argv=expected_argv, allowed_ids=frozenset(selected)
            )
    else:
        atomic_write_bytes(output / "specification.json", canonical_json(rebased_raw))

    complete = {string(row["id"]) for row in prior}
    pending = [key for key in selected if key not in complete]
    if (
        manifest_schema == "fused-corpus-v1"
        and not pending
        and (output / "corpus.json").exists()
        and (output / "result.json").exists()
    ):
        saved_corpus = read_json(output / "corpus.json")
        saved_result = read_json(output / "result.json")
        expected_manifest: Record = {
            "schema": manifest_schema,
            "target_sha256": target_sha,
            "protected": sorted(protected),
            "expected_train": len(prior),
            **(manifest_extra or {}),
            "records": prior,
        }
        if (
            saved_corpus == expected_manifest
            and saved_result.get("status") == "complete"
            and saved_result.get("route") == route
            and saved_result.get("records") == len(prior)
            and _resolve_pinned_ref(saved_result.get("corpus"), output, label="saved result corpus")
            == (output / "corpus.json").resolve()
        ):
            return saved_result | {"corpus": file_ref(output / "corpus.json")}

    progress = CaptureProgress(output, prior)
    attempt: Path | None = None
    try:
        if pending or manifest_schema != "fused-corpus-v1":
            attempt = _next_attempt(output)
            write_json(attempt / "command.json", {"argv": expected_argv, "pending": len(pending)})
        if pending:
            assert attempt is not None
            with _capture_process(expected_argv, binary.parent, attempt / "replay.log") as (
                stdin,
                replies,
            ):

                def send(key: str) -> None:
                    item = streams[key]
                    assert attempt is not None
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
                    row_min_labels = _effective_min_labels(min_labels, target_sha, item.row)
                    if row_min_labels is not None and not capture_supervision(
                        key,
                        derived,
                        min_labels=row_min_labels,
                        allow_tails=False,
                        allow_legacy_fallback=False,
                    ):
                        raise ValueError(
                            f"replayed record {key} yields zero supervision windows "
                            f"(min_labels={row_min_labels})"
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
                        else _publish_cell(key, output, destination, derived, hidden=hidden)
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
        if attempt is not None:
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
    *,
    clearance_bundle: Path | None = None,
    clearance_bundle_sha256: str | None = None,
    min_labels: int | None = None,
) -> Record:
    from bitdraft.model.w1m import Geometry
    from bitdraft.model.weights import load_fc
    from bitdraft.train.fusing import fuse_stream_cell

    if dtype not in ("f16", "float16", "f32", "float32"):
        raise ValueError("fused dtype must be f16/float16 or f32/float32")
    if not 1 <= rows <= 8192 or device not in ("cpu", "cuda"):
        raise ValueError("invalid chunk rows or device")
    spec_root = specification.resolve().parent
    raw_spec = read_json(specification)
    parsed_spec = _parse_replay_spec(raw_spec)
    _require_pinned_ref_meta(raw_spec["binary"], label="replay_and_fuse binary")
    _require_pinned_ref_meta(raw_spec["target"], label="replay_and_fuse target")
    if "libraries" in raw_spec:
        lib_names: set[str] = set()
        for ref in parsed_spec.libraries_raw:
            lib_path = _resolve_pinned_ref(ref, spec_root, label="replay_and_fuse library")
            lib_names.add(lib_path.name.split(".so")[0])
        if not {"libggml-cpu", "libggml-cuda"} <= lib_names:
            raise ValueError("explicit CPU/CUDA backend identities required")
    for ref in parsed_spec.streams_raw:
        _require_pinned_ref_meta(ref, label="replay_and_fuse stream")
    for ref in parsed_spec.corpora_raw:
        _require_pinned_ref_meta(ref, label="replay_and_fuse corpus")
    eff_bundle, eff_bundle_sha256 = _resolve_replay_clearance_bundle(
        raw_spec,
        spec_root,
        clearance_bundle,
        clearance_bundle_sha256,
        label="replay_and_fuse clearance_bundle",
    )
    out_half = dtype in ("f16", "float16")
    expected_out_dtype = "float16" if out_half else "float32"
    cfg = Geometry() if geometry is None else cast(Geometry, geometry)
    operand, fusion_sha256 = load_fc(baseline_path, cfg)
    operand = operand.to(device).float()
    baseline_sha256 = sha256_file(baseline_path)
    fusion_desc: Record = {
        "sha256": fusion_sha256,
        "operand": "fusion.operand",
        "shape": list(operand.shape),
        "frozen_format": "baseline-k",
        "frozen_baseline": file_ref(baseline_path),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rebased_spec = _effective_rebased_replay_spec(raw_spec, spec_root, output_dir, eff_bundle)
    fusion_spec: Record = {
        "schema": "fusion-specification-v1",
        "baseline_sha256": baseline_sha256,
        "fc_sha256": fusion_sha256,
        "fused_dtype": expected_out_dtype,
        "rows": rows,
        "device": device,
        "discard_raw": discard_raw,
        "replay_spec_sha256": canonical_identity(rebased_spec),
        "hidden": cfg.hidden,
    }
    fusion_spec_sha256 = canonical_identity(fusion_spec)
    fusion_spec_path = output_dir / "fusion-specification.json"
    if fusion_spec_path.exists():
        if canonical_identity(read_json(fusion_spec_path)) != canonical_identity(fusion_spec):
            raise ValueError("cannot resume replay_and_fuse with a changed fusion specification")
    elif any(
        (output_dir / name).exists()
        for name in ("specification.json", "progress.json", "result.json", "corpus.json")
    ) or any(output_dir.glob("attempt-*")):
        raise ValueError(
            "cannot resume plain replay directory with replay_and_fuse "
            "(missing fusion-specification.json)"
        )
    else:
        atomic_write_bytes(fusion_spec_path, canonical_json(fusion_spec))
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
        hidden=cfg.hidden,
        fused_dtype=expected_out_dtype,
        clearance_bundle=eff_bundle,
        clearance_bundle_sha256=eff_bundle_sha256,
        min_labels=min_labels,
    )
    corpus = read_json(output_dir / "corpus.json")
    measurements: list[Record] = []
    for item in sequence(corpus["records"]):
        row_rec = record(item)
        meta_path = _resolve_pinned_ref(
            row_rec["metadata"], output_dir, label="fused record metadata"
        )
        if read_json(meta_path).get("feature_dtype") != expected_out_dtype:
            raise ValueError("resumed fused record dtype differs from requested output dtype")
        cell_dir = meta_path.parent
        meas_paths = [
            resolved_file
            for f_ref in sequence(row_rec["files"])
            if (
                resolved_file := _resolve_pinned_ref(f_ref, output_dir, label="fused record file")
            ).name
            == "fusion-measurement.json"
        ]
        if (
            len(meas_paths) != 1
            or meas_paths[0].resolve() != (cell_dir / "fusion-measurement.json").resolve()
        ):
            raise ValueError("fused record missing pinned fusion-measurement.json")
        meas = read_json(meas_paths[0])
        _resolve_pinned_ref(meas.get("converted"), cell_dir, label="fusion measurement converted")
        measurements.append(
            meas | {"converted": rebase_ref(meas["converted"], output_dir, source=cell_dir)}
        )
    write_json(output_dir / "measurements.json", {"arrays": measurements})
    max_rel_l2 = max((float(cast(float, m["relative_l2"])) for m in measurements), default=0.0)
    total_bytes = sum(int(cast(int, record(m["converted"])["bytes"])) for m in measurements)
    summary: Record = replayed | {
        "corpus_format": "fused-corpus-v1",
        "fusion": fusion_desc,
        "fc_sha256": fusion_sha256,
        "baseline_sha256": baseline_sha256,
        "fusion_spec_sha256": fusion_spec_sha256,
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


def plan_replay_chunks(
    writer_dir: Path,
    output: Path,
    *,
    binary: Path,
    target: Path,
    chunk_size: int = 1000,
    feature_dtype: str = "float16",
    context: int = 32768,
    replay_chunk: int = 512,
    capture_limit_bytes: int | None = None,
    soft_targets: int | None = None,
    soft_top_k: int | None = None,
    strict_greedy: bool = True,
    libraries: Sequence[Path] | None = None,
    fused_dtype: str | None = None,
    dtype: str | None = None,
    rows: int = 1024,
    device: str = "cuda",
    hidden: int = 2560,
    discard_raw: bool | None = None,
    keep_raw: bool | None = None,
) -> Record:
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("positive chunk_size required")
    if feature_dtype not in {"float16", "float32"}:
        raise ValueError("invalid feature dtype")

    def _norm_fused_dtype(val: str) -> str:
        if val in ("f16", "float16"):
            return "float16"
        if val in ("f32", "float32"):
            return "float32"
        raise ValueError("invalid fused dtype")

    norm_dtype = _norm_fused_dtype(dtype) if dtype is not None else None
    norm_fused = _norm_fused_dtype(fused_dtype) if fused_dtype is not None else None
    if norm_dtype is not None and norm_fused is not None and norm_dtype != norm_fused:
        raise ValueError("dtype and fused_dtype disagree")
    effective_fused_dtype = norm_dtype or norm_fused or "float16"
    if discard_raw is not None and keep_raw is not None and keep_raw == discard_raw:
        raise ValueError("keep_raw and discard_raw disagree")
    effective_discard_raw = (
        (not keep_raw) if keep_raw is not None else (True if discard_raw is None else discard_raw)
    )
    if soft_targets is not None and soft_top_k is not None and soft_targets != soft_top_k:
        raise ValueError("soft_targets and soft_top_k disagree")
    effective_soft = (
        soft_top_k if soft_top_k is not None else (0 if soft_targets is None else soft_targets)
    )
    if (
        not 1024 <= context <= 32768
        or not 1 <= replay_chunk <= 512
        or not 0 <= effective_soft <= 64
        or type(rows) is not int
        or not 1 <= rows <= 8192
        or device not in ("cpu", "cuda")
    ):
        raise ValueError("invalid replay chunk plan parameters")
    writer_root = writer_dir.resolve()
    result_path = writer_root / "result.json"
    if result_path.is_file():
        writer_result = read_json(result_path)
        if writer_result.get("status") != "complete":
            raise ValueError("writer output is not complete")
        shard_paths = [
            resolve_ref(ref, writer_root, verify=True) for ref in sequence(writer_result["shards"])
        ]
    else:
        shard_paths = sorted((writer_root / "shards").glob("streams-*.json"))
        if not shard_paths:
            raise ValueError("no writer shards found in " + str(writer_root))

    ordered_entries: list[tuple[str, Path, int, int]] = []
    seen_ids: set[str] = set()
    for shard_path in shard_paths:
        shard = read_json(shard_path)
        if shard.get("schema") != "token-stream-bank-v1":
            raise ValueError("unsupported shard schema: " + str(shard_path))
        if sequence(shard.get("skipped", [])):
            raise ValueError("cannot plan replay over shard with skipped records")
        for item in sequence(shard["records"]):
            row = record(item)
            rid = string(row["id"])
            if rid in seen_ids:
                raise ValueError("duplicate record id across writer shards: " + rid)
            seen_ids.add(rid)
            stream = record(row["stream"])
            n_tokens = len(sequence(stream["tokens"]))
            spans = tuple(
                (integer(sequence(s)[0]), integer(sequence(s)[1]))
                for s in sequence(stream["supervised_spans"])
            )
            ordered_entries.append((rid, shard_path, n_tokens, _supervised_positions(spans)))
    if not ordered_entries:
        raise ValueError("writer contains zero stream records")

    output.mkdir(parents=True, exist_ok=True)
    raw_width = 2 if feature_dtype == "float16" else 4
    fused_width = 2 if effective_fused_dtype == "float16" else 4
    num_chunks = (len(ordered_entries) + chunk_size - 1) // chunk_size
    width = max(3, len(str(max(0, num_chunks - 1))))
    planned_chunks: list[Record] = []
    for idx in range(num_chunks):
        batch = ordered_entries[idx * chunk_size : (idx + 1) * chunk_size]
        chunk_dir = output / f"chunk-{str(idx).zfill(width)}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        used_shards: list[Path] = []
        seen_shards: set[Path] = set()
        for _, shard_path, _, _ in batch:
            if shard_path not in seen_shards:
                seen_shards.add(shard_path)
                used_shards.append(shard_path)
        max_raw = max((tok * hidden * 8 * raw_width for _, _, tok, _ in batch), default=0)
        total_raw = sum(tok * hidden * 8 * raw_width for _, _, tok, _ in batch)
        total_fused = sum(tok * hidden * fused_width for _, _, tok, _ in batch)
        soft_bytes = (
            sum(pos * effective_soft * 8 for _, _, _, pos in batch) if effective_soft else 0
        )
        if effective_discard_raw:
            forecast = 2 * max_raw + total_fused + soft_bytes
        else:
            forecast = total_raw + total_fused + 2 * soft_bytes
        budget = (
            capture_limit_bytes
            if capture_limit_bytes is not None
            else max(forecast + 64 * 1024 * 1024, 1)
        )
        spec_body: Record = {
            "schema": "token-replay-v1",
            "binary": file_ref(binary, chunk_dir),
            "target": file_ref(target, chunk_dir),
            "streams": [file_ref(p, chunk_dir) for p in used_shards],
            "ids": [rid for rid, _, _, _ in batch],
            "feature_dtype": feature_dtype,
            "context": context,
            "chunk": replay_chunk,
            "capture_limit_bytes": budget,
            "strict_greedy": strict_greedy,
        }
        if effective_soft > 0:
            spec_body["soft_targets"] = effective_soft
        if libraries:
            spec_body["libraries"] = [file_ref(lib, chunk_dir) for lib in libraries]
        spec_path = write_json(chunk_dir / "replay-spec.json", spec_body)
        fused_out = chunk_dir / "fused"
        planned_chunks.append(
            {
                "chunk": idx,
                "records": len(batch),
                "spec": file_ref(spec_path, output),
                "output_dir": os.path.relpath(fused_out, output.resolve()),
                "forecast_bytes": forecast,
                "capture_limit_bytes": budget,
            }
        )
    plan: Record = {
        "schema": "replay-chunk-plan-v1",
        "writer_dir": str(writer_root),
        "records": len(ordered_entries),
        "chunk_size": chunk_size,
        "fusion_settings": {
            "dtype": effective_fused_dtype,
            "rows": rows,
            "device": device,
            "keep_raw": not effective_discard_raw,
            "discard_raw": effective_discard_raw,
            "soft_top_k": effective_soft,
            "hidden": hidden,
        },
        "chunks": planned_chunks,
        "mixture": "mixture.json",
    }
    write_json(output / "plan.json", plan)
    return plan


def _normalize_plan_fusion_settings(raw_settings: object) -> Record:
    settings = record(raw_settings)
    dtype_raw = string(settings["dtype"])
    if dtype_raw in ("f16", "float16"):
        norm_dtype = "float16"
    elif dtype_raw in ("f32", "float32"):
        norm_dtype = "float32"
    else:
        raise ValueError("invalid plan fusion_settings dtype")
    rows = integer(settings["rows"])
    if not 1 <= rows <= 8192:
        raise ValueError("invalid plan fusion_settings rows")
    device = string(settings["device"])
    if device not in ("cpu", "cuda"):
        raise ValueError("invalid plan fusion_settings device")
    keep_raw = boolean(settings["keep_raw"])
    discard_raw = boolean(settings["discard_raw"])
    if keep_raw == discard_raw:
        raise ValueError("contradictory plan fusion_settings keep_raw and discard_raw")
    soft_top_k = integer(settings["soft_top_k"])
    if not 0 <= soft_top_k <= 64:
        raise ValueError("invalid plan fusion_settings soft_top_k")
    hidden = integer(settings["hidden"])
    if hidden < 1:
        raise ValueError("invalid plan fusion_settings hidden")
    return {
        "fused_dtype": norm_dtype,
        "rows": rows,
        "device": device,
        "discard_raw": discard_raw,
        "soft_top_k": soft_top_k,
        "hidden": hidden,
    }


def _verify_completed_fused_chunk(
    corpus_path: Path,
    *,
    expected_spec_path: Path | None = None,
    expected_spec_sha256: str | None = None,
    expected_records: int | None = None,
    expected_fusion_settings: Record | None = None,
    clearance_bundle: Path | None = None,
    clearance_bundle_sha256: str | None = None,
) -> tuple[Record, list[str], dict[str, Stream], set[str]]:
    comp_dir = corpus_path.parent
    manifest = read_json(corpus_path)
    if manifest.get("schema") != "fused-corpus-v1":
        raise ValueError("fused mixture requires fused-corpus-v1 components")
    comp_target = manifest.get("target_sha256")
    if not isinstance(comp_target, str) or not _HEX64_RE.fullmatch(comp_target):
        raise ValueError("fused chunk missing valid target_sha256")
    comp_fusion = record(manifest["fusion"])
    comp_fsha = comp_fusion.get("sha256")
    if not isinstance(comp_fsha, str) or not _HEX64_RE.fullmatch(comp_fsha):
        raise ValueError("fused chunk missing valid fusion sha256")
    if (
        comp_fusion.get("operand") != "fusion.operand"
        or comp_fusion.get("frozen_format") != "baseline-k"
    ):
        raise ValueError("fused chunk fusion descriptor has unsupported operand or format")
    comp_baseline_sha = _require_pinned_ref_meta(
        comp_fusion.get("frozen_baseline"), label="fused chunk frozen_baseline"
    )
    records_raw = [record(r) for r in sequence(manifest["records"])]
    actual_ids = [string(r["id"]) for r in records_raw]
    if expected_records is not None and len(actual_ids) != expected_records:
        raise ValueError(
            f"fused chunk record count mismatch: expected {expected_records}, got {len(actual_ids)}"
        )
    if manifest.get("expected_train") != len(actual_ids):
        raise ValueError("fused chunk expected_train disagrees with its records")
    spec_copy = comp_dir / "specification.json"
    fusion_spec_path = comp_dir / "fusion-specification.json"
    result_path = comp_dir / "result.json"
    if not spec_copy.is_file() or not fusion_spec_path.is_file() or not result_path.is_file():
        raise ValueError("incomplete fused chunk output binding in " + str(comp_dir))

    spec_data = read_json(spec_copy)
    spec_canonical_sha = canonical_identity(spec_data)
    if expected_spec_path is not None:
        if (
            expected_spec_sha256 is not None
            and sha256_file(expected_spec_path) != expected_spec_sha256
        ):
            raise ValueError("fused chunk plan spec digest disagrees with plan")
        expected_raw = read_json(expected_spec_path)
        _parse_replay_spec(expected_raw)
        expected_rebased = _rebase_replay_spec(
            expected_raw, expected_spec_path.resolve().parent, comp_dir
        )
        if (
            expected_rebased.get("clearance_bundle") is None
            and spec_data.get("clearance_bundle") is not None
        ):
            expected_with_bundle = expected_rebased | {
                "clearance_bundle": spec_data["clearance_bundle"]
            }
            if spec_canonical_sha != canonical_identity(expected_with_bundle):
                raise ValueError("fused chunk specification.json disagrees with pinned plan spec")
        elif spec_canonical_sha != canonical_identity(expected_rebased):
            raise ValueError("fused chunk specification.json disagrees with pinned plan spec")

    parsed_spec = _parse_replay_spec(spec_data)
    if expected_records is not None and len(parsed_spec.selected) != expected_records:
        raise ValueError("plan chunk record count disagrees with pinned chunk spec")
    if actual_ids != list(parsed_spec.selected):
        raise ValueError("fused chunk record IDs or order disagree with specification")
    spec_target_sha = _require_pinned_ref_meta(
        spec_data.get("target"), label="fused chunk specification target"
    )
    if comp_target != spec_target_sha:
        raise ValueError("fused chunk target_sha256 disagrees with specification")
    _require_pinned_ref_meta(spec_data.get("binary"), label="fused chunk specification binary")
    if "libraries" in spec_data:
        lib_names: set[str] = set()
        for lib_ref in sequence(spec_data["libraries"]):
            _require_pinned_ref_meta(lib_ref, label="fused chunk specification library")
            lib_names.add(Path(string(record(lib_ref)["path"])).name.split(".so")[0])
        if not {"libggml-cpu", "libggml-cuda"} <= lib_names:
            raise ValueError("explicit CPU/CUDA backend identities required")

    stream_paths = tuple(
        _resolve_pinned_ref(ref, comp_dir, label="fused chunk specification stream")
        for ref in parsed_spec.streams_raw
    )
    corpus_paths = tuple(
        _resolve_pinned_ref(ref, comp_dir, label="fused chunk specification corpus")
        for ref in parsed_spec.corpora_raw
    )
    eff_bundle, eff_bundle_sha = _resolve_replay_clearance_bundle(
        spec_data,
        comp_dir,
        clearance_bundle,
        clearance_bundle_sha256,
        label="fused chunk clearance_bundle",
    )

    streams, derived_protected = locate_streams(
        corpus_paths,
        parsed_spec.selected,
        stream_paths,
        clearance_bundle=eff_bundle,
        clearance_bundle_sha256=eff_bundle_sha,
        clearance_phase="replay",
    )
    if any(item.target != comp_target for item in streams.values()):
        raise ValueError("fused chunk stream target_sha256 disagrees with specification")
    if parsed_spec.strict_greedy and any(
        item.origin is None or "temperature" not in item.origin for item in streams.values()
    ):
        raise ValueError("strict_greedy requires classified writer streams")
    if any(len(item.tokens) > parsed_spec.context for item in streams.values()):
        raise ValueError("replay exceeds context; truncation is prohibited")

    manifest_protected = [string(v) for v in sequence(manifest["protected"])]
    expected_protected = sorted(derived_protected)
    if manifest_protected != expected_protected:
        raise ValueError("fused chunk corpus.json protected set disagrees with declared streams")
    check_train_protection(derived_protected)
    expected_prot_sha = canonical_identity(expected_protected)
    if "protected_sha256" in manifest and manifest.get("protected_sha256") != expected_prot_sha:
        raise ValueError("fused chunk corpus.json protected_sha256 disagrees with declared streams")
    if "protection" in manifest:
        prot_path = _resolve_pinned_ref(
            manifest["protection"], comp_dir, label="fused chunk corpus protection"
        )
        if protected_names(prot_path) != derived_protected:
            raise ValueError("fused chunk corpus.json protection disagrees with declared streams")

    fusion_spec = read_json(fusion_spec_path)
    expected_fusion_spec_keys = {
        "schema",
        "baseline_sha256",
        "fc_sha256",
        "fused_dtype",
        "rows",
        "device",
        "discard_raw",
        "replay_spec_sha256",
        "hidden",
    }
    if (
        set(fusion_spec) != expected_fusion_spec_keys
        or fusion_spec.get("schema") != "fusion-specification-v1"
        or fusion_spec.get("replay_spec_sha256") != spec_canonical_sha
        or fusion_spec.get("baseline_sha256") != comp_baseline_sha
        or fusion_spec.get("fc_sha256") != comp_fsha
    ):
        raise ValueError("fused chunk fusion-specification.json disagrees with plan or corpus")
    expected_dtype = string(fusion_spec["fused_dtype"])
    if expected_dtype not in ("float16", "float32"):
        raise ValueError("invalid fused chunk fusion-specification.json fused_dtype")
    expected_rows = integer(fusion_spec["rows"])
    expected_device = string(fusion_spec["device"])
    expected_discard_raw = boolean(fusion_spec["discard_raw"])
    expected_hidden = integer(fusion_spec["hidden"])
    if (
        not 1 <= expected_rows <= 8192
        or expected_device not in ("cpu", "cuda")
        or expected_hidden < 1
    ):
        raise ValueError("invalid fused chunk fusion-specification.json settings")
    if comp_fusion.get("shape") != [expected_hidden, 8 * expected_hidden]:
        raise ValueError("fused chunk fusion shape disagrees with hidden dimension")
    if expected_fusion_settings is not None:
        if (
            expected_dtype != expected_fusion_settings["fused_dtype"]
            or expected_rows != expected_fusion_settings["rows"]
            or expected_device != expected_fusion_settings["device"]
            or expected_discard_raw is not expected_fusion_settings["discard_raw"]
            or expected_hidden != expected_fusion_settings["hidden"]
            or parsed_spec.soft != expected_fusion_settings["soft_top_k"]
        ):
            raise ValueError(
                "fused chunk fusion-specification.json disagrees with plan fusion_settings"
            )
    expected_forecast = _forecast_bytes(
        streams,
        parsed_spec.selected,
        raw_dtype=parsed_spec.dtype,
        hidden=expected_hidden,
        soft=parsed_spec.soft,
        fused_dtype=expected_dtype,
        discard_raw=expected_discard_raw,
    )
    if expected_forecast > parsed_spec.limit:
        raise ValueError("fused chunk replay payload exceeds declared capture_limit_bytes")

    expected_fusion_spec_sha = canonical_identity(fusion_spec)
    out_width = 2 if expected_dtype == "float16" else 4
    expected_feature_bytes = sum(
        len(streams[k].tokens) * expected_hidden * out_width for k in parsed_spec.selected
    )
    res = read_json(result_path)
    res_fusion = record(res.get("fusion"))
    if (
        res.get("status") != "complete"
        or res.get("route") != "token-replay-fuse-v1"
        or res.get("corpus_format") != "fused-corpus-v1"
        or ("schema" in res and res.get("schema") != "fused-corpus-v1")
        or res.get("retokenised") is not False
        or res.get("records") != len(parsed_spec.selected)
        or res.get("arrays") != len(parsed_spec.selected)
        or _resolve_pinned_ref(res.get("corpus"), comp_dir, label="fused chunk result corpus")
        != corpus_path.resolve()
        or res.get("fused_dtype") != expected_dtype
        or res.get("rows") != expected_rows
        or res.get("device") != expected_device
        or res.get("discard_raw") is not expected_discard_raw
        or res.get("dtype") != parsed_spec.dtype
        or res.get("chunk") != parsed_spec.chunk
        or res.get("maximum_feature_bytes") != expected_forecast
        or res.get("feature_bytes") != expected_feature_bytes
        or res.get("fc_sha256") != comp_fsha
        or res.get("baseline_sha256") != comp_baseline_sha
        or res.get("fusion_spec_sha256") != expected_fusion_spec_sha
        or res_fusion != comp_fusion
    ):
        raise ValueError("fused chunk result.json disagrees with completed corpus or specification")

    for row in records_raw:
        item = streams[string(row["id"])]
        meta_path = _resolve_pinned_ref(
            row.get("metadata"), comp_dir, label="fused chunk record metadata"
        )
        meta = read_json(meta_path)
        _verify_fused_replay_record(
            row,
            comp_dir,
            meta_path,
            meta,
            item=item,
            protected=derived_protected,
            expected_fusion=comp_fsha,
            expected_target=comp_target,
            raw_dtype=parsed_spec.dtype,
            fused_dtype=expected_dtype,
            hidden=expected_hidden,
            chunk=parsed_spec.chunk,
            soft=parsed_spec.soft,
            strict_greedy=parsed_spec.strict_greedy,
            discard_raw=expected_discard_raw,
            context_label="fused chunk",
            min_labels=_effective_min_labels(None, comp_target, item.row),
        )
    return manifest, actual_ids, streams, derived_protected


def _discover_plan_for_corpora(corpora: Sequence[Path]) -> Path | None:
    for corpus_path in corpora:
        for parent in (corpus_path.parent.parent, corpus_path.parent.parent.parent):
            candidate = parent / "plan.json"
            if not candidate.is_file():
                continue
            raw = read_json(candidate)
            if raw.get("schema") != "replay-chunk-plan-v1":
                continue
            base = candidate.parent
            for entry in sequence(raw.get("chunks", [])):
                out_rel = Path(string(record(entry)["output_dir"]))
                comp_dir = out_rel if out_rel.is_absolute() else (base / out_rel)
                if (comp_dir / "corpus.json").resolve() == corpus_path.resolve():
                    return candidate
    return None


def assemble_fused_mixture(
    plan_or_dirs: Path | Sequence[Path],
    output: Path,
    *,
    plan: Path | None = None,
    clearance_bundle: Path | None = None,
    clearance_bundle_sha256: str | None = None,
) -> Record:
    if clearance_bundle is None and clearance_bundle_sha256 is not None:
        raise ValueError("clearance_bundle_sha256 requires clearance_bundle")
    plan_path: Path | None = None
    explicit_corpora: list[Path] | None = None

    if plan is not None:
        resolved_plan = plan.resolve()
        plan_path = resolved_plan / "plan.json" if resolved_plan.is_dir() else resolved_plan

    if isinstance(plan_or_dirs, Path):
        resolved = plan_or_dirs.resolve()
        if resolved.is_dir() and (resolved / "plan.json").is_file():
            candidate_plan = resolved / "plan.json"
            if plan_path is not None and plan_path != candidate_plan:
                raise ValueError("conflicting plan paths supplied to assemble_fused_mixture")
            plan_path = candidate_plan
        elif resolved.is_file() and read_json(resolved).get("schema") == "replay-chunk-plan-v1":
            if plan_path is not None and plan_path != resolved:
                raise ValueError("conflicting plan paths supplied to assemble_fused_mixture")
            plan_path = resolved
        else:
            corpus_path = (resolved / "corpus.json").resolve() if resolved.is_dir() else resolved
            if not corpus_path.is_file():
                raise ValueError("missing fused component corpus: " + str(corpus_path))
            explicit_corpora = [corpus_path]
    else:
        explicit_corpora = []
        for item in plan_or_dirs:
            p = item.resolve()
            corpus_path = (p / "corpus.json").resolve() if p.is_dir() else p
            if not corpus_path.is_file():
                raise ValueError("missing fused component corpus: " + str(corpus_path))
            explicit_corpora.append(corpus_path)

    if plan_path is None and explicit_corpora is not None:
        plan_path = _discover_plan_for_corpora(explicit_corpora)

    component_specs: list[tuple[Path, Path | None, str | None, int | None]] = []
    expected_total_records: int | None = None
    expected_fusion_settings: Record | None = None
    if plan_path is not None:
        plan_data = read_json(plan_path)
        if plan_data.get("schema") != "replay-chunk-plan-v1":
            raise ValueError("expected replay-chunk-plan-v1 manifest")
        if "fusion_settings" not in plan_data:
            raise ValueError("replay chunk plan missing fusion_settings")
        expected_fusion_settings = _normalize_plan_fusion_settings(plan_data["fusion_settings"])
        base = plan_path.parent
        plan_chunks = [record(e) for e in sequence(plan_data["chunks"])]
        if not plan_chunks:
            raise ValueError("replay chunk plan contains zero chunks")
        expected_total_records = integer(plan_data["records"])
        if sum(integer(c["records"]) for c in plan_chunks) != expected_total_records:
            raise ValueError("replay chunk plan record total disagrees with chunk counts")
        planned_corpora: list[Path] = []
        for idx, chunk_rec in enumerate(plan_chunks):
            if integer(chunk_rec["chunk"]) != idx:
                raise ValueError("replay chunk plan has non-sequential chunk indices")
            if "spec" not in chunk_rec:
                raise ValueError("replay chunk plan entry missing pinned spec")
            spec_path = _resolve_pinned_ref(chunk_rec["spec"], base, label="plan chunk spec")
            spec_sha = string(record(chunk_rec["spec"])["sha256"])
            out_rel = Path(string(chunk_rec["output_dir"]))
            comp_dir = out_rel if out_rel.is_absolute() else (base / out_rel)
            corpus_path = (comp_dir / "corpus.json").resolve()
            if not corpus_path.is_file():
                raise ValueError("missing completed fused chunk corpus: " + str(corpus_path))
            planned_corpora.append(corpus_path)
            component_specs.append(
                (corpus_path, spec_path, spec_sha, integer(chunk_rec["records"]))
            )
        if explicit_corpora is not None and explicit_corpora != planned_corpora:
            raise ValueError(
                "supplied fused chunks disagree with replay chunk plan "
                f"(expected {len(planned_corpora)} planned chunks, got {len(explicit_corpora)})"
            )
    else:
        assert explicit_corpora is not None
        for corpus_path in explicit_corpora:
            component_specs.append((corpus_path, None, None, None))

    if not component_specs:
        raise ValueError("fused mixture requires at least one component")

    target_sha: str | None = None
    fusion_sha: str | None = None
    baseline_sha: str | None = None
    fusion_desc: Record | None = None
    protected: set[str] = {"heldout24"}
    seen_ids: set[str] = set()
    prompts: set[str] = set()
    chunk_items: list[tuple[Stream, str]] = []
    total_records = 0
    out_path = (
        (output / "mixture.json") if (output.is_dir() or output.suffix != ".json") else output
    )
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    components: list[Record] = []
    for corpus_path, comp_spec_path, comp_spec_sha, expected_count in component_specs:
        manifest, chunk_ids, chunk_streams, chunk_protected = _verify_completed_fused_chunk(
            corpus_path,
            expected_spec_path=comp_spec_path,
            expected_spec_sha256=comp_spec_sha,
            expected_records=expected_count,
            expected_fusion_settings=expected_fusion_settings,
            clearance_bundle=clearance_bundle,
            clearance_bundle_sha256=clearance_bundle_sha256,
        )
        comp_target = string(manifest["target_sha256"])
        comp_fusion = record(manifest["fusion"])
        comp_fsha = string(comp_fusion["sha256"])
        comp_bsha = string(record(comp_fusion["frozen_baseline"])["sha256"])
        if target_sha is None:
            target_sha = comp_target
            fusion_sha = comp_fsha
            baseline_sha = comp_bsha
            fusion_desc = dict(comp_fusion)
            if "frozen_baseline" in fusion_desc:
                fusion_desc["frozen_baseline"] = rebase_ref(
                    fusion_desc["frozen_baseline"], out_dir, source=corpus_path.parent
                )
        elif comp_target != target_sha or comp_fsha != fusion_sha or comp_bsha != baseline_sha:
            raise ValueError("component target or fusion pin disagrees across chunks")
        protected.update(chunk_protected)
        for rid in chunk_ids:
            if rid in seen_ids:
                raise ValueError("duplicate record id across fused mixture chunks: " + rid)
            seen_ids.add(rid)
            stream = chunk_streams[rid]
            prompt = canonical_identity({"tokens": list(stream.tokens[: stream.prompt_tokens])})
            if prompt in prompts:
                raise ValueError("duplicate replay prompt across fused mixture chunks: " + rid)
            prompts.add(prompt)
            chunk_items.append((stream, prompt))
            total_records += 1
        components.append({"kind": "fused-corpus-v1", "source": file_ref(corpus_path, out_dir)})
    check_train_protection(protected)
    cross_identities: dict[str, tuple[str, bool]] = {}
    cross_seen_ids: set[str] = set()
    for stream, prompt in chunk_items:
        if prompt in protected or record_names(stream.row) & protected:
            raise ValueError(
                "protected record across fused mixture chunks: " + string(stream.row["id"])
            )
        admit_same_purpose_identities(
            stream.row,
            prompt,
            cross_identities,
            cross_seen_ids,
            protected,
            include_messages=False,
        )
    if expected_total_records is not None and total_records != expected_total_records:
        raise ValueError(
            f"fused mixture total records ({total_records}) disagrees with plan ({expected_total_records})"
        )
    assert target_sha is not None and fusion_desc is not None
    mixture: Record = {
        "schema": "fused-mixture-v1",
        "protected": sorted(protected),
        "target_sha256": target_sha,
        "fusion": fusion_desc,
        "components": components,
    }
    atomic_write_bytes(out_path, canonical_json(mixture))
    return {
        "schema": "fused-mixture-v1",
        "mixture": file_ref(out_path),
        "components": len(components),
        "records": total_records,
        "target_sha256": target_sha,
        "fusion_sha256": fusion_sha,
    }
