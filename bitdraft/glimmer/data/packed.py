from __future__ import annotations

import hashlib
import tempfile
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load, save
from torch import Tensor

import bitdraft.glimmer.data.codec as codec
from bitdraft.data.protection import (
    admit_same_purpose_identities,
    canonical_identity,
)
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    fsync_dir,
    integer,
    number,
    parse_json,
    record,
    sequence,
    sha256_bytes,
    string,
)
from bitdraft.supervision import Window
from bitdraft.train.dataset import Capture

from .replay import locate_glimmer_streams
from .spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_GGUF_TAPS,
    GLIMMER_HIDDEN_SIZE,
    GLIMMER_INTERIOR_CONTROL_IDS,
    GLIMMER_TEMPLATE_SHA256,
    GLIMMER_VOCAB_SIZE,
)

TARGET = "c89f471349b198c07e0f36ea39ec126a2cd3b3a19fb59cdb9ad1d9e45229269d"
WIDTH = len(GLIMMER_GGUF_TAPS) * GLIMMER_HIDDEN_SIZE
FACTORS = np.ones(WIDTH, dtype="<f4")
FACTORS.flags.writeable = False
SCALE_PIN = sha256_bytes(FACTORS.tobytes())
KINDS = ("reasoning", "user", "commentary", "tool", "unknown")
MASKS = (*KINDS, "answer", "next_answer", "control", "routing")
FILES = ("record.json", "labels.safetensors", codec.RAW_5TAP_CODEC_FILENAME)


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _verified(path: Path, pin: str, limit: int) -> bytes:
    _require(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= limit,
        f"invalid {path.name}",
    )
    data = path.read_bytes()
    _require(sha256_bytes(data) == pin, f"digest mismatch for {path.name}")
    return data


def _checked(folder: Path, raw: object, name: str, limit: int) -> bytes:
    pin = record(raw)
    _require(pin["path"] == name, "payload path mismatch")
    data = _verified(folder / name, string(pin["sha256"]), limit)
    _require(len(data) == integer(pin["bytes"]), "payload length mismatch")
    return data


def _metadata(meta: Record) -> tuple[Record, tuple[int, ...], int]:
    row = record(meta["stream_row"])
    stream = record(row["stream"])
    origin = record(stream["origin"])
    source = record(row["source_row"])
    tokens = tuple(integer(v) for v in sequence(stream["tokens"]))
    p, n = integer(stream["prompt_tokens"]), len(tokens)
    _require(
        row["role"] == "train"
        and row["ancestry"] == "verified"
        and row["window_policy"] == "full15"
        and stream["schema"] == "token-stream-v1"
        and stream["id"] == row["id"]
        and origin["synthetic"] is True
        and origin["target_precision"] == "nvfp4"
        and stream["target_sha256"] == TARGET
        and origin["engine"] == "MuseGlimmerTextModel.sdpa"
        and origin["glimmer_writer_schema"] == "glimmer-bank-writing-v1"
        and stream["template_sha256"] == source["template_sha256"] == GLIMMER_TEMPLATE_SHA256,
        "expected verified synthetic NVFP4 TRAIN stream",
    )
    _require(
        0 < p == integer(source["input_tokens"]) <= n <= 8192
        and tokens[0] == 200000
        and all(0 <= t < GLIMMER_VOCAB_SIZE for t in tokens)
        and all(t < 200000 or t in GLIMMER_INTERIOR_CONTROL_IDS for t in tokens[p:])
        and stream["supervised_spans"] == [[p - 1, n - 1]]
        and canonical_identity({"tokens": tokens}) == stream["tokens_sha256"]
        and canonical_identity({"tokens": tokens[:p]}) == source["token_sha256"],
        "token identity or supervision boundary",
    )
    admit_same_purpose_identities(row, string(source["token_sha256"]), {}, set(), set())
    generated = list(tokens[p:])
    if origin["stop_type"] == "eos":
        terminal = integer(meta["terminal_id"])
        _require(terminal in GLIMMER_EOG_IDS and meta["stop_position"] == n, "terminal")
        generated.append(terminal)
    else:
        _require(
            origin["stop_type"] == "limit"
            and meta["terminal_id"] is None
            and meta["stop_position"] is None
            and len(generated) == origin["output_cap"],
            "stop type",
        )
    _require(
        0 < len(generated) <= integer(origin["output_cap"])
        and generated == meta["generated"]
        and meta["counts"]
        == {"a4": 156 * (1 + n - p), "embedding_rows": n, "fc": 0, "lm_head": len(generated)},
        "decisions or non-raw features",
    )
    return row, tokens, p


def _validate_labels(meta: Record, labels: dict[str, Tensor]) -> None:
    _, tokens, p = _metadata(meta)
    n = len(tokens)
    _require(
        set(labels) == {"tokens", *MASKS}
        and labels["tokens"].dtype == torch.int64
        and labels["tokens"].tolist() == list(tokens),
        "labels identity",
    )
    pos = torch.arange(n)
    expected = {name: torch.zeros(n, dtype=torch.bool) for name in MASKS}
    expected["answer"] = pos >= p
    expected["next_answer"] = (pos >= p - 1) & (pos < n - 1)
    expected["control"] = (pos >= p) & (labels["tokens"] >= 200000)
    cursor = p
    for raw in sequence(meta["messages"]):
        msg = record(raw)
        start, body = map(integer, sequence(msg["header"]))
        content, end = map(integer, sequence(msg["content"]))
        kind = string(msg["kind"])
        _require(
            start == cursor and start <= body == content <= end <= n and kind in KINDS,
            "message boundaries",
        )
        expected["routing"][start:body] = True
        expected[kind][body:end] = True
        if end < n:
            _require(msg["end"] == "eom" and tokens[end] == 200007, "message end")
            expected["routing"][end] = True
        cursor = end + int(end < n)
        _require(cursor > start, "empty message")
    _require(cursor == n, "message coverage")
    for key, value in expected.items():
        _require(
            labels[key].dtype == torch.bool and torch.equal(labels[key], value),
            f"invalid mask {key}",
        )


def pack_row(
    folder: Path, metadata: Record, labels: dict[str, Tensor], chunks: Iterable[Tensor]
) -> str:
    _validate_labels(metadata, labels)
    n = len(labels["tokens"])
    folder.parent.mkdir(parents=True, exist_ok=True)
    _require(not folder.exists() and not folder.is_symlink(), "output already exists")
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".pending-") as tmp:
        stage = Path(tmp) / "row"
        stage.mkdir()
        writer = codec.StreamingFusedInt8Writer(
            stage / FILES[2], tokens=n, hidden=WIDTH, ch_scale=FACTORS
        )
        raw = hashlib.sha256()
        try:
            for x in chunks:
                _require(
                    x.device.type == "cpu"
                    and x.dtype == torch.bfloat16
                    and x.is_contiguous()
                    and x.ndim == 2
                    and 0 < len(x) <= 64
                    and x.shape[1] == WIDTH,
                    "BF16 tap geometry",
                )
                raw.update(x.view(torch.uint8).numpy().tobytes())
                writer.write_chunk(x.float().numpy())
            _require(raw.hexdigest() == metadata["raw_sha256"], "raw tap digest")
            writer.finalize()
        except BaseException:
            writer.abort()
            raise
        data = canonical_json(metadata)
        _require(len(data) <= 1 << 20, "oversized metadata")
        atomic_write_bytes(stage / FILES[0], data)
        atomic_write_bytes(stage / FILES[1], save(labels))
        entry = {k: metadata[k] for k in ("index", "raw_sha256", "logits_sha256")}
        entry.update(length=n, files=[file_ref(stage / name, stage) for name in FILES])
        receipt = canonical_json(entry)
        atomic_write_bytes(stage / "receipt.json", receipt)
        stage.rename(folder)
        fsync_dir(folder.parent)
    return sha256_bytes(receipt)


def _row(folder: Path, receipt_sha256: str) -> tuple[Record, list[object]]:
    _require(
        not folder.is_symlink() and {p.name for p in folder.iterdir()} == {*FILES, "receipt.json"},
        "row inventory",
    )
    entry = record(parse_json(_verified(folder / "receipt.json", receipt_sha256, 4096).decode()))
    refs = sequence(entry["files"])
    _require(len(refs) == 3, "row files")
    meta = record(parse_json(_checked(folder, refs[0], FILES[0], 1 << 20).decode()))
    _, tokens, _ = _metadata(meta)
    _require(
        entry["length"] == len(tokens)
        and all(entry[k] == meta[k] for k in ("index", "raw_sha256", "logits_sha256")),
        "record binding",
    )
    return meta, refs


def read_row(
    folder: Path, receipt_sha256: str, *, stop: int | None = None, fixture_width: int | None = None
) -> tuple[Record, dict[str, Tensor]]:
    meta, refs = _row(folder, receipt_sha256)
    _, tokens, _ = _metadata(meta)
    n = len(tokens)
    end = n if stop is None else integer(stop)
    _require(0 < end <= n, "prefix")
    _require(fixture_width is None or 1 <= integer(fixture_width) <= 256, "synthetic width")
    labels = load(_checked(folder, refs[1], FILES[1], 17 * n + 4096))
    _validate_labels(meta, labels)
    path = folder / FILES[2]
    pin = record(refs[2])
    _require(
        pin["path"] == FILES[2]
        and integer(pin["bytes"]) == codec.encoded_byte_size(n, WIDTH)
        and not path.is_symlink()
        and path.is_file(),
        "packed size",
    )
    h = codec.CODEC_HEADER_STRUCT
    group_bytes = WIDTH // 128 * 2
    width = fixture_width or GLIMMER_HIDDEN_SIZE
    out = torch.zeros((n, 5 * width), dtype=torch.bfloat16)
    state = hashlib.sha256()
    with path.open("rb") as stream:

        def consume(count: int) -> bytes:
            data = stream.read(count)
            _require(len(data) == count, "truncated packed features")
            state.update(data)
            return data

        _require(consume(h.size) == h.pack(codec.CODEC_MAGIC, n, WIDTH, 128, 0), "codec header")
        factors = consume(WIDTH * 4)
        _require(sha256_bytes(factors) == SCALE_PIN, "factor identity")
        scales = consume(n * group_bytes)
        for start in range(0, n, 64):
            count = min(64, n - start)
            codes = consume(count * WIDTH)
            if start >= end:
                continue
            take = min(count, end - start)
            payload = (
                h.pack(codec.CODEC_MAGIC, take, WIDTH, 128, 0)
                + factors
                + scales[start * group_bytes : (start + take) * group_bytes]
                + codes[: take * WIDTH]
            )
            decoded = codec.decode_fused_int8_g128(
                payload,
                expected_tokens=take,
                expected_hidden=WIDTH,
                expected_scale_sha256=SCALE_PIN,
            )
            out[start : start + take].view(take, 5, width).copy_(
                decoded.view(take, 5, GLIMMER_HIDDEN_SIZE)[:, :, :width]
            )
        _require(not stream.read(1) and state.hexdigest() == pin["sha256"], "INT8 digest")
    labels["raw"] = out
    return meta, labels


@dataclass(frozen=True)
class Policy:
    min_labels: int = 15
    group_windows: int = 64
    piece_limit: int | None = None
    fixture_width: int | None = None
    slots: int = 16

    def __post_init__(self) -> None:
        _require(1 <= integer(self.min_labels) < integer(self.slots) <= 16, "label width")
        _require(1 <= integer(self.group_windows) <= 8192, "group size")
        if self.piece_limit is not None:
            _require(1 <= integer(self.piece_limit) <= self.group_windows, "piece limit")
        if self.fixture_width is not None:
            _require(1 <= integer(self.fixture_width) <= 256, "synthetic width")


@dataclass(frozen=True)
class PackedCorpus:
    rows: tuple[tuple[Path, str], ...]
    protected: frozenset[str]
    policy: Policy = field(default_factory=Policy)
    dataset_sha256: str = field(init=False)
    ends: tuple[int, ...] = field(init=False)
    seed: int = field(init=False, default=0)
    fusion_sha256: None = field(init=False, default=None)

    @property
    def slots(self) -> int:
        return self.policy.slots

    def __post_init__(self) -> None:
        ends = []
        total = 0
        identities: dict[str, tuple[str, bool]] = {}
        seen: set[str] = set()
        exclusions = set(self.protected)
        for folder, pin in self.rows:
            meta, _ = _row(folder, pin)
            row, tokens, prompt = _metadata(meta)
            admit_same_purpose_identities(
                row, string(record(row["source_row"])["token_sha256"]), identities, seen, exclusions
            )
            anchors = max(0, len(tokens) - prompt - self.policy.min_labels)
            total += (anchors + self.policy.group_windows - 1) // self.policy.group_windows
            ends.append(total)
        _require(total > 0, "no eligible anchors")
        object.__setattr__(self, "ends", tuple(ends))
        object.__setattr__(
            self,
            "dataset_sha256",
            canonical_identity(
                dict(
                    schema="glimmer-packed-train-v1",
                    rows=[pin for _, pin in self.rows],
                    policy=asdict(self.policy),
                    protected=sorted(exclusions),
                    taps=GLIMMER_GGUF_TAPS,
                    codec=codec.CODEC_DTYPE,
                )
            ),
        )

    @classmethod
    def open(
        cls, root: Path, complete_sha256: str, *, policy: Policy | None = None
    ) -> PackedCorpus:
        root = root.absolute()
        _require(
            not root.is_symlink()
            and not (root / "rows").is_symlink()
            and not (root / "shards").is_symlink(),
            "linked archive",
        )
        seal = record(
            parse_json(_verified(root / "complete.json", complete_sha256, 16 << 20).decode())
        )
        live = record(
            parse_json(_verified(root / "live.json", string(seal["live_sha256"]), 1 << 20).decode())
        )
        details = record(live["codec"])
        _require(
            live["schema"] == "glimmer-live-packed-synthetic-v1"
            and live["synthetic"] is True
            and live["isolation_certified"] is False
            and details["projection"] is False
            and details["factors_sha256"] == SCALE_PIN
            and details["group"] == 128
            and details["format"] == codec.CODEC_DTYPE
            and details["width"] == WIDTH,
            "packed contract",
        )
        spec = record(
            parse_json(
                _verified(
                    root / "specification.json", string(live["producer_sha256"]), 1 << 20
                ).decode()
            )
        )
        inputs = record(spec["inputs"])
        settings = record(spec["settings"])
        _require(
            spec["schema"] == "glimmer-official-direct-v1"
            and spec["target"] == TARGET
            and inputs["fixture"] is True
            and spec["isolation_certified"] is False
            and settings["features"] == "raw"
            and settings["hf_outputs"] == [i - 1 for i in GLIMMER_GGUF_TAPS],
            "writer contract",
        )
        _verified(root / "official-nvfp4.json", TARGET, 1 << 20)
        _checked(root, record(inputs["files"])["protection.json"], "protection.json", 64 << 20)
        first = integer(inputs["first"])
        count = integer(inputs["count"])
        _require(
            0 <= first and 0 < count == len(sequence(seal["rows"])) and first + count <= 10000,
            "row range",
        )
        rows = []
        ids = []
        run_sha = canonical_identity(spec)
        for index, entry in enumerate(sequence(seal["rows"]), first):
            folder = root / "rows" / f"{index:05d}"
            pin = sha256_bytes(canonical_json(entry))
            meta, _ = _row(folder, pin)
            _require(meta["index"] == index and meta["run_sha256"] == run_sha, "run identity")
            ids.append(string(record(meta["stream_row"])["id"]))
            rows.append((folder, pin))
        paths = []
        records = []
        for ordinal, (shard, receipt) in enumerate(
            zip(sequence(seal["shards"]), sequence(seal["shard_receipts"]), strict=True)
        ):
            stem = f"shards/streams-{ordinal:05d}"
            raw = _checked(root, shard, stem + ".json", 64 << 20)
            manifest = record(parse_json(raw.decode()))
            protection = record(record(inputs["files"])["protection.json"])
            _require(
                manifest["protection"] == protection | {"path": "../protection.json"},
                "exclusion binding",
            )
            records.extend(sequence(manifest["records"]))
            _checked(root, receipt, stem + ".receipt", 1 << 20)
            paths.append(root / (stem + ".json"))
        for (folder, pin), saved in zip(rows, records, strict=True):
            meta, _ = _row(folder, pin)
            _require(canonical_json(meta["stream_row"]) == canonical_json(saved), "stream binding")
        _, protected = locate_glimmer_streams(
            tuple(paths), tuple(ids), expected_target_sha256=TARGET
        )
        return cls(tuple(rows), frozenset(protected), policy or Policy())

    def __len__(self) -> int:
        return self.ends[-1]

    def sample(self, cursor: int) -> tuple[Capture, tuple[Window, ...], int | None]:
        _require(integer(cursor) >= 0, "negative cursor")
        group = cursor % len(self)
        ordinal = bisect_right(self.ends, group)
        before = self.ends[ordinal - 1] if ordinal else 0
        folder, pin = self.rows[ordinal]
        meta, _ = _row(folder, pin)
        row, tokens, prompt = _metadata(meta)
        first = prompt + (group - before) * self.policy.group_windows
        stop = min(first + self.policy.group_windows, len(tokens) - self.policy.min_labels)
        _, tensors = read_row(folder, pin, stop=stop - 1, fixture_width=self.policy.fixture_width)
        windows = tuple(Window(a, tokens[a + 1 : a + self.slots]) for a in range(first, stop))
        stream = record(row["stream"])
        mode = "sampled" if number(record(stream["origin"])["temperature"]) else "greedy"
        category = mode + ("-thinking" if stream["thinking"] else "-direct")
        capture = Capture(string(row["id"]), tokens, tensors["raw"], windows, False, None, category)
        return capture, windows, self.policy.piece_limit
