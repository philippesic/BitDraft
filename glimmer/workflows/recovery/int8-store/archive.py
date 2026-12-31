from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import tempfile
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from glimmer_writer import codec
from glimmer_writer.spec import GLIMMER_GGUF_TAPS, GLIMMER_HIDDEN_SIZE
from safetensors.torch import load, save
from sealed_input import (
    ASSISTANT,
    MASKS,
    TARGET,
    Row,
    SealedRun,
    check_masks,
    digest,
    directory,
    locked,
    regular,
    require,
)
from train_input import TrainingCorpus, make_windows

from bitdraft.data.protection import canonical_identity
from bitdraft.io import (
    atomic_write_bytes,
    canonical_json,
    file_ref,
    fsync_dir,
    integer,
    parse_json,
    read_json,
    sha256_bytes,
    sha256_file,
)
from bitdraft.model.weights import fusion_identity
from bitdraft.train.dataset import Capture

HERE = Path(__file__).resolve().parent
SOURCES = {
    "short02": "0431d4739b501647fea3cba6602aaa0ca7bb52ca66ff3006ea20802179e8fb84",
    "mixed01": "66726708a3b4282ff2cc327f513ce859292a492bb73546dfdb816a0fafb1ef4e",
}
PINS = {
    "short02": "de9d79070ac20198f28edcc7e16cacf2575ae1cf8c110ada74d98ac45a260d62",
    "mixed01": "a9ea76ae24df7828309b06abedc5f43046615ee8a249b695e95ec7c0322855f6",
}
WIDTH = 5 * GLIMMER_HIDDEN_SIZE
BLOCK = 64
FACTORS = np.ones(WIDTH, dtype="<f4")
SCALE_PIN = sha256_bytes(FACTORS.tobytes())
PACKED = codec.RAW_5TAP_CODEC_FILENAME
LABELS = "labels.safetensors"
RECEIPT = "receipt.json"
SEAL = "complete.json"
SPEC = "specification.json"


def source(name: str) -> SealedRun:
    require(name in SOURCES, "only pinned synthetic fixtures")
    root = directory(directory(HERE.parent / "fast-writer") / "synthetic") / name
    run = SealedRun.open(root, SOURCES[name])
    require(run.kind == "raw", "raw only")
    return run


def specification(run: SealedRun) -> dict:
    return dict(
        schema="glimmer-int8-raw-synthetic-v1",
        synthetic=True,
        isolation_certified=False,
        complete_sha256=run.complete_sha256,
        specification_sha256=sha256_file(run.root / SPEC),
        target=TARGET,
        assistant=ASSISTANT,
        precision="nvfp4",
        features="raw",
        projection=dict(
            applied=False,
            fusion_sha256=None,
            hf_outputs=[1, 13, 25, 37, 49],
            gguf_taps=list(GLIMMER_GGUF_TAPS),
            tap_width=GLIMMER_HIDDEN_SIZE,
        ),
        codec=dict(
            format=codec.CODEC_DTYPE,
            group=128,
            width=WIDTH,
            factors="ones",
            scale_sha256=SCALE_PIN,
            source_sha256=sha256_file(Path(codec.__file__)),
            input="bf16-to-fp32",
            decode="fp16-to-bf16",
        ),
    )


def checked_file(path: Path, pin: dict) -> bytes:
    size = integer(pin["bytes"])
    data = regular(path, size).read_bytes()
    require(len(data) == size and sha256_bytes(data) == pin["sha256"], f"digest {path.name}")
    return data


def record(run: SealedRun, row: Row) -> dict:
    folder = directory(directory(run.root / "rows") / f"{row.index:05d}")
    data = regular(folder / "record.json").read_bytes()
    require(sha256_bytes(data) == row.record_sha256, "record digest")
    return parse_json(data.decode())


def write_row(run: SealedRun, ordinal: int, folder: Path) -> None:
    row = run.rows[ordinal]
    _, tensors = run.read(ordinal)
    x = tensors.pop("raw")
    staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=folder.parent))
    writer = codec.StreamingFusedInt8Writer(
        staging / PACKED, tokens=row.length, hidden=WIDTH, ch_scale=FACTORS
    )
    try:
        for block in x.split(BLOCK):
            writer.write_chunk(block.float().numpy())
        writer.finalize()
    except BaseException:
        writer.abort()
        raise
    atomic_write_bytes(staging / LABELS, save(tensors))
    receipt = dict(
        source=asdict(row), files=[file_ref(staging / f, staging) for f in (PACKED, LABELS)]
    )
    atomic_write_bytes(staging / RECEIPT, canonical_json(receipt))
    staging.rename(folder)
    fsync_dir(folder.parent)


def receipt_at(folder: Path, row: Row) -> dict:
    require({p.name for p in directory(folder).iterdir()} == {RECEIPT, PACKED, LABELS}, "row files")
    receipt = read_json(regular(folder / RECEIPT))
    require(canonical_json(receipt["source"]) == canonical_json(asdict(row)), "row identity")
    packed, labels = receipt["files"]
    require(
        packed["path"] == PACKED
        and labels["path"] == LABELS
        and integer(packed["bytes"]) == codec.encoded_byte_size(row.length, WIDTH)
        and 0 < integer(labels["bytes"]) <= 17 * row.length + 4096,
        "row geometry",
    )
    for pin in (packed, labels):
        digest(pin["sha256"])
        path = regular(folder / pin["path"], pin["bytes"])
        require(path.stat().st_size == pin["bytes"], "payload size")
    return receipt


def inventory(root: Path, run: SealedRun, spec: bytes) -> bytes:
    allowed = {SPEC, SEAL, *(f"{r.index:05d}" for r in run.rows)}
    for path in root.iterdir():
        require(
            not path.is_symlink()
            and (path.name in allowed or path.name.startswith((".pending-", ".tmp-"))),
            "unexpected store entry",
        )
    require(regular(root / SPEC).read_bytes() == spec, "specification identity")
    rows = [receipt_at(root / f"{row.index:05d}", row) for row in run.rows]
    return canonical_json(dict(specification_sha256=sha256_bytes(spec), rows=rows))


def location(name: str, base: Path) -> Path:
    require(name in SOURCES and base.parent == HERE and base.name not in ("..", "."), "store path")
    return directory(base) / name


def build(name: str, *, base: Path = HERE / "archives", max_new: int | None = None):
    run = source(name)
    require(base.parent == HERE and base.name not in ("..", "."), "store path")
    base.mkdir(exist_ok=True)
    root = location(name, base)
    root.mkdir(exist_ok=True)
    fd = os.open(directory(root), os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with locked(run.root):
            spec = canonical_json(specification(run))
            committed = (root / SEAL).exists()
            if not (root / SPEC).exists():
                require(not any(root.iterdir()), "unbound archive")
                atomic_write_bytes(root / SPEC, spec)
            require(regular(root / SPEC).read_bytes() == spec, "specification identity")
            new = 0
            for i, row in enumerate(run.rows):
                folder = root / f"{row.index:05d}"
                require(not folder.is_symlink(), "linked row")
                if folder.exists():
                    receipt = receipt_at(folder, row)
                    for pin in receipt["files"]:
                        require(
                            sha256_file(folder / pin["path"]) == pin["sha256"], "payload digest"
                        )
                    capture = run.root / "rows" / folder.name / "capture.safetensors"
                    require(
                        sha256_file(regular(capture, row.size)) == row.capture_sha256,
                        "capture digest",
                    )
                else:
                    require(not committed, "missing committed row")
                    if max_new is not None and new >= max_new:
                        return None
                    write_row(run, i, folder)
                    new += 1
            payload = inventory(root, run, spec)
            pin = sha256_bytes(payload)
            require(pin == PINS[name], "untrusted archive identity")
            if not committed:
                atomic_write_bytes(root / SEAL, payload)
            require(regular(root / SEAL, 16 << 20).read_bytes() == payload, "archive seal")
            return pin
    finally:
        os.close(fd)


def decode(path: Path, pin: dict, length: int, stop: int, width: int | None):
    require(0 < stop <= length, "prefix")
    header = codec.CODEC_HEADER_STRUCT
    group_bytes = WIDTH // 128 * 2
    with regular(path, pin["bytes"]).open("rb") as data:
        state = hashlib.sha256()

        def consume(size: int) -> bytes:
            value = data.read(size)
            require(len(value) == size, "truncated INT8 payload")
            state.update(value)
            return value

        require(
            consume(header.size) == header.pack(codec.CODEC_MAGIC, length, WIDTH, 128, 0),
            "codec header",
        )
        factors = consume(WIDTH * 4)
        require(sha256_bytes(factors) == SCALE_PIN, "factor identity")
        scales = consume(length * group_bytes)
        out = torch.zeros((length, WIDTH if width is None else 5 * width), dtype=torch.bfloat16)
        for start in range(0, length, BLOCK):
            count = min(BLOCK, length - start)
            codes = consume(count * WIDTH)
            if start >= stop:
                continue
            take = min(count, stop - start)
            payload = (
                header.pack(codec.CODEC_MAGIC, take, WIDTH, 128, 0)
                + factors
                + scales[start * group_bytes : (start + take) * group_bytes]
                + codes[: take * WIDTH]
            )
            block = codec.decode_fused_int8_g128(
                payload,
                expected_tokens=take,
                expected_hidden=WIDTH,
                expected_scale_sha256=SCALE_PIN,
            )
            dest = out[start : start + take]
            if width is None:
                dest.copy_(block)
            else:
                dest.view(take, 5, width).copy_(
                    block.view(take, 5, GLIMMER_HIDDEN_SIZE)[:, :, :width]
                )
        require(not data.read(1) and state.hexdigest() == pin["sha256"], "INT8 digest")
        return out


class Archive:
    kind = "raw"

    def __init__(self, name: str, *, base: Path = HERE / "archives"):
        self.source = source(name)
        self.root = location(name, base)
        self.rows = self.source.rows
        self.complete_sha256 = self.source.complete_sha256
        self.pin = PINS[name]
        with locked(self.root):
            payload = regular(self.root / SEAL, 16 << 20).read_bytes()
            require(sha256_bytes(payload) == self.pin, "archive seal")
            require(
                inventory(self.root, self.source, canonical_json(specification(self.source)))
                == payload,
                "archive identity",
            )
            self.receipts = tuple(parse_json(payload.decode())["rows"])

    def read(self, ordinal: int, *, stop: int | None = None, width: int | None = None):
        require(0 <= integer(ordinal) < len(self.rows), "ordinal")
        require(width is None or 1 <= integer(width) <= 256, "synthetic width")
        row = self.rows[ordinal]
        folder = self.root / f"{row.index:05d}"
        with locked(self.root), locked(self.source.root):
            receipt = self.receipts[ordinal]
            require(
                regular(directory(folder) / RECEIPT).read_bytes() == canonical_json(receipt),
                "receipt changed",
            )
            packed, labels = receipt["files"]
            tensors = load(checked_file(folder / LABELS, labels))
            meta = record(self.source, row)
            stream = meta["stream_row"]
            ids = tensors["tokens"]
            require(
                set(tensors) == {*MASKS, "tokens"}
                and ids.dtype == torch.int64
                and ids.tolist() == stream["stream"]["tokens"],
                "labels identity",
            )
            check_masks(tensors, meta, row)
            tensors["raw"] = decode(
                folder / PACKED,
                packed,
                row.length,
                row.length if stop is None else integer(stop),
                width,
            )
            return stream["id"], tensors

    def verify_all(self):
        for i in range(len(self.rows)):
            self.read(i)


@dataclass(frozen=True)
class PackedCorpus(TrainingCorpus):
    run: Archive
    projection_sha256: str | None = None

    def __post_init__(self):
        require(type(self.run) is Archive and self.policy.storage == "int8", "packed raw INT8 only")
        super().__post_init__()
        if self.projection_sha256 is not None:
            digest(self.projection_sha256)
        identity = dict(
            adapter=self.dataset_sha256,
            archive=self.run.pin,
            reader=sha256_file(Path(__file__)),
            projection=self.projection_sha256,
        )
        object.__setattr__(self, "dataset_sha256", canonical_identity(identity))

    def sample(self, cursor: int):
        require(integer(cursor) >= 0, "negative cursor")
        group = cursor % len(self)
        ordinal = bisect_right(self.ends, group)
        row = self.run.rows[ordinal]
        before = self.ends[ordinal - 1] if ordinal else 0
        first = row.prompt + (group - before) * self.policy.group_windows
        stop = min(first + self.policy.group_windows, row.length - self.policy.min_labels)
        name, tensors = self.run.read(ordinal, stop=stop - 1, width=self.policy.fixture_width)
        tokens = tuple(tensors["tokens"].tolist())
        windows = make_windows(tokens, tensors["answer"], tensors["next_answer"], first, stop)
        capture = Capture(name, tokens, tensors["raw"], windows, False, None, row.category)
        return capture, windows, self.policy.piece_limit

    def trainer(self, model, config):
        require(
            self.projection_sha256 is not None
            and model.fusion.operand.device.type == "cpu"
            and fusion_identity(model.fusion.operand) == self.projection_sha256,
            "independent projection pin required",
        )
        return super().trainer(model, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("name", choices=tuple(SOURCES))
    args = parser.parse_args()
    start = perf_counter()
    if args.action == "build":
        print("seal", build(args.name))
    else:
        archive = Archive(args.name)
        archive.source.verify_all()
        archive.verify_all()
    print(args.action, args.name, "seconds", round(perf_counter() - start, 4))
