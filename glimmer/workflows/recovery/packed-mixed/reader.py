from dataclasses import dataclass
from pathlib import Path

import archive
import sealed_input as source
import torch
from archive import LABELS, PACKED, RECEIPT, SEAL, SPEC
from safetensors.torch import load
from sealed_input import directory, locked, regular, require
from train_input import TrainingCorpus

from bitdraft.data.protection import canonical_identity
from bitdraft.io import (
    canonical_json,
    file_ref,
    integer,
    parse_json,
    read_json,
    sha256_bytes,
    sha256_file,
)
from bitdraft.model.weights import fusion_identity

HERE = Path(__file__).resolve().parent
BANK = HERE / "mixed01"
LIVE = "b75eae13fbc06398ff1f353cb1f4a3324341821797e2731eccbb720b8f14159b"
PRODUCER = "4021a854ad1c6643d4831ba089f0868452f7da3345067f33f6d5b75e3af84e5f"
RECORD = "record.json"


@dataclass(frozen=True)
class Row:
    index: int
    prompt: int
    length: int
    category: str


def inventory(folder: Path, names: set[str]):
    entries = tuple(directory(folder).iterdir())
    require({p.name for p in entries} == names, "inventory")
    for p in entries:
        require(
            not p.is_symlink() and (p.is_dir() or (p.is_file() and p.stat().st_nlink == 1)),
            "linked or special entry",
        )


def committed(root: Path):
    payload = regular(root / SEAL, 16 << 20).read_bytes()
    require(sha256_bytes(payload) == LIVE, "live seal")
    return parse_json(payload.decode())


def checked_row(root: Path, entry: dict):
    folder = directory(root / "rows") / f"{entry['index']:05d}"
    inventory(folder, {RECORD, LABELS, PACKED, RECEIPT})
    require(regular(folder / RECEIPT, 1536).read_bytes() == canonical_json(entry), "receipt")
    record, labels, packed = entry["files"]
    require([p["path"] for p in entry["files"]] == [RECORD, LABELS, PACKED], "payload names")
    meta = parse_json(archive.checked_file(folder / RECORD, record).decode())
    return folder, meta, labels, packed


def index(root: Path):
    inventory(
        root, {SPEC, SEAL, "live.json", "official-nvfp4.json", "protection.json", "rows", "shards"}
    )
    seal = committed(root)
    require(sha256_file(regular(root / "live.json")) == seal["live_sha256"], "manifest")
    live = read_json(root / "live.json")
    require(
        live["schema"] == "glimmer-live-packed-synthetic-v1"
        and live["synthetic"] is True
        and live["isolation_certified"] is False
        and live["codec"]["projection"] is False,
        "live contract",
    )
    require(sha256_file(regular(root / SPEC)) == live["producer_sha256"] == PRODUCER, "producer")
    identity = canonical_identity(read_json(root / SPEC))
    kind, first, count, _ = source.check_spec(root, seal | dict(run_sha256=identity))
    require(kind == "raw", "five raw taps required")
    inventory(root / "rows", {f"{i:05d}" for i in range(first, first + count)})
    parts = seal["shards"] + seal["shard_receipts"]
    inventory(root / "shards", {Path(p["path"]).name for p in parts})
    for pin in parts:
        require(file_ref(regular(root / pin["path"], 64 << 20), root) == pin, "shard")
    streams = [row for pin in seal["shards"] for row in read_json(root / pin["path"])["records"]]
    rows = []
    decisions = 0
    for i, (entry, stream) in enumerate(zip(seal["rows"], streams, strict=True), first):
        folder, meta, labels, packed = checked_row(root, entry)
        p, n, made = source.check_record(meta, stream, kind, identity, i)
        require(
            entry["index"] == i
            and entry["length"] == n
            and entry["logits_sha256"] == meta["logits_sha256"]
            and entry["raw_sha256"] == meta["raw_sha256"],
            "identity",
        )
        require(
            packed["bytes"] == archive.codec.encoded_byte_size(n, archive.WIDTH)
            and labels["bytes"] <= 17 * n + 4096,
            "geometry",
        )
        for pin in (labels, packed):
            require(file_ref(regular(folder / pin["path"], pin["bytes"]), folder) == pin, "payload")
        mode = "sampled" if stream["stream"]["origin"]["temperature"] else "greedy"
        category = mode + ("-thinking" if stream["stream"]["thinking"] else "-direct")
        rows.append(Row(i, p, n, category))
        decisions += made
    require(
        seal["decisions"] == decisions and seal["stored"] == sum(r.length - r.prompt for r in rows),
        "totals",
    )
    return tuple(rows)


class LiveArchive:
    kind = "raw"
    complete_sha256 = LIVE

    def __init__(self, root: Path = BANK):
        self.root = root.absolute()
        with locked(self.root):
            self.rows = index(self.root)

    def read(self, ordinal: int, *, stop: int | None = None, width: int | None = None):
        require(0 <= integer(ordinal) < len(self.rows), "ordinal")
        require(width is None or 1 <= integer(width) <= 256, "synthetic width")
        row = self.rows[ordinal]
        with locked(self.root):
            entry = committed(self.root)["rows"][ordinal]
            folder, meta, labels, packed = checked_row(self.root, entry)
            tensors = load(archive.checked_file(folder / LABELS, labels))
            stream = meta["stream_row"]
            require(
                set(tensors) == {*source.MASKS, "tokens"}
                and tensors["tokens"].dtype == torch.int64
                and tensors["tokens"].tolist() == stream["stream"]["tokens"],
                "labels",
            )
            source.check_masks(tensors, meta, row)
            tensors["raw"] = archive.decode(
                folder / PACKED,
                packed,
                row.length,
                row.length if stop is None else integer(stop),
                width,
            )
            return stream["id"], tensors


@dataclass(frozen=True)
class LiveCorpus(TrainingCorpus):
    run: LiveArchive
    projection_sha256: str | None = None

    def __post_init__(self):
        require(
            type(self.run) is LiveArchive and self.policy.storage == "int8", "live raw INT8 only"
        )
        super().__post_init__()
        if self.projection_sha256 is not None:
            source.digest(self.projection_sha256)
        identity = dict(
            adapter=self.dataset_sha256,
            reader=sha256_file(Path(__file__)),
            decoder=sha256_file(Path(archive.__file__)),
            projection=self.projection_sha256,
        )
        object.__setattr__(self, "dataset_sha256", canonical_identity(identity))

    sample = archive.PackedCorpus.sample

    def trainer(self, model, config):
        require(
            self.projection_sha256 is not None
            and model.fusion.operand.device.type == "cpu"
            and fusion_identity(model.fusion.operand) == self.projection_sha256,
            "projection pin",
        )
        return super().trainer(model, config)
