import argparse
import hashlib
import os
import resource
import shutil
import time
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import archive
import torch
from audit import (
    FILES,
    FIXED,
    GIB,
    HERE,
    LABEL_HEADER,
    LABELS,
    MAX_N,
    MIB,
    PACKED,
    PER_TOKEN,
    PINS,
    RECEIPT,
    RECEIPT_LIMIT,
    RECORD,
    SEAL,
    SEAL_LIMIT,
    SPEC,
    WIDTH,
    capacity,
    check_metadata,
    check_row,
    checked,
    inventory,
    lock,
    metadata_limit,
    require,
    verify,
)
from glimmer_writer import codec
from safetensors.torch import save
from sealed_input import MASKS, Row, check_masks

from bitdraft.io import canonical_json, file_ref, fsync_dir, sha256_bytes

BANKS = HERE / "banks"
BLOCK = 64


def write(path: Path, data: bytes, limit: int):
    require(len(data) <= limit, f"size cap {path}")
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def publish(root, path, data, limit):
    tmp = root / ".part"
    write(tmp, data, limit)
    tmp.rename(path)
    fsync_dir(path.parent)
    if path.parent != root:
        fsync_dir(root)


def pack_row(stage: Path, row: Row, meta: dict, labels: dict, chunks: Iterable[torch.Tensor]):
    record = canonical_json(meta)
    require(
        0 < row.length <= MAX_N and sha256_bytes(record) == row.record_sha256, "record identity"
    )
    require(
        set(labels) == {*MASKS, "tokens"}
        and labels["tokens"].dtype == torch.int64
        and labels["tokens"].tolist() == meta["stream_row"]["stream"]["tokens"],
        "labels",
    )
    check_masks(labels, meta, row)
    writer = codec.StreamingFusedInt8Writer(
        stage / PACKED, tokens=row.length, hidden=WIDTH, ch_scale=archive.FACTORS
    )
    raw = hashlib.sha256()
    blocks = 0
    try:
        for x in chunks:
            require(
                x.device.type == "cpu"
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
                and x.ndim == 2
                and 0 < len(x) <= BLOCK
                and x.shape[1] == WIDTH,
                "tap geometry",
            )
            raw.update(x.view(torch.uint8).numpy())
            writer.write_chunk(x.float().numpy())
            blocks += 1
        require(raw.hexdigest() == row.raw_sha256 == meta["raw_sha256"], "raw tap replay")
        writer.finalize()
    except BaseException:
        writer.abort()
        raise
    write(stage / LABELS, save(labels), LABEL_HEADER + 17 * row.length)
    write(stage / RECORD, record, MIB)
    refs = [file_ref(stage / path, stage) for path in (PACKED, LABELS)]
    write(stage / RECEIPT, canonical_json(dict(source=asdict(row), files=refs)), RECEIPT_LIMIT)
    fsync_dir(stage)
    return blocks


def discard_partial(root):
    part = root / ".part"
    if os.path.lexists(part):
        checked(part, 64 * MIB).unlink()
    stage = root / ".pending"
    if os.path.lexists(stage):
        for name in inventory(stage):
            require(name in FILES or name.startswith(".tmp-"), "foreign staging file")
            checked(stage / name, FIXED + MAX_N * PER_TOKEN).unlink()
        stage.rmdir()
    fsync_dir(root)


def ensure_dir(path):
    path.mkdir(exist_ok=True)
    require(path.is_dir() and not path.is_symlink(), "bad directory")
    fsync_dir(path.parent)


def check_space(root, planned, committed):
    require(shutil.disk_usage(root).free >= planned - committed, "free space")


def initialize(root, run, pins, spec):
    origin = root / "origin"
    ensure_dir(origin)
    ensure_dir(origin / "shards")
    for name, pin in pins["origin"].items():
        limit = metadata_limit(name)
        if not os.path.lexists(origin / name):
            payload = checked(run.root / name, limit, pin).read_bytes()
            publish(root, origin / name, payload, limit)
    if not os.path.lexists(root / SPEC):
        publish(root, root / SPEC, spec, MIB)


def build(name, base=BANKS):
    pins = PINS[name]
    require(base.parent == HERE and base.name not in (".", ".."), "output path")
    run = archive.source(name)
    keys = [f"{row.index:05d}" for row in run.rows]
    spec = canonical_json(archive.specification(run))
    require(keys == list(pins["rows"]) and sha256_bytes(spec) == pins["spec"], "source binding")
    planned = sum(capacity(sum(r.length for r in run.rows), len(keys)).values())
    require(planned <= 5 * GIB, "fixture budget")
    ensure_dir(base)
    root = base / name
    ensure_dir(root)
    with lock(root, True), lock(run.root):
        names = inventory(root)
        sealed = SEAL in names
        existing = sorted(names.intersection(keys))
        require(existing == keys[: len(existing)], "non-contiguous prefix")
        if sealed:
            require(names == {*keys, SPEC, "origin", SEAL}, "sealed inventory")
            checked(root / SEAL, SEAL_LIMIT, pins["seal"])
        else:
            require(names <= {*keys, SPEC, "origin", ".pending", ".part"}, "unexpected entry")
            discard_partial(root)
            if not existing:
                check_space(root, planned, 0)
                initialize(root, run, pins, spec)
        check_metadata(root, pins)
        receipts = []
        blocks = 0
        committed = 0
        for i, (row, key) in enumerate(zip(run.rows, keys, strict=True)):
            folder = root / key
            pin = pins["rows"][key]
            if i < len(existing):
                receipt = check_row(folder, pin)
            else:
                check_space(root, planned, committed)
                stage = root / ".pending"
                stage.mkdir()
                meta = archive.record(run, row)
                _, tensors = run.read(i)
                raw = tensors.pop("raw")
                blocks += pack_row(stage, row, meta, tensors, raw.split(BLOCK))
                del raw, tensors
                receipt = check_row(stage, pin)
                stage.rename(folder)
                fsync_dir(root)
            require(receipt["source"] == asdict(row), "row binding")
            receipts.append(receipt)
            committed += sum(ref["bytes"] for ref in receipt["files"])
        seal = canonical_json(dict(specification_sha256=pins["spec"], rows=receipts))
        require(sha256_bytes(seal) == pins["seal"], "archive identity")
        if not sealed:
            check_space(root, planned, committed)
            publish(root, root / SEAL, seal, SEAL_LIMIT)
        print(
            name,
            "reused",
            len(existing),
            "encoded",
            len(keys) - len(existing),
            "blocks",
            blocks,
            "seal",
            pins["seal"],
        )
        return root


def replay(name, base=BANKS):
    root = base / name
    run = archive.source(name)
    blocks = 0
    with lock(root), lock(run.root):
        receipts = verify(root, name)
        for i, (row, receipt) in enumerate(zip(run.rows, receipts, strict=True)):
            folder = root / f"{row.index:05d}"
            meta = archive.record(run, row)
            require(
                (folder / RECORD).read_bytes() == canonical_json(meta)
                and receipt["source"] == asdict(row),
                "record replay",
            )
            _, tensors = run.read(i)
            raw = tensors.pop("raw")
            require((folder / LABELS).read_bytes() == save(tensors), "label replay")
            scales = PER_TOKEN - WIDTH
            with (folder / PACKED).open("rb") as f:
                for start in range(0, row.length, 37):
                    x = raw[start : start + 37]
                    data = codec.encode_fused_int8_g128(x.float().numpy(), archive.FACTORS)
                    mid = FIXED + len(x) * scales
                    f.seek(FIXED + start * scales)
                    require(f.read(len(x) * scales) == data[FIXED:mid], "scale replay")
                    f.seek(FIXED + row.length * scales + start * WIDTH)
                    require(f.read(len(x) * WIDTH) == data[mid:], "code replay")
                    blocks += 1
            del x, raw, tensors
    print(name, "replayed all records, labels, raw digests, scales and codes", blocks, "blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "replay"))
    parser.add_argument("name", choices=PINS)
    args = parser.parse_args()
    start = time.monotonic()
    (build if args.action == "build" else replay)(args.name)
    print(
        args.action,
        "seconds",
        round(time.monotonic() - start, 3),
        "peak RSS KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
