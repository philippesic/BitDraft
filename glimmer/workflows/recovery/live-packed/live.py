import argparse
import os
import stat
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import capture
import fixtures
import inputs
import numpy as np
import sealed_input as source
import store
import torch
from glimmer_writer import codec
from prompts import require
from safetensors.torch import save

from bitdraft.data.protection import (
    admit_same_purpose_identities,
    canonical_identity,
    protected_names,
)
from bitdraft.io import (
    atomic_write_bytes,
    canonical_json,
    file_ref,
    fsync_dir,
    read_json,
    sha256_bytes,
    sha256_file,
)

HERE = Path(__file__).resolve().parent
SHORT = "9285c5a6afca1b2f5d11c3b4a68177ae3d964c6988ad7c64adecdefacd48b362"
WIDTH = store.WIDTH["raw"]
ONES = np.ones(WIDTH, dtype="<f4")
PACKED = codec.RAW_5TAP_CODEC_FILENAME
LABELS, RECORD, RECEIPT = "labels.safetensors", "record.json", "receipt.json"
FILES = {PACKED, LABELS, RECORD, RECEIPT}
SEAL = "complete.json"
MIB = 1 << 20


def short02():
    runtime = inputs.runtime()
    require(
        sha256_file(Path(source.__file__))
        == "0f3216806ebeecaaabcc32d6ba894ff692c8a0c13442b64afab201b4da23c9f6",
        "source validator",
    )
    runtime["fixture"] = dict(suite="short", sha256=sha256_file(Path(fixtures.__file__)))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        data = fixtures.example(Path(tmp), 0, 4)
    spec = store.specification(data, runtime, inputs.packages(), "raw", "resident")
    require(
        sha256_bytes(canonical_json(spec)) == SHORT and data.pins["fixture"] is True, "short02 only"
    )
    return data, spec


def binding():
    return dict(
        schema="glimmer-live-packed-synthetic-v1",
        synthetic=True,
        isolation_certified=False,
        producer_sha256=SHORT,
        implementation={
            p.name: sha256_file(p) for p in (HERE / "live.py", HERE / "run", Path(source.__file__))
        },
        codec=dict(
            format=codec.CODEC_DTYPE,
            group=128,
            width=WIDTH,
            factors_sha256=sha256_bytes(ONES.tobytes()),
            input="bf16-to-fp32",
            projection=False,
        ),
    )


def checked(path, limit=MIB):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= limit,
        f"bad file {path}",
    )
    return path


def names(folder):
    return {p.name for p in source.directory(folder).iterdir()}


def put(path, value, writing, limit=MIB):
    require(len(value) <= limit, "file limit")
    if writing and not os.path.lexists(path):
        atomic_write_bytes(path, value)
    store.verify_equal(checked(path, limit), value)


def describe_live(engine, item, tok, i, spec, replay=None):
    start = monotonic()
    sample = engine.generate(item, "raw", replay=replay)
    seconds = monotonic() - start
    meta, tensors = store.describe(item, tok, i, spec, sample)
    raw = tensors.pop("raw")
    require(
        raw.is_contiguous() and raw.device.type == "cpu" and len(raw) <= source.MAX_POSITIONS,
        "raw geometry",
    )
    return meta, tensors, raw, seconds


def write_payload(stage, meta, labels, raw):
    require(
        set(labels) == {*source.MASKS, "tokens"} and labels["tokens"].dtype == torch.int64,
        "labels only",
    )
    require(all(labels[k].dtype == torch.bool for k in source.MASKS), "mask types")
    writer = codec.StreamingFusedInt8Writer(
        stage / PACKED, tokens=len(raw), hidden=WIDTH, ch_scale=ONES
    )
    blocks = 0
    try:
        for chunk in raw.split(64):
            writer.write_chunk(chunk.float().numpy())
            blocks += 1
        writer.finalize()
    except BaseException:
        writer.abort()
        raise
    atomic_write_bytes(stage / LABELS, save(labels))
    atomic_write_bytes(stage / RECORD, canonical_json(meta))
    return blocks


def read_row(folder, item, tok, i, spec, writing=False):
    require(names(folder) == (FILES - {RECEIPT} if writing else FILES), "row inventory")
    meta = read_json(checked(folder / RECORD))
    row = meta["stream_row"]
    p, n, made = source.check_record(meta, row, "raw", canonical_identity(spec), i)
    answer = meta["generated"]
    stopped = meta["terminal_id"] is not None
    require(stopped or made == item.cap, "early limit")
    for token in answer:
        capture.valid_token(token)
    expected = store.build_glimmer_stream_row(
        item,
        dict(tokens=answer, stop_type="eos" if stopped else "limit"),
        eog_ids=store.GLIMMER_EOG_IDS,
        forbidden_ids=store.GLIMMER_FORBIDDEN_ANSWER_IDS,
        target_sha256=inputs.TARGET,
        target_precision="nvfp4",
        draft_origin=dict(engine=capture.SETTINGS["engine"], synthetic=True),
    )
    require(canonical_json(row) == canonical_json(expected), "source binding")
    ids = row["stream"]["tokens"]
    require(
        stopped == (answer[-1] in store.GLIMMER_EOG_IDS)
        and not any(t in store.GLIMMER_EOG_IDS for t in answer[:-1]),
        "terminal decision",
    )
    messages, masks = capture.boundaries(item, ids, tok, stopped)
    counts = capture.counts(item, answer, "raw")
    require(
        canonical_json(meta)
        == canonical_json(
            dict(
                index=i,
                run_sha256=canonical_identity(spec),
                generated=answer,
                messages=messages,
                terminal_id=answer[-1] if stopped else None,
                stop_position=n if stopped else None,
                stream_row=expected,
                counts=counts,
                dispatch=capture.dispatch(item, counts),
                raw_sha256=meta["raw_sha256"],
                logits_sha256=meta["logits_sha256"],
            )
        ),
        "record or dispatch",
    )
    store.verify_equal(folder / RECORD, canonical_json(meta))
    labels = masks | {"tokens": torch.tensor(ids, dtype=torch.int64)}
    source.check_masks(labels, meta, SimpleNamespace(prompt=p, length=n))
    put(folder / LABELS, save(labels), False, 4096 + 17 * n)
    size = codec.encoded_byte_size(n, WIDTH)
    packed = checked(folder / PACKED, size)
    header = codec.CODEC_HEADER_STRUCT.pack(codec.CODEC_MAGIC, n, WIDTH, 128, 0) + ONES.tobytes()
    with packed.open("rb") as f:
        require(packed.stat().st_size == size and f.read(len(header)) == header, "packed layout")
    receipt = dict(
        index=i,
        length=n,
        raw_sha256=meta["raw_sha256"],
        logits_sha256=meta["logits_sha256"],
        files=[file_ref(folder / f, folder) for f in (RECORD, LABELS, PACKED)],
    )
    put(folder / RECEIPT, canonical_json(receipt), writing, 1536)
    return meta, receipt


def clear_partials(folder, allowed=()):
    for name in names(folder):
        if name.startswith(".tmp-") or name in allowed:
            checked(folder / name, codec.encoded_byte_size(source.MAX_POSITIONS, WIDTH)).unlink()
    fsync_dir(folder)


def finish(root, data, spec, manifest, rows, receipts, writing):
    parts = root / "shards"
    if writing:
        parts.mkdir(exist_ok=True)
        clear_partials(parts)
    expected = {
        f"streams-{j:05d}.{suffix}"
        for j in range((len(rows) + 99) // 100)
        for suffix in ("json", "receipt")
    }
    require(names(parts) <= expected, "shard inventory")
    for name in names(parts):
        checked(parts / name, 64 * MIB if name.endswith(".json") else 4096)
    shards = store.seal(root, data, spec, rows, writing)
    require(names(parts) == expected, "shard files")
    seal = dict(
        live_sha256=sha256_bytes(manifest),
        rows=receipts,
        shards=shards,
        shard_receipts=[file_ref(path, root) for path in sorted(parts.glob("*.receipt"))],
        decisions=sum(
            r["length"] - len(item.prompt) + int(rw["stream"]["origin"]["stop_type"] == "eos")
            for r, rw, item in zip(receipts, rows, data.items, strict=True)
        ),
        stored=sum(
            r["length"] - len(item.prompt) for r, item in zip(receipts, data.items, strict=True)
        ),
    )
    payload = canonical_json(seal)
    put(root / SEAL, payload, writing, 16 * MIB)
    return sha256_bytes(payload)


def run(root, data, spec, mode, pin=None, limit=None):
    require(
        sha256_bytes(canonical_json(spec)) == SHORT
        and spec["inputs"] == data.pins
        and sha256_bytes(data.exclusions) == data.pins["files"]["protection.json"]["sha256"],
        "source pin",
    )
    require(root.parent == HERE and root.name not in (".", ".."), "output path")
    manifest = canonical_json(binding())
    static = {
        "specification.json": canonical_json(spec),
        "live.json": manifest,
        "protection.json": data.exclusions,
        "official-nvfp4.json": canonical_json(spec["packages"][inputs.MODEL.name]["files"])[:-1],
    }
    gen = mode == "generate"
    replay = mode == "replay"
    planned = store.capacity(data, "raw")["planned_bytes"]
    active = None
    totals = Counter()
    with store.locked(root, gen):
        sealed = SEAL in names(root)
        writing = gen and not sealed
        if writing:
            store.check_budget(root, planned, store.GIB)
            fsync_dir(root.parent)
            clear_partials(root)
        required = {*static, "rows", "shards", SEAL}
        require(names(root) <= required and (writing or names(root) == required), "run inventory")
        if not writing:
            require(sha256_file(checked(root / SEAL, 16 * MIB)) == pin, "external seal")
        records = root / "rows"
        if writing and "rows" not in names(root):
            require(names(root) <= set(static) and pin is None, "unbound output")
            for name, value in static.items():
                put(root / name, value, True)
            records.mkdir()
            fsync_dir(root)
        for name, value in static.items():
            put(root / name, value, False)
        keys = [f"{i:05d}" for i in range(len(data.items))]
        existing = names(records)
        if writing and ".pending" in existing:
            pending = records / ".pending"
            require(
                all(n in FILES or n.startswith(".tmp-") for n in names(pending)),
                "foreign staging file",
            )
            clear_partials(pending, FILES)
            pending.rmdir()
            existing.remove(".pending")
        reused = len(existing)
        require(
            existing == set(keys[:reused])
            and (reused == len(keys) or (writing and "shards" not in names(root))),
            "prefix",
        )
        rows, receipts = [], []
        identities, seen = {}, set()
        protected = protected_names(root / "protection.json")

        def append(meta, receipt):
            row = meta["stream_row"]
            admit_same_purpose_identities(
                row, row["source_row"]["token_sha256"], identities, seen, protected
            )
            rows.append(row)
            receipts.append(receipt)

        def prefix():
            return sha256_bytes(manifest + canonical_json(receipts)) if receipts else None

        for i in range(reused):
            append(*read_row(records / keys[i], data.items[i], data.tokenizer, i, spec))
        if writing:
            require(pin == prefix(), "external prefix")
        else:
            require(
                finish(root, data, spec, manifest, rows, receipts, False) == pin, "seal mismatch"
            )
        todo = range(0 if replay else reused, len(keys))
        if todo:
            engine = capture.Engine("resident")
            active = monotonic()
        for i in todo:
            start = monotonic()
            path = records / keys[i]
            item = data.items[i]
            expected = read_json(path / RECORD)["generated"] if replay else None
            meta, labels, raw, seconds = describe_live(
                engine, item, data.tokenizer, i, spec, expected
            )
            if replay:
                store.verify_equal(path / RECORD, canonical_json(meta))
                store.verify_equal(path / LABELS, save(labels))
                store.verify_equal(
                    path / PACKED, codec.encode_fused_int8_g128(raw.float().numpy(), ONES)
                )
                blocks = 0
            else:
                stage = records / ".pending"
                stage.mkdir()
                blocks = write_payload(stage, meta, labels, raw)
                confirmed, receipt = read_row(stage, item, data.tokenizer, i, spec, True)
                require(canonical_json(confirmed) == canonical_json(meta), "readback")
                append(confirmed, receipt)
                fsync_dir(stage)
                stage.rename(path)
                fsync_dir(records)
            del labels, raw
            kept = meta["counts"]["embedding_rows"] - len(item.prompt)
            totals.update(
                meta["counts"] | meta["dispatch"] | dict(kept=kept, blocks=blocks, generated=1)
            )
            store.log(
                "row",
                index=i,
                mode=mode,
                counts=meta["counts"],
                dispatch=meta["dispatch"],
                kept=kept,
                blocks=blocks,
                prefix=prefix(),
                seconds=monotonic() - start,
                engine_seconds=seconds,
            )
            if limit and totals["generated"] == limit and i + 1 < len(keys):
                break
        complete = len(rows) == len(keys)
        result = (
            finish(root, data, spec, manifest, rows, receipts, True)
            if writing and complete
            else (pin if complete else prefix())
        )
        elapsed = monotonic() - active if active else 0
        store.log(
            "result",
            mode=mode,
            pid=os.getpid(),
            reused=reused,
            sealed=complete,
            pin=result,
            totals=totals,
            seconds=elapsed,
            kept_per_s=totals["kept"] / elapsed if elapsed else None,
            memory=capture.memory(),
        )
        return result


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        require(
            not any(
                part in path
                for part in (
                    "capture.safetensors",
                    "/synthetic/",
                    "/archives/",
                    "/packed-writer/banks/",
                    "/fast-writer/runs/",
                )
            ),
            "control access",
        )
        if args[2] & (os.O_WRONLY | os.O_RDWR):
            require(not path.endswith((".safetensors", ".bf16")), "tensor serialization")


if __name__ == "__main__":
    start = monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "generate", "replay", "verify"))
    parser.add_argument("name", choices=("short02", "restart"))
    parser.add_argument("--pin")
    parser.add_argument("--limit", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    require(args.limit is None or args.mode == "generate", "bound only generation")
    sys.addaudithook(guard)
    data, spec = short02()
    store.log("short02", spec=SHORT, prompts=[len(i.prompt) for i in data.items])
    if args.mode != "plan":
        run(HERE / args.name, data, spec, args.mode, args.pin, args.limit)
    store.log("session", seconds=monotonic() - start)
