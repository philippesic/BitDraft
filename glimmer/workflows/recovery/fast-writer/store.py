import fcntl
import hashlib
import json
import os
import re
import shutil
import time
from contextlib import contextmanager

import torch
from capture import SETTINGS, boundaries, counts, dispatch, memory, raw_bytes, valid_token
from glimmer_writer.replay import locate_glimmer_streams
from glimmer_writer.spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_FORBIDDEN_ANSWER_IDS,
    GLIMMER_TEMPLATE_SHA256,
)
from glimmer_writer.writer import WRITER_SCHEMA, build_glimmer_stream_row
from inputs import TARGET
from prompts import MODEL, require
from safetensors.torch import load_file, save_file

from bitdraft.data.protection import canonical_identity
from bitdraft.data.streams import provenance, shard_binding
from bitdraft.io import (
    atomic_write_bytes,
    canonical_json,
    file_ref,
    fsync_dir,
    read_json,
    sha256_bytes,
)

WIDTH = dict(raw=33280, fused=6656)
GIB = 2**30


def log(event, **kwargs):
    print(event, json.dumps(kwargs, sort_keys=True), flush=True)


def specification(data, runtime, packages, features, head):
    return dict(
        schema="glimmer-official-direct-v1",
        target=TARGET,
        inputs=data.pins,
        isolation_certified=False,
        settings=SETTINGS | dict(head=head, features=features),
        packages=packages,
        runtime=runtime,
    )


def capacity(data, features):
    items = data.items
    positions = sum(len(i.prompt) + i.cap for i in items)
    overhead = (
        len(data.exclusions)
        + 2**20
        + sum(512 * 1024 + 4 * len(canonical_json(i.row)) for i in items)
    )
    return dict(
        positions=positions,
        max_decisions=sum(i.cap for i in items),
        feature_bytes=positions * 2 * WIDTH[features],
        planned_bytes=positions * 2 * WIDTH[features] + overhead,
    )


def check_budget(folder, planned, budget, used=0):
    require(planned <= budget, "planned storage exceeds budget")
    require(
        shutil.disk_usage(folder).free >= max(0, planned - used) + 2 * GIB,
        "insufficient space with 2 GiB reserve",
    )


def verify_equal(path, payload):
    require(
        path.is_file() and not path.is_symlink() and path.read_bytes() == payload,
        f"missing or changed {path}",
    )


def publish(path, payload, writing):
    if writing and not path.exists() and not path.is_symlink():
        atomic_write_bytes(path, payload)
    verify_equal(path, payload)


@contextmanager
def locked(folder, writing):
    if writing:
        folder.mkdir(exist_ok=True)
    require(folder.is_dir() and not folder.is_symlink(), "invalid run directory")
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def describe(item, tok, index, spec, sample):
    answer = sample.generated
    require(isinstance(answer, list) and 0 < len(answer) <= item.cap, "invalid answer length")
    for token in answer:
        valid_token(token)
    stopped = answer[-1] in GLIMMER_EOG_IDS
    require(stopped or len(answer) == item.cap, "early limit")
    features = spec["settings"]["features"]
    require(sample.counts == counts(item, answer, features), "execution witness missing")
    require(
        canonical_json(sample.dispatch) == canonical_json(dispatch(item, sample.counts)),
        "dispatch witness missing",
    )
    row = build_glimmer_stream_row(
        item,
        dict(tokens=answer, stop_type="eos" if stopped else "limit"),
        eog_ids=GLIMMER_EOG_IDS,
        forbidden_ids=GLIMMER_FORBIDDEN_ANSWER_IDS,
        target_sha256=TARGET,
        target_precision="nvfp4",
        draft_origin=dict(engine=SETTINGS["engine"], synthetic=spec["inputs"]["fixture"]),
    )
    stream = row["stream"]
    ids = stream["tokens"]
    messages, masks = boundaries(item, ids, tok, stopped)
    require(
        len(ids) == sample.counts["embedding_rows"]
        and stream["supervised_spans"] == [[len(item.prompt) - 1, len(ids) - 1]],
        "bad span",
    )
    x = sample.feature
    require(
        x.shape == (len(ids), WIDTH[features])
        and x.dtype == torch.bfloat16
        and torch.isfinite(x).all().item(),
        "feature shape, dtype or values",
    )
    for digest in (sample.raw_sha256, sample.logits_sha256):
        require(re.fullmatch("[0-9a-f]{64}", digest), "invalid capture digest")
    if features == "raw":
        require(
            hashlib.sha256(raw_bytes(x)).hexdigest() == sample.raw_sha256, "tap digest mismatch"
        )
    tensors = masks | {features: x, "tokens": torch.tensor(ids, dtype=torch.int64)}
    meta = dict(
        index=index,
        run_sha256=canonical_identity(spec),
        generated=answer,
        messages=messages,
        terminal_id=answer[-1] if stopped else None,
        stop_position=len(ids) if stopped else None,
        stream_row=row,
        counts=sample.counts,
        dispatch=sample.dispatch,
        raw_sha256=sample.raw_sha256,
        logits_sha256=sample.logits_sha256,
    )
    return meta, tensors


def write_row(path, meta, tensors):
    temp = path.parent / ".pending"
    temp.mkdir()
    payload = temp / "capture.safetensors"
    save_file(tensors, payload)
    with payload.open("rb") as f:
        os.fsync(f.fileno())
    atomic_write_bytes(temp / "record.json", canonical_json(meta))
    atomic_write_bytes(
        temp / "receipt.json",
        canonical_json([file_ref(temp / name, temp) for name in ("record.json", payload.name)]),
    )
    temp.rename(path)
    fsync_dir(path.parent)


def load_row(path, item, tok, index, spec):
    from capture import Sample

    require(
        not path.is_symlink()
        and {p.name for p in path.iterdir()}
        == {"record.json", "receipt.json", "capture.safetensors"}
        and not any(p.is_symlink() for p in path.iterdir()),
        "unexpected row files",
    )
    refs = [file_ref(path / name, path) for name in ("record.json", "capture.safetensors")]
    verify_equal(path / "receipt.json", canonical_json(refs))
    meta = read_json(path / "record.json")
    tensors = load_file(path / "capture.safetensors")
    value = tensors[spec["settings"]["features"]]
    sample = Sample(
        meta["generated"],
        value,
        meta["raw_sha256"],
        meta["logits_sha256"],
        meta["counts"],
        meta["dispatch"],
    )
    expected, arrays = describe(item, tok, index, spec, sample)
    verify_equal(path / "record.json", canonical_json(expected))
    require(
        arrays.keys() == tensors.keys()
        and all(
            tensors[k].dtype == v.dtype and torch.equal(v, tensors[k]) for k, v in arrays.items()
        ),
        "mask or stream drift",
    )
    return meta, refs, value


def seal(folder, data, spec, rows, writing):
    parts = folder / "shards"
    if writing:
        parts.mkdir(exist_ok=True)
    require(parts.is_dir() and not parts.is_symlink(), "invalid shards directory")
    paths = []
    for offset in range(0, len(rows), 100):
        batch = rows[offset : offset + 100]
        ids = [row["id"] for row in batch]
        path = parts / f"streams-{offset // 100:05d}.json"
        payload = canonical_json(
            dict(
                schema="token-stream-bank-v1",
                glimmer_writer_schema=WRITER_SCHEMA,
                skipped=[],
                target_sha256=TARGET,
                target_precision="nvfp4",
                template_sha256=GLIMMER_TEMPLATE_SHA256,
                protection=data.pins["files"]["protection.json"] | dict(path="../protection.json"),
                records=batch,
                provenance={
                    it.row["id"]: provenance(it.row) | dict(reasoning_effort=it.reasoning_effort)
                    for it in data.items[offset : offset + 100]
                },
            )
        )
        receipt = dict(
            binding=shard_binding(spec, ids),
            shard=dict(path=path.name, bytes=len(payload), sha256=sha256_bytes(payload)),
        )
        publish(path.with_suffix(".receipt"), canonical_json(receipt), writing)
        publish(path, payload, writing)
        paths.append(path)
    require(
        {p for p in parts.iterdir() if not p.name.startswith(".tmp-")}
        == set(paths) | {p.with_suffix(".receipt") for p in paths},
        "unexpected shards",
    )
    found, _ = locate_glimmer_streams(
        tuple(paths), tuple(i.row["id"] for i in data.items), expected_target_sha256=TARGET
    )
    require(
        all(list(found[r["id"]].tokens) == r["stream"]["tokens"] for r in rows),
        "reloaded stream mismatch",
    )
    return [file_ref(path, folder) for path in paths]


def run(folder, data, spec, action, budget, factory=None, max_new=None):
    require(max_new is None or (action == "generate" and max_new > 0), "invalid row bound")
    writing = action == "generate"
    replay = action == "replay"
    features = spec["settings"]["features"]
    plan = capacity(data, features)
    if writing:
        require(plan["planned_bytes"] <= budget, "planned storage exceeds budget")
    start = time.monotonic()
    first = data.pins["first"]
    with locked(folder, writing):
        path = folder / "specification.json"
        if not path.exists():
            require(
                not any(p for p in folder.iterdir() if not p.name.startswith(".tmp-")),
                "unbound directory",
            )
        if writing and not path.exists():
            check_budget(folder, plan["planned_bytes"], budget)
        publish(path, canonical_json(spec), writing)
        publish(folder / "protection.json", data.exclusions, writing)
        publish(
            folder / "official-nvfp4.json",
            canonical_json(spec["packages"][MODEL.name]["files"])[:-1],
            writing,
        )
        records = folder / "rows"
        if writing:
            records.mkdir(exist_ok=True)
        require(records.is_dir() and not records.is_symlink(), "missing rows")
        pending = records / ".pending"
        if pending.exists() and writing:
            require(not pending.is_symlink(), "invalid staging directory")
            shutil.rmtree(pending)
        paths = [records / f"{i:05d}" for i in range(first, first + len(data.items))]
        existing = sorted(records.iterdir())
        require(existing == paths[: len(existing)], "non-contiguous rows or unexpected files")
        sealed = (folder / "complete.json").exists()
        require(len(existing) == len(paths) or (writing and not sealed), "missing committed rows")
        if writing:
            used = sum(p.stat().st_size for d in existing for p in d.iterdir())
            check_budget(folder, plan["planned_bytes"], budget, used)
        rows, receipts = [], []
        engine = None
        new = decisions = stored = 0
        active_since = None
        current_stored = 0
        for i, (item, path) in enumerate(zip(data.items, paths, strict=True), first):
            before = time.monotonic()
            missing = not path.exists()
            if missing and max_new is not None and new >= max_new:
                seconds = time.monotonic() - active_since
                log(
                    "bounded",
                    committed=len(rows),
                    remaining=len(paths) - len(rows),
                    seconds=seconds,
                    stored=current_stored,
                    stored_per_s=current_stored / seconds,
                    memory=memory(),
                )
                return False
            if missing or replay:
                log(
                    "begin",
                    index=i,
                    prompt=len(item.prompt),
                    cap=item.cap,
                    sampled=bool(item.temperature),
                    thinking=item.row["thinking"],
                    mode=action,
                )
                if engine is None:
                    engine = factory(spec["settings"]["head"])
                    active_since = time.monotonic()
                    log("ready", seconds=active_since - before, memory=memory())
                    before = active_since
                if missing:
                    check_budget(
                        folder, (len(item.prompt) + item.cap) * 2 * WIDTH[features] + 2**20, budget
                    )
                    generated_at = time.monotonic()
                    result = engine.generate(item, features)
                    generation_seconds = time.monotonic() - generated_at
                    meta, tensors = describe(item, data.tokenizer, i, spec, result)
                    write_row(path, meta, tensors)
                    del tensors, result
                    new += 1
            meta, refs, value = load_row(path, item, data.tokenizer, i, spec)
            if replay:
                result = engine.generate(item, features, replay=meta["generated"])
                replayed, _ = describe(item, data.tokenizer, i, spec, result)
                require(
                    meta == replayed and torch.equal(value, result.feature), f"replay drift at {i}"
                )
                del result
            del value
            rows.append(meta["stream_row"])
            receipts.append(dict(index=i, files=refs))
            decisions += len(meta["generated"])
            kept = meta["counts"]["embedding_rows"] - len(item.prompt)
            stored += kept
            if replay or missing:
                current_stored += kept
            log(
                "record",
                index=i,
                status="replayed" if replay else ("generated" if missing else "verified"),
                prompt=len(item.prompt),
                cap=item.cap,
                sampled=bool(item.temperature),
                thinking=item.row["thinking"],
                terminal=meta["terminal_id"],
                kinds=[m["kind"] for m in meta["messages"]],
                counts=meta["counts"],
                dispatch=meta["dispatch"],
                memory=memory(),
                kept=kept,
                seconds=round(time.monotonic() - before, 3),
                generation_seconds=round(generation_seconds, 4) if missing else None,
                committed=len(rows),
            )
        shards = seal(folder, data, spec, rows, writing and not sealed)
        done = dict(
            run_sha256=canonical_identity(spec),
            rows=receipts,
            shards=shards,
            decisions=decisions,
            stored=stored,
        )
        payload = canonical_json(done)
        publish(folder / "complete.json", payload, writing)
        if active_since is not None:
            seconds = time.monotonic() - active_since
            log(
                "active",
                mode=action,
                seconds=seconds,
                stored=current_stored,
                stored_per_s=current_stored / seconds,
                memory=memory(),
            )
        log(
            "verified",
            complete_sha256=sha256_bytes(payload),
            rows=len(rows),
            generated=new,
            decisions=decisions,
            stored=stored,
            seconds=round(time.monotonic() - start, 3),
        )
        return True
