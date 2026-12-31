from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import tempfile
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from archive import BLOCK, LABELS, RECEIPT, SEAL, SPEC, checked_file, record
from fusion_binding import RECEIPT as REPLAY
from fusion_binding import _evidence, _receipt
from glimmer_writer import codec
from glimmer_writer.spec import GLIMMER_GGUF_TAPS
from provenance import FUSED, MANIFEST, RAW, SHAPE, D, features, pairs, tensor_sha
from provenance import HERE as PROOF_DIR
from safetensors.torch import load, save
from sealed_input import MASKS, TARGET, SealedRun, check_masks, directory, locked, regular, require
from train_input import FusionBinding, Policy, TrainingCorpus, make_windows
from trainer.dflash2_model import DFlash2Control

from bitdraft.data.protection import canonical_identity
from bitdraft.io import (
    atomic_write_bytes,
    canonical_json,
    file_ref,
    fsync_dir,
    integer,
    parse_json,
    sha256_bytes,
    sha256_file,
)
from bitdraft.model.w1m import Table
from bitdraft.model.weights import fusion_identity
from bitdraft.train.dataset import Capture

HERE = Path(__file__).resolve().parent
ROOT = HERE / "synth1"
PIN = "fc4279df931852acb57117121647f72d0988b3995d3fc1c905421c54530494af"
FC = "8b1a1b4f2234c33bf46842fdccdd58719df7f33ee0be7cee27d85f1ec61a639c"
BINDING = FusionBinding(FUSED, MANIFEST, FC)
PACKED = codec.CODEC_FILENAME
FACTORS = np.ones(D, dtype="<f4")
SCALE_PIN = sha256_bytes(FACTORS.tobytes())
GROUP_BYTES = D // 128 * 2


def sources(*, verify: bool):
    if verify:
        proof, packed = _evidence()
        del packed
    else:
        proof = _receipt(regular(PROOF_DIR / "replay.json").read_bytes())
    require(proof["fusion_identity"] == FC, "replay FC")
    raw, fused = pairs()
    for i, row in enumerate(proof["rows"]):
        require(
            i == row["index"]
            and row["positions"] == fused.rows[i].length
            and row["elements"] == row["positions"] * D
            and row["raw"] == raw.rows[i].raw_sha256
            and row["writer"] == row["cpu_expanded_cuda"] == 0
            and row["original_bf16"] > 0,
            "projection replay",
        )
        if verify:
            x, y = features(raw, fused, i)
            require((tensor_sha(x), tensor_sha(y)) == (row["raw"], row["fused"]), "replay tensors")
            del x, y
    return raw, fused


def specification(raw: SealedRun, fused: SealedRun) -> bytes:
    return canonical_json(
        dict(
            schema="glimmer-synth1-fused-int8-v1",
            synthetic=True,
            isolation_certified=False,
            raw=RAW,
            fused=FUSED,
            target=TARGET,
            assistant=MANIFEST,
            specs=[sha256_file(run.root / SPEC) for run in (raw, fused)],
            projection=dict(
                applied=True,
                fusion_sha256=FC,
                replay=REPLAY,
                precision="nvfp4-bf16-pre-norm",
                hf_outputs=[1, 13, 25, 37, 49],
                gguf_taps=list(GLIMMER_GGUF_TAPS),
            ),
            codec=dict(
                format=codec.CODEC_DTYPE,
                group=128,
                width=D,
                factors="ones",
                scale_sha256=SCALE_PIN,
                source_sha256=sha256_file(Path(codec.__file__)),
                input="bf16-to-fp32",
                decode="fp16-to-bf16",
            ),
        )
    )


def write_row(run: SealedRun, i: int, folder: Path):
    row = run.rows[i]
    _, data = run.read(i)
    y = data.pop("fused")
    staging = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".pending-"))
    writer = codec.StreamingFusedInt8Writer(
        staging / PACKED, tokens=row.length, hidden=D, ch_scale=FACTORS
    )
    try:
        for block in y.split(BLOCK):
            writer.write_chunk(block.float().numpy())
        writer.finalize()
    except BaseException:
        writer.abort()
        raise
    atomic_write_bytes(staging / LABELS, save(data))
    receipt = dict(
        source=asdict(row), files=[file_ref(staging / f, staging) for f in (PACKED, LABELS)]
    )
    atomic_write_bytes(staging / RECEIPT, canonical_json(receipt))
    staging.rename(folder)
    fsync_dir(folder.parent)


def inventory(root, run, spec, *, rehash):
    names = {SEAL, SPEC, *(f"{row.index:05d}" for row in run.rows)}
    require(
        all(
            not p.is_symlink() and (p.name in names or p.name.startswith((".pending-", ".tmp-")))
            for p in root.iterdir()
        ),
        "archive entries",
    )
    require(regular(root / SPEC).read_bytes() == spec, "specification identity")
    rows = []
    for row in run.rows:
        folder = directory(root / f"{row.index:05d}")
        require({p.name for p in folder.iterdir()} == {RECEIPT, PACKED, LABELS}, "row files")
        data = regular(folder / RECEIPT).read_bytes()
        meta = parse_json(data.decode())
        require(data == canonical_json(meta) and meta["source"] == asdict(row), "row identity")
        packed, labels = meta["files"]
        require(
            packed["path"] == PACKED
            and labels["path"] == LABELS
            and integer(packed["bytes"]) == codec.encoded_byte_size(row.length, D)
            and 0 < integer(labels["bytes"]) <= 17 * row.length + 4096,
            "payload geometry",
        )
        for pin in (packed, labels):
            path = regular(folder / pin["path"], pin["bytes"])
            require(path.stat().st_size == pin["bytes"], "payload size")
            if rehash:
                require(sha256_file(path) == pin["sha256"], "payload digest")
        rows.append(meta)
    return canonical_json(dict(specification_sha256=sha256_bytes(spec), rows=rows))


def local(root):
    require(root.parent == HERE and root.name not in (".", ".."), "archive path")
    return root


def build(root=ROOT, *, max_new=None):
    raw, fused = sources(verify=True)
    local(root).mkdir(exist_ok=True)
    fd = os.open(directory(root), os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with locked(raw.root), locked(fused.root):
            spec = specification(raw, fused)
            committed = (root / SEAL).exists()
            if not (root / SPEC).exists():
                require(not any(root.iterdir()), "unbound archive")
                atomic_write_bytes(root / SPEC, spec)
            require(regular(root / SPEC).read_bytes() == spec, "specification identity")
            new = 0
            for i, row in enumerate(fused.rows):
                folder = root / f"{row.index:05d}"
                require(not folder.is_symlink(), "linked row")
                if not folder.exists():
                    require(not committed, "missing committed row")
                    if max_new is not None and new >= max_new:
                        return None
                    write_row(fused, i, folder)
                    new += 1
            payload = inventory(root, fused, spec, rehash=True)
            require(sha256_bytes(payload) == PIN, "untrusted archive identity")
            if not committed:
                atomic_write_bytes(root / SEAL, payload)
            require(regular(root / SEAL).read_bytes() == payload, "archive seal")
            return PIN
    finally:
        os.close(fd)


def decode(path, pin, length, stop):
    require(0 < stop <= length, "prefix")
    header = codec.CODEC_HEADER_STRUCT
    with regular(path, pin["bytes"]).open("rb") as data:
        state = hashlib.sha256()

        def consume(size):
            value = data.read(size)
            require(len(value) == size, "truncated INT8 payload")
            state.update(value)
            return value

        require(
            consume(header.size) == header.pack(codec.CODEC_MAGIC, length, D, 128, 0),
            "codec header",
        )
        factors = consume(D * 4)
        require(sha256_bytes(factors) == SCALE_PIN, "factor identity")
        scales = consume(length * GROUP_BYTES)
        out = torch.zeros((length, D), dtype=torch.bfloat16)
        for start in range(0, length, BLOCK):
            count = min(BLOCK, length - start)
            codes = consume(count * D)
            if start >= stop:
                continue
            take = min(count, stop - start)
            payload = (
                header.pack(codec.CODEC_MAGIC, take, D, 128, 0)
                + factors
                + scales[start * GROUP_BYTES : (start + take) * GROUP_BYTES]
                + codes[: take * D]
            )
            out[start : start + take].copy_(
                codec.decode_fused_int8_g128(
                    payload,
                    expected_tokens=take,
                    expected_hidden=D,
                    expected_scale_sha256=SCALE_PIN,
                )
            )
        require(not data.read(1) and state.hexdigest() == pin["sha256"], "INT8 digest")
        return out


class Archive:
    kind = "fused"
    complete_sha256 = FUSED

    def __init__(self, root=ROOT):
        raw, self.source = sources(verify=False)
        self.rows = self.source.rows
        self.root = local(root)
        self.receipts = self._inventory(raw)

    def _inventory(self, raw: SealedRun):
        with locked(self.root):
            payload = regular(self.root / SEAL).read_bytes()
            require(sha256_bytes(payload) == PIN, "archive seal")
            require(
                inventory(self.root, self.source, specification(raw, self.source), rehash=False)
                == payload,
                "archive identity",
            )
            return tuple(parse_json(payload.decode())["rows"])

    def verify_all(self):
        raw, fused = sources(verify=True)
        require(fused == self.source and self.rows == fused.rows, "source identity")
        require(self.receipts == self._inventory(raw), "archive changed")
        for i in range(len(self.rows)):
            self.read(i)

    def read(self, ordinal: int, *, stop: int | None = None):
        require(0 <= integer(ordinal) < len(self.rows), "ordinal")
        row = self.rows[ordinal]
        with locked(self.root), locked(self.source.root):
            folder = directory(self.root / f"{row.index:05d}")
            receipt = self.receipts[ordinal]
            require(
                regular(folder / RECEIPT).read_bytes() == canonical_json(receipt), "receipt changed"
            )
            packed, labels = receipt["files"]
            tensors = load(checked_file(folder / LABELS, labels))
            meta = record(self.source, row)
            stream = meta["stream_row"]
            require(
                set(tensors) == {*MASKS, "tokens"}
                and tensors["tokens"].dtype == torch.int64
                and tensors["tokens"].tolist() == stream["stream"]["tokens"],
                "labels identity",
            )
            check_masks(tensors, meta, row)
            tensors["fused"] = decode(
                folder / PACKED, packed, row.length, row.length if stop is None else integer(stop)
            )
            return stream["id"], tensors


@dataclass(frozen=True)
class FusedCorpus(TrainingCorpus):
    run: Archive
    binding: FusionBinding = BINDING

    def __post_init__(self):
        require(
            type(self.run) is Archive
            and type(self.policy) is Policy
            and self.policy.storage == "int8",
            "packed INT8 only",
        )
        require(
            type(self.binding) is FusionBinding and self.binding == BINDING, "fixed replay binding"
        )
        super().__post_init__()
        identity = dict(
            adapter=self.dataset_sha256,
            archive=PIN,
            reader=sha256_file(Path(__file__)),
            replay=REPLAY,
        )
        object.__setattr__(self, "dataset_sha256", canonical_identity(identity))

    def sample(self, cursor: int):
        require(integer(cursor) >= 0, "negative cursor")
        group = cursor % len(self)
        i = bisect_right(self.ends, group)
        row = self.run.rows[i]
        first = row.prompt + (group - (self.ends[i - 1] if i else 0)) * self.policy.group_windows
        stop = min(first + self.policy.group_windows, row.length - self.policy.min_labels)
        name, data = self.run.read(i, stop=stop - 1)
        tokens = tuple(data["tokens"].tolist())
        windows = make_windows(tokens, data["answer"], data["next_answer"], first, stop)
        cap = Capture(name, tokens, data["fused"], windows, True, FC, row.category)
        return cap, windows, self.policy.piece_limit

    def trainer(self, model, config):
        require(type(model) is DFlash2Control and type(model.fusion) is Table, "frozen DFlash2 FC")
        require(model.plain == config.optimization.plain, "optimizer groups")
        w = model.fusion.operand
        require(
            w.device.type == "cpu"
            and w.dtype == torch.float32
            and w.shape == SHAPE
            and not w.requires_grad
            and not isinstance(w, torch.nn.Parameter)
            and dict(model.named_buffers()).get("fusion.operand") is w,
            "frozen CPU FC buffer",
        )
        require(fusion_identity(w) == FC, "model FC differs from replay")
        self.run.verify_all()
        return super().trainer(model, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "verify"))
    if parser.parse_args().action == "build":
        print("built", build())
    else:
        archive = Archive()
        archive.verify_all()
        print(
            "verified",
            PIN,
            "rows",
            len(archive.rows),
            "positions",
            sum(r.length for r in archive.rows),
        )
