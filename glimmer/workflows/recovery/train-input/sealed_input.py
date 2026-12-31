from __future__ import annotations

import fcntl
import hashlib
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from glimmer_writer.replay import locate_glimmer_streams
from glimmer_writer.spec import (
    GLIMMER_EOG_IDS,
    GLIMMER_HIDDEN_SIZE,
    GLIMMER_INTERIOR_CONTROL_IDS,
    GLIMMER_TEMPLATE_SHA256,
    GLIMMER_VOCAB_SIZE,
)
from safetensors.torch import load_file

from bitdraft.data.protection import admit_same_purpose_identities, canonical_identity
from bitdraft.io import canonical_json, file_ref, integer, parse_json, read_json, sha256_file

SYNTH1 = Path(__file__).resolve().parent.parent / "official-writer/synth1"
PINS = {
    "raw": "07e745feaee5fa730912659de106e8765aaf7670265ba6a3d0de6369e90db95a",
    "fused": "378dcbd4f4b17fefefa20db819ae44917c9eb3ad196f158c3ded03a9782fc6f3",
    "resident": "2d173c3467ac0e1b75a1b1cb699c637361506f7b705c3b712820ff135fcba462",
}
TARGET = "c89f471349b198c07e0f36ea39ec126a2cd3b3a19fb59cdb9ad1d9e45229269d"
ASSISTANT = "02500436e0662d12dfb03a25e93c2fb59941ed786d0abe055519dd6ccba6ca65"
SETTINGS = "d622989819b13381c645321b8f0b50437827fd411809d2cbd95d983643133d2c"
PACKAGE = "Muse-Glimmer-1.5-30B-NVFP4"
KINDS = ("reasoning", "user", "commentary", "tool", "unknown")
MASKS = (*KINDS, "answer", "next_answer", "control", "routing")
MAX_POSITIONS = 8192


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid digest")
    return value


def regular(path: Path, limit: int = 1 << 20) -> Path:
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= limit,
        "missing, linked or oversized input",
    )
    return path


def directory(path: Path) -> Path:
    require(path.is_dir() and not path.is_symlink(), "missing or linked directory")
    return path


@contextmanager
def locked(root: Path):
    fd = os.open(directory(root), os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Row:
    index: int
    record_sha256: str
    capture_sha256: str
    size: int
    prompt: int
    length: int
    raw_sha256: str
    stream_sha256: str
    category: str


def check_spec(root, seal):
    spec = read_json(regular(root / "specification.json"))
    require(canonical_identity(spec) == seal["run_sha256"], "specification digest")
    inputs = spec["inputs"]
    require(
        spec["schema"] == "glimmer-official-direct-v1"
        and spec["target"] == TARGET
        and inputs["fixture"] is True
        and spec["isolation_certified"] is False,
        "only official synthetic runs are admitted",
    )
    settings = spec["settings"].copy()
    kind = settings.pop("features")
    head = settings.pop("head")
    require(
        kind in ("raw", "fused")
        and head in ("streamed", "resident")
        and canonical_identity(settings) == SETTINGS,
        "writer settings or geometry",
    )
    for name, pin in ((PACKAGE, TARGET), (PACKAGE + "-assistant", ASSISTANT)):
        package = spec["packages"][name]
        require(canonical_identity(package["files"]) == package["sha256"] == pin, "package pin")
    require(sha256_file(regular(root / "official-nvfp4.json")) == TARGET, "target manifest")
    protection = file_ref(regular(root / "protection.json", 64 << 20), root)
    require(protection == inputs["files"]["protection.json"], "protection pin")
    first, count = integer(inputs["first"]), integer(inputs["count"])
    require(
        0 <= first and 0 < count == len(seal["rows"]) and first + count <= 10000, "writer range"
    )
    return kind, first, count, protection


def check_record(meta, row, kind, run_sha, index):
    require(
        meta["run_sha256"] == run_sha
        and integer(meta["index"]) == index
        and canonical_json(meta["stream_row"]) == canonical_json(row),
        "record binding",
    )
    digest(meta["raw_sha256"])
    digest(meta["logits_sha256"])
    stream = row["stream"]
    origin = stream["origin"]
    ids = stream["tokens"]
    p, n = integer(stream["prompt_tokens"]), len(ids)
    require(
        row["window_policy"] == "full15"
        and stream["template_sha256"] == GLIMMER_TEMPLATE_SHA256
        and origin["synthetic"] is True
        and origin["glimmer_writer_schema"] == "glimmer-bank-writing-v1"
        and origin["target_precision"] == "nvfp4"
        and origin["engine"] == "MuseGlimmerTextModel.sdpa",
        "stream contract",
    )
    require(
        0 < p <= n <= MAX_POSITIONS
        and ids[0] == 200000
        and all(0 <= integer(t) < GLIMMER_VOCAB_SIZE for t in ids)
        and all(t < 200000 or t in GLIMMER_INTERIOR_CONTROL_IDS for t in ids[p:])
        and stream["supervised_spans"] == [[p - 1, n - 1]],
        "token range or span",
    )
    terminal = meta["terminal_id"]
    stop = origin["stop_type"] == "eos"
    require(
        (stop and terminal in GLIMMER_EOG_IDS and meta["stop_position"] == n)
        or (not stop and terminal is None and meta["stop_position"] is None),
        "terminal",
    )
    generated = ids[p:] + ([terminal] if stop else [])
    require(
        0 < len(generated) <= integer(origin["output_cap"])
        and canonical_json(generated) == canonical_json(meta["generated"]),
        "decisions",
    )
    expected = dict(
        a4=156 * (1 + n - p), embedding_rows=n, fc=int(kind == "fused"), lm_head=len(generated)
    )
    require(canonical_json(meta["counts"]) == canonical_json(expected), "execution counters")
    return p, n, len(generated)


def index_rows(root, seal, kind, first, count, protection):
    rows_dir, parts = directory(root / "rows"), directory(root / "shards")
    require(
        sorted(p.name for p in rows_dir.iterdir())
        == [f"{i:05d}" for i in range(first, first + count)],
        "row order or pending files",
    )
    num_shards = (count + 99) // 100
    require(
        len(seal["shards"]) == num_shards and len(list(parts.iterdir())) == 2 * num_shards,
        "shard count",
    )
    rows = []
    identities, seen = {}, set()
    decisions = stored = 0
    for s, pin in enumerate(seal["shards"]):
        path = regular(parts / f"streams-{s:05d}.json", 64 << 20)
        regular(path.with_suffix(".receipt"))
        require(file_ref(path, root) == pin, "shard digest")
        shard = read_json(path)
        batch = shard["records"]
        require(
            shard["protection"] == protection | {"path": "../protection.json"}
            and shard["template_sha256"] == GLIMMER_TEMPLATE_SHA256
            and shard["target_precision"] == "nvfp4"
            and shard["glimmer_writer_schema"] == "glimmer-bank-writing-v1"
            and len(batch) == min(100, count - len(rows)),
            "shard binding",
        )
        ids = tuple(r["id"] for r in batch)
        _, protected = locate_glimmer_streams((path,), ids, expected_target_sha256=TARGET)
        for row in batch:
            admit_same_purpose_identities(
                row, row["source_row"]["token_sha256"], identities, seen, protected
            )
            entry = seal["rows"][len(rows)]
            i = first + len(rows)
            require(integer(entry["index"]) == i, "noncontiguous index")
            folder = directory(rows_dir / f"{i:05d}")
            require(
                {p.name for p in folder.iterdir()}
                == {"receipt.json", "record.json", "capture.safetensors"},
                "row inventory",
            )
            receipt = regular(folder / "receipt.json")
            require(receipt.read_bytes() == canonical_json(entry["files"]), "row receipt")
            record_pin, cap_pin = entry["files"]
            record_path = regular(folder / "record.json")
            require(record_pin == file_ref(record_path, folder), "record digest")
            meta = read_json(record_path)
            p, n, made = check_record(meta, row, kind, seal["run_sha256"], i)
            size = integer(cap_pin["bytes"])
            require(
                cap_pin["path"] == "capture.safetensors"
                and regular(folder / "capture.safetensors", n * 66600 + 65536).stat().st_size
                == size,
                "capture reference",
            )
            mode = "sampled" if row["stream"]["origin"]["temperature"] else "greedy"
            category = mode + ("-thinking" if row["stream"]["thinking"] else "-direct")
            rows.append(
                Row(
                    i,
                    record_pin["sha256"],
                    digest(cap_pin["sha256"]),
                    size,
                    p,
                    n,
                    meta["raw_sha256"],
                    canonical_identity(row["stream"]),
                    category,
                )
            )
            decisions += made
            stored += n - p
    require(
        integer(seal["decisions"]) == decisions and integer(seal["stored"]) == stored, "seal totals"
    )
    return tuple(rows)


def check_masks(tensors, meta, row):
    p, n = row.prompt, row.length
    pos = torch.arange(n)
    expected = {name: torch.zeros(n, dtype=torch.bool) for name in MASKS}
    expected["answer"] = pos >= p
    expected["next_answer"] = (pos >= p - 1) & (pos < n - 1)
    expected["control"] = (pos >= p) & (tensors["tokens"] >= 200000)
    cursor = p
    for msg in meta["messages"]:
        start, body = map(integer, msg["header"])
        content, end = map(integer, msg["content"])
        require(
            start == cursor and start <= body == content <= end <= n and msg["kind"] in KINDS,
            "message boundaries",
        )
        expected["routing"][start:body] = True
        expected[msg["kind"]][body:end] = True
        if end < n:
            require(msg["end"] == "eom" and tensors["tokens"][end].item() == 200007, "EOM")
            expected["routing"][end] = True
        cursor = end + int(end < n)
        require(cursor > start, "empty message")
    require(cursor == n, "incomplete message coverage")
    for key, value in expected.items():
        require(
            tensors[key].dtype == torch.bool and torch.equal(tensors[key], value),
            "invalid mask " + key,
        )


@dataclass(frozen=True)
class SealedRun:
    root: Path
    complete_sha256: str
    kind: str
    rows: tuple[Row, ...]

    @classmethod
    def open(cls, root: Path, complete_sha256: str):
        root = root.absolute()
        with locked(root):
            path = regular(root / "complete.json", 16 << 20)
            require(sha256_file(path) == digest(complete_sha256), "complete digest")
            seal = read_json(path)
            kind, first, count, protection = check_spec(root, seal)
            rows = index_rows(root, seal, kind, first, count, protection)
        return cls(root, complete_sha256, kind, rows)

    def verify_all(self) -> None:
        for i in range(len(self.rows)):
            self.read(i)

    def read(self, ordinal: int) -> tuple[str, dict[str, torch.Tensor]]:
        require(0 <= integer(ordinal) < len(self.rows), "row ordinal")
        row = self.rows[ordinal]
        with locked(self.root):
            folder = directory(directory(self.root / "rows") / f"{row.index:05d}")
            data = regular(folder / "record.json").read_bytes()
            require(hashlib.sha256(data).hexdigest() == row.record_sha256, "record digest")
            meta = parse_json(data.decode())
            path = regular(folder / "capture.safetensors", row.size)
            require(
                path.stat().st_size == row.size and sha256_file(path) == row.capture_sha256,
                "capture digest",
            )
            tensors = load_file(path, device="cpu")
            require(set(tensors) == {*MASKS, "tokens", self.kind}, "capture keys")
            ids = tensors["tokens"]
            require(
                ids.dtype == torch.int64 and ids.tolist() == meta["stream_row"]["stream"]["tokens"],
                "capture tokens",
            )
            check_masks(tensors, meta, row)
            x = tensors[self.kind]
            width = GLIMMER_HIDDEN_SIZE * (5 if self.kind == "raw" else 1)
            require(
                x.shape == (row.length, width) and x.dtype == torch.bfloat16 and x.is_contiguous(),
                "capture geometry or dtype",
            )
            require(
                all(torch.isfinite(chunk).all().item() for chunk in x.split(64)),
                "nonfinite features",
            )
            if self.kind == "raw":
                require(
                    hashlib.sha256(x.view(torch.uint8).numpy()).hexdigest() == row.raw_sha256,
                    "raw tap digest",
                )
            return meta["stream_row"]["id"], tensors
