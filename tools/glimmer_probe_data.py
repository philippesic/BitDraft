from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from bitdraft.data.protection import admit_same_purpose_identities, canonical_identity
from bitdraft.glimmer.data.spec import GLIMMER_GGUF_TAPS, GLIMMER_HIDDEN_SIZE, GLIMMER_VOCAB_SIZE
from bitdraft.io import (
    Record,
    canonical_json,
    integer,
    parse_json,
    record,
    sequence,
    sha256_bytes,
    string,
)

from .glimmer_answers import SCHEMA
from .glimmer_bank import MANIFEST, TRAIN_PIN, check_indices, train_lines
from .glimmer_tokens import TRAIN

PIN = "93ce055d835b7b26553afd793a95738a8b7b99d0fb0f529af2a746082d7af4f2"
HISTORY = 32
DEPTH = 3


def _hash(identity: str) -> int:
    return int(hashlib.sha256(identity.encode()).hexdigest(), 16)


def diagnostic_family(family: str) -> bool:
    return _hash("fold:" + family) % 5 == 0


def anchor_range(family: str, prompt: int, length: int, windows: int) -> range:
    count = length - prompt - DEPTH
    if count <= 0 or windows < 1:
        raise ValueError("no usable windows")
    take = min(count, windows)
    start = prompt + _hash("window:" + family) % (count - take + 1)
    return range(start, start + take)


def families(rows: Iterable[Record]) -> list[str]:
    parent: dict[str, str] = {}
    keys: list[str] = []
    seen: set[str] = set()
    identities: dict[str, tuple[str, bool]] = {}

    def leader(name: str) -> str:
        while parent.setdefault(name, name) != name:
            name = parent[name]
        return name

    for row in rows:
        keys.append(string(row["id"]))
        if row["role"] != "train" or row["ancestry"] != "verified":
            raise ValueError("only verified TRAIN prompts")
        names = admit_same_purpose_identities(
            row, string(row["token_sha256"]), identities, seen, set(), include_messages=True
        )
        roots = {leader(n) for n in names}
        key = min(roots)
        for root in roots:
            parent[root] = key
    return [leader(key) for key in keys]


@cache
def train_families() -> tuple[str, ...]:
    return tuple(families(record(parse_json(line.decode())) for line in train_lines(True)))


@dataclass(frozen=True)
class Example:
    family: str
    category: str
    prompt: int
    tokens: tuple[int, ...]
    features: Tensor
    pin: str


def selection(count: int, audit: Record) -> list[int]:
    if audit["schema"] == "glimmer-train-answers-v1":
        if audit["screen_sha256"] != PIN or not 1 <= count <= 3000:
            raise ValueError("unexpected legacy screen")
        return list(range(count))
    if (
        audit["schema"] != SCHEMA
        or audit.get("train_sha256") != TRAIN_PIN
        or audit.get("pool_sha256") != TRAIN
        or audit.get("manifest") != MANIFEST
    ):
        raise ValueError("unexpected training bank")
    indices = [integer(i) for i in sequence(audit["train_indices"])]
    check_indices(indices)
    quarantined = [integer(i) for i in sequence(audit["quarantine"])]
    draft_only = [integer(i) for i in sequence(audit["draft_only"])]
    if (
        len(indices) != count
        or not set(draft_only).issubset(range(count))
        or len(set(quarantined + draft_only)) != len(quarantined) + len(draft_only)
        or sorted(quarantined + draft_only) != audit["answer_quarantine"]
        or sha256_bytes(canonical_json([indices, quarantined, draft_only]))
        != audit["selection_sha256"]
    ):
        raise ValueError("changed training selection")
    return indices


def screen_rows(count: int, audit: Record) -> tuple[dict[int, Record], dict[int, str]]:
    indices = selection(count, audit)
    legacy = audit["schema"] == "glimmer-train-answers-v1"
    lines = train_lines(not legacy)
    rows = {i: record(parse_json(lines[i].decode())) for i in indices}
    if legacy:
        groups = families(record(parse_json(line.decode())) for line in lines)
    else:
        groups = list(train_families())
    return rows, {i: groups[i] for i in indices}


def admitted(root: Path, count: int, audit: Record) -> dict[int, str]:
    indices = selection(count, audit)
    if (
        audit.get("feature_checks") is not True
        or audit["expected"] != count
        or audit["complete"] is not True
        or sequence(audit["invalid"])
    ):
        raise ValueError("require complete matching answer audit without invalid captures")
    seals = {f"{i:06d}": (root / f"{i:06d}" / "row.sha256").read_text().strip() for i in indices}
    quarantine = {integer(i) for i in sequence(audit["quarantine"])}
    if (
        sha256_bytes(canonical_json(seals)) != audit["sealed_rows_sha256"]
        or not quarantine.issubset(range(count))
        or audit["retained"] != count - len(quarantine)
    ):
        raise ValueError("answer inventory changed since audit")
    return {i: seals[f"{i:06d}"] for j, i in enumerate(indices) if j not in quarantine}


def captures(root: Path, count: int, audit: Record) -> Iterator[Example]:
    from tools.glimmer_capture import read_row

    accepted = admitted(root, count, audit)
    rows, groups = screen_rows(count, audit)
    for index, pin in accepted.items():
        row = rows[index]
        if row.get("sampling") is not None:
            continue
        path = root / f"{index:06d}" / "row.json"
        tokens, p, raw, key, _ = read_row(path, pin)
        if (
            key != row["id"]
            or p != row["input_tokens"]
            or canonical_identity({"tokens": tokens[:p]}) != row["token_sha256"]
            or raw.shape != (len(tokens), len(GLIMMER_GGUF_TAPS) * GLIMMER_HIDDEN_SIZE)
        ):
            raise ValueError(f"unexpected TRAIN capture at {index}")
        yield Example(groups[index], string(row["category"]), p, tokens, raw, pin)


@dataclass(frozen=True)
class Data:
    history: Tensor
    offsets: Tensor
    anchors: Tensor
    labels: Tensor
    fit: Tensor
    diagnostic: Tensor
    families: Tensor
    categories: list[str]
    shortlist: Tensor
    provenance: Record

    def batch(self, ids: Tensor, history: int, taps: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        lag = torch.arange(history - 1, -1, -1, device=ids.device)
        positions = self.offsets[ids, None] - lag
        x = self.history[positions]
        if taps != tuple(range(len(GLIMMER_GGUF_TAPS))):
            x = x[:, :, taps]
        return self.anchors[ids], x.flatten(2).float()


def prepare(
    examples: Iterable[Example],
    device: torch.device,
    windows: int,
    channels: int,
    vocab: int,
    history: int = HISTORY,
) -> Data:
    groups: dict[str, int] = {}
    categories: list[str] = []
    pins: list[str] = []
    rows: list[list[int]] = []
    parts: list[Tensor] = []
    projection = None
    size = 0
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    ignored = 0
    history_used: list[int] = []
    for example in examples:
        p, tokens = example.prompt, example.tokens
        n = len(tokens) - p - DEPTH
        pins.append(example.pin)
        if n <= 0:
            ignored += 1
            continue
        if p < 1 or history < 1 or len(example.features) != len(tokens):
            raise ValueError("invalid history boundary")
        span = anchor_range(example.family, p, len(tokens), windows)
        start, stop = span.start, span.stop
        left = max(0, history - start)
        x = example.features[max(0, start - history) : stop - 1].reshape(
            -1, 5, example.features.shape[-1] // 5
        )
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite input")
        x = F.normalize(x.to(device).float(), dim=-1)
        if channels:
            if projection is None:
                projection = torch.randn(
                    x.shape[-1], channels, generator=torch.Generator().manual_seed(910)
                )
                projection = projection.to(device=device, dtype=dtype)
            x = x.to(dtype) @ projection
        x = F.layer_norm(x.float(), (x.shape[-1],)).to(dtype)
        if left:
            x = F.pad(x, (0, 0, 0, 0, left, 0))
        if (size + len(x)) * x[0].numel() * x.element_size() > 8 << 30:
            raise ValueError("use fewer windows or projected channels to stay below 8 GiB")
        parts.append(x.cpu())
        if example.family not in groups:
            groups[example.family] = len(groups)
            categories.append(example.category)
        family = groups[example.family]
        fold = int(diagnostic_family(example.family))
        for i in span:
            history_used.append(min(history, i))
            rows.append([family, fold, size + history - 1 + i - start, *tokens[i : i + DEPTH + 1]])
        size += len(x)
        if len(parts) % 25 == 0:
            print(f"loaded={len(parts)} windows={len(rows)}", flush=True)
    if not rows:
        raise ValueError("no usable windows")
    data = torch.tensor(rows, dtype=torch.long)
    fit = torch.where(data[:, 1] == 0)[0]
    diagnostic = torch.where(data[:, 1] == 1)[0]
    if not len(fit) or not len(diagnostic):
        raise ValueError("need both TRAIN folds, add captures")
    counts = torch.bincount(data[fit, 4:].flatten(), minlength=GLIMMER_VOCAB_SIZE)
    shortlist = counts.argsort(descending=True, stable=True)[:vocab]
    shortlist = (
        torch.arange(GLIMMER_VOCAB_SIZE)
        if vocab == GLIMMER_VOCAB_SIZE
        else shortlist[counts[shortlist] > 0]
    )
    mapping = torch.full_like(counts, len(shortlist))
    mapping[shortlist] = torch.arange(len(shortlist))
    labels = mapping[data[:, 4:]]
    known = labels[diagnostic] != len(shortlist)
    facts: Record = {
        "capture_pins": pins,
        "skipped_short": ignored,
        "history_limit": history,
        "full_history_windows": history_used.count(history),
        "min_history": min(history_used),
        "fit_windows": len(fit),
        "diagnostic_windows": len(diagnostic),
        "fit_families": len(data[fit, 0].unique()),
        "diagnostic_families": len(data[diagnostic, 0].unique()),
        "shortlist": len(shortlist),
        "shortlist_digest": canonical_identity(shortlist.tolist()),
        "diagnostic_coverage": known.float().mean(0).tolist(),
        "prefix_ceiling": known.cumprod(1).sum().item() / len(diagnostic),
    }
    return Data(
        torch.cat(parts) if device.type == "cpu" else _upload(parts, size, device),
        data[:, 2].to(device),
        mapping[data[:, 3]].to(device),
        labels.to(device),
        fit.to(device),
        diagnostic.to(device),
        data[:, 0].to(device),
        categories,
        shortlist,
        facts,
    )


def _upload(parts: list[Tensor], size: int, device: torch.device) -> Tensor:
    out = torch.empty((size, *parts[0].shape[1:]), dtype=parts[0].dtype, device=device)
    offset = 0
    for part in parts:
        out[offset : offset + len(part)].copy_(part)
        offset += len(part)
    return out
