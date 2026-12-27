import bisect
import math
import random
import re
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, cast, overload

import numpy as np
import torch
from torch import Tensor

from bitdraft.config import MAXIMUM_SLOTS, Grouping, Shape
from bitdraft.io import (
    Record,
    canonical_json,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
)
from bitdraft.model.w1m import Geometry

FeatureArray: TypeAlias = (
    np.ndarray[tuple[int, ...], np.dtype[np.float16]]
    | np.ndarray[tuple[int, ...], np.dtype[np.float32]]
)

TAPS = (2, 6, 10, 14, 18, 22, 26, 30)
READERS = 4
FINITE_BLOCK = 128 * 1024
TAP_SEMANTICS = "zero_based_pre_block_input_all_tokens"
FUSED_SEMANTICS = "fused_pre_encoder_norm_v1"
HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Window:
    anchor: int
    labels: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.anchor) is not int
            or self.anchor < 0
            or not isinstance(self.labels, tuple)
            or not 1 <= len(self.labels) <= 15
            or any(type(v) is not int or v < 0 for v in self.labels)
        ):
            raise ValueError("invalid supervision window")


@overload
def position_count(items: Sequence[Window]) -> int: ...


@overload
def position_count(items: Sequence[int], lengths: Sequence[int] = ()) -> int: ...


def position_count(items: Sequence[Window] | Sequence[int], lengths: Sequence[int] = ()) -> int:
    if not items:
        return 0
    if isinstance(items[0], Window):
        if lengths:
            raise ValueError("lengths cannot be combined with Window inputs")
        pairs = sorted((w.anchor, len(w.labels)) for w in cast(Sequence[Window], items))
    else:
        anchors = cast(Sequence[int], items)
        if lengths and (
            len(lengths) != len(anchors)
            or any(type(n) is not int or not 1 <= n <= 15 for n in lengths)
        ):
            raise ValueError("invalid supervision lengths")
        for anchor in anchors:
            if type(anchor) is not int or anchor < 0:
                raise ValueError("invalid supervision anchor")
        pairs = sorted((anchor, lengths[i] if lengths else 15) for i, anchor in enumerate(anchors))
    end = total = 0
    for anchor, width in pairs:
        total += max(0, anchor + width - max(end, anchor))
        end = max(end, anchor + width)
    return total


def span_supervision(
    record_id: str,
    tokens: tuple[int, ...],
    spans: tuple[tuple[int, int], ...],
    positions: tuple[int, ...],
    labels: tuple[int, ...],
    eog: frozenset[int],
    min_labels: int = 15,
    open_end: bool = False,
) -> list[Window]:
    if not record_id.strip() or not spans:
        raise ValueError("record id and supervised spans required")
    if type(min_labels) is not int or not 1 <= min_labels <= 15:
        raise ValueError("min_labels must be between 1 and 15")
    previous = -1
    for first, last in spans:
        if not previous < first <= last or last + (0 if open_end else 1) >= len(tokens):
            raise ValueError("supervised spans must be ordered inside the sequence")
        previous = last
    if len(labels) != len(positions) or positions != tuple(
        position for first, last in spans for position in range(first, last + 1)
    ):
        raise ValueError("logit positions must cover the supervised spans exactly")
    if any(type(v) is not int or v < 0 for v in (*tokens, *labels)):
        raise ValueError("invalid token identity")
    mapping = dict(zip(positions, labels, strict=True))
    selected: list[Window] = []
    for first, last in spans:
        follows = [
            mapping[position] == tokens[position + 1] and mapping[position] not in eog
            for position in range(first, last)
        ]
        for anchor in range(first, last + 1):
            end = anchor
            while end - anchor < 14 and end < last and follows[end - first]:
                end += 1
            chain = tuple(mapping[position] for position in range(anchor, end + 1))
            if len(chain) >= min_labels:
                selected.append(Window(anchor, chain))
    return selected


def capture_supervision(
    record_id: str,
    metadata: Record,
    min_labels: int = 15,
    allow_tails: bool = False,
) -> list[Window]:
    if not record_id.strip():
        raise ValueError("nonempty record_id required")
    if type(min_labels) is not int or not 1 <= min_labels <= 15:
        raise ValueError("min_labels must be between 1 and 15")
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    positions = tuple(integer(v) for v in sequence(metadata["logit_positions"]))
    labels = tuple(integer(v) for v in sequence(metadata["greedy_ids"]))
    eog = frozenset(integer(v) for v in sequence(metadata["eog_ids"]))
    policy = string(metadata.get("window_policy", "full15"))
    if policy not in ("full15", "up-to-15"):
        raise ValueError("explicit supported supervision policy required")
    effective_min = 1 if allow_tails or (policy == "up-to-15" and min_labels == 15) else min_labels
    if "supervised_spans" in metadata:
        spans: list[tuple[int, int]] = []
        for value in sequence(metadata["supervised_spans"]):
            first, last = (integer(item) for item in sequence(value))
            spans.append((first, last))
        return span_supervision(
            record_id,
            tokens,
            tuple(spans),
            positions,
            labels,
            eog,
            min_labels=effective_min,
            open_end="replay" in metadata,
        )
    prompt_tokens = integer(metadata["prompt_tokens"])
    if not 0 <= prompt_tokens <= len(tokens):
        raise ValueError("invalid prompt length")
    if len(positions) != len(labels) or positions != tuple(sorted(set(positions))):
        raise ValueError("capture positions are not unique and ordered")
    if any(type(p) is not int or not 0 <= p < len(tokens) for p in positions):
        raise ValueError("capture position outside next-token range")
    if any(type(v) is not int or v < 0 for v in (*tokens, *labels)):
        raise ValueError("invalid token identity")
    if any(value in eog for value in labels[:-1]):
        raise ValueError("post-EOG label exposure")
    terminal_eog = labels[-1] if labels and labels[-1] in eog else None
    stop = (
        next(
            (idx for idx in range(prompt_tokens, len(tokens)) if tokens[idx] == terminal_eog),
            len(tokens),
        )
        if terminal_eog is not None
        else len(tokens)
    )
    mapping = dict(zip(positions, labels, strict=True))
    selected: list[Window] = []
    for anchor in positions:
        if anchor < max(0, prompt_tokens - 1) or anchor >= stop:
            continue
        available: list[int] = []
        for offset in range(15):
            position = anchor + offset
            if position >= stop or position not in mapping:
                break
            available.append(mapping[position])
        if len(available) >= effective_min:
            selected.append(Window(anchor, tuple(available)))
    return selected


def _is_family_alias(source: str, alias: str, aliases: Sequence[str]) -> bool:
    if alias.startswith("repository:"):
        return True
    return (
        source in {"hermes", "toolace", "glaive"}
        and re.fullmatch(r"tool-function:[0-9a-f]{64}", alias) is not None
        and any(re.fullmatch(r"tool-schema:[0-9a-f]{64}", a.strip()) for a in aliases)
    )


def check_train_record(row: Record, protected: frozenset[str] = frozenset({"heldout24"})) -> None:
    if string(row["role"]) != "train":
        raise ValueError("non-train record refused for training")
    if string(row["ancestry"]) != "verified":
        raise ValueError("unverified training record provenance")
    record_id = string(row["id"]).strip()
    group = string(row["group"]).strip()
    aliases = tuple(string(v).strip() for v in sequence(row.get("aliases", [])))
    blocked = {name.strip() for name in protected} | {"heldout24"}
    if any(name in blocked for name in (record_id, group, *aliases)):
        raise ValueError("protected identity in training record: " + record_id)


def _finite_array(values: FeatureArray) -> bool:
    if values.dtype == np.float16:
        half = values.view(np.uint16).reshape(-1)
        for start in range(0, half.size, FINITE_BLOCK):
            chunk16 = half[start : start + FINITE_BLOCK]
            if bool((((chunk16 >= 0x7C00) & (chunk16 < 0x8000)) | (chunk16 >= 0xFC00)).any()):
                return False
        return True
    single = values.view(np.uint32).reshape(-1)
    for start in range(0, single.size, FINITE_BLOCK):
        chunk32 = single[start : start + FINITE_BLOCK]
        if bool(
            (((chunk32 >= 0x7F800000) & (chunk32 < 0x80000000)) | (chunk32 >= 0xFF800000)).any()
        ):
            return False
    return True


def _read_exact(path: Path, destination: memoryview, expected_sha256: str | None) -> None:
    target = destination.cast("B")
    with path.open("rb", buffering=0) as source:
        filled = 0
        while filled < target.nbytes:
            count = source.readinto(target[filled:])
            if not count:
                raise ValueError("feature file ended early: " + str(path))
            filled += count
        if source.read(1):
            raise ValueError("feature file exceeds expected size: " + str(path))
    if expected_sha256 is not None and sha256_bytes(bytes(target)) != expected_sha256:
        raise ValueError("feature file sha256 mismatch: " + str(path))


@dataclass(frozen=True)
class Capture:
    record_id: str
    tokens: tuple[int, ...]
    features: Tensor
    windows: tuple[Window, ...]
    fused: bool
    fusion_sha256: str | None = None
    category: str = "unclassified"

    @property
    def bytes(self) -> int:
        return self.features.numel() * self.features.element_size()


def _resolve_files(entry: Record, root: Path) -> dict[str, tuple[Path, str | None]]:
    files: dict[str, tuple[Path, str | None]] = {}
    for item in sequence(entry["files"]):
        path = resolve_ref(item, root, verify=False)
        digest = (
            string(record(item)["sha256"]) if isinstance(item, dict) and "sha256" in item else None
        )
        if path.name in files:
            raise ValueError("duplicate capture filename: " + path.name)
        files[path.name] = (path, digest)
    return files


def load_capture(
    entry: Record,
    root: Path,
    device: str | torch.device | None = None,
    *,
    hidden: int = 2560,
    min_labels: int = 15,
    allow_tails: bool = False,
    readers: ThreadPoolExecutor | None = None,
    verify: bool = False,
) -> Capture:
    record_id = string(entry["id"])
    meta_path = resolve_ref(entry["metadata"], root, verify=verify)
    metadata = read_json(meta_path)
    semantics = string(metadata["feature_semantics"])
    if metadata.get("taps") != list(TAPS):
        raise ValueError("capture tap semantics mismatch")
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    selected = tuple(
        capture_supervision(record_id, metadata, min_labels=min_labels, allow_tails=allow_tails)
    )
    feature_dtype = string(metadata.get("feature_dtype", "float32"))
    if feature_dtype not in ("float16", "float32"):
        raise ValueError("unsupported feature dtype: " + feature_dtype)
    half = feature_dtype == "float16"
    width = 2 if half else 4
    n = len(tokens)
    files = _resolve_files(entry, root)
    category = (
        string(entry["topic"])
        if isinstance(entry.get("topic"), str) and string(entry["topic"])
        else "unclassified"
    )
    if semantics == FUSED_SEMANTICS:
        fusion_sha = string(metadata["fusion_sha256"])
        fname = "fused.f16" if half else "fused.f32"
        if fname not in files:
            raise ValueError("missing fused feature file: " + fname)
        fpath, expected_sha = files[fname]
        if fpath.stat().st_size != n * hidden * width:
            raise ValueError("fused feature geometry mismatch")
        values: FeatureArray = (
            np.empty((n, hidden), dtype=np.float16)
            if half
            else np.empty((n, hidden), dtype=np.float32)
        )
        _read_exact(fpath, values.data.cast("B"), expected_sha if verify else None)
        if not _finite_array(values):
            raise ValueError("nonfinite fused features")
        features = torch.from_numpy(values)
        if device is not None:
            features = features.to(device)
        return Capture(record_id, tokens, features, selected, True, fusion_sha, category)
    if semantics != TAP_SEMANTICS:
        raise ValueError("unsupported capture feature semantics: " + semantics)
    suffix = "f16" if half else "f32"
    shape = (len(TAPS), n, hidden)
    taps: FeatureArray = (
        np.empty(shape, dtype=np.float16) if half else np.empty(shape, dtype=np.float32)
    )
    raw = taps.data.cast("B")
    stride = n * hidden * width
    parts: list[tuple[Path, memoryview, str | None]] = []
    for index, tap in enumerate(TAPS):
        fname = f"layer-{tap}.{suffix}"
        if fname not in files:
            raise ValueError("missing tap feature file: " + fname)
        fpath, expected_sha = files[fname]
        if fpath.stat().st_size != stride:
            raise ValueError("tap feature geometry mismatch: " + fname)
        parts.append(
            (fpath, raw[index * stride : (index + 1) * stride], expected_sha if verify else None)
        )
    del raw
    if readers is None:
        for fpath, part, expected_sha in parts:
            _read_exact(fpath, part, expected_sha)
    else:
        futures = [readers.submit(_read_exact, fpath, part, sha) for fpath, part, sha in parts]
        wait(futures)
        for fut in futures:
            fut.result()
    del parts
    if not _finite_array(taps):
        raise ValueError("nonfinite teacher features")
    stored = torch.from_numpy(taps)
    features = torch.empty((n, len(TAPS), hidden), dtype=stored.dtype)
    features.copy_(stored.permute(1, 0, 2))
    del stored, taps
    features = features.view(n, len(TAPS) * hidden)
    if device is not None:
        features = features.to(device)
    return Capture(record_id, tokens, features, selected, False, None, category)


class CaptureCache:
    def __init__(
        self,
        *,
        hidden: int = 2560,
        min_labels: int = 15,
        allow_tails: bool = False,
        verify: bool = False,
        max_entries: int = 1,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.hidden = hidden
        self.min_labels = min_labels
        self.allow_tails = allow_tails
        self.verify = verify
        self.max_entries = max_entries
        self._entries: OrderedDict[str, Capture] = OrderedDict()
        self._loader: ThreadPoolExecutor | None = None
        self._readers: ThreadPoolExecutor | None = None
        self._pending: tuple[str, Future[Capture]] | None = None

    def __enter__(self) -> "CaptureCache":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _discard(self) -> None:
        if self._pending is not None:
            _, future = self._pending
            self._pending = None
            future.cancel()
            wait((future,))

    def clear(self) -> None:
        self._discard()
        self._entries.clear()

    def close(self) -> None:
        self.clear()
        if self._loader is not None:
            self._loader.shutdown(wait=True)
            self._loader = None
        if self._readers is not None:
            self._readers.shutdown(wait=True)
            self._readers = None

    def load(self, entry: Record, root: Path) -> Capture:
        if self._readers is None:
            self._readers = ThreadPoolExecutor(READERS, "capture-read")
        return load_capture(
            entry,
            root,
            hidden=self.hidden,
            min_labels=self.min_labels,
            allow_tails=self.allow_tails,
            readers=self._readers,
            verify=self.verify,
        )

    def get(self, key: str, entry: Record, root: Path) -> Capture:
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        future: Future[Capture] | None = None
        if self._pending is not None and self._pending[0] == key:
            future = self._pending[1]
            self._pending = None
        while len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
        capture: Capture | None = None
        if future is not None and future.exception() is None:
            capture = future.result()
        del future
        if capture is None:
            capture = self.load(entry, root)
        self._entries[key] = capture
        return capture

    def prefetch(self, key: str, entry: Record, root: Path) -> None:
        if key in self._entries or (self._pending is not None and self._pending[0] == key):
            return
        self._discard()
        if self._loader is None:
            self._loader = ThreadPoolExecutor(1, "capture-prefetch")
        self._pending = (key, self._loader.submit(self.load, entry, root))


@dataclass(frozen=True)
class CorpusRecord:
    identity: str
    role: str
    entry: Record
    root: Path
    anchors: tuple[int, ...]
    label_lengths: tuple[int, ...]
    unique_positions: int
    cache_key: str
    category: str
    source: str
    group: str
    aliases: tuple[str, ...]


def _fusion_sha(raw: Record) -> str:
    value = string(record(raw["fusion"]).get("sha256"))
    if HEX64.fullmatch(value) is None:
        raise ValueError("invalid fusion sha256")
    return value


def _entry_cache_key(record_id: str, entry: Record, min_labels: int, allow_tails: bool) -> str:
    meta = entry["metadata"]
    meta_part = (
        string(record(meta)["sha256"]) if isinstance(meta, dict) and "sha256" in meta else str(meta)
    )
    return f"{min_labels}:{int(allow_tails)}:{record_id}:{meta_part}"


class TrainingCorpus:
    def __init__(
        self,
        manifest_path: Path,
        seed: int = 8101,
        grouping: Grouping | None = None,
        shape: Shape | None = None,
        slots: int = 4,
        min_labels: int = 15,
        allow_tails: bool = False,
        verify: bool = False,
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("nonnegative seed required")
        if type(slots) is not int or not 2 <= slots <= MAXIMUM_SLOTS:
            raise ValueError("slots must be between 2 and 16")
        if type(min_labels) is not int or not 1 <= min_labels <= 15:
            raise ValueError("min_labels must be between 1 and 15")
        self.shape: Shape = Geometry() if shape is None else shape
        if slots > self.shape.slots:
            raise ValueError("slots exceed model geometry")
        self.grouping = Grouping() if grouping is None else grouping
        self.slots = slots
        self.seed = seed
        self.allow_tails = allow_tails
        self.verify = verify
        resolved = manifest_path.resolve()
        raw = read_json(resolved)
        if raw.get("schema") == "fused-replay-min3-v1":
            min_labels = min(min_labels, 3)
            resolved = resolve_ref(raw["source"], resolved.parent, verify=verify)
            raw = read_json(resolved)
        self.min_labels = min_labels
        self.manifest_path = resolved
        self.dataset_sha256 = sha256_file(resolved)
        schema = raw.get("schema")
        self.target_sha256 = string(raw["target_sha256"])
        if HEX64.fullmatch(self.target_sha256) is None:
            raise ValueError("invalid target_sha256")
        self.fusion_sha256: str | None = None
        component_paths: list[Path] = []
        if schema == "fused-mixture-v1":
            self.fusion_sha256 = _fusion_sha(raw)
            for item in sequence(raw["components"]):
                comp = record(item)
                if comp.get("kind") != "fused-corpus-v1":
                    raise ValueError("fused-mixture-v1 requires fused-corpus-v1 components")
                component_paths.append(resolve_ref(comp["source"], resolved.parent, verify=verify))
        elif schema == "corpus-mixture-v1":
            for item in sequence(raw["components"]):
                comp = record(item)
                if comp.get("kind") != "corpus-v1":
                    raise ValueError("corpus-mixture-v1 requires corpus-v1 components")
                component_paths.append(resolve_ref(comp["source"], resolved.parent, verify=verify))
        elif schema == "fused-corpus-v1":
            self.fusion_sha256 = _fusion_sha(raw)
            component_paths.append(resolved)
        elif schema == 1:
            component_paths.append(resolved)
        else:
            raise ValueError("unsupported corpus schema: " + str(schema))
        self.fused = self.fusion_sha256 is not None
        self.component_digests = tuple(sha256_file(path) for path in component_paths)
        self.rows = self._load_components(component_paths)
        self.cache = CaptureCache(
            hidden=self.shape.hidden,
            min_labels=self.min_labels,
            allow_tails=self.allow_tails,
            verify=self.verify,
        )
        self._build_plan()

    def __enter__(self) -> "TrainingCorpus":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.cache.close()

    def _load_components(self, paths: list[Path]) -> tuple[CorpusRecord, ...]:
        protected: set[str] = {"heldout24"}
        raw_items: list[tuple[Record, Path]] = []
        for path in paths:
            manifest = read_json(path)
            if string(manifest["target_sha256"]) != self.target_sha256:
                raise ValueError("component target_sha256 differs from corpus")
            if self.fused:
                if manifest.get("schema") != "fused-corpus-v1":
                    raise ValueError("expected fused-corpus-v1 component")
                if _fusion_sha(manifest) != self.fusion_sha256:
                    raise ValueError("component fusion_sha256 differs from mixture")
            elif manifest.get("schema") != 1:
                raise ValueError("expected corpus-v1 component")
            protected.update(string(v).strip() for v in sequence(manifest.get("protected", [])))
            train_count = 0
            for item in sequence(manifest["records"]):
                row = record(item)
                role = string(row["role"])
                if role != "train":
                    protected.add(string(row["id"]).strip())
                    protected.add(string(row["group"]).strip())
                    protected.update(string(v).strip() for v in sequence(row.get("aliases", [])))
                    continue
                train_count += 1
                raw_items.append((row, path.parent))
            expected = manifest.get("expected_train")
            if expected is not None and integer(expected) != train_count:
                raise ValueError("training count mismatch in " + str(path))
        frozen_protected = frozenset(protected)
        identities: dict[str, tuple[str, bool]] = {}
        for row, _ in raw_items:
            check_train_record(row, frozen_protected)
            name = string(row["id"]).strip()
            source = string(row["source"])
            aliases = [string(v).strip() for v in sequence(row.get("aliases", []))]
            if name in identities:
                raise ValueError("duplicate training identity: " + name)
            identities[name] = (name, False)
            for alias in aliases:
                family = _is_family_alias(source, alias, aliases)
                previous, shared = identities.setdefault(alias, (name, family))
                if previous != name and not (family and shared):
                    raise ValueError(f"duplicate training identity or alias: {previous} and {name}")
        rows: list[CorpusRecord] = []
        prompt_hashes: set[str] = set()
        for row, root in raw_items:
            record_id = string(row["id"]).strip()
            meta_path = resolve_ref(row["metadata"], root, verify=self.verify)
            metadata = read_json(meta_path)
            expected_sem = FUSED_SEMANTICS if self.fused else TAP_SEMANTICS
            if (
                metadata.get("taps") != list(TAPS)
                or metadata.get("feature_semantics") != expected_sem
            ):
                raise ValueError("capture semantics mismatch: " + record_id)
            if metadata.get("fusion_sha256") != self.fusion_sha256:
                raise ValueError("record and corpus fusion_sha256 differ: " + record_id)
            if metadata.get("target_sha256", self.target_sha256) != self.target_sha256:
                raise ValueError("record and corpus target_sha256 differ: " + record_id)
            prompt_len = integer(metadata["prompt_tokens"])
            prompt_hash = sha256_bytes(
                canonical_json({"tokens": sequence(metadata["input_tokens"])[:prompt_len]})[:-1]
            )
            if prompt_hash in frozen_protected:
                raise ValueError("protected tokenized prompt in training corpus: " + record_id)
            if len(paths) > 1 and prompt_hash in prompt_hashes:
                raise ValueError("duplicate tokenized prompt across mixture: " + record_id)
            prompt_hashes.add(prompt_hash)
            selected = capture_supervision(
                record_id, metadata, min_labels=self.min_labels, allow_tails=self.allow_tails
            )
            anchors = tuple(w.anchor for w in selected)
            lengths = tuple(len(w.labels) for w in selected)
            topic = row.get("topic")
            category = topic.strip() if isinstance(topic, str) and topic.strip() else "unclassified"
            rows.append(
                CorpusRecord(
                    identity=record_id,
                    role="train",
                    entry=row,
                    root=root,
                    anchors=anchors,
                    label_lengths=lengths,
                    unique_positions=position_count(anchors, lengths),
                    cache_key=_entry_cache_key(record_id, row, self.min_labels, self.allow_tails),
                    category=category,
                    source=string(row["source"]),
                    group=string(row["group"]).strip(),
                    aliases=tuple(string(v).strip() for v in sequence(row.get("aliases", []))),
                )
            )
        return tuple(rows)

    def _build_plan(self) -> None:
        ends: list[int] = []
        for row in self.rows:
            ends.append((ends[-1] if ends else 0) + len(row.anchors))
        if not ends or not ends[-1]:
            raise ValueError("training corpus has no supervised windows")
        self._ends = tuple(ends)
        self.count = self._ends[-1]
        self.unique_positions = sum(
            position_count(
                row.anchors,
                tuple(min(self.slots - 1, length) for length in row.label_lengths),
            )
            for row in self.rows
        )
        logical = self.grouping.logical_windows
        self._physical_limits = tuple(
            self.grouping.windows(self.shape, row.anchors[-1], self.slots) if row.anchors else 1
            for row in self.rows
        )
        self._limits = tuple(
            min(len(row.anchors), logical or phys) if row.anchors else 1
            for row, phys in zip(self.rows, self._physical_limits, strict=True)
        )
        self._members: array[int] = (
            array("H") if max(len(row.anchors) for row in self.rows) <= 65536 else array("Q")
        )
        self._starts: array[int] = array("Q")
        self._order: array[int] = array("Q")
        generator = random.Random(self.seed)
        for index, row in enumerate(self.rows):
            count = len(row.anchors)
            members = list(range(count))
            generator.shuffle(members)
            start = len(self._members)
            self._members.fromlist(members)
            parts = math.ceil(count / self._limits[index])
            for part in range(parts):
                self._starts.append(start + part * count // parts)
        self._order.extend(range(len(self._starts)))
        self._starts.append(len(self._members))
        generator.shuffle(self._order)
        self.groups_per_pass = len(self._order)

    def group(self, cursor: int) -> tuple[int, tuple[int, ...], int | None]:
        if type(cursor) is not int or cursor < 0:
            raise ValueError("nonnegative cursor required")
        group_idx = self._order[cursor % self.groups_per_pass]
        start = self._starts[group_idx]
        seq_idx = bisect.bisect_right(self._ends, start)
        indices = tuple(sorted(self._members[start : self._starts[group_idx + 1]]))
        piece_limit = (
            self._physical_limits[seq_idx] if self.grouping.logical_windows is not None else None
        )
        return seq_idx, indices, piece_limit

    def load(self, sequence_idx: int) -> Capture:
        row = self.rows[sequence_idx]
        return self.cache.get(row.cache_key, row.entry, row.root)

    def load_sequence(self, index: int) -> tuple[Tensor, tuple[int, ...]]:
        row = self.rows[index]
        capture = self.cache.load(row.entry, row.root)
        return capture.features, capture.tokens

    def sample(self, cursor: int) -> tuple[Capture, tuple[Window, ...], int | None]:
        seq_idx, indices, piece_limit = self.group(cursor)
        row = self.rows[seq_idx]
        capture = self.cache.get(row.cache_key, row.entry, row.root)
        if len(capture.windows) != len(row.anchors):
            raise ValueError("admitted and materialized window disagreement")
        selected = tuple(capture.windows[i] for i in indices)
        next_idx, _, _ = self.group(cursor + 1)
        upcoming = self.rows[next_idx]
        self.cache.prefetch(upcoming.cache_key, upcoming.entry, upcoming.root)
        return capture, selected, piece_limit
