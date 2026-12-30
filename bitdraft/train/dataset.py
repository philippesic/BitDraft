import bisect
import hashlib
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
from bitdraft.data.protection import (
    canonical_identity,
    has_heldout_identity,
    has_heldout_record_identity,
    is_family_alias,
)
from bitdraft.data.screen import ScreenGuard, capture_source
from bitdraft.io import (
    Record,
    integer,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_file,
    string,
)
from bitdraft.model.w1m import Geometry
from bitdraft.supervision import Window as Window
from bitdraft.supervision import capture_supervision as capture_supervision
from bitdraft.supervision import prompt_identity, record_names, training_windows
from bitdraft.supervision import span_supervision as span_supervision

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


def check_train_record(row: Record, protected: frozenset[str] = frozenset({"heldout24"})) -> None:
    _check_record(row, {name.strip() for name in protected} | {"heldout24"})


def _check_record(row: Record, blocked: set[str]) -> None:
    if string(row["role"]) != "train":
        raise ValueError("non-train record refused for training")
    if string(row["ancestry"]) != "verified":
        raise ValueError("unverified training record provenance")
    record_id = string(row["id"]).strip()
    string(row["group"])
    names = record_names(row)
    if (
        not blocked.isdisjoint(names)
        or has_heldout_identity(names)
        or has_heldout_record_identity(row)
    ):
        raise ValueError("protected identity in training record: " + record_id)


def _finite_array(values: FeatureArray) -> bool:
    if values.dtype == np.float16:
        half = values.view(np.uint16).reshape(-1)
        for start in range(0, half.size, FINITE_BLOCK):
            if bool(((half[start : start + FINITE_BLOCK] & 0x7C00) == 0x7C00).any()):
                return False
        return True
    single = values.view(np.uint32).reshape(-1)
    for start in range(0, single.size, FINITE_BLOCK):
        if bool(((single[start : start + FINITE_BLOCK] & 0x7F800000) == 0x7F800000).any()):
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
    if expected_sha256 is not None and hashlib.sha256(target).hexdigest() != expected_sha256:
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
    soft_ids: Tensor | None = None
    soft_logprobs: Tensor | None = None
    soft_index: dict[int, int] | None = None

    @property
    def bytes(self) -> int:
        return self.features.numel() * self.features.element_size()


def _load_soft(
    metadata: Record,
    files: dict[str, tuple[Path, str | None]],
    verify: bool,
    device: str | torch.device | None,
) -> tuple[Tensor, Tensor, dict[int, int]]:
    if "soft_targets" not in metadata:
        raise ValueError("soft targets requested but missing soft_targets metadata")
    meta = record(metadata["soft_targets"])
    fname = string(meta.get("file", "soft.bin"))
    k = integer(meta["k"])
    n_pos = integer(meta["positions"])
    if not 1 <= k <= 64 or n_pos < 1:
        raise ValueError("invalid soft_targets geometry")
    positions = [integer(v) for v in sequence(metadata["logit_positions"])]
    greedy = [integer(v) for v in sequence(metadata["greedy_ids"])]
    if len(positions) != n_pos or len(greedy) != n_pos:
        raise ValueError("soft_targets positions disagree with logit_positions or greedy_ids")
    if fname not in files:
        raise ValueError("missing soft target file: " + fname)
    spath, expected_sha = files[fname]
    if verify and (expected_sha is None or HEX64.fullmatch(expected_sha) is None):
        raise ValueError("verified capture requires pinned sha256 file_ref for " + fname)
    row_bytes = k * 8
    if spath.stat().st_size != n_pos * row_bytes:
        raise ValueError("soft target file size mismatch: " + fname)
    raw = np.empty((n_pos, row_bytes), dtype=np.uint8)
    _read_exact(spath, raw.data.cast("B"), expected_sha if verify else None)
    ids = np.ascontiguousarray(raw[:, : k * 4].view(np.int32))
    lps = np.ascontiguousarray(raw[:, k * 4 :].view(np.float32))
    if not _finite_array(lps):
        raise ValueError("nonfinite soft target log-probabilities")
    if float(lps.max()) > 1e-4:
        raise ValueError("positive soft target log-probability")
    if k > 1 and not bool((lps[:, :-1] >= lps[:, 1:] - 1e-6).all()):
        raise ValueError("soft target log-probabilities are not descending")
    if not bool((ids[:, 0] == np.asarray(greedy, dtype=np.int32)).all()):
        raise ValueError("soft target top-1 id disagrees with greedy_ids")
    soft_ids = torch.from_numpy(ids)
    soft_lps = torch.from_numpy(lps)
    if device is not None:
        soft_ids = soft_ids.to(device)
        soft_lps = soft_lps.to(device)
    soft_index = {pos: idx for idx, pos in enumerate(positions)}
    return soft_ids, soft_lps, soft_index


def _require_pinned_ref(raw: object, label: str) -> Record:
    if not isinstance(raw, dict):
        raise ValueError("verified capture requires pinned file_ref with sha256 for " + label)
    ref = record(raw)
    string(ref["path"])
    if "sha256" not in ref:
        raise ValueError("verified capture requires pinned sha256 digest for " + label)
    digest = string(ref["sha256"])
    if HEX64.fullmatch(digest) is None:
        raise ValueError("invalid sha256 digest for " + label)
    return ref


def _resolve_files(
    entry: Record, root: Path, *, require_sha256: bool = False
) -> dict[str, tuple[Path, str | None]]:
    files: dict[str, tuple[Path, str | None]] = {}
    for item in sequence(entry["files"]):
        if require_sha256:
            ref = _require_pinned_ref(item, "files")
            path = resolve_ref(ref, root, verify=False)
            if "bytes" in ref and path.stat().st_size != integer(ref["bytes"]):
                raise ValueError(f"size mismatch for {path}")
            digest: str | None = string(ref["sha256"])
        else:
            path = resolve_ref(item, root, verify=False)
            digest = (
                string(record(item)["sha256"])
                if isinstance(item, dict) and "sha256" in item
                else None
            )
        if path.name in files:
            raise ValueError("duplicate capture filename: " + path.name)
        files[path.name] = (path, digest)
    return files


def _verify_token_stream(
    path: Path,
    expected_tokens: tuple[int, ...],
    expected_tokens_sha: str,
) -> None:
    stream = read_json(path)
    if "tokens" not in stream or "tokens_sha256" not in stream:
        raise ValueError("verified token-stream.json missing tokens or tokens_sha256")
    stream_tokens = tuple(integer(v) for v in sequence(stream["tokens"]))
    stream_sha = string(stream["tokens_sha256"])
    if stream_tokens != expected_tokens or stream_sha != expected_tokens_sha:
        raise ValueError("token-stream.json disagrees with capture input_tokens")
    if "origin" in stream and stream["origin"] is not None:
        origin = record(stream["origin"])
        if "source_metadata" in origin and origin["source_metadata"] is not None:
            origin_ref = _require_pinned_ref(
                origin["source_metadata"], "token-stream.origin.source_metadata"
            )
            resolve_ref(origin_ref, path.parent, verify=True)


def _verify_fusion_measurement(
    path: Path,
    *,
    fused: bool,
    expected_target: Path | None,
) -> None:
    meas = read_json(path)
    if "converted" in meas and meas["converted"] is not None:
        conv_ref = _require_pinned_ref(meas["converted"], "fusion-measurement.converted")
        conv_path = resolve_ref(conv_ref, path.parent, verify=True)
        if expected_target is not None and conv_path.resolve() != expected_target.resolve():
            raise ValueError("fusion-measurement.json converted target mismatch")
    elif fused:
        raise ValueError(
            "verified fused capture fusion-measurement.json requires pinned converted ref"
        )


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
    load_soft: bool = False,
) -> Capture:
    record_id = string(entry["id"])
    if verify:
        _require_pinned_ref(entry["metadata"], "metadata")
    meta_path = resolve_ref(entry["metadata"], root, verify=verify)
    metadata = read_json(meta_path)
    semantics = string(metadata["feature_semantics"])
    if metadata.get("taps") != list(TAPS):
        raise ValueError("capture tap semantics mismatch")
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    selected = tuple(training_windows(entry, metadata, min_labels, allow_tails))
    feature_dtype = string(metadata.get("feature_dtype", "float32"))
    if feature_dtype not in ("float16", "float32"):
        raise ValueError("unsupported feature dtype: " + feature_dtype)
    half = feature_dtype == "float16"
    width = 2 if half else 4
    n = len(tokens)
    files = _resolve_files(entry, root, require_sha256=verify)
    if verify:
        is_fused = semantics == FUSED_SEMANTICS
        fused_name = "fused.f16" if half else "fused.f32"
        expected_fused_path = files[fused_name][0] if is_fused and fused_name in files else None
        verified_meas: set[Path] = set()
        if "features" in entry and entry["features"] is not None:
            raw_feats = entry["features"]
            if isinstance(raw_feats, list):
                for feat_item in raw_feats:
                    _require_pinned_ref(feat_item, "features")
            else:
                _require_pinned_ref(raw_feats, "features")
        for opt_key in ("soft_targets", "fusion_measurement", "raw_capture"):
            if opt_key in entry and entry[opt_key] is not None:
                ref = _require_pinned_ref(entry[opt_key], opt_key)
                resolved_opt = resolve_ref(ref, root, verify=True)
                if opt_key == "fusion_measurement":
                    _verify_fusion_measurement(
                        resolved_opt, fused=is_fused, expected_target=expected_fused_path
                    )
                    verified_meas.add(resolved_opt.resolve())
        for meta_key in ("fusion_measurement", "raw_capture"):
            if meta_key in metadata and metadata[meta_key] is not None:
                ref = _require_pinned_ref(metadata[meta_key], meta_key)
                resolved_meta = resolve_ref(ref, meta_path.parent, verify=True)
                if meta_key == "fusion_measurement":
                    _verify_fusion_measurement(
                        resolved_meta, fused=is_fused, expected_target=expected_fused_path
                    )
                    verified_meas.add(resolved_meta.resolve())
        if "soft_targets" in metadata and metadata["soft_targets"] is not None:
            st_meta = record(metadata["soft_targets"])
            if "path" in st_meta:
                ref = _require_pinned_ref(st_meta, "soft_targets")
                resolve_ref(ref, meta_path.parent, verify=True)
        if "fused_source" in metadata and metadata["fused_source"] is not None:
            fs = record(metadata["fused_source"])
            if "metadata" in fs and fs["metadata"] is not None:
                _require_pinned_ref(fs["metadata"], "fused_source.metadata")
            if "features" in fs and fs["features"] is not None:
                for feat_item in sequence(fs["features"]):
                    _require_pinned_ref(feat_item, "fused_source.features")
        if "fusion-measurement.json" in files:
            mpath, msha = files["fusion-measurement.json"]
            if msha is None or sha256_file(mpath) != msha:
                raise ValueError("fusion-measurement.json sha256 mismatch: " + str(mpath))
            _verify_fusion_measurement(mpath, fused=is_fused, expected_target=expected_fused_path)
            verified_meas.add(mpath.resolve())
        has_token_replay = "token_replay" in metadata and metadata["token_replay"] is not None
        expected_tokens_sha = canonical_identity({"tokens": list(tokens)})
        verified_token_streams: list[Path] = []
        if "token-stream.json" in files:
            ts_path, ts_sha = files["token-stream.json"]
            if ts_sha is None or sha256_file(ts_path) != ts_sha:
                raise ValueError("token-stream.json sha256 mismatch: " + str(ts_path))
            _verify_token_stream(ts_path, tokens, expected_tokens_sha)
            verified_token_streams.append(ts_path)
        if "token_stream" in entry and entry["token_stream"] is not None:
            ts_ref = _require_pinned_ref(entry["token_stream"], "token_stream")
            ts_path = resolve_ref(ts_ref, root, verify=True)
            _verify_token_stream(ts_path, tokens, expected_tokens_sha)
            verified_token_streams.append(ts_path)
        if "token_stream" in metadata and metadata["token_stream"] is not None:
            ts_ref = _require_pinned_ref(metadata["token_stream"], "token_stream")
            ts_path = resolve_ref(ts_ref, meta_path.parent, verify=True)
            _verify_token_stream(ts_path, tokens, expected_tokens_sha)
            verified_token_streams.append(ts_path)
        if has_token_replay:
            replay_meta = record(metadata["token_replay"])
            if "source_metadata" not in replay_meta or replay_meta["source_metadata"] is None:
                raise ValueError(
                    "verified replay capture requires pinned token_replay.source_metadata"
                )
            source_ref = _require_pinned_ref(
                replay_meta["source_metadata"], "token_replay.source_metadata"
            )
            resolve_ref(source_ref, meta_path.parent, verify=True)
            if "tokens_sha256" in replay_meta and replay_meta["tokens_sha256"] is not None:
                if string(replay_meta["tokens_sha256"]) != expected_tokens_sha:
                    raise ValueError(
                        "token_replay tokens_sha256 disagrees with capture input_tokens"
                    )
            if "token_stream" in replay_meta and replay_meta["token_stream"] is not None:
                ts_ref = _require_pinned_ref(
                    replay_meta["token_stream"], "token_replay.token_stream"
                )
                ts_path = resolve_ref(ts_ref, meta_path.parent, verify=True)
                _verify_token_stream(ts_path, tokens, expected_tokens_sha)
                verified_token_streams.append(ts_path)
            if not verified_token_streams:
                raise ValueError("verified replay capture requires pinned token-stream.json")
        sidecar_meas = meta_path.parent / "fusion-measurement.json"
        if is_fused and has_token_replay and not verified_meas:
            raise ValueError(
                "verified fused replay capture requires pinned file_ref for fusion-measurement.json"
            )
        if sidecar_meas.is_file() and sidecar_meas.resolve() not in verified_meas:
            if has_token_replay:
                raise ValueError(
                    "verified replay capture requires pinned file_ref for fusion-measurement.json"
                )
            if is_fused:
                _verify_fusion_measurement(
                    sidecar_meas, fused=True, expected_target=expected_fused_path
                )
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
        if verify and (expected_sha is None or HEX64.fullmatch(expected_sha) is None):
            raise ValueError("verified capture requires pinned sha256 file_ref for " + fname)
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
        soft_ids, soft_lps, soft_index = (
            _load_soft(metadata, files, verify, device) if load_soft else (None, None, None)
        )
        return Capture(
            record_id,
            tokens,
            features,
            selected,
            True,
            fusion_sha,
            category,
            soft_ids,
            soft_lps,
            soft_index,
        )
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
        if verify and (expected_sha is None or HEX64.fullmatch(expected_sha) is None):
            raise ValueError("verified capture requires pinned sha256 file_ref for " + fname)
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
    soft_ids, soft_lps, soft_index = (
        _load_soft(metadata, files, verify, device) if load_soft else (None, None, None)
    )
    return Capture(
        record_id,
        tokens,
        features,
        selected,
        False,
        None,
        category,
        soft_ids,
        soft_lps,
        soft_index,
    )


class CaptureCache:
    def __init__(
        self,
        *,
        hidden: int = 2560,
        min_labels: int = 15,
        allow_tails: bool = False,
        verify: bool = False,
        max_entries: int = 1,
        load_soft: bool = False,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.hidden = hidden
        self.min_labels = min_labels
        self.allow_tails = allow_tails
        self.verify = verify
        self.max_entries = max_entries
        self.load_soft = load_soft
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
            load_soft=self.load_soft,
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
        capture = future.result() if future is not None else self.load(entry, root)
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
        calibration_only: bool = False,
        load_soft: bool = False,
        clearance_bundle: Path | None = None,
        clearance_bundle_sha256: str | None = None,
    ) -> None:
        self.calibration_only = calibration_only
        self.load_soft = load_soft
        self.clearance_bundle = clearance_bundle
        self.clearance_bundle_sha256 = clearance_bundle_sha256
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
        protected = {"heldout24", *(string(v).strip() for v in sequence(raw.get("protected", [])))}
        if raw.get("schema") == "fused-replay-min3-v1":
            min_labels = min(min_labels, 3)
            resolved = resolve_ref(raw["source"], resolved.parent, verify=verify)
            raw = read_json(resolved)
            protected.update(string(v).strip() for v in sequence(raw.get("protected", [])))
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
        self.rows = self._load_components(component_paths, protected)
        self.cache = CaptureCache(
            hidden=self.shape.hidden,
            min_labels=self.min_labels,
            allow_tails=self.allow_tails,
            verify=self.verify,
            load_soft=self.load_soft,
        )
        self._build_plan()

    def __enter__(self) -> "TrainingCorpus":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.cache.close()

    def _load_components(self, paths: list[Path], protected: set[str]) -> tuple[CorpusRecord, ...]:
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
                    protected.update(record_names(row))
                    if "metadata" in row:
                        meta = resolve_ref(row["metadata"], path.parent, verify=self.verify)
                        protected.add(prompt_identity(read_json(meta)))
                    continue
                train_count += 1
                raw_items.append((row, path.parent))
            expected = manifest.get("expected_train")
            if expected is not None and integer(expected) != train_count:
                raise ValueError("training count mismatch in " + str(path))
        identities: dict[str, tuple[str, bool]] = {}
        for row, _ in raw_items:
            _check_record(row, protected)
            name = string(row["id"]).strip()
            source = string(row["source"])
            aliases = [string(v).strip() for v in sequence(row.get("aliases", []))]
            if name in identities:
                raise ValueError("duplicate training identity: " + name)
            identities[name] = (name, False)
            for alias in aliases:
                family = is_family_alias(source, alias, aliases)
                previous, shared = identities.setdefault(alias, (name, family))
                if previous != name and not (family and shared):
                    raise ValueError(f"duplicate training identity or alias: {previous} and {name}")
        rows: list[CorpusRecord] = []
        guard = ScreenGuard(
            protected,
            "calibration" if self.calibration_only else "fit",
            clearance_bundle=self.clearance_bundle,
            clearance_bundle_sha256=self.clearance_bundle_sha256,
            clearance_phase="train",
        )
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
            if self.load_soft:
                if "soft_targets" not in metadata:
                    raise ValueError("missing soft_targets metadata: " + record_id)
                st_file = string(record(metadata["soft_targets"]).get("file", "soft.bin"))
                if st_file not in _resolve_files(row, root):
                    raise ValueError("missing soft target file for record: " + record_id)
            prompt_hash = prompt_identity(metadata)
            guard.check(
                row,
                prompt_hash,
                self.target_sha256,
                metadata,
                source=capture_source(row, root),
                metadata_root=meta_path.parent,
            )
            if prompt_hash in protected:
                raise ValueError("protected tokenized prompt in training corpus: " + record_id)
            if prompt_hash in prompt_hashes:
                raise ValueError("duplicate tokenized prompt in training corpus: " + record_id)
            prompt_hashes.add(prompt_hash)
            selected = training_windows(row, metadata, self.min_labels, self.allow_tails)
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
        self.screened = guard.screened is True
        self.screen_identities = guard.used
        self.screen_protected = protected if self.screened else set()
        self.isolation_digest: str | None = guard.clearance_digest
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
            row.unique_positions
            if self.slots - 1 >= 15
            else position_count(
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
