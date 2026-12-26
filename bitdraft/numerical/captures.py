import json
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import TypeAlias, cast

import numpy as np
import torch
from torch import Tensor

from bitdraft.contracts import Record, integer, record, sequence, string
from bitdraft.data import Artifact, Supervision, capture_supervision
from bitdraft.data import CaptureSpec as CaptureSpec

HalfArray: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.float16]]"
FloatArray: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.float32]]"
IntArray: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.int32]]"

TAPS = (2, 6, 10, 14, 18, 22, 26, 30)
READERS = 4
FINITE_BLOCK = 128 * 1024
TAP_SEMANTICS = "zero_based_pre_block_input_all_tokens"
FUSED_SEMANTICS = "fused_pre_encoder_norm_v1"


@dataclass(frozen=True)
class SoftTargets:
    rows: dict[int, int]
    ids: Tensor
    logprobs: Tensor


@dataclass(frozen=True)
class Capture:
    tokens: tuple[int, ...]
    features: Tensor
    windows: tuple[Supervision, ...]
    fusion: str | None = None
    soft: SoftTargets | None = None
    piece_limit: int | None = None

    @property
    def bytes(self) -> int:
        return self.features.numel() * self.features.element_size()


def finite(values: "HalfArray | FloatArray") -> bool:
    if values.dtype == np.float16:
        half = values.view(np.uint16).reshape(-1)
        for start in range(0, half.size, FINITE_BLOCK):
            chunk16 = half[start : start + FINITE_BLOCK]
            if bool(((chunk16 >= 0x7C00) & (chunk16 < 0x8000) | (chunk16 >= 0xFC00)).any()):
                return False
        return True
    single = values.view(np.uint32).reshape(-1)
    for start in range(0, single.size, FINITE_BLOCK):
        chunk32 = single[start : start + FINITE_BLOCK]
        if bool(((chunk32 >= 0x7F800000) & (chunk32 < 0x80000000) | (chunk32 >= 0xFF800000)).any()):
            return False
    return True


def soft_targets(metadata: Record, files: dict[str, Artifact]) -> SoftTargets | None:
    if "soft_targets" not in metadata:
        return None
    soft = record(metadata["soft_targets"])
    positions = tuple(integer(v) for v in sequence(metadata["logit_positions"]))
    k = integer(soft["k"])
    ref = files.get(string(soft["file"]))
    if (
        ref is None
        or not 1 <= k <= 64
        or integer(soft["positions"]) != len(positions)
        or ref.size != len(positions) * k * 8
    ):
        raise ValueError("soft target file geometry differs from the capture")
    data = bytearray(ref.size)
    ref.read_verified(memoryview(data))
    raw = torch.from_numpy(cast(IntArray, np.frombuffer(bytes(data), dtype=np.int32)).copy())
    rows = raw.view(len(positions), 2, k)
    ids = rows[:, 0].long()
    logprobs = rows[:, 1].contiguous().view(torch.float32)
    if not bool(torch.isfinite(logprobs).all()) or bool((logprobs > 1e-4).any()):
        raise ValueError("soft target log-probabilities must be finite and at most zero")
    return SoftTargets({position: row for row, position in enumerate(positions)}, ids, logprobs)


def load_capture(
    spec: CaptureSpec,
    byte_budget: int,
    hidden: int = 2560,
    readers: ThreadPoolExecutor | None = None,
    fusion: str | None = None,
) -> Capture:
    if type(byte_budget) is not int or byte_budget < 1 or hidden < 1:
        raise ValueError("explicit capture byte budget required")
    if spec.metadata.size > min(16 * 1024 * 1024, byte_budget // 32):
        raise ValueError("metadata exceeds capture budget")
    spec.metadata.verify()
    metadata = record(cast(object, json.loads(spec.metadata.path.read_text())))
    if fusion is not None:
        return load_fused(spec, metadata, byte_budget, hidden, fusion)
    if metadata.get("taps") != list(TAPS) or metadata.get("feature_semantics") != TAP_SEMANTICS:
        raise ValueError("capture tap or feature semantics mismatch")
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    positions = tuple(integer(v) for v in sequence(metadata["logit_positions"]))
    labels = tuple(integer(v) for v in sequence(metadata["greedy_ids"]))
    selected = capture_supervision(spec.identity, metadata)
    feature_dtype = metadata.get("feature_dtype", "float32")
    if feature_dtype not in ("float32", "float16"):
        raise ValueError("unsupported feature storage dtype")
    suffix = "f16" if feature_dtype == "float16" else "f32"
    storage_size = 2 if feature_dtype == "float16" else 4
    n = len(tokens)
    expected_size = n * hidden * len(TAPS) * 4
    if expected_size * 3 + spec.metadata.size * 32 > byte_budget:
        raise ValueError("capture materialization exceeds byte budget")
    files = {ref.path.name: ref for ref in spec.files}
    if len(files) != len(spec.files):
        raise ValueError("duplicate capture filenames")
    for tap in TAPS:
        ref = files.get(f"layer-{tap}.{suffix}")
        if ref is None or ref.size != n * hidden * storage_size:
            raise ValueError("capture feature geometry mismatch")
    feature_names = {f"layer-{tap}.{suffix}" for tap in TAPS}
    for ref in spec.files:
        if ref.path.name not in feature_names:
            ref.verify()
    for name, expected in (
        ("inputs.npy", tokens),
        ("label_positions.npy", positions),
        ("labels.npy", labels),
    ):
        if name in files:
            array = cast(IntArray, np.load(files[name].path, mmap_mode="r", allow_pickle=False))
            if (
                array.dtype != np.dtype("int32")
                or (array.ndim != 1 or array.size != len(expected))
                or tuple(integer(v) for v in sequence(cast(object, array.tolist()))) != expected
            ):
                raise ValueError("capture array metadata disagreement")
    shape = (len(TAPS), n, hidden)
    taps: HalfArray | FloatArray = (
        np.empty(shape, dtype=np.float16)
        if storage_size == 2
        else np.empty(shape, dtype=np.float32)
    )
    raw = taps.data.cast("B")
    size = n * hidden * storage_size
    parts = [
        (files[f"layer-{tap}.{suffix}"], raw[index * size : (index + 1) * size])
        for index, tap in enumerate(TAPS)
    ]
    del raw
    if readers is None:
        for ref, part in parts:
            ref.read_verified(part)
    else:
        reads = [readers.submit(ref.read_verified, part) for ref, part in parts]
        wait(reads)
        for read in reads:
            read.result()
    del parts
    if not finite(taps):
        raise ValueError("nonfinite teacher features")
    stored = torch.from_numpy(taps)
    features = torch.empty((n, len(TAPS), hidden), dtype=stored.dtype)
    features.copy_(stored.permute(1, 0, 2))
    del stored, taps
    features = features.view(n, len(TAPS) * hidden)
    return Capture(tokens, features, selected, None, soft_targets(metadata, files))


def load_fused(
    spec: CaptureSpec, metadata: Record, byte_budget: int, hidden: int, fusion: str
) -> Capture:
    if (
        metadata.get("taps") != list(TAPS)
        or metadata.get("feature_semantics") != FUSED_SEMANTICS
        or metadata.get("fusion_sha256") != fusion
    ):
        raise ValueError("fused capture semantics or fusion table identity mismatch")
    tokens = tuple(integer(v) for v in sequence(metadata["input_tokens"]))
    selected = capture_supervision(spec.identity, metadata, replay_view=spec.replay_view)
    feature_dtype = metadata.get("feature_dtype")
    if feature_dtype not in ("float32", "float16"):
        raise ValueError("unsupported fused storage dtype")
    half = feature_dtype == "float16"
    n = len(tokens)
    if n * hidden * 4 * 3 + spec.metadata.size * 32 > byte_budget:
        raise ValueError("capture materialization exceeds byte budget")
    name = "fused.f16" if half else "fused.f32"
    files = {ref.path.name: ref for ref in spec.files}
    if len(files) != len(spec.files):
        raise ValueError("duplicate capture filenames")
    stored = files.get(name)
    if stored is None or stored.size != n * hidden * (2 if half else 4):
        raise ValueError("fused feature geometry mismatch")
    for ref in spec.files:
        if ref.path.name != name:
            ref.verify()
    values: HalfArray | FloatArray = (
        np.empty((n, hidden), dtype=np.float16) if half else np.empty((n, hidden), dtype=np.float32)
    )
    stored.read_verified(values.data.cast("B"))
    if not finite(values):
        raise ValueError("nonfinite fused features")
    return Capture(
        tokens, torch.from_numpy(values), selected, fusion, soft_targets(metadata, files)
    )


def validate_capture(spec: CaptureSpec, byte_budget: int) -> Record:
    torch.set_num_threads(2)
    checked = load_capture(spec, byte_budget)
    return {
        "status": "passed",
        "checks": "product loader: authenticated arrays, geometry, finite values, tokens, labels and EOG",
        "supervision_windows": len(checked.windows),
        "materialized_bytes": checked.bytes,
    }


class CaptureCache:
    def __init__(self, byte_budget: int, hidden: int = 2560, fusion: str | None = None) -> None:
        if type(byte_budget) is not int or byte_budget < 1:
            raise ValueError("positive cache budget required")
        self.byte_budget = byte_budget
        self.hidden = hidden
        self.fusion = fusion
        self.entries: OrderedDict[str, Capture] = OrderedDict()
        self.loader: ThreadPoolExecutor | None = None
        self.readers: ThreadPoolExecutor | None = None
        self.pending: tuple[str, Future[Capture]] | None = None

    @staticmethod
    def key(spec: CaptureSpec) -> str:
        return (
            ("min3:" if spec.replay_view else "full:")
            + spec.identity
            + ":"
            + spec.metadata.sha256
            + ":"
            + ":".join(ref.sha256 for ref in spec.files)
        )

    def clear(self) -> None:
        self.discard()
        self.entries.clear()

    def discard(self) -> None:
        if self.pending is not None:
            _, future = self.pending
            self.pending = None
            future.cancel()
            wait((future,))

    def load(self, spec: CaptureSpec) -> Capture:
        if self.readers is None:
            self.readers = ThreadPoolExecutor(READERS, "capture-read")
        return load_capture(spec, self.byte_budget, self.hidden, self.readers, self.fusion)

    def get(self, spec: CaptureSpec) -> Capture:
        key = self.key(spec)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        future = None
        if self.pending is not None and self.pending[0] == key:
            future = self.pending[1]
            self.pending = None
        self.clear()
        capture = None
        if future is not None and future.exception() is None:
            capture = future.result()
        del future
        if capture is None:
            capture = self.load(spec)
        self.entries[key] = capture
        return capture

    def prefetch(self, spec: CaptureSpec) -> None:
        key = self.key(spec)
        if key in self.entries or (self.pending is not None and self.pending[0] == key):
            return
        self.discard()
        if self.loader is None:
            self.loader = ThreadPoolExecutor(1, "capture-prefetch")
        self.pending = key, self.loader.submit(self.load, spec)
