from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from bitdraft.io import (
    Record,
    atomic_write_bytes,
    file_ref,
    integer,
    number,
    read_json,
    record,
    resolve_ref,
    sha256_bytes,
    string,
    write_json,
)

from .spec import GLIMMER_DFLASH_NORM_EPS, GLIMMER_HIDDEN_SIZE

# Binary format exact-compatible with branch 8afe7607 (bitdraft/train/fused_codec.py).
CODEC_DTYPE = "int8_g128_sqrt_v1"
CODEC_ALIASES = frozenset({"i8g128", CODEC_DTYPE})
CODEC_FILENAME = "fused.i8g128"
RAW_5TAP_CODEC_FILENAME = "taps5.i8g128"
CODEC_MAGIC = b"BDFC0001"
CODEC_HEADER_STRUCT = struct.Struct("<8sQIIQ")
CODEC_HEADER_BYTES = CODEC_HEADER_STRUCT.size
DEFAULT_GROUP_SIZE = 128
DEFAULT_POWER = 0.5
DEFAULT_MIN_RMS = 1e-2
DEFAULT_BOOTSTRAP_RECORDS = 32
DEFAULT_BOOTSTRAP_BYTES = 512 * 1024 * 1024
DECODE_CHUNK_ROWS = 2048
_RMS_EPS = GLIMMER_DFLASH_NORM_EPS
_FP16_MAX = 65504.0
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _hex64(value: object, message: str) -> str:
    text = string(value)
    if _HEX64.fullmatch(text) is None:
        raise ValueError(message)
    return text


def encoded_byte_size(tokens: int, hidden: int, group_size: int = DEFAULT_GROUP_SIZE) -> int:
    if tokens < 1 or hidden < 1 or group_size < 1 or hidden % group_size != 0:
        raise ValueError("invalid fused codec geometry")
    groups = hidden // group_size
    return CODEC_HEADER_BYTES + hidden * 4 + tokens * (hidden + groups * 2)


def _rms_rows(
    values: np.ndarray[tuple[int, int], np.dtype[np.float32]],
    gamma: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None,
) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    inv_rms = 1.0 / np.sqrt(np.mean(np.square(values), axis=-1, keepdims=True) + _RMS_EPS)
    out = values * inv_rms
    if gamma is not None:
        out = out * gamma[None, :]
    return cast("np.ndarray[tuple[int, int], np.dtype[np.float32]]", out)


def measure_roundtrip(
    original_f16: np.ndarray[tuple[int, int], np.dtype[np.float16]]
    | np.ndarray[tuple[int, int], np.dtype[np.float32]],
    decoded_f16: np.ndarray[tuple[int, int], np.dtype[np.float16]],
    spike_indices: np.ndarray[tuple[int], np.dtype[np.intp]],
    *,
    norm_gamma: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None,
) -> dict[str, float]:
    n_tok = int(original_f16.shape[0])
    raw_e = raw_n = nrm_e = nrm_n = sp_e = sp_n = max_abs = 0.0
    for start in range(0, n_tok, DECODE_CHUNK_ROWS):
        end = min(n_tok, start + DECODE_CHUNK_ROWS)
        orig = np.asarray(original_f16[start:end], dtype=np.float32)
        dec = np.asarray(decoded_f16[start:end], dtype=np.float32)
        diff = dec.astype(np.float64) - orig.astype(np.float64)
        raw_e += float(np.square(diff).sum())
        raw_n += float(np.square(orig.astype(np.float64)).sum())
        max_abs = max(max_abs, float(np.abs(diff).max()))
        e_orig = _rms_rows(orig, norm_gamma)
        e_dec = _rms_rows(dec, norm_gamma)
        e_diff = e_dec.astype(np.float64) - e_orig.astype(np.float64)
        nrm_e += float(np.square(e_diff).sum())
        nrm_n += float(np.square(e_orig.astype(np.float64)).sum())
        sp_e += float(np.square(e_diff[:, spike_indices]).sum())
        sp_n += float(np.square(e_orig[:, spike_indices].astype(np.float64)).sum())
    return {
        "raw_e": raw_e,
        "raw_n": raw_n,
        "nrm_e": nrm_e,
        "nrm_n": nrm_n,
        "sp_e": sp_e,
        "sp_n": sp_n,
        "max_abs": max_abs,
        "raw_rel_l2": math.sqrt(raw_e / max(raw_n, 1e-12)),
        "rmsnorm_rel_l2": math.sqrt(nrm_e / max(nrm_n, 1e-12)),
        "spike_rel_l2": math.sqrt(sp_e / max(sp_n, 1e-12)),
    }


class ChannelScaleAccumulator:
    """Streaming TRAIN-only channel RMS^0.5 scale fitter (exact 8afe7607 numerics)."""

    def __init__(
        self,
        hidden: int = GLIMMER_HIDDEN_SIZE,
        *,
        stride: int = 4,
        power: float = DEFAULT_POWER,
        min_rms: float = DEFAULT_MIN_RMS,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> None:
        if (
            type(hidden) is not int
            or hidden < 1
            or hidden % group_size != 0
            or type(stride) is not int
            or stride < 1
            or not math.isfinite(power)
            or power != DEFAULT_POWER
            or not math.isfinite(min_rms)
            or min_rms <= 0.0
        ):
            raise ValueError("invalid scale fitting parameters for " + CODEC_DTYPE)
        self.hidden = hidden
        self.stride = stride
        self.power = power
        self.min_rms = min_rms
        self.group_size = group_size
        self._sq_sum = np.zeros(hidden, dtype=np.float64)
        self.sampled_tokens = 0
        self.total_tokens = 0
        self.records_used = 0
        self._record_offset = 0
        self._in_record = False

    def begin_record(self) -> None:
        self._record_offset = 0
        self._in_record = True

    def update_chunk(
        self,
        values: np.ndarray[tuple[int, int], np.dtype[np.float16]]
        | np.ndarray[tuple[int, int], np.dtype[np.float32]],
        *,
        context: str = "",
    ) -> None:
        if not self._in_record:
            raise ValueError("begin_record() must be called before update_chunk()")
        if values.ndim != 2 or int(values.shape[1]) != self.hidden:
            raise ValueError("scale accumulator chunk geometry mismatch")
        rows = int(values.shape[0])
        if rows < 1:
            return
        first = (-self._record_offset) % self.stride
        if first < rows:
            sub = np.asarray(values[first :: self.stride], dtype=np.float32)
            if not bool(np.isfinite(sub).all()):
                suffix = f": {context}" if context else ""
                raise ValueError("nonfinite feature value during scale fit" + suffix)
            self._sq_sum += np.square(sub.astype(np.float64)).sum(axis=0)
            self.sampled_tokens += int(sub.shape[0])
        self._record_offset += rows
        self.total_tokens += rows

    def end_record(self) -> None:
        if not self._in_record:
            raise ValueError("end_record() called without matching begin_record()")
        self._in_record = False
        self.records_used += 1

    def add_f16_file(self, path: Path, tokens: int) -> None:
        if tokens < 1 or path.stat().st_size != tokens * self.hidden * 2:
            raise ValueError("f16 feature geometry mismatch: " + str(path))
        self.begin_record()
        mm = np.memmap(path, dtype=np.dtype("<f2"), mode="r", shape=(tokens, self.hidden))
        try:
            block = 4096 * self.stride
            for start in range(0, tokens, block):
                end = min(tokens, start + block)
                self.update_chunk(mm[start:end], context=str(path))
        finally:
            del mm
        self.end_record()

    def finalize(
        self,
        *,
        fit_corpus_sha256: str,
        target_sha256: str | None = None,
        fusion_sha256: str | None = None,
        fit_corpus_bytes: int | None = None,
        scale_origin: str | None = None,
    ) -> tuple[np.ndarray[tuple[int], np.dtype[np.float32]], Record]:
        if self._in_record:
            raise ValueError("cannot finalize scale accumulator mid-record")
        if self.records_used == 0 or self.sampled_tokens == 0:
            raise ValueError("no eligible train records for scale fitting")
        _hex64(fit_corpus_sha256, "invalid fit_corpus_sha256")
        ch_rms = np.sqrt(self._sq_sum / self.sampled_tokens).astype(np.float32)
        ch_scale = np.ascontiguousarray(
            np.power(np.maximum(ch_rms, self.min_rms), self.power), dtype=np.dtype("<f4")
        )
        if not bool(np.isfinite(ch_scale).all()) or float(ch_scale.min()) <= 0.0:
            raise ValueError("invalid fitted channel scales")
        scale_sha = sha256_bytes(ch_scale.tobytes())
        summary: Record = {
            "schema": "fused-codec-scale-v1",
            "format": CODEC_DTYPE,
            "group_size": self.group_size,
            "fit_corpus_sha256": fit_corpus_sha256,
            "hidden": self.hidden,
            "stride": self.stride,
            "power": self.power,
            "min_rms": self.min_rms,
            "records_used": self.records_used,
            "total_tokens": self.total_tokens,
            "sampled_tokens": self.sampled_tokens,
            "rms_min": float(ch_rms.min()),
            "rms_median": float(np.median(ch_rms)),
            "rms_max": float(ch_rms.max()),
            "scale_min": float(ch_scale.min()),
            "scale_max": float(ch_scale.max()),
            "scale_sha256": scale_sha,
        }
        if fit_corpus_bytes is not None:
            summary["fit_corpus_bytes"] = fit_corpus_bytes
        if target_sha256 is not None:
            summary["target_sha256"] = _hex64(target_sha256, "invalid target_sha256")
        if fusion_sha256 is not None:
            summary["fusion_sha256"] = _hex64(fusion_sha256, "invalid fusion_sha256")
        if scale_origin is not None:
            summary["scale_origin"] = string(scale_origin)
        return ch_scale, summary


def write_codec_scale_files(
    out_dir: Path,
    ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
    scale_summary: Record,
) -> tuple[Path, Path]:
    scale_f32 = np.ascontiguousarray(ch_scale, dtype=np.dtype("<f4"))
    scale_bytes = scale_f32.tobytes()
    expected_sha = _hex64(scale_summary.get("scale_sha256"), "invalid scale_sha256")
    if sha256_bytes(scale_bytes) != expected_sha:
        raise ValueError("scale bytes disagree with scale_summary sha256")
    out_dir.mkdir(parents=True, exist_ok=True)
    scale_bin = out_dir / "codec-scale.f32"
    atomic_write_bytes(scale_bin, scale_bytes)
    scale_json = out_dir / "codec-scale.json"
    write_json(scale_json, scale_summary | {"scale_file": file_ref(scale_bin, out_dir)})
    return scale_bin, scale_json


def load_channel_scales(
    scale_spec_path: Path,
    *,
    hidden: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    verify: bool = True,
    expected_target_sha256: str | None = None,
    expected_fusion_sha256: str | None = None,
) -> tuple[np.ndarray[tuple[int], np.dtype[np.float32]], Record]:
    resolved = scale_spec_path.resolve()
    raw = read_json(resolved)
    if raw.get("schema") != "fused-codec-scale-v1":
        raise ValueError("scale_file must have schema fused-codec-scale-v1")
    if string(raw.get("format")) != CODEC_DTYPE:
        raise ValueError("unsupported scale file format")
    if integer(raw.get("hidden")) != hidden:
        raise ValueError(f"scale file hidden ({raw.get('hidden')}) != expected ({hidden})")
    if integer(raw.get("group_size", DEFAULT_GROUP_SIZE)) != group_size:
        raise ValueError("scale file group_size mismatch")
    if number(raw.get("power")) != DEFAULT_POWER:
        raise ValueError("scale file power mismatch")
    scale_sha = _hex64(raw.get("scale_sha256"), "invalid scale_sha256")
    _hex64(raw.get("fit_corpus_sha256"), "invalid fit_corpus_sha256")
    if expected_target_sha256 is not None and "target_sha256" in raw:
        if _hex64(raw["target_sha256"], "invalid target_sha256") != expected_target_sha256:
            raise ValueError("scale file target_sha256 differs from corpus target")
    if expected_fusion_sha256 is not None and "fusion_sha256" in raw:
        if _hex64(raw["fusion_sha256"], "invalid fusion_sha256") != expected_fusion_sha256:
            raise ValueError("scale file fusion_sha256 differs from frozen fusion projection")
    scale_ref = raw["scale_file"]
    if isinstance(scale_ref, dict) and "sha256" in scale_ref:
        if string(record(scale_ref)["sha256"]) != scale_sha:
            raise ValueError("scale_file sha256 differs from scale_sha256")
    bin_path = resolve_ref(scale_ref, resolved.parent, verify=verify)
    raw_bytes = bin_path.read_bytes()
    if len(raw_bytes) != hidden * 4:
        raise ValueError("codec scale binary size mismatch")
    if sha256_bytes(raw_bytes) != scale_sha:
        raise ValueError("codec scale binary sha256 mismatch")
    arr = np.ascontiguousarray(
        np.frombuffer(raw_bytes, dtype=np.dtype("<f4")), dtype=np.dtype("<f4")
    )
    if not bool(np.isfinite(arr).all()) or float(arr.min()) <= 0.0:
        raise ValueError("invalid channel scales loaded from scale file")
    return arr, raw


def codec_manifest_block(
    base_dir: Path,
    scale_bin: Path,
    scale_sha: str,
    fit_corpus_sha: str,
    *,
    filename: str = CODEC_FILENAME,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> Record:
    return {
        "format": CODEC_DTYPE,
        "file": filename,
        "group_size": group_size,
        "power": DEFAULT_POWER,
        "scale_sha256": _hex64(scale_sha, "invalid scale_sha256"),
        "scale_file": file_ref(scale_bin, base_dir),
        "fit_corpus_sha256": _hex64(fit_corpus_sha, "invalid fit_corpus_sha256"),
    }


def encode_fused_int8_g128_chunk(
    values: np.ndarray[tuple[int, int], np.dtype[np.float16]]
    | np.ndarray[tuple[int, int], np.dtype[np.float32]],
    inv_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float16]],
    np.ndarray[tuple[int, int], np.dtype[np.int8]],
]:
    if values.ndim != 2 or inv_scale.ndim != 1 or values.shape[1] != inv_scale.shape[0]:
        raise ValueError("encode chunk inputs have mismatched shapes")
    rows, hidden = int(values.shape[0]), int(values.shape[1])
    if rows < 1 or group_size < 1 or hidden % group_size != 0:
        raise ValueError("invalid fused codec chunk geometry")
    groups = hidden // group_size
    chunk = np.asarray(values, dtype=np.float32)
    if not bool(np.isfinite(chunk).all()):
        raise ValueError("nonfinite fused feature value")
    scaled = (chunk * inv_scale[None, :]).reshape(rows, groups, group_size)
    absmax = np.max(np.abs(scaled), axis=-1)
    # Keep zero groups exact (scale=0 -> code=0); clamp non-zero scales to normal FP16 range.
    raw_sc = absmax / 127.0
    sc_f16 = np.where(absmax > 0.0, np.maximum(raw_sc, 6.103515625e-5), 0.0).astype(np.float16)
    if not bool(np.isfinite(sc_f16).all()):
        raise ValueError("FP16 group scale overflow during fused encoding")
    sc_f32 = sc_f16.astype(np.float32)[:, :, None]
    inv_g = np.where(sc_f32 > 0.0, 1.0 / np.where(sc_f32 > 0.0, sc_f32, 1.0), 0.0)
    q = np.clip(np.rint(scaled * inv_g), -127.0, 127.0).astype(np.int8)
    return (
        cast(
            "np.ndarray[tuple[int, int], np.dtype[np.float16]]",
            np.ascontiguousarray(sc_f16, dtype=np.dtype("<f2")),
        ),
        cast(
            "np.ndarray[tuple[int, int], np.dtype[np.int8]]",
            np.ascontiguousarray(q.reshape(rows, hidden), dtype=np.int8),
        ),
    )


def encode_fused_int8_g128(
    values: np.ndarray[tuple[int, int], np.dtype[np.float16]]
    | np.ndarray[tuple[int, int], np.dtype[np.float32]],
    ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> bytes:
    if values.ndim != 2 or ch_scale.ndim != 1 or values.shape[1] != ch_scale.shape[0]:
        raise ValueError("encode inputs have mismatched shapes")
    tokens, hidden = int(values.shape[0]), int(values.shape[1])
    if tokens < 1 or group_size < 1 or hidden % group_size != 0:
        raise ValueError("invalid fused codec geometry")
    scale_f32 = np.ascontiguousarray(ch_scale, dtype=np.dtype("<f4"))
    if not bool(np.isfinite(scale_f32).all()) or float(scale_f32.min()) <= 0.0:
        raise ValueError("channel scale must be finite and strictly positive")
    groups = hidden // group_size
    inv_scale = (1.0 / scale_f32).astype(np.float32)
    group_scales = np.empty((tokens, groups), dtype=np.dtype("<f2"))
    codes = np.empty((tokens, hidden), dtype=np.int8)
    for start in range(0, tokens, DECODE_CHUNK_ROWS):
        end = min(tokens, start + DECODE_CHUNK_ROWS)
        sc_f16, q = encode_fused_int8_g128_chunk(
            values[start:end], inv_scale, group_size=group_size
        )
        group_scales[start:end] = sc_f16
        codes[start:end] = q
    header = CODEC_HEADER_STRUCT.pack(CODEC_MAGIC, tokens, hidden, group_size, 0)
    return header + scale_f32.tobytes() + group_scales.tobytes() + codes.tobytes()


def decode_fused_int8_g128(
    payload: bytes | bytearray | memoryview,
    *,
    expected_tokens: int,
    expected_hidden: int,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
    expected_scale_sha256: str | None = None,
) -> Tensor:
    view = memoryview(payload).cast("B")
    if view.nbytes < CODEC_HEADER_BYTES:
        raise ValueError("compressed fused payload truncated before header")
    magic, tokens, hidden, group_size, flags = CODEC_HEADER_STRUCT.unpack_from(view, 0)
    if magic != CODEC_MAGIC or flags != 0:
        raise ValueError("invalid compressed fused header magic or flags")
    if tokens != expected_tokens or hidden != expected_hidden or group_size != expected_group_size:
        raise ValueError("compressed fused payload geometry mismatch")
    expected_size = encoded_byte_size(tokens, hidden, group_size)
    if view.nbytes != expected_size:
        raise ValueError("compressed fused payload byte length mismatch")
    groups = hidden // group_size
    scale_end = CODEC_HEADER_BYTES + hidden * 4
    scale_bytes = view[CODEC_HEADER_BYTES:scale_end]
    if (
        expected_scale_sha256 is not None
        and hashlib.sha256(scale_bytes).hexdigest() != expected_scale_sha256
    ):
        raise ValueError("compressed fused channel scale sha256 mismatch")
    ch_scale_np = np.frombuffer(scale_bytes, dtype=np.dtype("<f4"))
    if not bool(np.isfinite(ch_scale_np).all()) or float(ch_scale_np.min()) <= 0.0:
        raise ValueError("invalid channel scale in compressed fused payload")
    ch_scale = torch.from_numpy(ch_scale_np.astype(np.float32, copy=True))

    gscale_end = scale_end + tokens * groups * 2
    gscale_np = np.frombuffer(view[scale_end:gscale_end], dtype=np.dtype("<f2")).reshape(
        tokens, groups, 1
    )
    if not bool(np.isfinite(gscale_np).all()) or float(gscale_np.min()) < 0.0:
        raise ValueError("invalid group scale in compressed fused payload")
    codes_np = np.frombuffer(view[gscale_end:], dtype=np.int8).reshape(tokens, groups, group_size)

    out = torch.empty((tokens, hidden), dtype=torch.float16)
    for start in range(0, tokens, DECODE_CHUNK_ROWS):
        end = min(tokens, start + DECODE_CHUNK_ROWS)
        c_chunk = torch.from_numpy(codes_np[start:end].astype(np.float32, copy=True))
        g_chunk = torch.from_numpy(gscale_np[start:end].astype(np.float32, copy=True))
        c_chunk.mul_(g_chunk)
        flat = c_chunk.view(end - start, hidden)
        flat.mul_(ch_scale)
        flat.clamp_(-_FP16_MAX, _FP16_MAX)
        half = flat.half()
        if not bool(torch.isfinite(half).all()):
            raise ValueError("nonfinite value produced while decoding compressed fused features")
        out[start:end] = half
    return out


class StreamingFusedInt8Writer:
    """Atomic streaming writer for BDFC0001 INT8 files with inline roundtrip metrics."""

    def __init__(
        self,
        out_path: Path,
        *,
        tokens: int,
        hidden: int,
        ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
        group_size: int = DEFAULT_GROUP_SIZE,
        norm_gamma: np.ndarray[tuple[int], np.dtype[np.float32]] | None = None,
    ) -> None:
        if tokens < 1 or hidden < 1 or group_size < 1 or hidden % group_size != 0:
            raise ValueError("invalid streaming fused codec geometry")
        scale_f32 = np.ascontiguousarray(ch_scale, dtype=np.dtype("<f4"))
        if scale_f32.shape != (hidden,) or not bool(np.isfinite(scale_f32).all()):
            raise ValueError("invalid channel scale for streaming writer")
        if float(scale_f32.min()) <= 0.0:
            raise ValueError("channel scale must be strictly positive")
        self.out_path = out_path
        self.tokens = tokens
        self.hidden = hidden
        self.group_size = group_size
        self.groups = hidden // group_size
        self._scale_f32 = scale_f32
        self._inv_scale = (1.0 / scale_f32).astype(np.float32)
        self._spike_indices = np.argsort(scale_f32)[::-1][: min(10, hidden)]
        self._norm_gamma = (
            None if norm_gamma is None else np.ascontiguousarray(norm_gamma, dtype=np.float32)
        )
        self._scale_end = CODEC_HEADER_BYTES + hidden * 4
        self._gscale_end = self._scale_end + tokens * self.groups * 2
        self._expected_bytes = encoded_byte_size(tokens, hidden, group_size)
        self._group_scales = np.empty((tokens, self.groups), dtype=np.dtype("<f2"))
        self._written = 0
        self._raw_e = self._raw_n = 0.0
        self._nrm_e = self._nrm_n = 0.0
        self._sp_e = self._sp_n = 0.0
        self._max_abs = 0.0
        self._fusion_e = self._fusion_n = self._fusion_max_abs = 0.0
        self._has_fusion_ref = False
        self._closed = False
        self._finalized = False

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=out_path.parent)
        self._tmp_path = Path(tmp_name)
        try:
            self._sink = os.fdopen(fd, "wb")
            header = CODEC_HEADER_STRUCT.pack(CODEC_MAGIC, tokens, hidden, group_size, 0)
            self._sink.write(header)
            self._sink.write(self._scale_f32.tobytes())
            self._sink.seek(self._gscale_end)
        except BaseException:
            self.abort()
            raise

    def write_chunk(
        self,
        values_f16: np.ndarray[tuple[int, int], np.dtype[np.float16]]
        | np.ndarray[tuple[int, int], np.dtype[np.float32]],
        *,
        reference_f32: np.ndarray[tuple[int, int], np.dtype[np.float32]] | None = None,
    ) -> None:
        if self._closed or self._finalized:
            raise ValueError("cannot write to closed StreamingFusedInt8Writer")
        take = int(values_f16.shape[0])
        if take < 1 or self._written + take > self.tokens:
            raise ValueError("streaming writer chunk exceeds declared token count")
        sc_f16, codes = encode_fused_int8_g128_chunk(
            values_f16, self._inv_scale, group_size=self.group_size
        )
        self._group_scales[self._written : self._written + take] = sc_f16
        self._sink.write(codes.tobytes())

        dec_f32 = (
            codes.astype(np.float32).reshape(take, self.groups, self.group_size)
            * sc_f16.astype(np.float32)[:, :, None]
        ).reshape(take, self.hidden) * self._scale_f32[None, :]
        np.clip(dec_f32, -_FP16_MAX, _FP16_MAX, out=dec_f32)
        dec_f16 = dec_f32.astype(np.float16)
        if not bool(np.isfinite(dec_f16).all()):
            raise ValueError("nonfinite value produced while streaming compressed features")

        chunk_stats = measure_roundtrip(
            values_f16, dec_f16, self._spike_indices, norm_gamma=self._norm_gamma
        )
        self._raw_e += chunk_stats["raw_e"]
        self._raw_n += chunk_stats["raw_n"]
        self._nrm_e += chunk_stats["nrm_e"]
        self._nrm_n += chunk_stats["nrm_n"]
        self._sp_e += chunk_stats["sp_e"]
        self._sp_n += chunk_stats["sp_n"]
        self._max_abs = max(self._max_abs, chunk_stats["max_abs"])
        if reference_f32 is not None:
            self._has_fusion_ref = True
            ref64 = reference_f32.astype(np.float64)
            dec64 = dec_f16.astype(np.float64)
            fdiff = dec64 - ref64
            self._fusion_e += float(np.square(fdiff).sum())
            self._fusion_n += float(np.square(ref64).sum())
            self._fusion_max_abs = max(self._fusion_max_abs, float(np.abs(fdiff).max()))
        self._written += take

    def finalize(self) -> dict[str, float]:
        if self._closed or self._finalized:
            raise ValueError("StreamingFusedInt8Writer already finalized or closed")
        try:
            if self._written != self.tokens:
                raise ValueError("streaming writer finalized before all tokens were written")
            self._sink.seek(self._scale_end)
            self._sink.write(self._group_scales.tobytes())
            self._sink.flush()
            os.fsync(self._sink.fileno())
            self._sink.close()
            self._closed = True
            if self._tmp_path.stat().st_size != self._expected_bytes:
                raise ValueError("streaming compressed file size mismatch")
            os.replace(self._tmp_path, self.out_path)
            self._finalized = True
        except BaseException:
            self.abort()
            raise
        raw_rel = math.sqrt(self._raw_e / max(self._raw_n, 1e-12))
        fusion_rel = (
            math.sqrt(self._fusion_e / max(self._fusion_n, 1e-12))
            if self._has_fusion_ref
            else raw_rel
        )
        return {
            "raw_e": self._raw_e,
            "raw_n": self._raw_n,
            "nrm_e": self._nrm_e,
            "nrm_n": self._nrm_n,
            "sp_e": self._sp_e,
            "sp_n": self._sp_n,
            "max_abs": self._max_abs,
            "raw_rel_l2": raw_rel,
            "rmsnorm_rel_l2": math.sqrt(self._nrm_e / max(self._nrm_n, 1e-12)),
            "spike_rel_l2": math.sqrt(self._sp_e / max(self._sp_n, 1e-12)),
            "fusion_rel_l2": fusion_rel,
            "fusion_max_abs": self._fusion_max_abs if self._has_fusion_ref else self._max_abs,
            "encoded_bytes": float(self._expected_bytes),
        }

    def abort(self) -> None:
        if not self._closed:
            try:
                self._sink.close()
            except OSError:
                pass
            self._closed = True
        if not self._finalized:
            self._tmp_path.unlink(missing_ok=True)


def load_glimmer_fc_from_gguf(
    assistant_gguf: Path,
    *,
    expected_hidden: int = GLIMMER_HIDDEN_SIZE,
    expected_taps: tuple[int, ...] = (2, 14, 26, 38, 50),
) -> tuple[Tensor, Tensor | None, str]:
    """Load and verify Glimmer DFlash2 fc.weight (and optional enc.output_norm.weight) from GGUF.

    Reuses the exact dequantization logic from archived glimmer-pilot/fusion/test.py while
    verifying dflash.target_layers == [2, 14, 26, 38, 50].
    """
    import gguf

    reader = gguf.GGUFReader(str(assistant_gguf))
    layers_field = reader.fields.get("dflash.target_layers")
    if layers_field is None:
        raise ValueError("assistant GGUF missing dflash.target_layers field")
    gguf_layers = tuple(int(v) for v in layers_field.contents())
    if gguf_layers != expected_taps:
        raise ValueError(
            f"assistant GGUF dflash.target_layers {list(gguf_layers)} != expected {list(expected_taps)}"
        )

    def _read_tensor(name: str) -> Tensor | None:
        for tensor in reader.tensors:
            if tensor.name == name:
                arr = np.asarray(
                    gguf.quants.dequantize(tensor.data, tensor.tensor_type), dtype=np.float32
                )
                return torch.from_numpy(np.ascontiguousarray(arr))
        return None

    fc = _read_tensor("fc.weight")
    if fc is None:
        raise ValueError("assistant GGUF missing fc.weight")
    concat_width = len(expected_taps) * expected_hidden
    fc = fc.reshape(expected_hidden, concat_width).contiguous()
    norm_gamma = _read_tensor("enc.output_norm.weight")
    if norm_gamma is not None:
        norm_gamma = norm_gamma.reshape(expected_hidden).contiguous()
    fc_sha = sha256_bytes(fc.numpy().tobytes())
    return fc, norm_gamma, fc_sha


def load_fc_weight_file(
    path: Path,
    *,
    expected_hidden: int = GLIMMER_HIDDEN_SIZE,
    expected_taps: tuple[int, ...] = (2, 14, 26, 38, 50),
) -> tuple[Tensor, Tensor | None, str]:
    """Load fc.weight from either a real DFlash2 GGUF or a .pt/.npz projection bundle."""
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        return load_glimmer_fc_from_gguf(
            path, expected_hidden=expected_hidden, expected_taps=expected_taps
        )
    concat_width = len(expected_taps) * expected_hidden
    if suffix == ".npz":
        with np.load(path) as data:
            fc = torch.from_numpy(np.ascontiguousarray(data["fc_weight"], dtype=np.float32))
            norm_gamma = (
                torch.from_numpy(np.ascontiguousarray(data["norm_gamma"], dtype=np.float32))
                if "norm_gamma" in data
                else None
            )
    elif suffix == ".pt":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(blob, dict) or "fc_weight" not in blob:
            raise ValueError("projection .pt file must be a dict containing fc_weight")
        fc = blob["fc_weight"].detach().cpu().float().contiguous()
        raw_gamma = blob.get("norm_gamma")
        norm_gamma = None if raw_gamma is None else raw_gamma.detach().cpu().float().contiguous()
    else:
        raise ValueError(f"unsupported projection file extension: {path.suffix!r}")
    if tuple(fc.shape) != (expected_hidden, concat_width):
        raise ValueError(
            f"projection fc_weight shape {tuple(fc.shape)} != expected {(expected_hidden, concat_width)}"
        )
    if norm_gamma is not None and tuple(norm_gamma.shape) != (expected_hidden,):
        raise ValueError(
            f"norm_gamma shape {tuple(norm_gamma.shape)} != expected {(expected_hidden,)}"
        )
    fc_sha = sha256_bytes(fc.numpy().tobytes())
    return fc, norm_gamma, fc_sha
