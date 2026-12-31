from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import struct
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from bitdraft.clock import now
from bitdraft.data.protection import (
    has_heldout_identity,
    has_heldout_record_identity,
    is_family_alias,
)
from bitdraft.data.screen import ScreenGuard, capture_source
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    canonical_json,
    file_ref,
    integer,
    number,
    read_json,
    record,
    resolve_ref,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
    write_json,
)
from bitdraft.supervision import prompt_identity, record_names

CODEC_DTYPE = "int8_g128_sqrt_v1"
CODEC_ALIASES = frozenset({"i8g128", CODEC_DTYPE})
CODEC_FILENAME = "fused.i8g128"
CODEC_MAGIC = b"BDFC0001"
CODEC_HEADER_STRUCT = struct.Struct("<8sQIIQ")
CODEC_HEADER_BYTES = CODEC_HEADER_STRUCT.size
DEFAULT_GROUP_SIZE = 128
DEFAULT_POWER = 0.5
DEFAULT_MIN_RMS = 1e-2
DEFAULT_BOOTSTRAP_RECORDS = 32
DEFAULT_BOOTSTRAP_BYTES = 512 * 1024 * 1024
FUSED_SEMANTICS_NAME = "fused_pre_encoder_norm_v1"
TAP_SEMANTICS_NAME = "zero_based_pre_block_input_all_tokens"
TAPS = (2, 6, 10, 14, 18, 22, 26, 30)
DECODE_CHUNK_ROWS = 2048
_RMS_EPS = 1e-6
_FP16_MAX = 65504.0
_HEX64 = re.compile(r"[0-9a-f]{64}")
_LOAD_LOCK = threading.Lock()
_LOAD_BUCKETS: dict[str, dict[str, object]] = {}


def is_codec_dtype(dtype: str) -> bool:
    return dtype in CODEC_ALIASES


def reset_feature_load_stats() -> None:
    with _LOAD_LOCK:
        _LOAD_BUCKETS.clear()


def record_feature_load(
    kind: str,
    *,
    tokens: int,
    n_bytes: int,
    purpose: str = "unscreened",
    scale_sha256: str | None = None,
    decode_seconds: float = 0.0,
) -> None:
    key = f"{kind}:{purpose}"
    with _LOAD_LOCK:
        bucket = _LOAD_BUCKETS.get(key)
        if bucket is None:
            bucket = {
                "kind": kind,
                "purpose": purpose,
                "loads": 0,
                "tokens": 0,
                "bytes": 0,
                "decode_seconds": 0.0,
                "scale_sha256s": set(),
            }
            _LOAD_BUCKETS[key] = bucket
        bucket["loads"] = cast(int, bucket["loads"]) + 1
        bucket["tokens"] = cast(int, bucket["tokens"]) + int(tokens)
        bucket["bytes"] = cast(int, bucket["bytes"]) + int(n_bytes)
        bucket["decode_seconds"] = cast(float, bucket["decode_seconds"]) + float(decode_seconds)
        if scale_sha256 is not None:
            cast(set[str], bucket["scale_sha256s"]).add(scale_sha256)


def snapshot_feature_load_stats() -> Record:
    with _LOAD_LOCK:
        out: Record = {}
        for key, bucket in sorted(_LOAD_BUCKETS.items()):
            out[key] = {
                "kind": bucket["kind"],
                "purpose": bucket["purpose"],
                "loads": bucket["loads"],
                "tokens": bucket["tokens"],
                "bytes": bucket["bytes"],
                "decode_seconds": round(cast(float, bucket["decode_seconds"]), 4),
                "scale_sha256s": sorted(cast(set[str], bucket["scale_sha256s"])),
            }
        return out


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


@dataclass(frozen=True)
class _AuthTrainRow:
    component_index: int
    root: Path
    row: Record
    meta_path: Path
    metadata: Record


@dataclass(frozen=True)
class _AuthFusedSource:
    source_path: Path
    source_sha256: str
    source_bytes: int
    source_schema: str
    is_min3_wrapper: bool
    inner_path: Path
    inner_schema: str
    target_sha256: str
    fusion: Record
    fusion_sha256: str
    protected: frozenset[str]
    component_paths: tuple[Path, ...]
    component_protected: tuple[frozenset[str], ...]
    rows: tuple[_AuthTrainRow, ...]
    screened: bool


def _load_authenticated_fused_source(corpus_path: Path, *, verify: bool = True) -> _AuthFusedSource:
    resolved = corpus_path.resolve()
    raw = read_json(resolved)
    source_sha = sha256_file(resolved)
    source_bytes = resolved.stat().st_size
    wrapper_schema = raw.get("schema")
    protected: set[str] = {
        "heldout24",
        *(string(v).strip() for v in sequence(raw.get("protected", []))),
    }
    if wrapper_schema == "fused-replay-min3-v1":
        is_min3_wrapper = True
        inner_path = resolve_ref(raw["source"], resolved.parent, verify=verify)
        inner_raw = read_json(inner_path)
        protected.update(string(v).strip() for v in sequence(inner_raw.get("protected", [])))
        source_schema = "fused-replay-min3-v1"
    else:
        is_min3_wrapper = False
        inner_path = resolved
        inner_raw = raw
        source_schema = (
            string(wrapper_schema) if isinstance(wrapper_schema, str) else str(wrapper_schema)
        )

    inner_schema = inner_raw.get("schema")
    if inner_schema not in ("fused-corpus-v1", "fused-mixture-v1"):
        raise ValueError(
            "fused codec requires a fused-corpus-v1, fused-mixture-v1, or fused-replay-min3-v1 manifest"
        )
    target_sha = _hex64(inner_raw.get("target_sha256"), "invalid target_sha256")
    fusion_raw = record(inner_raw["fusion"])
    fusion_sha = _hex64(fusion_raw.get("sha256"), "invalid fusion sha256")

    component_paths: list[Path] = []
    if inner_schema == "fused-mixture-v1":
        for item in sequence(inner_raw["components"]):
            comp = record(item)
            if comp.get("kind") != "fused-corpus-v1":
                raise ValueError("fused-mixture-v1 requires fused-corpus-v1 components")
            component_paths.append(resolve_ref(comp["source"], inner_path.parent, verify=verify))
        if not component_paths:
            raise ValueError("fused-mixture-v1 has no components")
    else:
        component_paths.append(inner_path)

    raw_items: list[tuple[int, Path, Record]] = []
    comp_protected_sets: list[set[str]] = []
    for comp_idx, comp_path in enumerate(component_paths):
        manifest = read_json(comp_path)
        if manifest.get("schema") != "fused-corpus-v1":
            raise ValueError("expected fused-corpus-v1 component: " + str(comp_path))
        if string(manifest["target_sha256"]) != target_sha:
            raise ValueError("component target_sha256 differs from corpus")
        if (
            _hex64(record(manifest["fusion"]).get("sha256"), "invalid component fusion sha256")
            != fusion_sha
        ):
            raise ValueError("component fusion_sha256 differs from mixture")
        comp_prot: set[str] = {
            "heldout24",
            *(string(v).strip() for v in sequence(manifest.get("protected", []))),
        }
        train_count = 0
        for item in sequence(manifest["records"]):
            row = record(item)
            if has_heldout_record_identity(row):
                raise ValueError("protected identity refused by fused codec")
            role = string(row["role"])
            if role != "train":
                non_train_names = record_names(row)
                comp_prot.update(non_train_names)
                if "metadata" in row:
                    meta_p = resolve_ref(row["metadata"], comp_path.parent, verify=verify)
                    comp_prot.add(prompt_identity(read_json(meta_p)))
                continue
            train_count += 1
            raw_items.append((comp_idx, comp_path.parent, row))
        expected = manifest.get("expected_train")
        if expected is not None and integer(expected) != train_count:
            raise ValueError("training count mismatch in " + str(comp_path))
        protected.update(comp_prot)
        comp_protected_sets.append(comp_prot)

    identities: dict[str, tuple[str, bool]] = {}
    for _, _, row in raw_items:
        if string(row["role"]) != "train":
            raise ValueError("non-train record refused by fused codec")
        if string(row["ancestry"]) != "verified":
            raise ValueError("unverified record provenance refused by fused codec")
        name = string(row["id"]).strip()
        string(row["group"])
        names = record_names(row)
        if (
            not protected.isdisjoint(names)
            or has_heldout_identity(names)
            or has_heldout_record_identity(row)
        ):
            raise ValueError("protected identity in training record: " + name)
        source_name = string(row["source"])
        aliases = [string(v).strip() for v in sequence(row.get("aliases", []))]
        if name in identities:
            raise ValueError("duplicate training identity: " + name)
        identities[name] = (name, False)
        for alias in aliases:
            family = is_family_alias(source_name, alias, aliases)
            previous, shared = identities.setdefault(alias, (name, family))
            if previous != name and not (family and shared):
                raise ValueError(f"duplicate training identity or alias: {previous} and {name}")

    guard = ScreenGuard(protected, "fit")
    prompt_hashes: set[str] = set()
    auth_rows: list[_AuthTrainRow] = []
    for comp_idx, comp_root, row in raw_items:
        record_id = string(row["id"]).strip()
        meta_path = resolve_ref(row["metadata"], comp_root, verify=verify)
        metadata = read_json(meta_path)
        if (
            metadata.get("taps") != list(TAPS)
            or metadata.get("feature_semantics") != FUSED_SEMANTICS_NAME
        ):
            raise ValueError("capture semantics mismatch: " + record_id)
        if metadata.get("fusion_sha256") != fusion_sha:
            raise ValueError("record and corpus fusion_sha256 differ: " + record_id)
        if metadata.get("target_sha256", target_sha) != target_sha:
            raise ValueError("record and corpus target_sha256 differ: " + record_id)
        prompt_hash = prompt_identity(metadata)
        guard.check(
            row,
            prompt_hash,
            target_sha,
            metadata,
            source=capture_source(row, comp_root),
            metadata_root=meta_path.parent,
        )
        if prompt_hash in protected:
            raise ValueError("protected tokenized prompt in training corpus: " + record_id)
        if prompt_hash in prompt_hashes:
            raise ValueError("duplicate tokenized prompt in training corpus: " + record_id)
        prompt_hashes.add(prompt_hash)
        auth_rows.append(_AuthTrainRow(comp_idx, comp_root, row, meta_path, metadata))

    if not auth_rows:
        raise ValueError("no eligible train records in fused corpus")

    return _AuthFusedSource(
        source_path=resolved,
        source_sha256=source_sha,
        source_bytes=source_bytes,
        source_schema=source_schema,
        is_min3_wrapper=is_min3_wrapper,
        inner_path=inner_path,
        inner_schema=string(inner_schema),
        target_sha256=target_sha,
        fusion=fusion_raw,
        fusion_sha256=fusion_sha,
        protected=frozenset(protected),
        component_paths=tuple(component_paths),
        component_protected=tuple(frozenset(s) for s in comp_protected_sets),
        rows=tuple(auth_rows),
        screened=guard.screened is True,
    )


def _resolve_record_files(
    entry: Record, root: Path, *, verify: bool = True
) -> dict[str, tuple[Path, str | None]]:
    files: dict[str, tuple[Path, str | None]] = {}
    for item in sequence(entry["files"]):
        path = resolve_ref(item, root, verify=verify)
        digest = (
            string(record(item)["sha256"]) if isinstance(item, dict) and "sha256" in item else None
        )
        if path.name in files:
            raise ValueError("duplicate capture filename: " + path.name)
        files[path.name] = (path, digest)
    return files


@dataclass(frozen=True)
class AuthRawRow:
    component_index: int
    root: Path
    row: Record
    meta_path: Path
    metadata: Record


@dataclass(frozen=True)
class AuthRawSource:
    source_path: Path
    source_sha256: str
    source_bytes: int
    source_schema: str
    target_sha256: str
    protected: frozenset[str]
    component_paths: tuple[Path, ...]
    component_protected: tuple[frozenset[str], ...]
    rows: tuple[AuthRawRow, ...]
    screened: bool


def load_authenticated_raw_source(corpus_path: Path, *, verify: bool = True) -> AuthRawSource:
    resolved = corpus_path.resolve()
    raw = read_json(resolved)
    source_sha = sha256_file(resolved)
    source_bytes = resolved.stat().st_size
    schema = raw.get("schema")
    if schema not in (1, "corpus-mixture-v1"):
        raise ValueError("direct int8 fusion requires corpus-v1 or corpus-mixture-v1 manifests")
    source_schema = "corpus-v1" if schema == 1 else "corpus-mixture-v1"
    target_sha = _hex64(raw.get("target_sha256"), "invalid target_sha256")
    protected: set[str] = {
        "heldout24",
        *(string(v).strip() for v in sequence(raw.get("protected", []))),
    }

    component_paths: list[Path] = []
    if schema == "corpus-mixture-v1":
        for item in sequence(raw["components"]):
            comp = record(item)
            if comp.get("kind") != "corpus-v1":
                raise ValueError("corpus-mixture-v1 requires corpus-v1 components")
            component_paths.append(resolve_ref(comp["source"], resolved.parent, verify=verify))
        if not component_paths:
            raise ValueError("corpus-mixture-v1 has no components")
    else:
        component_paths.append(resolved)

    raw_items: list[tuple[int, Path, Record]] = []
    comp_protected_sets: list[set[str]] = []
    for comp_idx, comp_path in enumerate(component_paths):
        manifest = read_json(comp_path)
        if manifest.get("schema") != 1:
            raise ValueError("expected corpus-v1 component: " + str(comp_path))
        if string(manifest["target_sha256"]) != target_sha:
            raise ValueError("component target_sha256 differs from corpus")
        comp_prot: set[str] = {
            "heldout24",
            *(string(v).strip() for v in sequence(manifest.get("protected", []))),
        }
        train_count = 0
        for item in sequence(manifest["records"]):
            row = record(item)
            if has_heldout_record_identity(row):
                raise ValueError("protected identity refused by fused codec")
            role = string(row["role"])
            if role != "train":
                comp_prot.update(record_names(row))
                if "metadata" in row:
                    meta_p = resolve_ref(row["metadata"], comp_path.parent, verify=verify)
                    comp_prot.add(prompt_identity(read_json(meta_p)))
                continue
            train_count += 1
            raw_items.append((comp_idx, comp_path.parent, row))
        expected = manifest.get("expected_train")
        if expected is not None and integer(expected) != train_count:
            raise ValueError("training count mismatch in " + str(comp_path))
        protected.update(comp_prot)
        comp_protected_sets.append(comp_prot)

    identities: dict[str, tuple[str, bool]] = {}
    for _, _, row in raw_items:
        if string(row["role"]) != "train":
            raise ValueError("non-train record refused by fused codec")
        if string(row["ancestry"]) != "verified":
            raise ValueError("unverified record provenance refused by fused codec")
        name = string(row["id"]).strip()
        string(row["group"])
        names = record_names(row)
        if (
            not protected.isdisjoint(names)
            or has_heldout_identity(names)
            or has_heldout_record_identity(row)
        ):
            raise ValueError("protected identity in training record: " + name)
        source_name = string(row["source"])
        aliases = [string(v).strip() for v in sequence(row.get("aliases", []))]
        if name in identities:
            raise ValueError("duplicate training identity: " + name)
        identities[name] = (name, False)
        for alias in aliases:
            family = is_family_alias(source_name, alias, aliases)
            previous, shared = identities.setdefault(alias, (name, family))
            if previous != name and not (family and shared):
                raise ValueError(f"duplicate training identity or alias: {previous} and {name}")

    guard = ScreenGuard(protected, "fit")
    prompt_hashes: set[str] = set()
    auth_rows: list[AuthRawRow] = []
    for comp_idx, comp_root, row in raw_items:
        record_id = string(row["id"]).strip()
        meta_path = resolve_ref(row["metadata"], comp_root, verify=verify)
        metadata = read_json(meta_path)
        if (
            metadata.get("taps") != list(TAPS)
            or metadata.get("feature_semantics") != TAP_SEMANTICS_NAME
        ):
            raise ValueError("direct int8 fusion requires eight-tap source captures: " + record_id)
        src_dtype = string(metadata.get("feature_dtype", "float32"))
        if src_dtype not in ("float16", "float32"):
            raise ValueError("unsupported source feature dtype: " + record_id)
        if metadata.get("target_sha256", target_sha) != target_sha:
            raise ValueError("record and corpus target_sha256 differ: " + record_id)
        prompt_hash = prompt_identity(metadata)
        guard.check(
            row,
            prompt_hash,
            target_sha,
            metadata,
            source=capture_source(row, comp_root),
            metadata_root=meta_path.parent,
        )
        if prompt_hash in protected:
            raise ValueError("protected tokenized prompt in training corpus: " + record_id)
        if prompt_hash in prompt_hashes:
            raise ValueError("duplicate tokenized prompt in training corpus: " + record_id)
        prompt_hashes.add(prompt_hash)
        auth_rows.append(AuthRawRow(comp_idx, comp_root, row, meta_path, metadata))

    if not auth_rows:
        raise ValueError("no eligible train records in raw corpus")

    return AuthRawSource(
        source_path=resolved,
        source_sha256=source_sha,
        source_bytes=source_bytes,
        source_schema=source_schema,
        target_sha256=target_sha,
        protected=frozenset(protected),
        component_paths=tuple(component_paths),
        component_protected=tuple(frozenset(s) for s in comp_protected_sets),
        rows=tuple(auth_rows),
        screened=guard.screened is True,
    )


class ChannelScaleAccumulator:
    def __init__(
        self,
        hidden: int = 2560,
        *,
        stride: int = 4,
        power: float = DEFAULT_POWER,
        min_rms: float = DEFAULT_MIN_RMS,
    ) -> None:
        if (
            type(hidden) is not int
            or hidden < 1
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
                raise ValueError("nonfinite fused feature value during scale fit" + suffix)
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
            raise ValueError("fused.f16 geometry mismatch: " + str(path))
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
            "group_size": DEFAULT_GROUP_SIZE,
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


def _find_fused_f16(entry: Record, root: Path, *, verify: bool = True) -> tuple[Path, int, str]:
    files = _resolve_record_files(entry, root, verify=verify)
    if "fused.f16" not in files:
        raise ValueError("record lacks fused.f16: " + string(entry["id"]))
    path, digest = files["fused.f16"]
    return path, path.stat().st_size, digest if digest is not None else sha256_file(path)


def fit_channel_scales(
    corpus_path: Path,
    *,
    hidden: int = 2560,
    stride: int = 4,
    power: float = DEFAULT_POWER,
    min_rms: float = DEFAULT_MIN_RMS,
    verify: bool = True,
) -> tuple[np.ndarray[tuple[int], np.dtype[np.float32]], Record]:
    acc = ChannelScaleAccumulator(hidden=hidden, stride=stride, power=power, min_rms=min_rms)
    auth = _load_authenticated_fused_source(corpus_path, verify=verify)
    for item in auth.rows:
        if string(item.metadata.get("feature_dtype", "float32")) != "float16":
            raise ValueError(
                "scale fitting requires float16 fused.f16 source: " + string(item.row["id"])
            )
        fpath, n_bytes, _ = _find_fused_f16(item.row, item.root, verify=verify)
        n_tok = len(sequence(item.metadata["input_tokens"]))
        if n_bytes != n_tok * hidden * 2 or n_tok < 1:
            raise ValueError("fused.f16 geometry mismatch: " + str(fpath))
        acc.add_f16_file(fpath, n_tok)
    return acc.finalize(
        fit_corpus_sha256=auth.source_sha256,
        target_sha256=auth.target_sha256,
        fusion_sha256=auth.fusion_sha256,
        fit_corpus_bytes=auth.source_bytes,
    )


def load_channel_scales(
    scale_spec_path: Path,
    *,
    hidden: int = 2560,
    verify: bool = True,
    expected_target_sha256: str | None = None,
    expected_fusion_sha256: str | None = None,
) -> tuple[np.ndarray[tuple[int], np.dtype[np.float32]], Record]:
    resolved = scale_spec_path.resolve()
    raw = read_json(resolved)
    schema = raw.get("schema")
    if schema == "fused-replay-min3-v1":
        resolved = resolve_ref(raw["source"], resolved.parent, verify=verify)
        raw = read_json(resolved)
        schema = raw.get("schema")
    if schema == "fused-codec-scale-v1":
        if string(raw.get("format")) != CODEC_DTYPE:
            raise ValueError("unsupported scale file format")
        if integer(raw.get("hidden")) != hidden:
            raise ValueError("scale file hidden dimension mismatch")
        if "group_size" in raw and integer(raw["group_size"]) != DEFAULT_GROUP_SIZE:
            raise ValueError("scale file group_size mismatch")
        if number(raw.get("power")) != DEFAULT_POWER:
            raise ValueError("scale file power mismatch")
        scale_sha = _hex64(raw.get("scale_sha256"), "invalid scale_sha256 in scale file")
        fit_corpus_sha = _hex64(raw.get("fit_corpus_sha256"), "invalid fit_corpus_sha256")
        scale_ref = raw["scale_file"]
        summary_base: Record = {
            "schema": "fused-codec-scale-v1",
            "format": CODEC_DTYPE,
            "group_size": DEFAULT_GROUP_SIZE,
            "fit_corpus_sha256": fit_corpus_sha,
            "hidden": hidden,
            "power": DEFAULT_POWER,
            "scale_sha256": scale_sha,
        }
        for key in (
            "fit_corpus_bytes",
            "target_sha256",
            "fusion_sha256",
            "scale_origin",
            "stride",
            "min_rms",
            "records_used",
            "total_tokens",
            "sampled_tokens",
            "rms_min",
            "rms_median",
            "rms_max",
            "scale_min",
            "scale_max",
        ):
            if key in raw:
                summary_base[key] = raw[key]
    elif schema in ("fused-corpus-v1", "fused-mixture-v1"):
        scale_sha = (
            validate_manifest_codec(raw, resolved.parent, hidden=hidden, verify=verify) or ""
        )
        if not scale_sha:
            raise ValueError("manifest does not contain feature_codec scale")
        codec = record(raw["feature_codec"])
        if "scale_file" not in codec:
            raise ValueError("manifest feature_codec lacks scale_file")
        scale_ref = codec["scale_file"]
        fit_corpus_sha = _hex64(
            codec.get("fit_corpus_sha256"), "invalid fit_corpus_sha256 in manifest"
        )
        summary_base = {
            "schema": "fused-codec-scale-v1",
            "format": CODEC_DTYPE,
            "group_size": DEFAULT_GROUP_SIZE,
            "fit_corpus_sha256": fit_corpus_sha,
            "hidden": hidden,
            "power": DEFAULT_POWER,
            "scale_sha256": scale_sha,
        }
        if "target_sha256" in raw:
            summary_base["target_sha256"] = _hex64(
                raw["target_sha256"], "invalid target_sha256 in scale manifest"
            )
        if "fusion" in raw:
            summary_base["fusion_sha256"] = _hex64(
                record(raw["fusion"]).get("sha256"), "invalid fusion sha256 in scale manifest"
            )
    else:
        raise ValueError("scale_file must be a fused-codec-scale-v1 or compressed corpus manifest")

    if "target_sha256" in summary_base:
        scale_target = _hex64(summary_base["target_sha256"], "invalid target_sha256 in scale file")
        if expected_target_sha256 is not None and scale_target != expected_target_sha256:
            raise ValueError("scale file target_sha256 differs from corpus target")
    if "fusion_sha256" in summary_base:
        scale_fusion = _hex64(summary_base["fusion_sha256"], "invalid fusion_sha256 in scale file")
        if expected_fusion_sha256 is not None and scale_fusion != expected_fusion_sha256:
            raise ValueError("scale file fusion_sha256 differs from frozen baseline fc")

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
    summary_base.setdefault("scale_min", float(arr.min()))
    summary_base.setdefault("scale_max", float(arr.max()))
    return arr, summary_base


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


def codec_manifest_block(
    base_dir: Path,
    scale_bin: Path,
    scale_sha: str,
    fit_corpus_sha: str,
) -> Record:
    return {
        "format": CODEC_DTYPE,
        "file": CODEC_FILENAME,
        "group_size": DEFAULT_GROUP_SIZE,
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


class StreamingFusedInt8Writer:
    def __init__(
        self,
        out_path: Path,
        *,
        tokens: int,
        hidden: int,
        ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
        group_size: int = DEFAULT_GROUP_SIZE,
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
        self._spike_indices = np.argsort(scale_f32)[::-1][:10]
        self._scale_end = CODEC_HEADER_BYTES + hidden * 4
        self._gscale_end = self._scale_end + tokens * self.groups * 2
        self._expected_bytes = encoded_byte_size(tokens, hidden, group_size)
        self._group_scales = np.empty((tokens, self.groups), dtype=np.dtype("<f2"))
        self._written = 0
        self._raw_e = 0.0
        self._raw_n = 0.0
        self._nrm_e = 0.0
        self._nrm_n = 0.0
        self._sp_e = 0.0
        self._sp_n = 0.0
        self._max_abs = 0.0
        self._fusion_e = 0.0
        self._fusion_n = 0.0
        self._fusion_max_abs = 0.0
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
            # Write codes sequentially past the group_scales region, then backfill group_scales on finalize.
            self._sink.seek(self._gscale_end)
        except BaseException:
            self.abort()
            raise

    def write_chunk(
        self,
        values_f16: np.ndarray[tuple[int, int], np.dtype[np.float16]],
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
            raise ValueError("nonfinite value produced while streaming compressed fused features")

        chunk_stats = _measure_roundtrip(values_f16, dec_f16, self._spike_indices)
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
        # Clamp FP16 ceiling so boundary inputs like 65504.0 cannot overflow on scale round-up.
        flat.clamp_(-_FP16_MAX, _FP16_MAX)
        half = flat.half()
        if not bool(torch.isfinite(half).all()):
            raise ValueError("nonfinite value produced while decoding compressed fused features")
        out[start:end] = half
    return out


def validate_manifest_codec(
    manifest: Record,
    root: Path,
    *,
    hidden: int,
    verify: bool = False,
) -> str | None:
    if "feature_codec" not in manifest:
        return None
    codec = record(manifest["feature_codec"])
    if string(codec.get("format")) != CODEC_DTYPE:
        raise ValueError("unsupported manifest feature_codec format")
    if string(codec.get("file", "")) != CODEC_FILENAME:
        raise ValueError("unsupported manifest feature_codec filename")
    if integer(codec.get("group_size")) != DEFAULT_GROUP_SIZE:
        raise ValueError("manifest feature_codec group_size mismatch")
    if number(codec.get("power")) != DEFAULT_POWER:
        raise ValueError("manifest feature_codec power mismatch")
    scale_sha = _hex64(codec.get("scale_sha256"), "invalid manifest feature_codec scale_sha256")
    if "scale_file" in codec:
        scale_ref = codec["scale_file"]
        if isinstance(scale_ref, dict) and "sha256" in scale_ref:
            if string(record(scale_ref)["sha256"]) != scale_sha:
                raise ValueError("manifest scale_file sha256 differs from scale_sha256")
        scale_path = resolve_ref(scale_ref, root, verify=verify)
        raw = scale_path.read_bytes()
        if len(raw) != hidden * 4:
            raise ValueError("codec scale file size mismatch")
        if verify and sha256_bytes(raw) != scale_sha:
            raise ValueError("codec scale file sha256 mismatch")
        arr = np.frombuffer(raw, dtype=np.dtype("<f4"))
        if not bool(np.isfinite(arr).all()) or float(arr.min()) <= 0.0:
            raise ValueError("invalid channel scale values in scale file")
    return scale_sha


def codec_file_info(
    metadata: Record,
    files: dict[str, tuple[Path, str | None]],
    n_tokens: int,
    hidden: int,
    *,
    expected_scale_sha256: str | None = None,
) -> tuple[Path, str | None, int, str]:
    codec = record(metadata["feature_codec"])
    if string(codec.get("format")) != CODEC_DTYPE:
        raise ValueError("unsupported feature_codec format")
    fname = string(codec.get("file", ""))
    if fname != CODEC_FILENAME:
        raise ValueError("unsupported feature_codec filename: " + fname)
    group_size = integer(codec.get("group_size"))
    if group_size != DEFAULT_GROUP_SIZE:
        raise ValueError("unsupported feature_codec group_size")
    if number(codec.get("power")) != DEFAULT_POWER:
        raise ValueError("unsupported feature_codec power")
    scale_sha = _hex64(codec.get("scale_sha256"), "missing or invalid feature_codec scale_sha256")
    if expected_scale_sha256 is not None and scale_sha != expected_scale_sha256:
        raise ValueError("record feature_codec scale_sha256 differs from manifest")
    if fname not in files:
        raise ValueError("missing compressed fused feature file: " + fname)
    fpath, expected_sha = files[fname]
    if fpath.stat().st_size != encoded_byte_size(n_tokens, hidden, group_size):
        raise ValueError("compressed fused feature geometry mismatch")
    return fpath, expected_sha, group_size, scale_sha


def _rms_rows(
    values: np.ndarray[tuple[int, int], np.dtype[np.float32]],
) -> np.ndarray[tuple[int, int], np.dtype[np.float32]]:
    v64 = values.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(np.square(v64), axis=-1, keepdims=True) + _RMS_EPS)
    return cast(
        "np.ndarray[tuple[int, int], np.dtype[np.float32]]",
        (v64 * inv).astype(np.float32),
    )


def _measure_roundtrip(
    original_f16: np.ndarray[tuple[int, int], np.dtype[np.float16]],
    decoded_f16: np.ndarray[tuple[int, int], np.dtype[np.float16]],
    spike_indices: np.ndarray[tuple[int], np.dtype[np.intp]],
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
        e_orig = _rms_rows(orig)
        e_dec = _rms_rows(dec)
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


def _select_stratified_indices(rows: Sequence[_AuthTrainRow], limit: int) -> list[int]:
    by_topic: dict[str, list[int]] = {}
    for idx, item in enumerate(rows):
        topic = item.row.get("topic")
        key = topic.strip() if isinstance(topic, str) and topic.strip() else "unclassified"
        by_topic.setdefault(key, []).append(idx)
    selected: list[int] = []
    topics = sorted(by_topic)
    pos = 0
    while len(selected) < limit:
        added = False
        for top in topics:
            bucket = by_topic[top]
            if pos < len(bucket):
                selected.append(bucket[pos])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        pos += 1
    return sorted(selected)


def _write_atomic_stream(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as sink:
            sink.write(payload)
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class ProvenanceStore:
    def __init__(self, out_dir: Path) -> None:
        self.prov_dir = out_dir / "provenance"
        self._by_sha: dict[str, Path] = {}
        self.total_bytes = 0

    @property
    def file_count(self) -> int:
        return len(self._by_sha)

    def stage(self, source_path: Path, expected_sha256: str | None = None) -> Path:
        raw = source_path.read_bytes()
        digest = sha256_bytes(raw)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"sha256 mismatch for provenance file: {source_path}")
        existing = self._by_sha.get(digest)
        if existing is not None:
            return existing
        self.prov_dir.mkdir(parents=True, exist_ok=True)
        safe_name = source_path.name
        candidate = self.prov_dir / f"{digest[:16]}-{safe_name}"
        if candidate.exists():
            if candidate.is_symlink():
                raise ValueError(f"symlink forbidden in provenance directory: {candidate}")
            if sha256_file(candidate) != digest:
                candidate = self.prov_dir / f"{digest}-{safe_name}"
        if not candidate.exists():
            atomic_write_bytes(candidate, raw)
        elif candidate.is_symlink() or sha256_file(candidate) != digest:
            raise ValueError(f"corrupted existing provenance file: {candidate}")
        self._by_sha[digest] = candidate
        self.total_bytes += len(raw)
        return candidate


_ProvenanceStore = ProvenanceStore


def _digest_only_ref(raw: object) -> Record:
    if isinstance(raw, dict):
        ref = record(raw)
        out: Record = {}
        if "path" in ref:
            out["name"] = Path(string(ref["path"])).name
        elif "name" in ref:
            out["name"] = string(ref["name"])
        if "sha256" in ref:
            out["sha256"] = string(ref["sha256"])
        if "bytes" in ref:
            out["bytes"] = integer(ref["bytes"])
        return out
    return {"name": Path(string(raw)).name}


def sanitize_fusion(raw_fusion: Record) -> Record:
    fusion = dict(raw_fusion)
    if "frozen_baseline" in fusion:
        fb = fusion.pop("frozen_baseline")
        if isinstance(fb, dict):
            fb_rec = record(fb)
            if "sha256" in fb_rec:
                fusion["frozen_baseline_sha256"] = string(fb_rec["sha256"])
            if "bytes" in fb_rec:
                fusion["frozen_baseline_bytes"] = integer(fb_rec["bytes"])
    return fusion


_sanitize_fusion = sanitize_fusion


def sanitize_fused_source(raw_fsrc: Record) -> Record:
    out: Record = {}
    for key, val in raw_fsrc.items():
        if key == "metadata":
            out[key] = _digest_only_ref(val)
        elif key == "features":
            out[key] = [_digest_only_ref(item) for item in sequence(val)]
        else:
            out[key] = val
    return out


_sanitize_fused_source = sanitize_fused_source


def compress_f16_cell_to_int8(
    record_id: str,
    src_row: Record,
    src_root: Path,
    manifest_dir: Path,
    prov_store: ProvenanceStore,
    ch_scale: np.ndarray[tuple[int], np.dtype[np.float32]],
    scale_summary: Record,
    *,
    hidden: int,
    verify_source: bool = True,
    record_source_f16_digest: bool = False,
) -> tuple[Record, Record, dict[str, float]]:
    meta_path = resolve_ref(src_row["metadata"], src_root, verify=verify_source)
    metadata = read_json(meta_path)
    if string(metadata.get("feature_dtype", "float32")) != "float16":
        raise ValueError("bootstrap compression expects float16 fused.f16 source: " + record_id)
    src_files = _resolve_record_files(src_row, src_root, verify=verify_source)
    if "fused.f16" not in src_files:
        raise ValueError("record lacks fused.f16: " + record_id)
    if any(name.startswith("fused.") and name != "fused.f16" for name in src_files):
        raise ValueError("source record mixes fused feature formats: " + record_id)
    f16_path, f16_ref_sha = src_files["fused.f16"]
    f16_bytes = f16_path.stat().st_size
    f16_sha = f16_ref_sha if f16_ref_sha is not None else sha256_file(f16_path)

    n_tok = len(sequence(metadata["input_tokens"]))
    if f16_bytes != n_tok * hidden * 2 or n_tok < 1:
        raise ValueError("fused.f16 size disagrees with input_tokens: " + record_id)

    scale_sha = string(scale_summary["scale_sha256"])
    cell_dir = manifest_dir / sha256_bytes(record_id.encode("utf-8"))
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_feat = cell_dir / CODEC_FILENAME

    writer = StreamingFusedInt8Writer(
        out_feat,
        tokens=n_tok,
        hidden=hidden,
        ch_scale=ch_scale,
        group_size=DEFAULT_GROUP_SIZE,
    )
    mm = np.memmap(f16_path, dtype=np.dtype("<f2"), mode="r", shape=(n_tok, hidden))
    try:
        for start in range(0, n_tok, DECODE_CHUNK_ROWS):
            end = min(n_tok, start + DECODE_CHUNK_ROWS)
            writer.write_chunk(mm[start:end])
        stats = writer.finalize()
    except BaseException:
        writer.abort()
        raise
    finally:
        del mm

    new_files: list[Record] = [file_ref(out_feat, manifest_dir)]
    copied_by_name: dict[str, tuple[Path, str]] = {}
    sidecar_bytes_total = 0
    for fname, (src_file, _) in sorted(src_files.items()):
        if fname == "fused.f16":
            continue
        dest = cell_dir / fname
        if fname == "token-stream.json":
            stream = read_json(src_file)
            if "origin" in stream and isinstance(stream["origin"], dict):
                origin = dict(record(stream["origin"]))
                if "source_metadata" in origin:
                    orig_ref = origin["source_metadata"]
                    orig_path = resolve_ref(orig_ref, src_file.parent, verify=verify_source)
                    orig_sha = (
                        string(record(orig_ref)["sha256"])
                        if isinstance(orig_ref, dict) and "sha256" in orig_ref
                        else None
                    )
                    local_sm = prov_store.stage(orig_path, expected_sha256=orig_sha)
                    origin["source_metadata"] = file_ref(local_sm, cell_dir)
                stream["origin"] = origin
            sidecar_bytes = canonical_json(stream)
        else:
            sidecar_bytes = src_file.read_bytes()
        atomic_write_bytes(dest, sidecar_bytes)
        sidecar_bytes_total += len(sidecar_bytes)
        copied_by_name[fname] = (dest, sha256_bytes(sidecar_bytes))
        new_files.append(file_ref(dest, manifest_dir))

    updated_meta = dict(metadata)
    if "token_replay" in updated_meta:
        replay = dict(record(updated_meta["token_replay"]))
        if "source_metadata" in replay:
            sm_ref = replay["source_metadata"]
            sm_path = resolve_ref(sm_ref, meta_path.parent, verify=verify_source)
            sm_sha = (
                string(record(sm_ref)["sha256"])
                if isinstance(sm_ref, dict) and "sha256" in sm_ref
                else None
            )
            local_sm = prov_store.stage(sm_path, expected_sha256=sm_sha)
            replay["source_metadata"] = file_ref(local_sm, cell_dir)
        updated_meta["token_replay"] = replay
    if "raw_capture" in updated_meta:
        raw_ref = updated_meta["raw_capture"]
        raw_src = resolve_ref(raw_ref, meta_path.parent, verify=verify_source)
        raw_sha = sha256_file(raw_src)
        if "capture.json" in copied_by_name and copied_by_name["capture.json"][1] == raw_sha:
            local_raw = copied_by_name["capture.json"][0]
        else:
            raw_name = (
                "capture.json" if "capture.json" not in copied_by_name else "raw-capture.json"
            )
            local_raw = cell_dir / raw_name
            raw_payload = raw_src.read_bytes()
            atomic_write_bytes(local_raw, raw_payload)
            sidecar_bytes_total += len(raw_payload)
        updated_meta["raw_capture"] = file_ref(local_raw, cell_dir)
    if "fused_source" in updated_meta:
        updated_meta["fused_source"] = sanitize_fused_source(record(updated_meta["fused_source"]))

    codec_meta: Record = {
        "format": CODEC_DTYPE,
        "file": CODEC_FILENAME,
        "group_size": DEFAULT_GROUP_SIZE,
        "power": DEFAULT_POWER,
        "scale_sha256": scale_sha,
        "fit_corpus_sha256": scale_summary["fit_corpus_sha256"],
        "raw_rel_l2": round(stats["raw_rel_l2"], 6),
        "rmsnorm_rel_l2": round(stats["rmsnorm_rel_l2"], 6),
    }
    if record_source_f16_digest:
        codec_meta["source_fused_f16"] = {
            "name": f16_path.name,
            "sha256": f16_sha,
            "bytes": f16_bytes,
        }
    updated_meta["feature_dtype"] = CODEC_DTYPE
    updated_meta["feature_codec"] = codec_meta
    meta_out = cell_dir / "fused-metadata.json"
    atomic_write_bytes(meta_out, canonical_json(updated_meta))

    measurement: Record = {
        "id": record_id,
        "tokens": n_tok,
        "relative_l2": stats["raw_rel_l2"],
        "raw_rel_l2": stats["raw_rel_l2"],
        "rmsnorm_rel_l2": stats["rmsnorm_rel_l2"],
        "max_absolute": stats["max_abs"],
        "converted": file_ref(out_feat, cell_dir),
    }
    atomic_write_bytes(cell_dir / "fusion-measurement.json", canonical_json(measurement))

    stats["sidecar_bytes"] = float(sidecar_bytes_total)
    stats["orig_f16_bytes"] = float(f16_bytes)
    cell_refs: Record = {"metadata": file_ref(meta_out, manifest_dir), "files": new_files}
    return cell_refs, measurement, stats


def compress_fused_corpus(
    source_corpus: Path,
    output_dir: Path,
    *,
    scale_source: Path | None = None,
    scale_file: Path | None = None,
    hidden: int = 2560,
    group_size: int = DEFAULT_GROUP_SIZE,
    power: float = DEFAULT_POWER,
    fit_stride: int = 4,
    limit_records: int | None = None,
    verify_source: bool = True,
) -> Record:
    began = now()
    if group_size != DEFAULT_GROUP_SIZE or power != DEFAULT_POWER:
        raise ValueError(
            f"{CODEC_DTYPE} requires group_size={DEFAULT_GROUP_SIZE} and power={DEFAULT_POWER}"
        )
    if scale_source is not None and scale_file is not None:
        raise ValueError("specify at most one of scale_source and scale_file")

    src_path = source_corpus.resolve()
    out_dir = output_dir.resolve()
    if out_dir.exists():
        raise ValueError("compressed output directory must not already exist: " + str(out_dir))
    if out_dir == src_path.parent or src_path.parent in out_dir.parents:
        raise ValueError("compressed output must be isolated outside source corpus directory")

    auth = _load_authenticated_fused_source(src_path, verify=verify_source)
    if scale_file is not None:
        scale_origin_path = scale_file.resolve()
        scale_origin_sha = sha256_file(scale_origin_path)
        ch_scale, scale_summary = load_channel_scales(
            scale_origin_path,
            hidden=hidden,
            verify=verify_source,
            expected_target_sha256=auth.target_sha256,
            expected_fusion_sha256=auth.fusion_sha256,
        )
    else:
        fit_path = src_path if scale_source is None else scale_source.resolve()
        scale_origin_path = fit_path
        scale_origin_sha = sha256_file(fit_path)
        ch_scale, scale_summary = fit_channel_scales(
            fit_path,
            hidden=hidden,
            stride=fit_stride,
            power=power,
            verify=verify_source,
        )
    scale_sha = string(scale_summary["scale_sha256"])
    spike_indices = np.argsort(ch_scale)[::-1][:10]

    if limit_records is not None:
        if type(limit_records) is not int or limit_records < 1:
            raise ValueError("limit_records must be a positive integer")
        chosen_set = set(_select_stratified_indices(auth.rows, limit_records))
        selected_rows = [item for idx, item in enumerate(auth.rows) if idx in chosen_set]
    else:
        selected_rows = list(auth.rows)

    out_dir.mkdir(parents=True, exist_ok=False)
    scale_bin = out_dir / "codec-scale.f32"
    atomic_write_bytes(scale_bin, ch_scale.tobytes())
    write_json(
        out_dir / "codec-scale.json",
        scale_summary | {"scale_file": file_ref(scale_bin, out_dir)},
    )

    prov_store = _ProvenanceStore(out_dir)
    is_mixture = auth.inner_schema == "fused-mixture-v1"
    comp_records: dict[int, list[Record]] = {}
    comp_dirs: dict[int, Path] = {}
    if is_mixture:
        used_comp_indices = sorted({item.component_index for item in selected_rows})
        for out_idx, orig_idx in enumerate(used_comp_indices):
            cdir = out_dir / f"component-{out_idx}"
            cdir.mkdir(parents=True, exist_ok=True)
            comp_dirs[orig_idx] = cdir
            comp_records[orig_idx] = []
    else:
        comp_dirs[0] = out_dir
        comp_records[0] = []

    tot_orig_bytes = 0
    tot_comp_bytes = 0
    tot_sidecar_bytes = 0
    tot_tokens = 0
    tot_raw_e = tot_raw_n = tot_nrm_e = tot_nrm_n = tot_sp_e = tot_sp_n = 0.0
    worst_rec_nrm = 0.0
    worst_rec_id = ""
    max_abs_err = 0.0
    train_count = 0

    for item in selected_rows:
        row = item.row
        metadata = item.metadata
        meta_path = item.meta_path
        record_id = string(row["id"])
        if string(metadata.get("feature_dtype", "float32")) != "float16":
            raise ValueError("compress_fused_corpus expects float16 fused.f16 source: " + record_id)

        src_files = _resolve_record_files(row, item.root, verify=verify_source)
        if "fused.f16" not in src_files:
            raise ValueError("record lacks fused.f16: " + record_id)
        if any(name.startswith("fused.") and name != "fused.f16" for name in src_files):
            raise ValueError("source record mixes fused feature formats: " + record_id)
        f16_path, f16_ref_sha = src_files["fused.f16"]
        f16_bytes = f16_path.stat().st_size
        f16_sha = f16_ref_sha if f16_ref_sha is not None else sha256_file(f16_path)

        n_tok = len(sequence(metadata["input_tokens"]))
        if f16_bytes != n_tok * hidden * 2 or n_tok < 1:
            raise ValueError("fused.f16 size disagrees with input_tokens: " + record_id)

        manifest_dir = comp_dirs[item.component_index]
        cell_dir = manifest_dir / sha256_bytes(record_id.encode("utf-8"))
        cell_dir.mkdir(parents=True, exist_ok=True)
        out_feat = cell_dir / CODEC_FILENAME

        mm = np.memmap(f16_path, dtype=np.dtype("<f2"), mode="r", shape=(n_tok, hidden))
        try:
            payload = encode_fused_int8_g128(mm, ch_scale, group_size=group_size)
            _write_atomic_stream(out_feat, payload)
            decoded = decode_fused_int8_g128(
                payload,
                expected_tokens=n_tok,
                expected_hidden=hidden,
                expected_group_size=group_size,
                expected_scale_sha256=scale_sha,
            )
            stats = _measure_roundtrip(
                mm,
                cast("np.ndarray[tuple[int, int], np.dtype[np.float16]]", decoded.numpy()),
                spike_indices,
            )
            del decoded
        finally:
            del mm

        tot_orig_bytes += f16_bytes
        tot_comp_bytes += len(payload)
        tot_tokens += n_tok
        tot_raw_e += stats["raw_e"]
        tot_raw_n += stats["raw_n"]
        tot_nrm_e += stats["nrm_e"]
        tot_nrm_n += stats["nrm_n"]
        tot_sp_e += stats["sp_e"]
        tot_sp_n += stats["sp_n"]
        max_abs_err = max(max_abs_err, stats["max_abs"])
        if stats["rmsnorm_rel_l2"] > worst_rec_nrm:
            worst_rec_nrm = stats["rmsnorm_rel_l2"]
            worst_rec_id = record_id

        new_files: list[Record] = [file_ref(out_feat, manifest_dir)]
        copied_by_name: dict[str, tuple[Path, str]] = {}
        for fname, (src_file, _) in sorted(src_files.items()):
            if fname == "fused.f16":
                continue
            dest = cell_dir / fname
            if fname == "token-stream.json":
                stream = read_json(src_file)
                if "origin" in stream and isinstance(stream["origin"], dict):
                    origin = dict(record(stream["origin"]))
                    if "source_metadata" in origin:
                        orig_ref = origin["source_metadata"]
                        orig_path = resolve_ref(orig_ref, src_file.parent, verify=verify_source)
                        orig_sha = (
                            string(record(orig_ref)["sha256"])
                            if isinstance(orig_ref, dict) and "sha256" in orig_ref
                            else None
                        )
                        local_sm = prov_store.stage(orig_path, expected_sha256=orig_sha)
                        origin["source_metadata"] = file_ref(local_sm, cell_dir)
                    stream["origin"] = origin
                sidecar_bytes = canonical_json(stream)
            else:
                sidecar_bytes = src_file.read_bytes()
            atomic_write_bytes(dest, sidecar_bytes)
            tot_sidecar_bytes += len(sidecar_bytes)
            copied_by_name[fname] = (dest, sha256_bytes(sidecar_bytes))
            new_files.append(file_ref(dest, manifest_dir))

        updated_meta = dict(metadata)
        if "token_replay" in updated_meta:
            replay = dict(record(updated_meta["token_replay"]))
            if "source_metadata" in replay:
                sm_ref = replay["source_metadata"]
                sm_path = resolve_ref(sm_ref, meta_path.parent, verify=verify_source)
                sm_sha = (
                    string(record(sm_ref)["sha256"])
                    if isinstance(sm_ref, dict) and "sha256" in sm_ref
                    else None
                )
                local_sm = prov_store.stage(sm_path, expected_sha256=sm_sha)
                replay["source_metadata"] = file_ref(local_sm, cell_dir)
            updated_meta["token_replay"] = replay
        if "raw_capture" in updated_meta:
            raw_ref = updated_meta["raw_capture"]
            raw_src = resolve_ref(raw_ref, meta_path.parent, verify=verify_source)
            raw_sha = sha256_file(raw_src)
            if "capture.json" in copied_by_name and copied_by_name["capture.json"][1] == raw_sha:
                local_raw = copied_by_name["capture.json"][0]
            else:
                raw_name = (
                    "capture.json" if "capture.json" not in copied_by_name else "raw-capture.json"
                )
                local_raw = cell_dir / raw_name
                raw_payload = raw_src.read_bytes()
                atomic_write_bytes(local_raw, raw_payload)
                tot_sidecar_bytes += len(raw_payload)
            updated_meta["raw_capture"] = file_ref(local_raw, cell_dir)
        if "fused_source" in updated_meta:
            updated_meta["fused_source"] = _sanitize_fused_source(
                record(updated_meta["fused_source"])
            )

        updated_meta["feature_dtype"] = CODEC_DTYPE
        updated_meta["feature_codec"] = {
            "format": CODEC_DTYPE,
            "file": CODEC_FILENAME,
            "group_size": group_size,
            "power": power,
            "scale_sha256": scale_sha,
            "fit_corpus_sha256": scale_summary["fit_corpus_sha256"],
            "source_fused_f16": {
                "name": f16_path.name,
                "sha256": f16_sha,
                "bytes": f16_bytes,
            },
            "raw_rel_l2": round(stats["raw_rel_l2"], 6),
            "rmsnorm_rel_l2": round(stats["rmsnorm_rel_l2"], 6),
        }
        meta_out = cell_dir / "fused-metadata.json"
        atomic_write_bytes(meta_out, canonical_json(updated_meta))

        comp_records[item.component_index].append(
            dict(row)
            | {
                "metadata": file_ref(meta_out, manifest_dir),
                "files": new_files,
            }
        )
        train_count += 1

    sanitized_fusion = _sanitize_fusion(auth.fusion)

    def _codec_block(base_dir: Path) -> Record:
        return {
            "format": CODEC_DTYPE,
            "file": CODEC_FILENAME,
            "group_size": group_size,
            "power": power,
            "scale_sha256": scale_sha,
            "scale_file": file_ref(scale_bin, base_dir),
            "fit_corpus_sha256": scale_summary["fit_corpus_sha256"],
        }

    if is_mixture:
        produced_components: list[Path] = []
        for orig_idx in sorted(comp_dirs):
            cdir = comp_dirs[orig_idx]
            orig_comp_path = auth.component_paths[orig_idx]
            c_rows = comp_records[orig_idx]
            comp_manifest_body: Record = {
                "schema": "fused-corpus-v1",
                "target_sha256": auth.target_sha256,
                "protected": sorted(auth.component_protected[orig_idx]),
                "expected_train": len(c_rows),
                "fusion": sanitized_fusion,
                "feature_codec": _codec_block(cdir),
                "source_manifest": {
                    "schema": "fused-corpus-v1",
                    "sha256": sha256_file(orig_comp_path),
                    "bytes": orig_comp_path.stat().st_size,
                },
                "records": c_rows,
            }
            comp_manifest_path = cdir / "corpus.json"
            atomic_write_bytes(comp_manifest_path, canonical_json(comp_manifest_body))
            produced_components.append(comp_manifest_path)

        inner_out_manifest = out_dir / "mixture.json"
        mixture_body: Record = {
            "schema": "fused-mixture-v1",
            "target_sha256": auth.target_sha256,
            "protected": sorted(auth.protected),
            "fusion": sanitized_fusion,
            "feature_codec": _codec_block(out_dir),
            "source_manifest": {
                "schema": auth.inner_schema,
                "sha256": sha256_file(auth.inner_path),
                "bytes": auth.inner_path.stat().st_size,
            },
            "components": [
                {"kind": "fused-corpus-v1", "source": file_ref(p, out_dir)}
                for p in produced_components
            ],
        }
        atomic_write_bytes(inner_out_manifest, canonical_json(mixture_body))
    else:
        inner_out_manifest = out_dir / "corpus.json"
        out_manifest_body: Record = {
            "schema": "fused-corpus-v1",
            "target_sha256": auth.target_sha256,
            "protected": sorted(auth.protected),
            "expected_train": train_count,
            "fusion": sanitized_fusion,
            "feature_codec": _codec_block(out_dir),
            "source_manifest": {
                "schema": auth.inner_schema,
                "sha256": sha256_file(auth.inner_path),
                "bytes": auth.inner_path.stat().st_size,
            },
            "records": comp_records[0],
        }
        atomic_write_bytes(inner_out_manifest, canonical_json(out_manifest_body))

    if auth.is_min3_wrapper:
        out_manifest_path = out_dir / "replay-min3.json"
        wrapper_body: Record = {
            "schema": "fused-replay-min3-v1",
            "protected": sorted(auth.protected),
            "source": file_ref(inner_out_manifest, out_dir),
            "source_manifest": {
                "schema": auth.source_schema,
                "sha256": auth.source_sha256,
                "bytes": auth.source_bytes,
            },
        }
        atomic_write_bytes(out_manifest_path, canonical_json(wrapper_body))
    else:
        out_manifest_path = inner_out_manifest

    elapsed = now() - began
    ratio = tot_comp_bytes / max(tot_orig_bytes, 1)
    saved_report: Record = {
        "schema": "fused-codec-report-v1",
        "format": CODEC_DTYPE,
        "corpus_schema": auth.source_schema,
        "self_contained": True,
        "screened": auth.screened,
        "source_corpus_sha256": auth.source_sha256,
        "scale_source_sha256": scale_origin_sha,
        "output_corpus": os.path.relpath(out_manifest_path, out_dir),
        "scale_file": os.path.relpath(scale_bin, out_dir),
        "train_records": train_count,
        "total_tokens": tot_tokens,
        "group_size": group_size,
        "power": power,
        "scale_sha256": scale_sha,
        "source_feature_bytes": tot_orig_bytes,
        "compressed_feature_bytes": tot_comp_bytes,
        "sidecar_bytes": tot_sidecar_bytes,
        "provenance_files": prov_store.file_count,
        "provenance_bytes": prov_store.total_bytes,
        "bytes_saved": tot_orig_bytes - tot_comp_bytes,
        "size_ratio": round(ratio, 5),
        "compression_factor": round(1.0 / max(ratio, 1e-12), 4),
        "raw_rel_l2": round(math.sqrt(tot_raw_e / max(tot_raw_n, 1e-12)), 6),
        "rmsnorm_rel_l2": round(math.sqrt(tot_nrm_e / max(tot_nrm_n, 1e-12)), 6),
        "spike_rel_l2": round(math.sqrt(tot_sp_e / max(tot_sp_n, 1e-12)), 6),
        "worst_record_rmsnorm_rel_l2": round(worst_rec_nrm, 6),
        "worst_record_id": worst_rec_id,
        "max_abs_error": round(max_abs_err, 5),
        "elapsed_seconds": round(elapsed, 2),
    }
    write_json(out_dir / "compression-report.json", saved_report)
    return saved_report | {
        "source_corpus": str(src_path),
        "scale_source": str(scale_origin_path),
        "output_corpus": str(out_manifest_path),
    }


def _check_no_internal_symlinks(root: Path, base: Path, raw_rel: Path) -> Path:
    if raw_rel.is_absolute():
        raise ValueError(f"absolute path forbidden in portable corpus: {raw_rel}")
    cur = base
    for part in raw_rel.parts:
        if part in ("", "."):
            continue
        if part == "..":
            cur = cur.parent
            try:
                cur.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"relative path escapes corpus root: {raw_rel}") from exc
            continue
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink forbidden inside portable corpus: {cur}")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"resolved path escapes corpus root: {raw_rel}") from exc
    return resolved


def _assert_no_escaping_paths(obj: object, base: Path, root: Path, *, context: str) -> None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key == "path" and isinstance(val, str):
                _check_no_internal_symlinks(root, base, Path(val))
            else:
                _assert_no_escaping_paths(val, base, root, context=context)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_escaping_paths(item, base, root, context=context)


def verify_self_contained_layout(
    corpus_path: Path,
    *,
    hidden: int = 2560,
    verify: bool = True,
) -> Record:
    if corpus_path.is_symlink():
        raise ValueError("portable corpus manifest cannot be a symlink")
    manifest_path = corpus_path.resolve()
    root = manifest_path.parent
    for entry in root.rglob("*"):
        if entry.is_symlink():
            raise ValueError(f"symlink forbidden inside portable corpus: {entry}")
    checked_refs = 0
    local_files: set[Path] = {manifest_path}
    provenance_files: set[Path] = set()

    def check_pin(ref: object, base: Path, *, label: str) -> Path:
        nonlocal checked_refs
        pin = record(ref)
        raw_path = Path(string(pin["path"]))
        _hex64(pin.get("sha256"), f"missing sha256 pin ({label})")
        if integer(pin.get("bytes")) < 0:
            raise ValueError(f"invalid byte pin ({label})")
        _check_no_internal_symlinks(root, base, raw_path)
        resolved = resolve_ref(pin, base, verify=verify)
        checked_refs += 1
        local_files.add(resolved)
        return resolved

    top = read_json(manifest_path)
    _assert_no_escaping_paths(top, root, root, context=str(manifest_path))
    schema = top.get("schema")
    if schema == "fused-replay-min3-v1":
        inner_path = check_pin(top["source"], root, label="replay-min3.source")
        inner = read_json(inner_path)
        _assert_no_escaping_paths(inner, inner_path.parent, root, context=str(inner_path))
    else:
        inner_path = manifest_path
        inner = top

    inner_schema = inner.get("schema")
    if inner_schema not in ("fused-corpus-v1", "fused-mixture-v1"):
        raise ValueError("unsupported compressed corpus schema: " + str(inner_schema))

    top_scale_sha = validate_manifest_codec(inner, inner_path.parent, hidden=hidden, verify=verify)
    if top_scale_sha is None:
        raise ValueError("compressed corpus manifest lacks feature_codec")
    top_codec = record(inner["feature_codec"])
    if "scale_file" not in top_codec:
        raise ValueError("compressed corpus manifest lacks feature_codec.scale_file")
    check_pin(top_codec["scale_file"], inner_path.parent, label="manifest.scale_file")

    scale_json_path = root / "codec-scale.json"
    if scale_json_path.exists():
        if scale_json_path.is_symlink():
            raise ValueError("codec-scale.json cannot be a symlink")
        scale_doc = read_json(scale_json_path)
        _assert_no_escaping_paths(scale_doc, root, root, context=str(scale_json_path))
        if string(scale_doc.get("scale_sha256")) != top_scale_sha:
            raise ValueError("codec-scale.json scale_sha256 differs from manifest")
        check_pin(scale_doc["scale_file"], root, label="codec-scale.scale_file")
        local_files.add(scale_json_path)

    report_json_path = root / "compression-report.json"
    if report_json_path.exists():
        if report_json_path.is_symlink():
            raise ValueError("compression-report.json cannot be a symlink")
        report_doc = read_json(report_json_path)
        _assert_no_escaping_paths(report_doc, root, root, context=str(report_json_path))
        if "output_corpus" in report_doc:
            _check_no_internal_symlinks(root, root, Path(string(report_doc["output_corpus"])))
        if "scale_file" in report_doc:
            _check_no_internal_symlinks(root, root, Path(string(report_doc["scale_file"])))
        local_files.add(report_json_path)

    comp_paths: list[Path] = []
    if inner_schema == "fused-mixture-v1":
        for idx, item in enumerate(sequence(inner["components"])):
            comp = record(item)
            if comp.get("kind") != "fused-corpus-v1":
                raise ValueError("fused-mixture-v1 requires fused-corpus-v1 components")
            comp_paths.append(
                check_pin(comp["source"], inner_path.parent, label=f"component-{idx}")
            )
    else:
        comp_paths.append(inner_path)

    record_count = 0
    feature_bytes = 0
    for comp_path in comp_paths:
        comp_doc = read_json(comp_path)
        comp_root = comp_path.parent
        _assert_no_escaping_paths(comp_doc, comp_root, root, context=str(comp_path))
        comp_scale_sha = validate_manifest_codec(comp_doc, comp_root, hidden=hidden, verify=verify)
        if comp_scale_sha != top_scale_sha:
            raise ValueError("component feature_codec differs from top-level manifest")
        comp_codec = record(comp_doc["feature_codec"])
        if "scale_file" not in comp_codec:
            raise ValueError("component manifest lacks feature_codec.scale_file")
        check_pin(comp_codec["scale_file"], comp_root, label="component.scale_file")

        for item in sequence(comp_doc["records"]):
            row = record(item)
            if string(row["role"]) != "train":
                raise ValueError("portable compressed corpus must contain train records only")
            record_id = string(row["id"])
            meta_path = check_pin(row["metadata"], comp_root, label=f"{record_id}:metadata")
            metadata = read_json(meta_path)
            _assert_no_escaping_paths(metadata, meta_path.parent, root, context=str(meta_path))
            if string(metadata.get("feature_dtype", "")) != CODEC_DTYPE:
                raise ValueError("record is not compressed with " + CODEC_DTYPE + ": " + record_id)

            files_map: dict[str, tuple[Path, str | None]] = {}
            for fref in sequence(row["files"]):
                fpath = check_pin(fref, comp_root, label=f"{record_id}:file")
                if fpath.name in files_map:
                    raise ValueError("duplicate file in record: " + fpath.name)
                files_map[fpath.name] = (fpath, string(record(fref)["sha256"]))
                if fpath.name == CODEC_FILENAME:
                    feature_bytes += fpath.stat().st_size
                if fpath.name == "token-stream.json":
                    stream_doc = read_json(fpath)
                    _assert_no_escaping_paths(stream_doc, fpath.parent, root, context=str(fpath))
                    origin = record(stream_doc.get("origin", {})) if "origin" in stream_doc else {}
                    if "source_metadata" in origin:
                        prov_p = check_pin(
                            origin["source_metadata"],
                            fpath.parent,
                            label=f"{record_id}:token-stream.source_metadata",
                        )
                        provenance_files.add(prov_p)

            n_tok = len(sequence(metadata["input_tokens"]))
            codec_file_info(metadata, files_map, n_tok, hidden, expected_scale_sha256=top_scale_sha)
            if "raw_capture" in metadata:
                check_pin(
                    metadata["raw_capture"], meta_path.parent, label=f"{record_id}:raw_capture"
                )
            if "token_replay" in metadata:
                replay = record(metadata["token_replay"])
                if "source_metadata" in replay:
                    prov_p = check_pin(
                        replay["source_metadata"],
                        meta_path.parent,
                        label=f"{record_id}:token_replay.source_metadata",
                    )
                    provenance_files.add(prov_p)
            record_count += 1

    tree_bytes = sum(
        p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink()
    )
    return {
        "schema": "fused-codec-layout-v1",
        "self_contained": True,
        "external_refs": 0,
        "corpus_schema": string(schema) if isinstance(schema, str) else str(schema),
        "scale_sha256": top_scale_sha,
        "records": record_count,
        "checked_refs": checked_refs,
        "unique_local_files": len(local_files),
        "provenance_files": len(provenance_files),
        "feature_bytes": feature_bytes,
        "total_tree_bytes": tree_bytes,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="2x fused-feature storage codec (int8_g128_sqrt_v1)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_comp = sub.add_parser(
        "compress", help="Compress an approved fused corpus into a self-contained directory"
    )
    p_comp.add_argument("source_corpus", type=Path)
    p_comp.add_argument("output_dir", type=Path)
    p_comp.add_argument("--scale-source", type=Path, default=None)
    p_comp.add_argument("--scale-file", type=Path, default=None)
    p_comp.add_argument("--fit-stride", type=int, default=4)
    p_comp.add_argument("--limit-records", type=int, default=None)
    p_comp.add_argument("--threads", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    import json

    args = _build_parser().parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.cmd == "compress":
        report = compress_fused_corpus(
            args.source_corpus,
            args.output_dir,
            scale_source=args.scale_source,
            scale_file=args.scale_file,
            fit_stride=args.fit_stride,
            limit_records=args.limit_records,
            verify_source=True,
        )
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
