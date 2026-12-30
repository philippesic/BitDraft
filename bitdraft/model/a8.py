from __future__ import annotations

import errno
import hashlib
import math
import os
import re
import stat
import struct
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gguf.constants import GGMLQuantizationType, GGUFValueType

from bitdraft.io import Record, sha256_bytes
from bitdraft.model.gguf_io import FastField, FastGGUFReader, FastTensor, open_gguf

SCHEMA = "bitdraft-inference-a8-v1"
CHUNK_BYTES = 8 * 1024 * 1024
MAX_DIFF_COLLECT = 64

SHORTLIST_KEY = "dflash.vocab_shortlist"
SHORTLIST_SIZE_KEY = SHORTLIST_KEY + ".size"
SHORTLIST_MIXTURE_KEY = SHORTLIST_KEY + ".mixture"
SHORTLIST_RULE_KEY = SHORTLIST_KEY + ".rule"
SHORTLIST_FROZEN_KEY = SHORTLIST_KEY + ".frozen_sha256"
SHORTLIST_SOURCE_KEY = SHORTLIST_KEY + ".source"
SHORTLIST_QUANTIZER_KEY = SHORTLIST_KEY + ".quantizer"
SHORTLIST_TARGET_TABLE_KEY = SHORTLIST_KEY + ".target_table"
ROWS_ONLY_KEY = SHORTLIST_KEY + ".rows_only"
ROWS_TENSOR = "token_embd.shortlist"
DERIVED_KEY = SHORTLIST_KEY + ".derived_type"
TIED_KEY = "dflash.component.tied"
WSP_VERSION_KEY = "dflash.wsp.version"
NO_VOCAB_MODEL = "no_vocab"

_VALID_W1AX_BITS = frozenset({1, 2, 4, 8})
_BINARY_TENSOR_SUFFIXES = (".w1a1_packed", ".w1a1_scale", ".w1ax_midpoint")
_FORBIDDEN_W1AX_TENSORS = frozenset({"d2t", "markov_w1.weight", "selector_hidden.weight"})
_FLOAT_QTYPES = frozenset({GGMLQuantizationType.F32, GGMLQuantizationType.F16})
_TARGET_TABLE_RE = re.compile(r"^(0|[1-9][0-9]*):([0-9a-f]{64})$")
_SOURCE_TAG_RE = re.compile(r"^token_embd\.weight ([0-9a-f]{64})$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_INT_TYPES = frozenset(
    {
        GGUFValueType.UINT8,
        GGUFValueType.INT8,
        GGUFValueType.UINT16,
        GGUFValueType.INT16,
        GGUFValueType.UINT32,
        GGUFValueType.INT32,
        GGUFValueType.UINT64,
        GGUFValueType.INT64,
    }
)


@dataclass(frozen=True)
class W1AxLayerParams:
    gu_bits: int
    gu_mode: int
    gu_clip: float
    down_bits: int
    down_mode: int
    down_clip: float
    gate_bits_offset: int
    up_bits_offset: int


@dataclass(frozen=True)
class W1AxContract:
    package_kind: str
    layers: int
    n_embd: int
    n_ff: int
    wsp_version: int | None
    config_hash: str | None
    layer_params: tuple[W1AxLayerParams, ...]
    target_offsets: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class VocabContract:
    vocab_mode: str
    n_vocab_tokens: int | None
    mask_token_id: int | None
    shortlist_size: int | None
    shortlist_len: int | None
    rows_only: bool
    derived_type: int | None
    target_table: str | None
    frozen_sha256: str | None
    source_tag: str | None
    quantizer_sha256: str | None


@dataclass(frozen=True)
class _GgufSnapshot:
    header: tuple[int, int, int, int, int, int]
    tensors: tuple[tuple[str, tuple[int, ...], int, int], ...]
    kvs: tuple[tuple[str, tuple[int, ...], int, int, int], ...]
    w1ax: W1AxContract
    vocab: VocabContract

    @property
    def tensor_count(self) -> int:
        return self.header[1]

    @property
    def kv_count(self) -> int:
        return self.header[2]

    @property
    def data_offset(self) -> int:
        return self.header[4]

    @property
    def file_size(self) -> int:
        return self.header[5]


def parse_target_table(value: str) -> tuple[int, str]:
    match = _TARGET_TABLE_RE.fullmatch(value)
    if match is None:
        raise ValueError("invalid target_table format; expected <ggml_type_u32>:<64-hex-sha256>")
    type_id = int(match.group(1))
    try:
        GGMLQuantizationType(type_id)
    except ValueError as exc:
        raise ValueError(f"unknown ggml_type in target_table: {type_id}") from exc
    return type_id, match.group(2)


def _require_u32(fields: Mapping[str, FastField], key: str) -> tuple[FastField, int]:
    field = fields.get(key)
    if field is None:
        raise ValueError(f"missing required GGUF key: {key}")
    if field.types != [GGUFValueType.UINT32] or type(val := field.contents()) is not int:
        raise ValueError(f"expected UINT32 for {key}")
    return field, val


def _require_str(fields: Mapping[str, FastField], key: str) -> str:
    field = fields.get(key)
    if field is None:
        raise ValueError(f"missing required GGUF key: {key}")
    if field.types != [GGUFValueType.STRING] or not isinstance(val := field.contents(), str):
        raise ValueError(f"expected STRING for {key}")
    return val


def _require_canonical_bool(fields: Mapping[str, FastField], key: str) -> bool:
    field = fields.get(key)
    if field is None:
        raise ValueError(f"missing required GGUF key: {key}")
    if field.types != [GGUFValueType.BOOL]:
        raise ValueError(f"expected BOOL for {key}")
    raw = field.raw_value
    if raw is None or len(raw) != 1 or raw[0] not in (0, 1):
        raise ValueError(f"invalid GGUF bool value for {key}")
    return raw[0] == 1


def _read_clip_f32(fields: Mapping[str, FastField], key: str, mode: int) -> tuple[float, bytes]:
    field = fields.get(key)
    if field is None:
        raise ValueError(f"missing required GGUF key: {key}")
    if field.types == [GGUFValueType.FLOAT32] and isinstance(raw_val := field.contents(), float):
        clip = raw_val
    elif field.types == [GGUFValueType.UINT16] and type(raw_u16 := field.contents()) is int:
        # Mirrors dflash.cpp FP16 clip decoding before packing into op_params.
        (clip,) = struct.unpack("<e", struct.pack("<H", raw_u16))
    else:
        raise ValueError(f"expected FLOAT32 or UINT16 for {key}")
    if not math.isfinite(clip) or (mode != 0 and clip <= 0.0):
        raise ValueError(f"invalid quantizer clip bound for {key}: {clip}")
    return clip, struct.pack("<f", clip)


def _check_tensor(
    tensors: Mapping[str, FastTensor],
    name: str,
    qtypes: frozenset[GGMLQuantizationType],
    shape: tuple[int, ...],
    label: str,
) -> None:
    tensor = tensors.get(name)
    if (
        tensor is None
        or tensor.tensor_type not in qtypes
        or tuple(int(d) for d in tensor.shape.tolist()) != shape
    ):
        raise ValueError(f"missing or invalid {label}: {name}")


def _check_head_tensor(
    tensors: Mapping[str, FastTensor],
    n_embd: int | None,
    n_vocab_tokens: int | None,
    mask_token_id: int | None,
    *,
    require_q4k_head: bool,
    max_shortlist_id: int | None = None,
) -> None:
    out_t = tensors.get("output.weight")
    if out_t is None:
        raise ValueError("drafter GGUF missing output.weight")
    out_shape = tuple(int(v) for v in out_t.shape.tolist())
    if len(out_shape) != 2 or (
        require_q4k_head
        and (out_t.tensor_type != GGMLQuantizationType.Q4_K or out_shape[0] % 256 != 0)
    ):
        raise ValueError("output.weight has wrong type or geometry")
    if n_embd is not None and out_shape[0] != n_embd:
        raise ValueError("output.weight width differs from embedding_length")
    if n_vocab_tokens is not None and out_shape[1] != n_vocab_tokens:
        raise ValueError("tokenizer.ggml.tokens length differs from output.weight rows")
    if max_shortlist_id is not None and max_shortlist_id >= out_shape[1]:
        raise ValueError("dflash.vocab_shortlist exceeds output.weight rows")
    if mask_token_id is not None and mask_token_id >= out_shape[1]:
        raise ValueError("tokenizer.ggml.mask_token_id exceeds output.weight rows")


def validate_w1ax_v2_contract(
    reader: FastGGUFReader,
    *,
    expected_gu_bits: int | None = None,
    expected_down_bits: int | None = None,
    require_all_wsp_projections: bool = True,
    require_config_hash: bool = True,
    require_tied: bool = True,
) -> W1AxContract:
    fields = reader.fields
    if _require_str(fields, "general.architecture") != "dflash":
        raise ValueError("expected general.architecture == 'dflash'")
    _, layers = _require_u32(fields, "dflash.block_count")
    _, n_embd = _require_u32(fields, "dflash.embedding_length")
    _, n_ff = _require_u32(fields, "dflash.feed_forward_length")
    if layers < 1 or n_embd < 32 or n_embd % 32 != 0 or n_ff < 32 or n_ff % 32 != 0:
        raise ValueError("invalid W1_M layer or projection dimensions")

    _, version = _require_u32(fields, "dflash.w1ax.version")
    if version != 2:
        raise ValueError(f"expected dflash.w1ax.version == 2, got {version}")
    _, act_bits = _require_u32(fields, "dflash.w1ax.activation_bits")
    if act_bits != 8:
        raise ValueError(f"expected dflash.w1ax.activation_bits == 8, got {act_bits}")
    for key, expected in (
        ("dflash.w1ax.profile", f"ffn{layers * 3}"),
        ("dflash.w1ax.bit_order", "little"),
        ("dflash.w1ax.sign_rule", "nonnegative_is_one"),
        ("dflash.w1ax.scale_rule", "f32_learned_nonnegative"),
    ):
        if _require_str(fields, key) != expected:
            raise ValueError(f"expected {key} == {expected!r}")

    config_hash: str | None = None
    if "dflash.w1ax.config_hash" in fields:
        config_hash = _require_str(fields, "dflash.w1ax.config_hash")
        if not config_hash.strip():
            raise ValueError("drafter GGUF has empty dflash.w1ax.config_hash")
    elif require_config_hash:
        raise ValueError("drafter GGUF missing string dflash.w1ax.config_hash")

    if TIED_KEY in fields:
        if not _require_canonical_bool(fields, TIED_KEY) and require_tied:
            raise ValueError("drafter GGUF must declare dflash.component.tied = True")
    elif require_tied:
        raise ValueError("drafter GGUF must declare dflash.component.tied = True")

    declared_field = fields.get("dflash.w1ax.tensors")
    expected_declared = {
        f"blk.{i}.ffn_{p}.weight" for i in range(layers) for p in ("gate", "up", "down")
    }
    if (
        declared_field is None
        or declared_field.types != [GGUFValueType.ARRAY, GGUFValueType.STRING]
        or declared_field.array_len != len(expected_declared)
        or set(str(x) for x in declared_field.contents()) != expected_declared
    ):
        raise ValueError("dflash.w1ax.tensors does not match expected FFN projection set")

    wsp_version: int | None = None
    package_kind = "w1m"
    if WSP_VERSION_KEY in fields:
        _, wsp_val = _require_u32(fields, WSP_VERSION_KEY)
        if wsp_val != 1:
            raise ValueError(f"unsupported dflash.wsp.version: {wsp_val}")
        wsp_version, package_kind = 1, "wsp"

    tensor_map = {t.name: t for t in reader.tensors}
    for forbidden in _FORBIDDEN_W1AX_TENSORS:
        if forbidden in tensor_map:
            raise ValueError(f"incompatible tensor present in W1_M GGUF: {forbidden}")
    if require_tied and "token_embd.weight" in tensor_map:
        raise ValueError("tied W1_M GGUF must not carry token_embd.weight")

    for tensor in reader.tensors:
        for suffix in _BINARY_TENSOR_SUFFIXES:
            if (
                tensor.name.endswith(suffix)
                and tensor.name[: -len(suffix)] + ".weight" not in expected_declared
            ):
                raise ValueError(f"undeclared binary tensor: {tensor.name}")
        if tensor.name.endswith(".w1ax_gain") and (
            tensor.name[: -len(".w1ax_gain")] + ".weight" not in expected_declared
            or tensor.name.endswith(".ffn_up.w1ax_gain")
        ):
            raise ValueError(f"unexpected gain tensor: {tensor.name}")

    i32_qtype = frozenset({GGMLQuantizationType.I32})
    for layer in range(layers):
        for part in ("gate", "up", "down"):
            base = f"blk.{layer}.ffn_{part}"
            if base + ".weight" in tensor_map:
                raise ValueError(f"unpacked dense FFN tensor present: {base}.weight")
            k, rows = (n_ff, n_embd) if part == "down" else (n_embd, n_ff)
            _check_tensor(
                tensor_map, base + ".w1a1_packed", i32_qtype, (k // 32, rows), "packed sign tensor"
            )
            _check_tensor(tensor_map, base + ".w1a1_scale", _FLOAT_QTYPES, (rows,), "scale tensor")
            _check_tensor(
                tensor_map, base + ".w1ax_midpoint", _FLOAT_QTYPES, (rows,), "midpoint tensor"
            )
            if part != "up":
                _check_tensor(tensor_map, base + ".w1ax_gain", _FLOAT_QTYPES, (k,), "gain tensor")

    allowed_wsp = {"fc.weight"} | {
        f"blk.{i}.attn_{p}.weight" for i in range(layers) for p in ("q", "k", "v", "output")
    }
    i8_tensors = [t for t in reader.tensors if t.tensor_type == GGMLQuantizationType.I8]
    if package_kind == "w1m":
        if i8_tensors:
            raise ValueError(
                f"unexpected I8 tensor without dflash.wsp.version: {i8_tensors[0].name}"
            )
    else:
        if not i8_tensors:
            raise ValueError("WSP v1 GGUF has no packed I8 matrices")
        for tensor in i8_tensors:
            if tensor.name not in allowed_wsp or len(tensor.shape) != 2:
                raise ValueError(f"unexpected packed I8 WSP tensor: {tensor.name}")
        if require_all_wsp_projections:
            missing = sorted(allowed_wsp - {t.name for t in i8_tensors})
            if missing:
                raise ValueError(
                    f"incomplete WSP v1 GGUF: missing {len(missing)} packed I8 projections "
                    f"(first: {missing[0]})"
                )

    layer_params: list[W1AxLayerParams] = []
    target_offsets: list[tuple[str, int]] = []
    for layer in range(layers):
        parts: dict[str, tuple[int, int, int, float, bytes]] = {}
        for part in ("gate", "up", "down"):
            base = f"blk.{layer}.ffn_{part}"
            bits_field, bits = _require_u32(fields, base + ".w1ax.bits")
            if bits not in _VALID_W1AX_BITS:
                raise ValueError(f"unsupported quantizer bits {bits} for {base}.w1ax.bits")
            _, mode = _require_u32(fields, base + ".w1ax.mode")
            if mode > 2:
                raise ValueError(f"unsupported quantizer mode {mode} for {base}.w1ax.mode")
            clip_f32, clip_b = _read_clip_f32(fields, base + ".w1ax.clip", mode)
            if bits_field.value_offset is None:
                raise ValueError(f"missing byte offset for {base}.w1ax.bits")
            parts[part] = (bits_field.value_offset, bits, mode, clip_f32, clip_b)

        g_off, g_bits, g_mode, g_clip, g_clip_b = parts["gate"]
        u_off, u_bits, u_mode, _, u_clip_b = parts["up"]
        _, d_bits, d_mode, d_clip, _ = parts["down"]
        if expected_down_bits is not None and d_bits != expected_down_bits:
            raise ValueError(
                f"expected blk.{layer}.ffn_down.w1ax.bits == {expected_down_bits}, got {d_bits}"
            )
        # dflash.cpp enforces memcmp(gate.op_params, up.op_params, 12) == 0.
        if (g_bits, g_mode, g_clip_b) != (u_bits, u_mode, u_clip_b):
            raise ValueError(
                f"layer {layer} W1Ax gate/up metadata mismatch (quantizer parameters disagree)"
            )
        if expected_gu_bits is not None and g_bits != expected_gu_bits:
            if expected_gu_bits == 4 and g_bits == 8:
                raise ValueError(
                    f"blk.{layer}.ffn_gate.w1ax.bits is already 8 (expected 4); "
                    "source package already uses A8 gate/up activations"
                )
            raise ValueError(
                f"expected blk.{layer}.ffn_gate.w1ax.bits == {expected_gu_bits}, got {g_bits}"
            )
        layer_params.append(
            W1AxLayerParams(g_bits, g_mode, g_clip, d_bits, d_mode, d_clip, g_off, u_off)
        )
        target_offsets.extend(
            ((f"blk.{layer}.ffn_gate.w1ax.bits", g_off), (f"blk.{layer}.ffn_up.w1ax.bits", u_off))
        )

    return W1AxContract(
        package_kind,
        layers,
        n_embd,
        n_ff,
        wsp_version,
        config_hash,
        tuple(layer_params),
        tuple(target_offsets),
    )


def validate_vocab_shortlist_contract(
    reader: FastGGUFReader,
    *,
    n_embd: int | None = None,
    require_mask_token: bool = True,
    require_output_in_full: bool = True,
    require_q4k_head: bool = False,
) -> VocabContract:
    fields = reader.fields
    tensors = {t.name: t for t in reader.tensors}

    tokens_field = fields.get("tokenizer.ggml.tokens")
    if "tokenizer.ggml.model" in fields:
        tok_model = _require_str(fields, "tokenizer.ggml.model")
        if not tok_model.strip() or tok_model == NO_VOCAB_MODEL:
            raise ValueError("tokenizer.ggml.model='no_vocab' is incompatible with DFlash loading")
        if tokens_field is None:
            raise ValueError("tokenizer.ggml.model present without tokenizer.ggml.tokens")
    n_vocab_tokens: int | None = None
    if tokens_field is not None:
        if (
            tokens_field.types != [GGUFValueType.ARRAY, GGUFValueType.STRING]
            or tokens_field.array_len is None
            or tokens_field.array_len < 1
        ):
            raise ValueError("tokenizer.ggml.tokens must be a non-empty string array")
        n_vocab_tokens = tokens_field.array_len

    mask_token_id: int | None = None
    mask_field = fields.get("tokenizer.ggml.mask_token_id")
    if mask_field is None:
        if require_mask_token:
            raise ValueError("drafter GGUF missing tokenizer.ggml.mask_token_id")
    else:
        if (
            len(mask_field.types) != 1
            or mask_field.types[0] not in _INT_TYPES
            or isinstance(raw_mask := mask_field.contents(), bool)
            or not isinstance(raw_mask, int)
            or raw_mask < 0
        ):
            raise ValueError("invalid tokenizer.ggml.mask_token_id")
        if n_vocab_tokens is not None and raw_mask >= n_vocab_tokens:
            raise ValueError("tokenizer.ggml.mask_token_id out of tokenizer vocabulary range")
        mask_token_id = raw_mask

    sl_field = fields.get(SHORTLIST_KEY)
    if sl_field is None:
        if any(k.startswith(SHORTLIST_KEY + ".") for k in fields) or ROWS_TENSOR in tensors:
            raise ValueError("shortlist flags/tensor present without dflash.vocab_shortlist")
        if require_output_in_full:
            _check_head_tensor(
                tensors, n_embd, n_vocab_tokens, mask_token_id, require_q4k_head=require_q4k_head
            )
        return VocabContract(
            "full", n_vocab_tokens, mask_token_id, None, None, False, None, None, None, None, None
        )

    if (
        sl_field.types != [GGUFValueType.ARRAY, GGUFValueType.INT32]
        or sl_field.array_len is None
        or sl_field.array_len < 1
        or sl_field.raw_value is None
    ):
        raise ValueError("dflash.vocab_shortlist must be an INT32 array")
    sl_len = sl_field.array_len
    ids_arr = np.frombuffer(
        sl_field.raw_value,
        dtype=np.dtype(np.int32).newbyteorder(sl_field.endian),
        count=sl_len,
        offset=12,
    )
    if int(ids_arr[0]) < 0 or (sl_len > 1 and not bool(np.all(ids_arr[1:] > ids_arr[:-1]))):
        raise ValueError("dflash.vocab_shortlist must be strictly ascending non-negative ids")
    if n_vocab_tokens is not None and int(ids_arr[-1]) >= n_vocab_tokens:
        raise ValueError("dflash.vocab_shortlist exceeds tokenizer vocabulary size")
    ids_sha = sha256_bytes(np.ascontiguousarray(ids_arr, dtype="<i4").tobytes())

    _, size_val = _require_u32(fields, SHORTLIST_SIZE_KEY)
    allow_zero = SHORTLIST_FROZEN_KEY not in fields and SHORTLIST_MIXTURE_KEY in fields
    if size_val != sl_len and not (allow_zero and size_val == 0):
        raise ValueError(
            f"dflash.vocab_shortlist.size ({size_val}) differs from shortlist length ({sl_len})"
        )

    frozen_sha: str | None = None
    if SHORTLIST_FROZEN_KEY in fields:
        frozen_sha = _require_str(fields, SHORTLIST_FROZEN_KEY)
        if _HEX64_RE.fullmatch(frozen_sha) is None or frozen_sha != ids_sha:
            raise ValueError("dflash.vocab_shortlist.frozen_sha256 disagrees with embedded ids")
    if SHORTLIST_MIXTURE_KEY in fields and not _require_str(fields, SHORTLIST_MIXTURE_KEY).strip():
        raise ValueError("dflash.vocab_shortlist.mixture must be a non-empty string")
    if SHORTLIST_RULE_KEY in fields and not _require_str(fields, SHORTLIST_RULE_KEY).strip():
        raise ValueError("dflash.vocab_shortlist.rule must be a non-empty string")
    source_tag: str | None = None
    if SHORTLIST_SOURCE_KEY in fields:
        source_tag = _require_str(fields, SHORTLIST_SOURCE_KEY)
        if _SOURCE_TAG_RE.fullmatch(source_tag) is None:
            raise ValueError("invalid dflash.vocab_shortlist.source format")
    quantizer_sha: str | None = None
    if SHORTLIST_QUANTIZER_KEY in fields:
        quantizer_sha = _require_str(fields, SHORTLIST_QUANTIZER_KEY)
        if _HEX64_RE.fullmatch(quantizer_sha) is None:
            raise ValueError("invalid dflash.vocab_shortlist.quantizer sha256")

    has_rows_only = ROWS_ONLY_KEY in fields
    has_derived = DERIVED_KEY in fields
    derived_type: int | None = None
    if has_rows_only:
        if not _require_canonical_bool(fields, ROWS_ONLY_KEY):
            raise ValueError("dflash.vocab_shortlist.rows_only must be boolean True")
        if "output.weight" in tensors:
            raise ValueError("rows_only shortlist GGUF must not carry output.weight")
        if has_derived:
            _, derived_val = _require_u32(fields, DERIVED_KEY)
            if derived_val != GGMLQuantizationType.Q4_K.value:
                raise ValueError("dflash.vocab_shortlist.derived_type must be UINT32 Q4_K (12)")
            if ROWS_TENSOR in tensors:
                raise ValueError("derived shortlist GGUF must not carry token_embd.shortlist")
            derived_type, vocab_mode = derived_val, "derived"
        else:
            rt = tensors.get(ROWS_TENSOR)
            if rt is None:
                raise ValueError("rows_only shortlist GGUF missing token_embd.shortlist")
            rt_shape = tuple(int(v) for v in rt.shape.tolist())
            if (
                rt.tensor_type != GGMLQuantizationType.Q4_K
                or len(rt_shape) != 2
                or rt_shape[0] % 256 != 0
                or rt_shape[1] != sl_len
                or (n_embd is not None and rt_shape[0] != n_embd)
            ):
                raise ValueError("token_embd.shortlist has wrong type or geometry")
            vocab_mode = "rows_only"
    else:
        if has_derived:
            raise ValueError("dflash.vocab_shortlist.derived_type requires rows_only = True")
        if SHORTLIST_TARGET_TABLE_KEY in fields:
            raise ValueError("dflash.vocab_shortlist.target_table requires rows_only = True")
        if ROWS_TENSOR in tensors:
            raise ValueError("full-vocab shortlist GGUF requires output.weight only")
        _check_head_tensor(
            tensors,
            n_embd,
            n_vocab_tokens,
            mask_token_id,
            require_q4k_head=require_q4k_head,
            max_shortlist_id=int(ids_arr[-1]),
        )
        vocab_mode = "full_shortlist"

    target_table: str | None = None
    if SHORTLIST_TARGET_TABLE_KEY in fields:
        target_table = _require_str(fields, SHORTLIST_TARGET_TABLE_KEY)
        parse_target_table(target_table)

    return VocabContract(
        vocab_mode,
        n_vocab_tokens,
        mask_token_id,
        size_val,
        sl_len,
        has_rows_only,
        derived_type,
        target_table,
        frozen_sha,
        source_tag,
        quantizer_sha,
    )


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
    finally:
        os.close(fd)


def _inspect_gguf(path: Path, *, expected_gu_bits: int) -> _GgufSnapshot:
    if not path.exists():
        raise ValueError(f"missing GGUF file: {path}")
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"expected regular GGUF file: {path}")
    file_size = st.st_size
    if file_size < 24:
        raise ValueError(f"truncated GGUF file: {path}")
    try:
        reader = open_gguf(path)
    except (KeyError, UnicodeDecodeError) as exc:
        raise ValueError(f"malformed GGUF header in {path}: {exc}") from exc
    with reader:
        if reader.endian != "<":
            raise ValueError(f"unsupported big-endian GGUF file: {path}")
        if reader.data_offset > file_size:
            raise ValueError("GGUF alignment padding exceeds file size")
        tensors_desc: list[tuple[str, tuple[int, ...], int, int]] = []
        for tensor in reader.tensors:
            dims = tuple(int(d) for d in tensor.shape.tolist())
            if not 1 <= len(dims) <= 4 or any(d < 1 for d in dims):
                raise ValueError(f"invalid tensor shape for {tensor.name}: {dims}")
            rel_offset = tensor.data_offset - reader.data_offset
            if rel_offset < 0 or rel_offset % reader.alignment != 0:
                raise ValueError(f"unaligned tensor offset for {tensor.name}")
            tensors_desc.append((tensor.name, dims, int(tensor.tensor_type.value), rel_offset))

        w1ax = validate_w1ax_v2_contract(
            reader, expected_gu_bits=expected_gu_bits, expected_down_bits=8
        )
        vocab = validate_vocab_shortlist_contract(reader, n_embd=w1ax.n_embd)
        kvs = tuple(
            (
                key,
                tuple(int(t.value) for t in field.types),
                field.offset,
                field.value_offset if field.value_offset is not None else -1,
                len(field.raw_kv) if field.raw_kv is not None else 0,
            )
            for key, field in reader.fields.items()
            if not key.startswith("GGUF.")
        )
        header = (
            int(reader.fields["GGUF.version"].contents()),
            int(reader.fields["GGUF.tensor_count"].contents()),
            int(reader.fields["GGUF.kv_count"].contents()),
            reader.alignment,
            reader.data_offset,
            file_size,
        )
        return _GgufSnapshot(header, tuple(tensors_desc), kvs, w1ax, vocab)


def _stream_hash_single(path: Path, data_offset: int, expected_size: int) -> tuple[str, str]:
    file_h, pay_h, offset = hashlib.sha256(), hashlib.sha256(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            file_h.update(chunk)
            end = offset + len(chunk)
            if end > data_offset:
                pay_h.update(chunk[max(0, data_offset - offset) :])
            offset = end
    if offset != expected_size:
        raise ValueError(f"file size changed during hashing: {path}")
    return file_h.hexdigest(), pay_h.hexdigest()


def _stream_diff_and_hash(
    source_path: Path,
    candidate_path: Path,
    data_offset: int,
    expected_size: int,
    *,
    max_diffs: int = MAX_DIFF_COLLECT,
) -> tuple[str, str, str, str, list[tuple[int, int, int]]]:
    sf_h, cf_h, sp_h, cp_h = (hashlib.sha256() for _ in range(4))
    diffs: list[tuple[int, int, int]] = []
    offset = 0
    with source_path.open("rb") as f_src, candidate_path.open("rb") as f_cand:
        while True:
            bs, bd = f_src.read(CHUNK_BYTES), f_cand.read(CHUNK_BYTES)
            if len(bs) != len(bd):
                raise ValueError("file size changed during streaming diff")
            if not bs:
                break
            sf_h.update(bs)
            cf_h.update(bd)
            end = offset + len(bs)
            if end > data_offset:
                start = max(0, data_offset - offset)
                sp_h.update(bs[start:])
                cp_h.update(bd[start:])
            if bs != bd:
                mv_src, mv_dst = memoryview(bs), memoryview(bd)
                for sub in range(0, len(bs), 65536):
                    s_src, s_dst = mv_src[sub : sub + 65536], mv_dst[sub : sub + 65536]
                    if s_src == s_dst:
                        continue
                    a_src = np.frombuffer(s_src, dtype=np.uint8)
                    a_dst = np.frombuffer(s_dst, dtype=np.uint8)
                    need = max_diffs - len(diffs) + 1
                    for idx in np.flatnonzero(a_src != a_dst)[:need].tolist():
                        diffs.append((offset + sub + int(idx), int(a_src[idx]), int(a_dst[idx])))
                        if len(diffs) > max_diffs:
                            raise ValueError(
                                f"more than {max_diffs} bytes differ between source and A8 output"
                            )
            offset = end
    if offset != expected_size:
        raise ValueError("file size changed during streaming diff")
    return sf_h.hexdigest(), cf_h.hexdigest(), sp_h.hexdigest(), cp_h.hexdigest(), diffs


def _verify_paired_snapshots(
    src_path: Path, src: _GgufSnapshot, cand_path: Path, cand: _GgufSnapshot
) -> tuple[str, str, str, list[int]]:
    if src.header != cand.header:
        raise ValueError("GGUF header layout differs between source and A8 candidate")
    if src.tensors != cand.tensors:
        raise ValueError("GGUF tensor descriptors differ between source and A8 candidate")
    if src.w1ax.package_kind != cand.w1ax.package_kind:
        raise ValueError("package kind differs between source and A8 candidate")
    if src.w1ax.target_offsets != cand.w1ax.target_offsets:
        raise ValueError("target w1ax.bits metadata offsets differ between source and A8 candidate")
    if src.kvs != cand.kvs:
        raise ValueError("GGUF metadata layout differs between source and A8 candidate")

    expected = sorted((off, 4, 8) for _, off in cand.w1ax.target_offsets)
    src_sha, cand_sha, src_pay, cand_pay, diffs = _stream_diff_and_hash(
        src_path,
        cand_path,
        cand.data_offset,
        cand.file_size,
        max_diffs=max(MAX_DIFF_COLLECT, len(expected)),
    )
    if diffs != expected:
        expected_set = set(expected)
        in_hdr = any(
            off < cand.data_offset for off, a, b in diffs if (off, a, b) not in expected_set
        )
        label = "unexpected metadata/header byte diff" if in_hdr else "unexpected byte diff"
        raise ValueError(
            f"{label} between source and A8 candidate: "
            f"got {len(diffs)} differing bytes, expected {len(expected)} (0x04 -> 0x08)"
        )
    if src_pay != cand_pay:
        raise ValueError("tensor payload SHA-256 differs between source and A8 candidate")
    return src_sha, cand_sha, cand_pay, [off for off, _, _ in diffs]


def _run_expand(expand_binary: Path, source: Path, output: Path) -> str:
    completed = subprocess.run(
        [str(expand_binary), str(source), str(output)],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    if completed.returncode != 0:
        detail = (
            completed.stderr.strip() or completed.stdout.strip() or f"rc={completed.returncode}"
        )
        raise ValueError(f"WSP expand failed for {source.name}: {detail}")
    return completed.stdout.strip()


def _verify_cpp_expand(
    expand_binary: Path, candidate_gguf: Path, source_gguf: Path | None
) -> Record:
    if not expand_binary.is_file() or not os.access(expand_binary, os.X_OK):
        raise ValueError(f"WSP expand binary missing or not executable: {expand_binary}")
    with tempfile.TemporaryDirectory(prefix="bitdraft-a8-expand-") as tmp_dir:
        tmp = Path(tmp_dir)
        exp_cand = tmp / "candidate-expanded.gguf"
        stdout = _run_expand(expand_binary, candidate_gguf, exp_cand)
        snap_cand = _inspect_gguf(exp_cand, expected_gu_bits=8)
        if snap_cand.w1ax.package_kind != "w1m":
            raise ValueError("expanded WSP GGUF still carries dflash.wsp.version")
        if source_gguf is None:
            exp_sha, exp_pay = _stream_hash_single(
                exp_cand, snap_cand.data_offset, snap_cand.file_size
            )
            return {
                "expand_stdout": stdout,
                "expanded_bytes": snap_cand.file_size,
                "expanded_sha256": exp_sha,
                "expanded_payload_sha256": exp_pay,
                "expanded_payload_byte_identical": None,
                "expanded_differing_bytes": None,
            }
        exp_src = tmp / "source-expanded.gguf"
        _run_expand(expand_binary, source_gguf, exp_src)
        snap_src = _inspect_gguf(exp_src, expected_gu_bits=4)
        _, exp_cand_sha, exp_pay, exp_offsets = _verify_paired_snapshots(
            exp_src, snap_src, exp_cand, snap_cand
        )
        return {
            "expand_stdout": stdout,
            "expanded_bytes": snap_cand.file_size,
            "expanded_sha256": exp_cand_sha,
            "expanded_payload_sha256": exp_pay,
            "expanded_payload_byte_identical": True,
            "expanded_differing_bytes": len(exp_offsets),
        }


def verify_a8_gguf(
    candidate_gguf: Path,
    *,
    source_gguf: Path | None = None,
    expand_binary: Path | None = None,
) -> Record:
    cand = _inspect_gguf(candidate_gguf, expected_gu_bits=8)
    if expand_binary is not None and cand.w1ax.package_kind != "wsp":
        raise ValueError("--expand-binary requires a WSP v1 GGUF")

    source_ref: Record | None = None
    differing_offsets: list[int] | None = None
    differing_bytes: int | None = None
    payload_identical: bool | None = None
    if source_gguf is not None:
        if not source_gguf.exists():
            raise ValueError(f"missing GGUF file: {source_gguf}")
        if source_gguf.resolve() == candidate_gguf.resolve() or os.path.samefile(
            source_gguf, candidate_gguf
        ):
            raise ValueError("source_gguf and candidate_gguf must be distinct files")
        src = _inspect_gguf(source_gguf, expected_gu_bits=4)
        src_sha, cand_sha, pay_sha, diffs = _verify_paired_snapshots(
            source_gguf, src, candidate_gguf, cand
        )
        source_ref = {"path": str(source_gguf.resolve()), "sha256": src_sha, "bytes": src.file_size}
        differing_offsets, differing_bytes, payload_identical = diffs, len(diffs), True
    else:
        cand_sha, pay_sha = _stream_hash_single(candidate_gguf, cand.data_offset, cand.file_size)

    cpp_expand = (
        _verify_cpp_expand(expand_binary, candidate_gguf, source_gguf)
        if expand_binary is not None
        else None
    )
    return {
        "schema": SCHEMA,
        "verified": True,
        "mode": "paired" if source_gguf is not None else "standalone",
        "package_kind": cand.w1ax.package_kind,
        "vocab_mode": cand.vocab.vocab_mode,
        "layers": cand.w1ax.layers,
        "source": source_ref,
        "output": {
            "path": str(candidate_gguf.resolve()),
            "sha256": cand_sha,
            "bytes": cand.file_size,
        },
        "tensor_count": cand.tensor_count,
        "kv_count": cand.kv_count,
        "data_offset": cand.data_offset,
        "payload_bytes": cand.file_size - cand.data_offset,
        "payload_sha256": pay_sha,
        "payload_byte_identical": payload_identical,
        "w1ax_config_hash": cand.w1ax.config_hash,
        "wsp_version": cand.w1ax.wsp_version,
        "shortlist_size": cand.vocab.shortlist_size,
        "rows_only": cand.vocab.rows_only,
        "derived_type": cand.vocab.derived_type,
        "target_table": cand.vocab.target_table,
        "target_keys": [key for key, _ in cand.w1ax.target_offsets],
        "differing_bytes": differing_bytes,
        "differing_offsets": differing_offsets,
        "gate_up_quantizer_match": True,
        "cpp_expand": cpp_expand,
    }


def _copy_and_patch(
    source_gguf: Path, tmp_path: Path, target_offsets: tuple[tuple[str, int], ...]
) -> None:
    with source_gguf.open("rb") as reader:
        before = os.fstat(reader.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"expected regular GGUF file: {source_gguf}")
        written = 0
        with tmp_path.open("r+b") as writer:
            while chunk := reader.read(CHUNK_BYTES):
                writer.write(chunk)
                written += len(chunk)
            after = os.fstat(reader.fileno())
            if (
                written != before.st_size
                or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns
            ):
                raise ValueError(f"source GGUF changed during copy: {source_gguf}")
            for key, value_offset in target_offsets:
                writer.seek(value_offset)
                raw_cur = writer.read(4)
                if len(raw_cur) != 4 or struct.unpack("<I", raw_cur)[0] != 4:
                    raise ValueError(f"pre-patch value mismatch for {key}")
                writer.seek(value_offset)
                writer.write(struct.pack("<I", 8))
            writer.flush()
            os.fsync(writer.fileno())


def export_a8_gguf(
    source_gguf: Path,
    output_gguf: Path,
    *,
    expand_binary: Path | None = None,
    overwrite: bool = False,
) -> Record:
    if output_gguf.is_symlink():
        raise ValueError(f"refusing to write through symlink: {output_gguf}")
    if output_gguf.is_dir():
        raise ValueError(f"output path is a directory: {output_gguf}")
    src = _inspect_gguf(source_gguf, expected_gu_bits=4)
    if expand_binary is not None and src.w1ax.package_kind != "wsp":
        raise ValueError("--expand-binary requires a WSP v1 GGUF")
    if expand_binary is not None and (
        not expand_binary.is_file() or not os.access(expand_binary, os.X_OK)
    ):
        raise ValueError(f"WSP expand binary missing or not executable: {expand_binary}")
    if source_gguf.resolve() == output_gguf.resolve() or (
        output_gguf.exists() and os.path.samefile(source_gguf, output_gguf)
    ):
        raise ValueError("output_gguf must be distinct from source_gguf (in-place edit refused)")
    if output_gguf.exists() and not overwrite:
        raise ValueError(
            f"refusing to overwrite existing output without overwrite=True: {output_gguf}"
        )

    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-a8-", dir=output_gguf.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        _copy_and_patch(source_gguf, tmp_path, src.w1ax.target_offsets)
        receipt = verify_a8_gguf(tmp_path, source_gguf=source_gguf, expand_binary=expand_binary)
        if overwrite:
            os.replace(tmp_path, output_gguf)
        else:
            try:
                os.link(tmp_path, output_gguf)
            except FileExistsError as exc:
                raise ValueError(f"output file already exists: {output_gguf}") from exc
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                    raise
                if output_gguf.exists():
                    raise ValueError(f"output file already exists: {output_gguf}") from exc
                os.replace(tmp_path, output_gguf)
            else:
                tmp_path.unlink()
        _fsync_dir(output_gguf.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    output_meta = dict(receipt["output"]) if isinstance(receipt["output"], dict) else {}
    output_meta["path"] = str(output_gguf.resolve())
    receipt["output"] = output_meta
    return receipt
