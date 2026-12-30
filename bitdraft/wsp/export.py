from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, Protocol, TypeAlias, cast

import gguf
import numpy as np
import torch
from gguf.constants import GGMLQuantizationType, GGUFValueType
from torch import Tensor

from bitdraft.io import (
    Record,
    atomic_write_bytes,
    integer,
    record,
    sequence,
    sha256_bytes,
    sha256_file,
    string,
)
from bitdraft.model.a8 import (
    ROWS_TENSOR,
    SHORTLIST_FROZEN_KEY,
    SHORTLIST_KEY,
    SHORTLIST_MIXTURE_KEY,
    SHORTLIST_SIZE_KEY,
    SHORTLIST_TARGET_TABLE_KEY,
    WSP_VERSION_KEY,
    validate_vocab_shortlist_contract,
    validate_w1ax_v2_contract,
)
from bitdraft.model.gguf_io import FastGGUFReader, FastGGUFWriter, fields_equal, open_gguf
from bitdraft.model.shortlist import pack_shortlist_i32
from bitdraft.wsp.formats import decode_matrix, load_package

U8Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.uint8]]"
F32Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.float32]]"
NativeArray: TypeAlias = (
    "np.ndarray[tuple[int, ...], np.dtype[np.uint8 | np.int8 | np.int32 | np.float16 | np.float32]]"
)
# Quantized GGML types accepted by native dflash.cpp for shortlist rows (stored or derived):
# ggml_is_quantized(t) && !ggml_quantize_requires_imatrix(t).
SHORTLIST_QUANT_TYPES: dict[int, str] = {
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    18: "IQ3_XXS",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
}

_LUT_X: U8Array = cast(U8Array, np.arange(256, dtype=np.uint8))
_LUT2_P0: U8Array = cast(
    U8Array,
    (
        ((_LUT_X >> 0) & 1)
        | (((_LUT_X >> 2) & 1) << 1)
        | (((_LUT_X >> 4) & 1) << 2)
        | (((_LUT_X >> 6) & 1) << 3)
    ).astype(np.uint8),
)
_LUT2_P1: U8Array = cast(
    U8Array,
    (
        ((_LUT_X >> 1) & 1)
        | (((_LUT_X >> 3) & 1) << 1)
        | (((_LUT_X >> 5) & 1) << 2)
        | (((_LUT_X >> 7) & 1) << 3)
    ).astype(np.uint8),
)
_LUT4: tuple[U8Array, ...] = tuple(
    cast(U8Array, (((_LUT_X >> b) & 1) | (((_LUT_X >> (b + 4)) & 1) << 1)).astype(np.uint8))
    for b in range(4)
)


class _Writer(Protocol):
    fout: list[BinaryIO] | None
    state: object

    def write_header_to_file(self) -> None: ...
    def write_kv_data_to_file(self) -> None: ...
    def write_ti_data_to_file(self) -> None: ...
    def write_padding(self, _output: BinaryIO, _size: int, /) -> None: ...


class _Types(Protocol):
    @property
    def F32(self) -> object: ...
    @property
    def I8(self) -> object: ...


class _WriterStates(Protocol):
    @property
    def EMPTY(self) -> object: ...


class _GgufAPI(Protocol):
    @property
    def GGMLQuantizationType(self) -> _Types: ...
    @property
    def WriterState(self) -> _WriterStates: ...
    def dequantize(self, _data: object, _kind: object, /) -> F32Array: ...


def _write_gguf_buffers(writer: _Writer, output: BinaryIO, payloads: Sequence[U8Array]) -> None:
    api = cast(_GgufAPI, gguf)
    writer.fout = [output]
    if not writer.fout:
        raise ValueError("GGUF writer output stream unavailable")
    writer.state = api.WriterState.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_padding(output, output.tell())
    chunk = 1024 * 1024
    for view in payloads:
        raw = view.data.cast("B")
        for offset in range(0, raw.nbytes, chunk):
            output.write(raw[offset : offset + chunk])
        writer.write_padding(output, raw.nbytes)


def _half_bytes(parts: Sequence[Tensor]) -> Tensor:
    data = torch.stack(list(parts), dim=-1).contiguous()
    if data.dtype != torch.float16 or not bool(torch.isfinite(data).all()):
        raise ValueError("expected finite FP16 metadata fields")
    return data.view(torch.uint8)


def _transpose_bit_planes(packed_u8: U8Array, rows: int, groups: int, bits: int) -> U8Array:
    if bits == 2:
        p = packed_u8.reshape(rows, groups, 16, 2)
        p0 = _LUT2_P0[p[:, :, :, 0]] | (_LUT2_P0[p[:, :, :, 1]] << 4)
        p1 = _LUT2_P1[p[:, :, :, 0]] | (_LUT2_P1[p[:, :, :, 1]] << 4)
        return cast(U8Array, np.concatenate((p0, p1), axis=-1))
    if bits == 4:
        p = packed_u8.reshape(rows, groups, 16, 4)
        planes4 = [
            _LUT4[b][p[:, :, :, 0]]
            | (_LUT4[b][p[:, :, :, 1]] << 2)
            | (_LUT4[b][p[:, :, :, 2]] << 4)
            | (_LUT4[b][p[:, :, :, 3]] << 6)
            for b in range(4)
        ]
        return cast(U8Array, np.concatenate(planes4, axis=-1))
    if bits == 3:
        p = packed_u8.reshape(rows, groups, 16, 3)
        b0, b1, b2 = p[:, :, :, 0], p[:, :, :, 1], p[:, :, :, 2]
        w = (
            b0.astype(np.uint32)
            | (b1.astype(np.uint32) << np.uint32(8))
            | (b2.astype(np.uint32) << np.uint32(16))
        )
        planes3: list[U8Array] = []
        for bit in range(3):
            acc = np.zeros((rows, groups, 16), dtype=np.uint8)
            for s in range(8):
                acc |= (((w >> np.uint32(3 * s + bit)) & np.uint32(1)).astype(np.uint8)) << s
            planes3.append(cast(U8Array, acc))
        return cast(U8Array, np.concatenate(planes3, axis=-1))
    raise ValueError(f"unsupported WSP bit width: {bits}")


def _pack_quant(tensors: Mapping[str, Tensor], prefix: str, bits: int, out_bits: int) -> Tensor:
    scale = tensors[prefix + "scale"].detach().cpu().to(torch.float16)
    zero = tensors[prefix + "zero"].detach().cpu().to(torch.float16)
    packed_t = tensors[prefix + "packed"].detach().cpu().to(torch.uint8).contiguous()
    rows, groups = int(scale.shape[0]), int(scale.shape[1])
    planes = torch.from_numpy(
        _transpose_bit_planes(cast(U8Array, packed_t.numpy()), rows, groups, bits)
    )
    if bits < out_bits:
        pad = torch.zeros((rows, groups, 16 * (out_bits - bits)), dtype=torch.uint8)
        planes = torch.cat((planes, pad), dim=-1)
    return torch.cat((_half_bytes((scale, zero)), planes), dim=-1).reshape(rows, -1)


def _residual(tensors: Mapping[str, Tensor], prefix: str, rows: int, cols: Sequence[int]) -> Tensor:
    col_list: list[int] = [int(c) for c in cols]
    shape = (rows, len(col_list))
    expected_rows = torch.arange(rows, dtype=torch.int32)[:, None].expand(shape)
    expected_cols = torch.tensor(col_list, dtype=torch.int16)[None, :].expand(shape)
    if not torch.equal(
        tensors[prefix + "sparse_rows"].reshape(shape), expected_rows
    ) or not torch.equal(tensors[prefix + "sparse_cols"].reshape(shape), expected_cols):
        raise ValueError(f"unexpected sparse residual layout for {prefix}")
    vals = tensors[prefix + "sparse_vals"].reshape(shape)
    if vals.dtype != torch.float16 or not bool(torch.isfinite(vals).all()):
        raise ValueError(f"invalid sparse residual values for {prefix}")
    return vals


def _pack_attention(tensors: Mapping[str, Tensor], name: str, spec: Record) -> U8Array:
    pieces: list[Tensor] = []
    prefix = name + "__"
    has_parts = "parts" in spec
    parts = [record(p) for p in sequence(spec["parts"])] if has_parts else [spec]
    out_bits = max(integer(p["bits"]) for p in parts) if has_parts else integer(spec["bits"])
    for idx, part in enumerate(parts):
        key = prefix + f"h{idx}_" if has_parts else prefix
        out = _pack_quant(tensors, key, integer(part["bits"]), out_bits)
        if "attn_output" not in name:
            cols = (0, 850) if "attn_q" in name else (0, 177, 850)
            part_rows = integer(sequence(part["shape"])[0])
            correction = _residual(tensors, key, part_rows, cols)
            extra = (
                torch.nn.functional.pad(correction, (0, 4 - len(cols)))
                .contiguous()
                .view(torch.uint8)
            )
            out = torch.cat((out, extra), dim=1)
        pieces.append(out)
    return cast(U8Array, torch.cat(pieces, dim=0).contiguous().numpy())


def _pack_fusion(tensors: Mapping[str, Tensor], raw_fc: U8Array) -> U8Array:
    if raw_fc.ndim != 2:
        raise ValueError(f"expected 2D Q4_K fc.weight bytes, got shape {tuple(raw_fc.shape)}")
    rows = int(raw_fc.shape[0])
    expected_in_cols = (rows * 8 // 256) * 144
    if rows < 256 or rows % 256 != 0 or int(raw_fc.shape[1]) != expected_in_cols:
        raise ValueError(
            f"expected uncompressed Q4_K fc.weight bytes of shape ({rows}, {expected_in_cols}), "
            f"got {tuple(raw_fc.shape)}"
        )
    groups = rows // 128
    tail_bytes = (rows // 256) * 144
    expected_out_cols = 4 * groups * 20 + groups * 40 + 2 * groups * 52 + tail_bytes + 16
    chunks: list[Tensor] = []
    corrections: list[Tensor] = []
    for idx in range(7):
        key = f"fc.weight__c{idx}_"
        corrections.append(_residual(tensors, key, rows, (0,) if idx < 6 else (0, 1)))
        if idx < 4:
            fields = (
                _half_bytes((tensors[key + "scale"], tensors[key + "mid"])),
                tensors[key + "packed"].detach().cpu().to(torch.uint8).reshape(rows, groups, 16),
            )
            chunks.append(torch.cat(fields, dim=-1).reshape(rows, -1))
        elif idx == 4:
            mid = tensors[key + "mid"]
            fields2 = (
                _half_bytes(
                    (tensors[key + "scale1"], tensors[key + "scale2"], mid, torch.zeros_like(mid))
                ),
                tensors[key + "packed1"].detach().cpu().to(torch.uint8).reshape(rows, groups, 16),
                tensors[key + "packed2"].detach().cpu().to(torch.uint8).reshape(rows, groups, 16),
            )
            chunks.append(torch.cat(fields2, dim=-1).reshape(rows, -1))
        else:
            chunks.append(_pack_quant(tensors, key, 3, 3))
    raw_tail = torch.from_numpy(
        cast(U8Array, np.array(raw_fc[:, -tail_bytes:], dtype=np.uint8, copy=True))
    )
    tail_corr = torch.cat(corrections, dim=1).contiguous().view(torch.uint8)
    result = torch.cat((*chunks, raw_tail, tail_corr), dim=1).contiguous()
    if tuple(result.shape) != (rows, expected_out_cols):
        raise ValueError(f"unexpected packed fc.weight shape: {tuple(result.shape)}")
    return cast(U8Array, result.numpy())


def _validate_wsp_gguf_contract(reader: FastGGUFReader) -> tuple[str, int]:
    w1ax = validate_w1ax_v2_contract(
        reader,
        require_all_wsp_projections=True,
        require_config_hash=True,
        require_tied=True,
    )
    vocab = validate_vocab_shortlist_contract(
        reader,
        n_embd=w1ax.n_embd,
        require_mask_token=True,
        require_output_in_full=True,
        require_q4k_head=False,
    )
    return vocab.vocab_mode, w1ax.layers


def _gguf_vocab_size(reader: FastGGUFReader) -> int | None:
    sizes: set[int] = set()
    if "dflash.vocab_size" in reader.fields:
        size = integer(reader.fields["dflash.vocab_size"].contents())
        if size < 1:
            raise ValueError("invalid dflash.vocab_size")
        sizes.add(size)
    if "tokenizer.ggml.tokens" in reader.fields:
        tok_field = reader.fields["tokenizer.ggml.tokens"]
        if list(tok_field.types) != [GGUFValueType.ARRAY, GGUFValueType.STRING]:
            raise ValueError("tokenizer.ggml.tokens must be a STRING array")
        tokens = sequence(tok_field.contents())
        if not tokens or not all(isinstance(v, str) for v in tokens):
            raise ValueError("invalid tokenizer.ggml.tokens field")
        sizes.add(len(tokens))
    tensors = {t.name: t for t in reader.tensors}
    has_d2t = "d2t" in tensors
    d2t_len: int | None = None
    if has_d2t:
        d2t_tensor = tensors["d2t"]
        if d2t_tensor.tensor_type.name != "I64":
            raise ValueError(f"d2t tensor must be I64, got {d2t_tensor.tensor_type.name}")
        d2t_shape = tuple(int(d) for d in d2t_tensor.shape.tolist())
        if len(d2t_shape) != 1 or d2t_shape[0] < 1:
            raise ValueError("d2t tensor must be a non-empty 1D mapping")
        d2t_len = d2t_shape[0]
    for tname in ("output.weight", "token_embd.weight"):
        if tname in tensors:
            tshape = tuple(int(d) for d in tensors[tname].shape.tolist())
            if len(tshape) != 2 or tshape[0] < 1 or tshape[1] < 1:
                raise ValueError(f"invalid vocabulary table shape: {tname}")
            if tname == "output.weight" and has_d2t:
                assert d2t_len is not None
                if tshape[1] != d2t_len:
                    raise ValueError(
                        f"output.weight rows ({tshape[1]}) disagree with d2t length ({d2t_len})"
                    )
            else:
                sizes.add(tshape[1])
    if len(sizes) > 1:
        raise ValueError("inconsistent vocabulary size metadata or table shapes")
    if sizes:
        return next(iter(sizes))
    return None


def _validate_shortlist_ids(ids: list[int], vocab_size: int, label: str) -> None:
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"invalid {label} shortlist IDs")
    if any(tok < 0 or tok >= (1 << 31) for tok in ids):
        raise ValueError(f"invalid {label} shortlist IDs")
    if any(tok >= vocab_size for tok in ids):
        raise ValueError(f"out-of-vocabulary {label} shortlist IDs (vocab_size={vocab_size})")


def _make_writer(
    reader: FastGGUFReader, shortlist_ids: list[int] | None, compact: bool
) -> FastGGUFWriter:
    writer = FastGGUFWriter(None, "dflash")
    skip = {"general.architecture", WSP_VERSION_KEY}
    if shortlist_ids is not None:
        skip.update({SHORTLIST_KEY, SHORTLIST_SIZE_KEY, SHORTLIST_FROZEN_KEY})
    writer.copy_fields(reader, skip=skip)
    if shortlist_ids is not None:
        writer.add_key_value(
            SHORTLIST_KEY,
            shortlist_ids,
            GGUFValueType.ARRAY,
            GGUFValueType.INT32,
        )
        writer.add_uint32(SHORTLIST_SIZE_KEY, len(shortlist_ids))
    if compact:
        writer.add_uint32(WSP_VERSION_KEY, 1)
    return writer


def _extract_shortlist_trim(
    reader: FastGGUFReader, tensors: Mapping[str, Tensor]
) -> tuple[list[int] | None, list[int] | None]:
    if "shortlist_trim_indices" not in tensors:
        return None, None
    if SHORTLIST_KEY not in reader.fields:
        raise ValueError("WSP package trims shortlist, but base GGUF has no dflash.vocab_shortlist")
    sl_field = reader.fields[SHORTLIST_KEY]
    if sl_field.types != [GGUFValueType.ARRAY, GGUFValueType.INT32]:
        raise ValueError("base dflash.vocab_shortlist must be an INT32 array")
    idx_t = tensors["shortlist_trim_indices"].detach().cpu().long()
    all_ids = [integer(v) for v in sequence(sl_field.contents())]
    if (
        idx_t.ndim != 1
        or idx_t.numel() == 0
        or (idx_t.numel() > 1 and not bool((idx_t[1:] > idx_t[:-1]).all().item()))
        or int(idx_t[0].item()) < 0
        or int(idx_t[-1].item()) >= len(all_ids)
    ):
        raise ValueError("shortlist_trim_indices must be strictly increasing within shortlist")
    idx_list = [int(idx_t[i].item()) for i in range(idx_t.numel())]
    return idx_list, [all_ids[i] for i in idx_list]


def _write_variant(
    base: FastGGUFReader,
    manifest: Record,
    tensors: Mapping[str, Tensor],
    indices: list[int] | None,
    shortlist_ids: list[int] | None,
    output_path: Path,
    compact: bool,
) -> tuple[int, str, int]:
    api = cast(_GgufAPI, gguf)
    matrices = record(manifest.get("matrices", {}))
    norms = record(manifest.get("norms", {}))
    writer = _make_writer(base, shortlist_ids, compact)
    buffers: list[U8Array] = []
    packed_count = 0
    for tensor in base.tensors:
        name = tensor.name
        data = cast(NativeArray, tensor.data)
        raw_dtype: object = tensor.tensor_type
        if name in matrices:
            spec = record(matrices[name])
            if compact:
                if name == "fc.weight":
                    if tensor.tensor_type != GGMLQuantizationType.Q4_K:
                        raise ValueError("fc.weight must be Q4_K in base GGUF for WSP export")
                    data = _pack_fusion(tensors, cast(U8Array, data))
                else:
                    data = _pack_attention(tensors, name, spec)
                raw_dtype = api.GGMLQuantizationType.I8
                packed_count += 1
            else:
                shape_vals = tuple(integer(v) for v in sequence(spec["shape"]))
                source = torch.from_numpy(
                    cast(F32Array, api.dequantize(data, raw_dtype).reshape(shape_vals))
                ).to(torch.float32)
                decoded, _ = decode_matrix(
                    spec, tensors, name + "__", source, 0, torch.device("cpu")
                )
                data = cast(F32Array, decoded.contiguous().numpy())
                raw_dtype = api.GGMLQuantizationType.F32
        elif name in norms:
            data = cast(F32Array, tensors[string(norms[name])].detach().cpu().float().numpy())
            raw_dtype = api.GGMLQuantizationType.F32
        elif name == ROWS_TENSOR and indices is not None:
            data = cast(U8Array, np.ascontiguousarray(cast(U8Array, data)[indices]))
        else:
            data = cast(NativeArray, np.ascontiguousarray(data))
        writer.add_tensor(name, data, raw_dtype=raw_dtype)
        buffers.append(cast(U8Array, data.view(np.uint8).reshape(-1)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=output_path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as sink:
            _write_gguf_buffers(writer, sink, buffers)
            sink.flush()
            os.fsync(sink.fileno())
        os.replace(tmp, output_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return output_path.stat().st_size, sha256_file(output_path), packed_count


def export_wsp_gguf(
    base_gguf: Path,
    package_dir: Path,
    output_gguf: Path,
    expand_f32: Path | None = None,
    shortlist_i32: Path | None = None,
) -> Record:
    manifest, tensors = load_package(package_dir)
    with open_gguf(base_gguf) as base:
        if WSP_VERSION_KEY in base.fields:
            raise ValueError("base GGUF is already a WSP export")
        vocab_mode, layers = _validate_wsp_gguf_contract(base)
        expected_wsp = {"fc.weight"} | {
            f"blk.{i}.attn_{p}.weight" for i in range(layers) for p in ("q", "k", "v", "output")
        }
        pkg_matrices = set(record(manifest.get("matrices", {})))
        if pkg_matrices != expected_wsp:
            missing = sorted(expected_wsp - pkg_matrices)
            extra = sorted(pkg_matrices - expected_wsp)
            raise ValueError(
                f"incomplete or invalid WSP v1 package matrix set (missing={missing[:2]}, extra={extra[:2]})"
            )
        indices, shortlist_ids = _extract_shortlist_trim(base, tensors)
        shortlist_sha: str | None = None
        if shortlist_ids is not None and shortlist_i32 is not None:
            atomic_write_bytes(
                shortlist_i32, struct.pack(f"<{len(shortlist_ids)}i", *shortlist_ids)
            )
            shortlist_sha = sha256_file(shortlist_i32)
        compact_bytes, compact_sha, packed_count = _write_variant(
            base, manifest, tensors, indices, shortlist_ids, output_gguf, compact=True
        )
        receipt: Record = {
            "schema": "bitdraft-wsp-export-v1",
            "base_sha256": sha256_file(base_gguf),
            "output_gguf": str(output_gguf),
            "compact_bytes": compact_bytes,
            "compact_sha256": compact_sha,
            "packed_matrices": packed_count,
            "vocab_mode": vocab_mode,
            "shortlist_size": len(shortlist_ids) if shortlist_ids is not None else None,
            "shortlist_sha256": shortlist_sha,
        }
        if SHORTLIST_TARGET_TABLE_KEY in base.fields:
            receipt["target_table"] = string(base.fields[SHORTLIST_TARGET_TABLE_KEY].contents())
        if expand_f32 is not None:
            f32_bytes, f32_sha, _ = _write_variant(
                base, manifest, tensors, indices, shortlist_ids, expand_f32, compact=False
            )
            receipt["expanded_f32_gguf"] = str(expand_f32)
            receipt["expanded_bytes"] = f32_bytes
            receipt["expanded_sha256"] = f32_sha
    return receipt


def verify_wsp_gguf(
    compact_gguf: Path,
    base_gguf: Path,
    package_dir: Path,
    expand_binary: Path | None = None,
    *,
    target_vocab_size: int | None = None,
) -> Record:
    if target_vocab_size is not None and (
        type(target_vocab_size) is not int or target_vocab_size < 1
    ):
        raise ValueError("target_vocab_size must be a positive integer")
    manifest, tensors = load_package(package_dir)
    api = cast(_GgufAPI, gguf)
    with open_gguf(compact_gguf) as compact_reader, open_gguf(base_gguf) as base_reader:
        original = {t.name: t for t in base_reader.tensors}
        compact = {t.name: t for t in compact_reader.tensors}
        if set(compact) != set(original):
            raise ValueError("compact GGUF tensor inventory differs from base GGUF")
        if WSP_VERSION_KEY in base_reader.fields:
            raise ValueError("base GGUF must not carry dflash.wsp.version")
        wsp_ver_field = compact_reader.fields.get(WSP_VERSION_KEY)
        if wsp_ver_field is None:
            raise ValueError("missing dflash.wsp.version in compact GGUF")
        if (
            list(wsp_ver_field.types) != [GGUFValueType.UINT32]
            or integer(wsp_ver_field.contents()) != 1
        ):
            raise ValueError("expected scalar UINT32 dflash.wsp.version == 1")
        if (
            "d2t" in original
            or "d2t" in compact
            or "dflash.d2t" in base_reader.fields
            or "dflash.d2t" in compact_reader.fields
        ):
            raise ValueError("WSP/W1_M GGUF cannot carry reduced-vocabulary d2t mappings")

        matrices = record(manifest.get("matrices", {}))
        norms = record(manifest.get("norms", {}))

        packed_shapes_pre = {
            name
            for name, item in compact.items()
            if item.tensor_type == api.GGMLQuantizationType.I8
        }
        for name, orig_item in original.items():
            if name in packed_shapes_pre or name == ROWS_TENSOR or name in norms:
                continue
            comp_item = compact[name]
            if comp_item.tensor_type != orig_item.tensor_type:
                raise ValueError(
                    f"preserved tensor type mismatch: {name} "
                    f"({comp_item.tensor_type.name} != {orig_item.tensor_type.name})"
                )
            if tuple(int(d) for d in comp_item.shape.tolist()) != tuple(
                int(d) for d in orig_item.shape.tolist()
            ):
                raise ValueError(f"preserved tensor shape mismatch: {name}")

        validate_w1ax_v2_contract(
            base_reader,
            require_all_wsp_projections=True,
            require_config_hash=True,
            require_tied=False,
        )
        validate_w1ax_v2_contract(
            compact_reader,
            require_all_wsp_projections=True,
            require_config_hash=True,
            require_tied=False,
        )

        base_vocab = _gguf_vocab_size(base_reader)
        compact_vocab = _gguf_vocab_size(compact_reader)
        if base_vocab is not None and compact_vocab is not None and base_vocab != compact_vocab:
            raise ValueError("base and compact GGUF vocabulary sizes differ")
        resolved_vocab = base_vocab if base_vocab is not None else compact_vocab
        if (
            target_vocab_size is not None
            and resolved_vocab is not None
            and resolved_vocab != target_vocab_size
        ):
            raise ValueError(
                f"GGUF vocabulary size ({resolved_vocab}) differs from "
                f"target_vocab_size ({target_vocab_size})"
            )

        for key in set(base_reader.fields) | set(compact_reader.fields):
            if (
                key.startswith("GGUF.")
                or key == SHORTLIST_KEY
                or key.startswith(SHORTLIST_KEY + ".")
                or key == WSP_VERSION_KEY
            ):
                continue
            if key not in base_reader.fields:
                raise ValueError(f"unexpected metadata key in compact GGUF: {key}")
            if key not in compact_reader.fields:
                raise ValueError(f"missing metadata key in compact GGUF: {key}")
            if not fields_equal(compact_reader.fields[key], base_reader.fields[key]):
                raise ValueError(f"metadata mismatch for {key}")

        has_shortlist_signal = (
            SHORTLIST_KEY in base_reader.fields
            or SHORTLIST_KEY in compact_reader.fields
            or any(
                k.startswith(SHORTLIST_KEY + ".")
                for k in set(base_reader.fields) | set(compact_reader.fields)
            )
            or ROWS_TENSOR in original
            or ROWS_TENSOR in compact
            or "shortlist_trim_indices" in tensors
        )
        indices: list[int] | None = None
        trimmed_ids: list[int] | None = None
        if has_shortlist_signal:
            if (
                SHORTLIST_KEY not in base_reader.fields
                or SHORTLIST_KEY not in compact_reader.fields
                or SHORTLIST_SIZE_KEY not in compact_reader.fields
                or SHORTLIST_SIZE_KEY not in base_reader.fields
            ):
                raise ValueError("missing shortlist metadata in compact or base GGUF")
            for label, sl_field in (
                ("base", base_reader.fields[SHORTLIST_KEY]),
                ("compact", compact_reader.fields[SHORTLIST_KEY]),
            ):
                if list(sl_field.types) != [GGUFValueType.ARRAY, GGUFValueType.INT32]:
                    raise ValueError(f"{label} dflash.vocab_shortlist must be an INT32 array")
            if (
                "dflash.component.tied" not in base_reader.fields
                or "dflash.component.tied" not in compact_reader.fields
                or base_reader.fields["dflash.component.tied"].contents() is not True
                or compact_reader.fields["dflash.component.tied"].contents() is not True
            ):
                raise ValueError("shortlist GGUF requires dflash.component.tied == True")
            base_sl = [integer(v) for v in sequence(base_reader.fields[SHORTLIST_KEY].contents())]
            shortlist = [
                integer(v) for v in sequence(compact_reader.fields[SHORTLIST_KEY].contents())
            ]
            if target_vocab_size is not None:
                vocab_size = target_vocab_size
            elif resolved_vocab is not None:
                vocab_size = resolved_vocab
            else:
                raise ValueError("cannot resolve vocabulary size bound for shortlist verification")
            _validate_shortlist_ids(base_sl, vocab_size, "base")
            _validate_shortlist_ids(shortlist, vocab_size, "compact")
            index = {tok: i for i, tok in enumerate(base_sl)}
            if any(tok not in index for tok in shortlist):
                raise ValueError("compact shortlist contains token absent from base shortlist")
            compact_size_field = compact_reader.fields[SHORTLIST_SIZE_KEY]
            base_size_field = base_reader.fields[SHORTLIST_SIZE_KEY]
            if list(compact_size_field.types) != [GGUFValueType.UINT32]:
                raise ValueError("compact dflash.vocab_shortlist.size must be a UINT32")
            compact_size = integer(compact_size_field.contents())
            base_size = integer(base_size_field.contents())
            if base_size < 0 or (base_size != 0 and base_size < len(base_sl)):
                raise ValueError("invalid base shortlist size")
            indices, trimmed_ids = _extract_shortlist_trim(base_reader, tensors)
            if trimmed_ids is not None:
                if shortlist != trimmed_ids:
                    raise ValueError("compact shortlist IDs disagree with package trim indices")
                if compact_size != len(shortlist):
                    raise ValueError("invalid compact shortlist size")
            else:
                if shortlist != base_sl:
                    raise ValueError("untrimmed compact shortlist IDs differ from base shortlist")
                allow_zero = (
                    SHORTLIST_FROZEN_KEY not in compact_reader.fields
                    and SHORTLIST_MIXTURE_KEY in compact_reader.fields
                )
                if compact_size != base_size or (
                    compact_size != len(shortlist) and not (allow_zero and compact_size == 0)
                ):
                    raise ValueError("invalid compact shortlist size")

            expected_extra_sl = {
                k
                for k in base_reader.fields
                if k.startswith(SHORTLIST_KEY + ".") and k != SHORTLIST_SIZE_KEY
            }
            if trimmed_ids is not None:
                expected_extra_sl.discard(SHORTLIST_FROZEN_KEY)
            actual_extra_sl = {
                k
                for k in compact_reader.fields
                if k.startswith(SHORTLIST_KEY + ".") and k != SHORTLIST_SIZE_KEY
            }
            if actual_extra_sl != expected_extra_sl:
                raise ValueError("compact shortlist metadata key set differs from expected")
            for key in sorted(expected_extra_sl):
                if not fields_equal(compact_reader.fields[key], base_reader.fields[key]):
                    raise ValueError(f"shortlist metadata mismatch for {key}")
            if SHORTLIST_FROZEN_KEY in compact_reader.fields:
                expected_frozen_sha = sha256_bytes(pack_shortlist_i32(shortlist))
                if (
                    string(compact_reader.fields[SHORTLIST_FROZEN_KEY].contents())
                    != expected_frozen_sha
                ):
                    raise ValueError(
                        "compact dflash.vocab_shortlist.frozen_sha256 disagrees with ids"
                    )

            has_rows_only = (
                "dflash.vocab_shortlist.rows_only" in base_reader.fields
                or "dflash.vocab_shortlist.rows_only" in compact_reader.fields
            )
            rows_only_val = False
            if has_rows_only:
                for label, rdr in (("base", base_reader), ("compact", compact_reader)):
                    if "dflash.vocab_shortlist.rows_only" not in rdr.fields:
                        raise ValueError(
                            f"missing dflash.vocab_shortlist.rows_only in {label} GGUF"
                        )
                    ro_field = rdr.fields["dflash.vocab_shortlist.rows_only"]
                    if (
                        list(ro_field.types) != [GGUFValueType.BOOL]
                        or ro_field.contents() is not True
                    ):
                        raise ValueError(
                            f"{label} dflash.vocab_shortlist.rows_only must be boolean true when present"
                        )
                rows_only_val = True
            if (
                "dflash.vocab_shortlist.derived_type" in base_reader.fields
                or "dflash.vocab_shortlist.derived_type" in compact_reader.fields
            ):
                int_gguf_types = {
                    GGUFValueType.UINT8,
                    GGUFValueType.INT8,
                    GGUFValueType.UINT16,
                    GGUFValueType.INT16,
                    GGUFValueType.UINT32,
                    GGUFValueType.INT32,
                    GGUFValueType.UINT64,
                    GGUFValueType.INT64,
                }
                derived_vals: list[int] = []
                for label, rdr in (("base", base_reader), ("compact", compact_reader)):
                    if "dflash.vocab_shortlist.derived_type" not in rdr.fields:
                        raise ValueError(
                            f"missing dflash.vocab_shortlist.derived_type in {label} GGUF"
                        )
                    dt_field = rdr.fields["dflash.vocab_shortlist.derived_type"]
                    if len(dt_field.types) != 1 or dt_field.types[0] not in int_gguf_types:
                        raise ValueError(
                            f"{label} dflash.vocab_shortlist.derived_type must be an integer metadata value"
                        )
                    derived_val = integer(dt_field.contents())
                    if derived_val not in SHORTLIST_QUANT_TYPES:
                        raise ValueError(
                            f"invalid dflash.vocab_shortlist.derived_type: {derived_val}"
                        )
                    derived_vals.append(derived_val)
                if derived_vals[0] != derived_vals[1]:
                    raise ValueError("base and compact dflash.vocab_shortlist.derived_type differ")
                if not rows_only_val:
                    raise ValueError(
                        "derived shortlist requires dflash.vocab_shortlist.rows_only == True"
                    )
                if (
                    ROWS_TENSOR in original
                    or "output.weight" in original
                    or "token_embd.weight" in original
                ):
                    raise ValueError(
                        "derived shortlist GGUF must omit token_embd.shortlist and full vocabulary tables"
                    )
            elif rows_only_val:
                if (
                    ROWS_TENSOR not in original
                    or "output.weight" in original
                    or "token_embd.weight" in original
                ):
                    raise ValueError(
                        "rows-only shortlist GGUF requires token_embd.shortlist and must omit full vocabulary tables"
                    )
                orig_sl = original[ROWS_TENSOR]
                comp_sl = compact[ROWS_TENSOR]
                if orig_sl.tensor_type.name not in SHORTLIST_QUANT_TYPES.values():
                    raise ValueError(
                        f"unsupported token_embd.shortlist tensor type: {orig_sl.tensor_type.name}"
                    )
                orig_sl_shape = tuple(int(d) for d in orig_sl.shape.tolist())
                comp_sl_shape = tuple(int(d) for d in comp_sl.shape.tolist())
                if len(orig_sl_shape) != 2 or orig_sl_shape[1] != len(base_sl):
                    raise ValueError(
                        "base token_embd.shortlist shape disagrees with shortlist length"
                    )
                if comp_sl.tensor_type != orig_sl.tensor_type:
                    raise ValueError(
                        f"compact token_embd.shortlist tensor type mismatch: "
                        f"{comp_sl.tensor_type.name} != {orig_sl.tensor_type.name}"
                    )
                if comp_sl_shape != (orig_sl_shape[0], len(shortlist)):
                    raise ValueError("compact token_embd.shortlist shape mismatch")
                expected_rows = cast(U8Array, orig_sl.data)[[index[tok] for tok in shortlist]]
                if not np.array_equal(
                    np.ascontiguousarray(cast(U8Array, comp_sl.data)).view(np.uint8).reshape(-1),
                    np.ascontiguousarray(expected_rows).view(np.uint8).reshape(-1),
                ):
                    raise ValueError("compact token_embd.shortlist rows mismatch")
            else:
                if (
                    "output.weight" not in original
                    or "token_embd.weight" in original
                    or ROWS_TENSOR in original
                ):
                    raise ValueError(
                        "full-table tied shortlist GGUF requires output.weight and must omit "
                        "token_embd.weight and token_embd.shortlist"
                    )

        packed_shapes: Record = {
            name: [int(d) for d in cast(U8Array, item.data).shape]
            for name, item in compact.items()
            if item.tensor_type == api.GGMLQuantizationType.I8
        }
        if set(packed_shapes) != set(matrices):
            raise ValueError("packed I8 tensor set does not match package matrices")
        for name in sorted(packed_shapes):
            spec = record(matrices[name])
            if name == "fc.weight":
                if original[name].tensor_type != GGMLQuantizationType.Q4_K:
                    raise ValueError("base fc.weight must be Q4_K for WSP verification")
                expected_packed = _pack_fusion(tensors, cast(U8Array, original[name].data))
            else:
                expected_packed = _pack_attention(tensors, name, spec)
            actual_packed = np.ascontiguousarray(compact[name].data).view(np.uint8)
            if actual_packed.shape != expected_packed.shape or not np.array_equal(
                actual_packed, expected_packed
            ):
                raise ValueError(f"packed WSP matrix payload mismatch: {name}")

        preserved_count = 0
        for name, orig_item in original.items():
            if name in packed_shapes or name == ROWS_TENSOR:
                continue
            comp_item = compact[name]
            if name in norms:
                if comp_item.tensor_type != orig_item.tensor_type:
                    raise ValueError(
                        f"norm tensor type mismatch: {name} "
                        f"({comp_item.tensor_type.name} != {orig_item.tensor_type.name})"
                    )
                if tuple(int(d) for d in comp_item.shape.tolist()) != tuple(
                    int(d) for d in orig_item.shape.tolist()
                ):
                    raise ValueError(f"norm tensor shape mismatch: {name}")
                expected_norm = tensors[string(norms[name])].detach().cpu().numpy()
                compact_norm = np.asarray(comp_item.data)
                if expected_norm.dtype != compact_norm.dtype:
                    raise ValueError(
                        f"norm tensor dtype mismatch: {name} "
                        f"({expected_norm.dtype} != {compact_norm.dtype})"
                    )
                if expected_norm.shape != compact_norm.shape:
                    raise ValueError(
                        f"norm tensor shape mismatch: {name} "
                        f"({expected_norm.shape} != {compact_norm.shape})"
                    )
                if not np.array_equal(
                    np.ascontiguousarray(expected_norm).view(np.uint8),
                    np.ascontiguousarray(compact_norm).view(np.uint8),
                ):
                    raise ValueError(f"norm tensor mismatch: {name}")
                continue
            if comp_item.tensor_type != orig_item.tensor_type:
                raise ValueError(
                    f"preserved tensor type mismatch: {name} "
                    f"({comp_item.tensor_type.name} != {orig_item.tensor_type.name})"
                )
            if tuple(int(d) for d in comp_item.shape.tolist()) != tuple(
                int(d) for d in orig_item.shape.tolist()
            ):
                raise ValueError(f"preserved tensor shape mismatch: {name}")
            if not np.array_equal(
                np.ascontiguousarray(orig_item.data).view(np.uint8).reshape(-1),
                np.ascontiguousarray(comp_item.data).view(np.uint8).reshape(-1),
            ):
                raise ValueError(f"preserved tensor modified: {name}")
            preserved_count += 1

        base_vocab_mode, _ = _validate_wsp_gguf_contract(base_reader)
        compact_vocab_mode, _ = _validate_wsp_gguf_contract(compact_reader)
        if compact_vocab_mode != base_vocab_mode:
            raise ValueError(
                f"compact vocabulary mode ({compact_vocab_mode}) differs from base ({base_vocab_mode})"
            )

        result: Record = {
            "schema": "bitdraft-wsp-verify-v1",
            "base_sha256": sha256_file(base_gguf),
            "compact_gguf": str(compact_gguf),
            "compact_bytes": compact_gguf.stat().st_size,
            "compact_sha256": sha256_file(compact_gguf),
            "packed_matrices": len(packed_shapes),
            "packed_shapes": packed_shapes,
            "packed_bytes_verified": True,
            "preserved_tensors": preserved_count,
            "vocab_mode": compact_vocab_mode,
            "shortlist_matches": True,
        }
        if SHORTLIST_TARGET_TABLE_KEY in compact_reader.fields:
            result["target_table"] = string(
                compact_reader.fields[SHORTLIST_TARGET_TABLE_KEY].contents()
            )
        if expand_binary is not None:
            with tempfile.TemporaryDirectory(prefix="wsp-verify-") as tmp_dir:
                tmp = Path(tmp_dir)
                cpp_out, py_out = tmp / "cpp-expanded.gguf", tmp / "py-expanded.gguf"
                expanded_proc = subprocess.run(
                    [str(expand_binary), str(compact_gguf), str(cpp_out)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                wrong = subprocess.run(
                    [str(expand_binary), str(base_gguf), str(tmp / "control.gguf")],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if wrong.returncode != 1 or (tmp / "control.gguf").exists():
                    raise ValueError("expand binary failed to reject non-WSP control GGUF")
                overwrite = subprocess.run(
                    [str(expand_binary), str(compact_gguf), str(cpp_out)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if overwrite.returncode != 1:
                    raise ValueError("expand binary failed to reject existing output path")
                py_bytes, py_sha, _ = _write_variant(
                    base_reader, manifest, tensors, indices, trimmed_ids, py_out, compact=False
                )
                cpp_sha = sha256_file(cpp_out)
                if cpp_sha != py_sha or cpp_out.stat().st_size != py_bytes:
                    raise ValueError("C++ expand output differs from Python F32 reference")
                result["expanded_bytes"] = py_bytes
                result["expanded_sha256"] = cpp_sha
                result["expand_stdout"] = expanded_proc.stdout.strip()
                result["cpp_expansion_matches"] = True
                result["control_rejected"] = True
                result["overwrite_rejected"] = True
    return result
