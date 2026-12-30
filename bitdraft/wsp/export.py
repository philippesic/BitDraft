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
from torch import Tensor

from bitdraft.io import (
    Record,
    atomic_write_bytes,
    integer,
    record,
    sequence,
    sha256_file,
    string,
)
from bitdraft.wsp.formats import decode_matrix, load_package

U8Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.uint8]]"
F32Array: TypeAlias = "np.ndarray[tuple[int, ...], np.dtype[np.float32]]"
NativeArray: TypeAlias = (
    "np.ndarray[tuple[int, ...], np.dtype[np.uint8 | np.int8 | np.int32 | np.float32]]"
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


class _Kind(Protocol):
    @property
    def name(self) -> str: ...


class _TensorItem(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def shape(self) -> Sequence[int]: ...
    @property
    def data(self) -> object: ...
    @property
    def n_bytes(self) -> int: ...
    @property
    def tensor_type(self) -> _Kind: ...


class _Field(Protocol):
    @property
    def types(self) -> Sequence[object]: ...
    def contents(self) -> object: ...


class _Reader(Protocol):
    @property
    def tensors(self) -> list[_TensorItem]: ...
    @property
    def fields(self) -> dict[str, _Field]: ...


class _Writer(Protocol):
    fout: list[BinaryIO] | None
    state: object

    def add_key_value(
        self, _key: str, _value: object, _kind: object, _subtype: object | None = None, /
    ) -> None: ...
    def add_uint32(self, _key: str, _value: int, /) -> None: ...
    def add_array(self, _key: str, _value: Sequence[object], /) -> None: ...
    def add_tensor(
        self,
        _name: str,
        _tensor: NativeArray,
        _raw_shape: Sequence[int] | None = None,
        _raw_dtype: object = None,
        /,
    ) -> None: ...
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
    def GGUFReader(self, _path: str, /) -> _Reader: ...
    def GGUFWriter(self, _path: None, _architecture: str, /) -> _Writer: ...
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
        for offset in range(0, view.nbytes, chunk):
            output.write(view[offset : offset + chunk].tobytes())
        writer.write_padding(output, view.nbytes)


def _half_bytes(parts: Sequence[Tensor]) -> Tensor:
    data = torch.stack(list(parts), dim=-1).contiguous()
    if data.dtype != torch.float16 or not bool(torch.isfinite(data).all()):
        raise ValueError("expected finite FP16 metadata fields")
    return data.view(torch.uint8)


def _pack_quant(tensors: Mapping[str, Tensor], prefix: str, bits: int, output_bits: int) -> Tensor:
    scales = tensors[prefix + "scale"]
    rows, groups = scales.shape
    affine = _half_bytes((scales, tensors[prefix + "zero"]))
    packed = (
        tensors[prefix + "packed"].detach().cpu().to(torch.uint8).reshape(rows, groups, bits * 16)
    )
    shifts = torch.arange(8, dtype=torch.uint8)
    codes = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(rows, groups, 128, bits)
    planes = (
        (codes.transpose(2, 3).reshape(rows, groups, bits, 16, 8) << shifts)
        .sum(dim=-1, dtype=torch.uint8)
        .reshape(rows, groups, bits * 16)
    )
    if output_bits > bits:
        pad = torch.zeros((rows, groups, 16 * (output_bits - bits)), dtype=torch.uint8)
        planes = torch.cat((planes, pad), dim=-1)
    return torch.cat((affine, planes), dim=-1).reshape(rows, -1)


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
    chunks: list[Tensor] = []
    corrections: list[Tensor] = []
    for idx in range(7):
        key = f"fc.weight__c{idx}_"
        corrections.append(_residual(tensors, key, 2560, (0,) if idx < 6 else (0, 1)))
        if idx < 4:
            fields = (
                _half_bytes((tensors[key + "scale"], tensors[key + "mid"])),
                tensors[key + "packed"].detach().cpu().to(torch.uint8).reshape(2560, 20, 16),
            )
            chunks.append(torch.cat(fields, dim=-1).reshape(2560, -1))
        elif idx == 4:
            mid = tensors[key + "mid"]
            fields2 = (
                _half_bytes(
                    (tensors[key + "scale1"], tensors[key + "scale2"], mid, torch.zeros_like(mid))
                ),
                tensors[key + "packed1"].detach().cpu().to(torch.uint8).reshape(2560, 20, 16),
                tensors[key + "packed2"].detach().cpu().to(torch.uint8).reshape(2560, 20, 16),
            )
            chunks.append(torch.cat(fields2, dim=-1).reshape(2560, -1))
        else:
            chunks.append(_pack_quant(tensors, key, 3, 3))
    raw_tail = torch.from_numpy(
        cast(U8Array, np.array(raw_fc[:, -1440:], dtype=np.uint8, copy=True))
    )
    tail_corr = torch.cat(corrections, dim=1).contiguous().view(torch.uint8)
    result = torch.cat((*chunks, raw_tail, tail_corr), dim=1).contiguous()
    if tuple(result.shape) != (2560, 5936):
        raise ValueError(f"unexpected packed fc.weight shape: {tuple(result.shape)}")
    return cast(U8Array, result.numpy())


def _make_writer(reader: _Reader, shortlist_ids: list[int] | None, compact: bool) -> _Writer:
    api = cast(_GgufAPI, gguf)
    writer = api.GGUFWriter(None, "dflash")
    skip = {"general.architecture", "dflash.wsp.version"}
    if shortlist_ids is not None:
        skip.update({"dflash.vocab_shortlist", "dflash.vocab_shortlist.size"})
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key in skip:
            continue
        if not field.types:
            raise ValueError(f"metadata field missing type: {key}")
        writer.add_key_value(
            key,
            field.contents(),
            field.types[0],
            field.types[-1] if len(field.types) > 1 else None,
        )
    if shortlist_ids is not None:
        writer.add_array("dflash.vocab_shortlist", shortlist_ids)
        writer.add_uint32("dflash.vocab_shortlist.size", len(shortlist_ids))
    if compact:
        writer.add_uint32("dflash.wsp.version", 1)
    return writer


def _extract_shortlist_trim(
    reader: _Reader, tensors: Mapping[str, Tensor]
) -> tuple[list[int] | None, list[int] | None]:
    if "shortlist_trim_indices" not in tensors:
        return None, None
    idx_t = tensors["shortlist_trim_indices"].detach().cpu().long()
    all_ids = [integer(v) for v in sequence(reader.fields["dflash.vocab_shortlist"].contents())]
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
    base: _Reader,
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
                data = (
                    _pack_fusion(tensors, cast(U8Array, data))
                    if name == "fc.weight"
                    else _pack_attention(tensors, name, spec)
                )
                raw_dtype = api.GGMLQuantizationType.I8
                packed_count += 1
            else:
                shape_vals = tuple(integer(v) for v in sequence(spec["shape"]))
                source = torch.from_numpy(
                    cast(F32Array, api.dequantize(data, raw_dtype).reshape(shape_vals))
                ).to(torch.float32)
                decoded, _ = decode_matrix(
                    spec, tensors, name + "__", source, tensor.n_bytes, torch.device("cpu")
                )
                data = cast(NativeArray, decoded.numpy())
                raw_dtype = api.GGMLQuantizationType.F32
        elif name in norms:
            norm_data = cast(F32Array, tensors[string(norms[name])].numpy())
            if norm_data.shape != data.shape or norm_data.dtype != np.float32:
                raise ValueError(f"norm shape or dtype mismatch for {name}")
            data = norm_data
        elif name == "token_embd.shortlist" and indices is not None:
            data = cast(NativeArray, cast(U8Array, data)[indices])
        writer.add_tensor(name, data, None, raw_dtype)
        buffers.append(cast(U8Array, data.view(np.uint8).reshape(-1)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-wsp-", dir=output_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            _write_gguf_buffers(writer, stream, buffers)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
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
    api = cast(_GgufAPI, gguf)
    base = api.GGUFReader(str(base_gguf))
    indices, shortlist_ids = _extract_shortlist_trim(base, tensors)
    shortlist_sha: str | None = None
    if shortlist_ids is not None and shortlist_i32 is not None:
        atomic_write_bytes(shortlist_i32, struct.pack(f"<{len(shortlist_ids)}i", *shortlist_ids))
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
        "shortlist_size": len(shortlist_ids) if shortlist_ids is not None else None,
        "shortlist_sha256": shortlist_sha,
    }
    if expand_f32 is not None:
        f32_bytes, f32_sha, _ = _write_variant(
            base, manifest, tensors, indices, shortlist_ids, expand_f32, compact=False
        )
        receipt["expanded_f32_gguf"] = str(expand_f32)
        receipt["expanded_bytes"] = f32_bytes
        receipt["expanded_sha256"] = f32_sha
    return receipt


def _gguf_vocab_size(reader: _Reader) -> int | None:
    sizes: set[int] = set()
    if "dflash.vocab_size" in reader.fields:
        size = integer(reader.fields["dflash.vocab_size"].contents())
        if size < 1:
            raise ValueError("invalid dflash.vocab_size")
        sizes.add(size)
    if "tokenizer.ggml.tokens" in reader.fields:
        tok_field = reader.fields["tokenizer.ggml.tokens"]
        if list(tok_field.types) != [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING]:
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
        d2t_shape = tuple(int(d) for d in d2t_tensor.shape)
        if len(d2t_shape) != 1 or d2t_shape[0] < 1:
            raise ValueError("d2t tensor must be a non-empty 1D mapping")
        d2t_len = d2t_shape[0]
    for tname in ("output.weight", "token_embd.weight"):
        if tname in tensors:
            tshape = tuple(int(d) for d in tensors[tname].shape)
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
    compact_reader = api.GGUFReader(str(compact_gguf))
    base_reader = api.GGUFReader(str(base_gguf))
    original = {t.name: t for t in base_reader.tensors}
    compact = {t.name: t for t in compact_reader.tensors}
    if set(compact) != set(original):
        raise ValueError("compact GGUF tensor inventory differs from base GGUF")
    if "dflash.wsp.version" in base_reader.fields:
        raise ValueError("base GGUF must not carry dflash.wsp.version")
    if "dflash.wsp.version" not in compact_reader.fields:
        raise ValueError("missing dflash.wsp.version in compact GGUF")
    wsp_ver_field = compact_reader.fields["dflash.wsp.version"]
    if (
        list(wsp_ver_field.types) != [gguf.GGUFValueType.UINT32]
        or integer(wsp_ver_field.contents()) != 1
    ):
        raise ValueError("expected scalar UINT32 dflash.wsp.version == 1")
    for label, rdr in (("base", base_reader), ("compact", compact_reader)):
        if "dflash.w1ax.version" not in rdr.fields:
            raise ValueError(f"missing dflash.w1ax.version in {label} GGUF")
        w1ax_ver_field = rdr.fields["dflash.w1ax.version"]
        if (
            list(w1ax_ver_field.types) != [gguf.GGUFValueType.UINT32]
            or integer(w1ax_ver_field.contents()) != 2
        ):
            raise ValueError(f"{label} WSP GGUF requires scalar UINT32 dflash.w1ax.version == 2")
        if "dflash.block_count" not in rdr.fields:
            raise ValueError(f"missing dflash.block_count in {label} GGUF")
        bc = integer(rdr.fields["dflash.block_count"].contents())
        if bc < 1:
            raise ValueError(f"invalid dflash.block_count in {label} GGUF")
        if "dflash.w1ax.tensors" not in rdr.fields:
            raise ValueError(f"missing dflash.w1ax.tensors in {label} GGUF")
        decl_field = rdr.fields["dflash.w1ax.tensors"]
        if list(decl_field.types) != [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING]:
            raise ValueError(f"{label} dflash.w1ax.tensors must be a STRING array")
        decl_names = [string(v) for v in sequence(decl_field.contents())]
        expected_decl = {
            f"blk.{layer}.ffn_{proj}.weight"
            for layer in range(bc)
            for proj in ("gate", "up", "down")
        }
        if len(decl_names) != len(expected_decl) or set(decl_names) != expected_decl:
            raise ValueError(f"{label} dflash.w1ax.tensors does not match 3*block_count FFN names")
        tmap = original if label == "base" else compact
        if any(
            name.endswith((".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"))
            for name in tmap
        ):
            raise ValueError(f"{label} WSP GGUF cannot carry unpacked FFN weight tensors")
        expected_packed: set[str] = set()
        for layer in range(bc):
            for proj in ("gate", "up", "down"):
                stem = f"blk.{layer}.ffn_{proj}"
                expected_packed.add(f"{stem}.w1a1_packed")
                expected_packed.add(f"{stem}.w1a1_scale")
                expected_packed.add(f"{stem}.w1ax_midpoint")
                if proj != "up":
                    expected_packed.add(f"{stem}.w1ax_gain")
        actual_packed = {
            name
            for name in tmap
            if name.endswith((".w1a1_packed", ".w1a1_scale", ".w1ax_midpoint", ".w1ax_gain"))
        }
        if actual_packed != expected_packed:
            raise ValueError(
                f"{label} packed W1AX tensor inventory does not match declared FFN set"
            )
        for layer in range(bc):
            for proj in ("gate", "up", "down"):
                stem = f"blk.{layer}.ffn_{proj}"
                if tmap[f"{stem}.w1a1_packed"].tensor_type.name != "I32":
                    raise ValueError(f"{label} {stem}.w1a1_packed must be I32")
                if tmap[f"{stem}.w1a1_scale"].tensor_type.name not in {"F32", "F16"}:
                    raise ValueError(f"{label} {stem}.w1a1_scale must be F32 or F16")
        attn_names = {
            f"blk.{layer}.attn_{proj}.weight"
            for layer in range(bc)
            for proj in ("q", "k", "v", "output")
        }
        proj_names = {"fc.weight"} | attn_names
        if not proj_names <= set(tmap):
            raise ValueError(f"{label} missing required attention/fusion projection tensors")
        if label == "compact":
            pkg_matrices = set(record(manifest.get("matrices", {})))
            if not attn_names <= pkg_matrices or not pkg_matrices <= proj_names:
                raise ValueError(
                    "WSP package matrices must cover all attention projections and optional fc.weight"
                )
        for pname in proj_names:
            is_i8 = tmap[pname].tensor_type.name == "I8"
            if label == "base" and is_i8:
                raise ValueError(f"base GGUF projection {pname} must not be packed I8")
            if label == "compact":
                expected_i8 = pname in record(manifest.get("matrices", {}))
                if is_i8 != expected_i8:
                    raise ValueError(
                        f"compact WSP GGUF projection {pname} I8 type ({is_i8}) "
                        f"disagrees with package ({expected_i8})"
                    )
    for key in set(base_reader.fields) | set(compact_reader.fields):
        if (
            key.startswith("GGUF.")
            or key == "dflash.vocab_shortlist"
            or key.startswith("dflash.vocab_shortlist.")
            or key == "dflash.wsp.version"
        ):
            continue
        if key not in base_reader.fields:
            raise ValueError(f"unexpected metadata key in compact GGUF: {key}")
        if key not in compact_reader.fields:
            raise ValueError(f"missing metadata key in compact GGUF: {key}")
        base_field = base_reader.fields[key]
        comp_field = compact_reader.fields[key]
        if list(comp_field.types) != list(base_field.types) or (
            comp_field.contents() != base_field.contents()
        ):
            raise ValueError(f"metadata mismatch for {key}")
    matrices = record(manifest.get("matrices", {}))
    norms = record(manifest.get("norms", {}))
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
    effective_full_vocab = target_vocab_size if target_vocab_size is not None else resolved_vocab
    if (
        "d2t" in original
        or "d2t" in compact
        or "dflash.d2t" in base_reader.fields
        or "dflash.d2t" in compact_reader.fields
    ):
        raise ValueError("WSP/W1_M GGUF cannot carry reduced-vocabulary d2t mappings")
    has_shortlist_signal = (
        "dflash.vocab_shortlist" in base_reader.fields
        or "dflash.vocab_shortlist" in compact_reader.fields
        or any(
            k.startswith("dflash.vocab_shortlist.")
            for k in set(base_reader.fields) | set(compact_reader.fields)
        )
        or "token_embd.shortlist" in original
        or "token_embd.shortlist" in compact
        or "shortlist_trim_indices" in tensors
    )
    if has_shortlist_signal:
        if (
            "d2t" in original
            or "d2t" in compact
            or "dflash.d2t" in base_reader.fields
            or "dflash.d2t" in compact_reader.fields
        ):
            raise ValueError("shortlist GGUF cannot carry reduced-vocabulary d2t mappings")
        if (
            "dflash.vocab_shortlist" not in base_reader.fields
            or "dflash.vocab_shortlist" not in compact_reader.fields
            or "dflash.vocab_shortlist.size" not in compact_reader.fields
            or "dflash.vocab_shortlist.size" not in base_reader.fields
        ):
            raise ValueError("missing shortlist metadata in compact or base GGUF")
        for label, sl_field in (
            ("base", base_reader.fields["dflash.vocab_shortlist"]),
            ("compact", compact_reader.fields["dflash.vocab_shortlist"]),
        ):
            if list(sl_field.types) != [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32]:
                raise ValueError(f"{label} dflash.vocab_shortlist must be an INT32 array")
        if (
            "dflash.component.tied" not in base_reader.fields
            or "dflash.component.tied" not in compact_reader.fields
            or base_reader.fields["dflash.component.tied"].contents() is not True
            or compact_reader.fields["dflash.component.tied"].contents() is not True
        ):
            raise ValueError("shortlist GGUF requires dflash.component.tied == True")
        for key in set(base_reader.fields) | set(compact_reader.fields):
            if (
                not key.startswith("dflash.vocab_shortlist.")
                or key == "dflash.vocab_shortlist.size"
            ):
                continue
            if key not in base_reader.fields or key not in compact_reader.fields:
                raise ValueError(f"shortlist metadata key mismatch: {key}")
            if list(compact_reader.fields[key].types) != list(base_reader.fields[key].types) or (
                compact_reader.fields[key].contents() != base_reader.fields[key].contents()
            ):
                raise ValueError(f"shortlist metadata mismatch for {key}")
        base_sl = [
            integer(v) for v in sequence(base_reader.fields["dflash.vocab_shortlist"].contents())
        ]
        shortlist = [
            integer(v) for v in sequence(compact_reader.fields["dflash.vocab_shortlist"].contents())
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
        compact_size = integer(compact_reader.fields["dflash.vocab_shortlist.size"].contents())
        base_size = integer(base_reader.fields["dflash.vocab_shortlist.size"].contents())
        if base_size < 0 or (base_size != 0 and base_size < len(base_sl)):
            raise ValueError("invalid base shortlist size")
        _, trimmed_ids = _extract_shortlist_trim(base_reader, tensors)
        if trimmed_ids is not None:
            if shortlist != trimmed_ids:
                raise ValueError("compact shortlist IDs disagree with package trim indices")
            if compact_size != len(shortlist):
                raise ValueError("invalid compact shortlist size")
        else:
            if shortlist != base_sl:
                raise ValueError("untrimmed compact shortlist IDs differ from base shortlist")
            if compact_size != base_size or (compact_size != 0 and compact_size < len(shortlist)):
                raise ValueError("invalid compact shortlist size")
        has_rows_only = (
            "dflash.vocab_shortlist.rows_only" in base_reader.fields
            or "dflash.vocab_shortlist.rows_only" in compact_reader.fields
        )
        rows_only_val = False
        if has_rows_only:
            for label, rdr in (("base", base_reader), ("compact", compact_reader)):
                if "dflash.vocab_shortlist.rows_only" not in rdr.fields:
                    raise ValueError(f"missing dflash.vocab_shortlist.rows_only in {label} GGUF")
                ro_field = rdr.fields["dflash.vocab_shortlist.rows_only"]
                if (
                    list(ro_field.types) != [gguf.GGUFValueType.BOOL]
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
                gguf.GGUFValueType.UINT8,
                gguf.GGUFValueType.INT8,
                gguf.GGUFValueType.UINT16,
                gguf.GGUFValueType.INT16,
                gguf.GGUFValueType.UINT32,
                gguf.GGUFValueType.INT32,
                gguf.GGUFValueType.UINT64,
                gguf.GGUFValueType.INT64,
            }
            derived_vals: list[int] = []
            for label, rdr in (("base", base_reader), ("compact", compact_reader)):
                if "dflash.vocab_shortlist.derived_type" not in rdr.fields:
                    raise ValueError(f"missing dflash.vocab_shortlist.derived_type in {label} GGUF")
                dt_field = rdr.fields["dflash.vocab_shortlist.derived_type"]
                if len(dt_field.types) != 1 or dt_field.types[0] not in int_gguf_types:
                    raise ValueError(
                        f"{label} dflash.vocab_shortlist.derived_type must be an integer metadata value"
                    )
                derived_val = integer(dt_field.contents())
                if derived_val not in SHORTLIST_QUANT_TYPES:
                    raise ValueError(f"invalid dflash.vocab_shortlist.derived_type: {derived_val}")
                derived_vals.append(derived_val)
            if derived_vals[0] != derived_vals[1]:
                raise ValueError("base and compact dflash.vocab_shortlist.derived_type differ")
            if not rows_only_val:
                raise ValueError(
                    "derived shortlist requires dflash.vocab_shortlist.rows_only == True"
                )
            if (
                "token_embd.shortlist" in original
                or "output.weight" in original
                or "token_embd.weight" in original
            ):
                raise ValueError(
                    "derived shortlist GGUF must omit token_embd.shortlist and full vocabulary tables"
                )
        elif rows_only_val:
            if (
                "token_embd.shortlist" not in original
                or "output.weight" in original
                or "token_embd.weight" in original
            ):
                raise ValueError(
                    "rows-only shortlist GGUF requires token_embd.shortlist and must omit full vocabulary tables"
                )
            orig_sl = original["token_embd.shortlist"]
            comp_sl = compact["token_embd.shortlist"]
            if orig_sl.tensor_type.name not in SHORTLIST_QUANT_TYPES.values():
                raise ValueError(
                    f"unsupported token_embd.shortlist tensor type: {orig_sl.tensor_type.name}"
                )
            orig_sl_shape = tuple(int(d) for d in orig_sl.shape)
            comp_sl_shape = tuple(int(d) for d in comp_sl.shape)
            if len(orig_sl_shape) != 2 or orig_sl_shape[1] != len(base_sl):
                raise ValueError("base token_embd.shortlist shape disagrees with shortlist length")
            for label, rdr in (("base", base_reader), ("compact", compact_reader)):
                if "dflash.embedding_length" in rdr.fields:
                    emb_len = integer(rdr.fields["dflash.embedding_length"].contents())
                    if emb_len < 1 or orig_sl_shape[0] != emb_len:
                        raise ValueError(
                            f"{label} token_embd.shortlist embedding width disagrees with dflash.embedding_length"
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
                or "token_embd.shortlist" in original
            ):
                raise ValueError(
                    "full-table tied shortlist GGUF requires output.weight and must omit "
                    "token_embd.weight and token_embd.shortlist"
                )
    else:
        for label, rdr in (("base", base_reader), ("compact", compact_reader)):
            if (
                "dflash.component.tied" in rdr.fields
                and rdr.fields["dflash.component.tied"].contents() is True
            ):
                if "output.weight" not in original or "token_embd.weight" in original:
                    raise ValueError(
                        f"{label} tied full-table GGUF requires output.weight and must omit "
                        "token_embd.weight"
                    )
                if (
                    "d2t" in original
                    and effective_full_vocab is not None
                    and int(original["d2t"].shape[0]) != effective_full_vocab
                ):
                    raise ValueError(
                        f"{label} tied head cannot use a reduced d2t vocabulary mapping"
                    )
    for label, rdr in (("base", base_reader), ("compact", compact_reader)):
        if "dflash.embedding_length" in rdr.fields:
            emb_len = integer(rdr.fields["dflash.embedding_length"].contents())
            if emb_len < 1:
                raise ValueError(f"invalid {label} dflash.embedding_length")
            for tname in ("output.weight", "token_embd.weight"):
                if tname in original:
                    tshape = tuple(int(d) for d in original[tname].shape)
                    if len(tshape) != 2 or tshape[0] != emb_len:
                        raise ValueError(
                            f"{label} {tname} width ({tshape[0] if tshape else 0}) disagrees "
                            f"with dflash.embedding_length ({emb_len})"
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
        expected_packed_arr = (
            _pack_fusion(tensors, cast(U8Array, original[name].data))
            if name == "fc.weight"
            else _pack_attention(tensors, name, spec)
        )
        compact_arr = np.asarray(compact[name].data)
        if compact_arr.shape != expected_packed_arr.shape:
            raise ValueError(
                f"packed WSP matrix shape mismatch for {name}: "
                f"{compact_arr.shape} != {expected_packed_arr.shape}"
            )
        if not np.array_equal(
            np.ascontiguousarray(compact_arr).view(np.uint8),
            np.ascontiguousarray(expected_packed_arr).view(np.uint8),
        ):
            raise ValueError(f"packed WSP matrix bytes mismatch for {name}")
    preserved_count = 0
    for name, orig_item in original.items():
        if name in packed_shapes or name == "token_embd.shortlist":
            continue
        comp_item = compact[name]
        if name in norms:
            if comp_item.tensor_type != orig_item.tensor_type:
                raise ValueError(
                    f"norm tensor type mismatch: {name} "
                    f"({comp_item.tensor_type.name} != {orig_item.tensor_type.name})"
                )
            if tuple(int(d) for d in comp_item.shape) != tuple(int(d) for d in orig_item.shape):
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
        if tuple(int(d) for d in comp_item.shape) != tuple(int(d) for d in orig_item.shape):
            raise ValueError(f"preserved tensor shape mismatch: {name}")
        if not np.array_equal(
            np.ascontiguousarray(cast(U8Array, orig_item.data)).view(np.uint8).reshape(-1),
            np.ascontiguousarray(cast(U8Array, comp_item.data)).view(np.uint8).reshape(-1),
        ):
            raise ValueError(f"preserved tensor modified: {name}")
        preserved_count += 1
    result: Record = {
        "schema": "bitdraft-wsp-verify-v1",
        "base_sha256": sha256_file(base_gguf),
        "compact_gguf": str(compact_gguf),
        "compact_bytes": compact_gguf.stat().st_size,
        "compact_sha256": sha256_file(compact_gguf),
        "packed_matrices": len(packed_shapes),
        "packed_shapes": packed_shapes,
        "preserved_tensors": preserved_count,
        "shortlist_matches": True,
    }
    if expand_binary is not None:
        with tempfile.TemporaryDirectory(prefix="wsp-verify-") as tmp_dir:
            tmp = Path(tmp_dir)
            cpp_out, py_out = tmp / "cpp-expanded.gguf", tmp / "py-expanded.gguf"
            subprocess.run([str(expand_binary), str(compact_gguf), str(cpp_out)], check=True)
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
            indices, shortlist_ids = _extract_shortlist_trim(base_reader, tensors)
            py_bytes, py_sha, _ = _write_variant(
                base_reader, manifest, tensors, indices, shortlist_ids, py_out, compact=False
            )
            cpp_sha = sha256_file(cpp_out)
            if cpp_sha != py_sha or cpp_out.stat().st_size != py_bytes:
                raise ValueError("C++ expand output differs from Python F32 reference")
            result["expanded_bytes"] = py_bytes
            result["expanded_sha256"] = cpp_sha
            result["cpp_expansion_matches"] = True
            result["control_rejected"] = True
            result["overwrite_rejected"] = True
    return result
