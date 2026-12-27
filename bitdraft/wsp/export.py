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


class _Kind(Protocol):
    @property
    def name(self) -> str: ...


class _TensorItem(Protocol):
    @property
    def name(self) -> str: ...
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
    raw_tail = torch.from_numpy(cast(U8Array, np.ascontiguousarray(raw_fc[:, -1440:])))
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


def verify_wsp_gguf(
    compact_gguf: Path,
    base_gguf: Path,
    package_dir: Path,
    expand_binary: Path | None = None,
) -> Record:
    manifest, tensors = load_package(package_dir)
    api = cast(_GgufAPI, gguf)
    compact_reader = api.GGUFReader(str(compact_gguf))
    base_reader = api.GGUFReader(str(base_gguf))
    original = {t.name: t for t in base_reader.tensors}
    compact = {t.name: t for t in compact_reader.tensors}
    if set(compact) != set(original):
        raise ValueError("compact GGUF tensor inventory differs from base GGUF")
    if integer(compact_reader.fields["dflash.wsp.version"].contents()) != 1:
        raise ValueError("expected dflash.wsp.version == 1")
    for key, field in base_reader.fields.items():
        if key.startswith(("GGUF.", "dflash.vocab_shortlist")):
            continue
        if key not in compact_reader.fields:
            raise ValueError(f"missing metadata key in compact GGUF: {key}")
        if compact_reader.fields[key].contents() != field.contents():
            raise ValueError(f"metadata mismatch for {key}")
    matrices = record(manifest.get("matrices", {}))
    norms = record(manifest.get("norms", {}))
    if "dflash.vocab_shortlist" in base_reader.fields:
        shortlist = [
            integer(v) for v in sequence(compact_reader.fields["dflash.vocab_shortlist"].contents())
        ]
        if len(set(shortlist)) != len(shortlist) or len(shortlist) != integer(
            compact_reader.fields["dflash.vocab_shortlist.size"].contents()
        ):
            raise ValueError("invalid compact shortlist metadata")
        base_sl = [
            integer(v) for v in sequence(base_reader.fields["dflash.vocab_shortlist"].contents())
        ]
        index = {tok: i for i, tok in enumerate(base_sl)}
        expected_rows = cast(U8Array, original["token_embd.shortlist"].data)[
            [index[tok] for tok in shortlist]
        ]
        if not np.array_equal(cast(U8Array, compact["token_embd.shortlist"].data), expected_rows):
            raise ValueError("compact token_embd.shortlist rows mismatch")
    packed_shapes: Record = {
        name: [int(d) for d in cast(U8Array, item.data).shape]
        for name, item in compact.items()
        if item.tensor_type == api.GGMLQuantizationType.I8
    }
    if set(packed_shapes) != set(matrices):
        raise ValueError("packed I8 tensor set does not match package matrices")
    preserved_count = 0
    for name, orig_item in original.items():
        if name in packed_shapes or name == "token_embd.shortlist":
            continue
        if name in norms:
            expected_norm = cast(F32Array, tensors[string(norms[name])].numpy())
            if not np.array_equal(cast(F32Array, compact[name].data), expected_norm):
                raise ValueError(f"norm tensor mismatch: {name}")
            continue
        if not np.array_equal(cast(U8Array, orig_item.data), cast(U8Array, compact[name].data)):
            raise ValueError(f"preserved tensor modified: {name}")
        preserved_count += 1
    result: Record = {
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
