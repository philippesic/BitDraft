from __future__ import annotations

import struct
import sys
from collections import OrderedDict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any, BinaryIO, Literal, TypeAlias, cast

import numpy as np
from gguf.constants import (
    GGML_QUANT_SIZES,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFEndian,
    GGUFValueType,
)
from gguf.gguf_writer import WriterState
from gguf.quants import quant_shape_from_byte_shape, quant_shape_to_byte_shape
from numpy.typing import NDArray

EndianPrefix: TypeAlias = Literal["<", ">"]

READER_SUPPORTED_VERSIONS = (2, GGUF_VERSION)
MAX_ARRAY_DEPTH = 32

_SCALAR_SPECS: dict[GGUFValueType, tuple[str, int, type[np.generic]]] = {
    GGUFValueType.UINT8: ("B", 1, np.uint8),
    GGUFValueType.INT8: ("b", 1, np.int8),
    GGUFValueType.UINT16: ("H", 2, np.uint16),
    GGUFValueType.INT16: ("h", 2, np.int16),
    GGUFValueType.UINT32: ("I", 4, np.uint32),
    GGUFValueType.INT32: ("i", 4, np.int32),
    GGUFValueType.FLOAT32: ("f", 4, np.float32),
    GGUFValueType.UINT64: ("Q", 8, np.uint64),
    GGUFValueType.INT64: ("q", 8, np.int64),
    GGUFValueType.FLOAT64: ("d", 8, np.float64),
    GGUFValueType.BOOL: ("?", 1, np.bool_),
}

_EXACT_WIRE_TYPES = frozenset(
    {
        GGUFValueType.UINT8,
        GGUFValueType.INT8,
        GGUFValueType.UINT16,
        GGUFValueType.INT16,
        GGUFValueType.UINT32,
        GGUFValueType.INT32,
        GGUFValueType.UINT64,
        GGUFValueType.INT64,
        GGUFValueType.STRING,
    }
)

_TENSOR_DTYPE: dict[GGMLQuantizationType, type[np.generic]] = {
    GGMLQuantizationType.F16: np.float16,
    GGMLQuantizationType.F32: np.float32,
    GGMLQuantizationType.F64: np.float64,
    GGMLQuantizationType.I8: np.int8,
    GGMLQuantizationType.I16: np.int16,
    GGMLQuantizationType.I32: np.int32,
    GGMLQuantizationType.I64: np.int64,
}

_NP_TO_GGML: dict[np.dtype[Any], GGMLQuantizationType] = {
    np.dtype(np.float16): GGMLQuantizationType.F16,
    np.dtype(np.float32): GGMLQuantizationType.F32,
    np.dtype(np.float64): GGMLQuantizationType.F64,
    np.dtype(np.int8): GGMLQuantizationType.I8,
    np.dtype(np.int16): GGMLQuantizationType.I16,
    np.dtype(np.int32): GGMLQuantizationType.I32,
    np.dtype(np.int64): GGMLQuantizationType.I64,
}

_HOST_ENDIAN: EndianPrefix = "<" if sys.byteorder == "little" else ">"


def _endian_prefix(endianess: GGUFEndian) -> EndianPrefix:
    return "<" if endianess == GGUFEndian.LITTLE else ">"


def _ggml_pad(size: int, alignment: int) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def _scan_value(
    view: memoryview,
    offs: int,
    raw_type: int,
    unpack_u32: Any,
    unpack_u64: Any,
    nbytes: int,
    depth: int = 0,
) -> tuple[int, list[GGUFValueType], int | None]:
    gtype = GGUFValueType(raw_type)
    if gtype == GGUFValueType.STRING:
        if offs + 8 > nbytes:
            raise ValueError("truncated GGUF string header")
        (slen,) = unpack_u64(view, offs)
        end = offs + 8 + slen
        if end > nbytes:
            raise ValueError("truncated GGUF string payload")
        return end, [gtype], None
    spec = _SCALAR_SPECS.get(gtype)
    if spec is not None:
        end = offs + spec[1]
        if end > nbytes:
            raise ValueError("truncated GGUF scalar value")
        return end, [gtype], None
    if gtype == GGUFValueType.ARRAY:
        if depth >= MAX_ARRAY_DEPTH:
            raise ValueError("GGUF array nesting exceeds maximum depth")
        if offs + 12 > nbytes:
            raise ValueError("truncated GGUF array header")
        (raw_itype,) = unpack_u32(view, offs)
        (alen,) = unpack_u64(view, offs + 4)
        elem_type = GGUFValueType(raw_itype)
        pos = offs + 12
        if alen == 0:
            return pos, [GGUFValueType.ARRAY], 0
        elem_spec = _SCALAR_SPECS.get(elem_type)
        if elem_spec is not None:
            end = pos + alen * elem_spec[1]
            if end > nbytes:
                raise ValueError("truncated GGUF scalar array")
            return end, [GGUFValueType.ARRAY, elem_type], alen
        if elem_type == GGUFValueType.STRING:
            for _ in range(alen):
                if pos + 8 > nbytes:
                    raise ValueError("truncated GGUF string array")
                (slen,) = unpack_u64(view, pos)
                pos += 8 + slen
                if pos > nbytes:
                    raise ValueError("truncated GGUF string array")
            return pos, [GGUFValueType.ARRAY, GGUFValueType.STRING], alen
        if elem_type == GGUFValueType.ARRAY:
            types: list[GGUFValueType] = [GGUFValueType.ARRAY]
            for idx in range(alen):
                pos, sub_types, _ = _scan_value(
                    view, pos, raw_itype, unpack_u32, unpack_u64, nbytes, depth + 1
                )
                if idx == 0:
                    types.extend(sub_types)
            return pos, types, alen
    raise ValueError(f"Unknown/unhandled field type {gtype}")


def _decode_nested(
    raw: memoryview,
    offs: int,
    raw_type: int,
    endian: EndianPrefix,
    unpack_u32: Any,
    unpack_u64: Any,
    depth: int = 0,
) -> tuple[int, list[object]]:
    gtype = GGUFValueType(raw_type)
    if gtype == GGUFValueType.STRING:
        (slen,) = unpack_u64(raw, offs)
        start = offs + 8
        end = start + slen
        return end, [bytes(raw[start:end]).decode("utf-8")]
    spec = _SCALAR_SPECS.get(gtype)
    if spec is not None:
        fmt, size, _ = spec
        prefix = "" if gtype == GGUFValueType.BOOL else endian
        val = struct.unpack_from(prefix + fmt, raw, offs)[0]
        return offs + size, [val]
    if gtype == GGUFValueType.ARRAY:
        if depth >= MAX_ARRAY_DEPTH:
            raise ValueError("GGUF array nesting exceeds maximum depth")
        (raw_itype,) = unpack_u32(raw, offs)
        (alen,) = unpack_u64(raw, offs + 4)
        pos = offs + 12
        items: list[object] = []
        for _ in range(alen):
            pos, sub = _decode_nested(
                raw, pos, raw_itype, endian, unpack_u32, unpack_u64, depth + 1
            )
            items.extend(sub)
        return pos, items
    raise ValueError(f"Unknown/unhandled field type {gtype}")


class FastField:
    __slots__ = (
        "offset",
        "name",
        "types",
        "_raw_kv",
        "_val_rel",
        "_endian",
        "_array_len",
        "_synthetic",
    )

    def __init__(
        self,
        offset: int,
        name: str,
        types: list[GGUFValueType],
        *,
        raw_kv: memoryview | None = None,
        val_rel: int = 0,
        endian: EndianPrefix = "<",
        array_len: int | None = None,
        synthetic: object = None,
    ) -> None:
        self.offset = offset
        self.name = name
        self.types = types
        self._raw_kv = raw_kv
        self._val_rel = val_rel
        self._endian = endian
        self._array_len = array_len
        self._synthetic = synthetic

    @property
    def raw_kv(self) -> memoryview | None:
        return self._raw_kv

    @property
    def raw_value(self) -> memoryview | None:
        if self._raw_kv is None:
            return None
        return self._raw_kv[self._val_rel :]

    @property
    def endian(self) -> EndianPrefix:
        return self._endian

    @property
    def array_len(self) -> int | None:
        return self._array_len

    @property
    def value_offset(self) -> int | None:
        if self._raw_kv is None:
            return None
        return self.offset + self._val_rel

    def contents(self, index_or_slice: int | slice = slice(None)) -> Any:
        if not self.types:
            return None
        if self._raw_kv is None:
            return self._synthetic
        raw = self._raw_kv[self._val_rel :]
        main_type = self.types[0]
        endian = self._endian

        if main_type == GGUFValueType.STRING:
            (slen,) = struct.unpack_from(endian + "Q", raw, 0)
            return bytes(raw[8 : 8 + slen]).decode("utf-8")

        spec = _SCALAR_SPECS.get(main_type)
        if spec is not None:
            fmt, _, _ = spec
            prefix = "" if main_type == GGUFValueType.BOOL else endian
            return struct.unpack_from(prefix + fmt, raw, 0)[0]

        if main_type == GGUFValueType.ARRAY:
            alen = 0 if self._array_len is None else self._array_len
            if alen == 0:
                empty: list[object] = []
                return empty[index_or_slice]
            sub_type = self.types[1]
            if len(self.types) == 2:
                sub_spec = _SCALAR_SPECS.get(sub_type)
                if sub_spec is not None:
                    dtype = np.dtype(sub_spec[2]).newbyteorder(endian)
                    arr = np.frombuffer(raw, dtype=dtype, count=alen, offset=12)
                    if isinstance(index_or_slice, int):
                        return arr[index_or_slice].item()
                    return arr[index_or_slice].tolist()
                if sub_type == GGUFValueType.STRING:
                    unpack_u64 = struct.Struct(endian + "Q").unpack_from
                    buf = raw.tobytes()
                    pos = 12
                    if isinstance(index_or_slice, int):
                        target = index_or_slice + alen if index_or_slice < 0 else index_or_slice
                        if not 0 <= target < alen:
                            raise IndexError("list index out of range")
                        for i in range(alen):
                            (slen,) = unpack_u64(buf, pos)
                            pos += 8
                            if i == target:
                                return buf[pos : pos + slen].decode("utf-8")
                            pos += slen
                    items: list[str] = []
                    append = items.append
                    for _ in range(alen):
                        (slen,) = unpack_u64(buf, pos)
                        pos += 8
                        append(buf[pos : pos + slen].decode("utf-8"))
                        pos += slen
                    return items[index_or_slice]
            unpack_u32 = struct.Struct(endian + "I").unpack_from
            unpack_u64 = struct.Struct(endian + "Q").unpack_from
            _, flat = _decode_nested(
                raw, 0, int(GGUFValueType.ARRAY), endian, unpack_u32, unpack_u64
            )
            return flat[index_or_slice]

        raise ValueError(f"Unknown/unhandled field type {main_type}")


def fields_equal(left: FastField, right: FastField) -> bool:
    if left.types != right.types:
        return False
    if left.endian == right.endian and left.raw_value is not None and right.raw_value is not None:
        if len(left.types) == 1 and left.types[0] in _EXACT_WIRE_TYPES:
            return left.raw_value == right.raw_value
        if (
            len(left.types) == 2
            and left.types[0] == GGUFValueType.ARRAY
            and left.types[1] in _EXACT_WIRE_TYPES
        ):
            return left.raw_value == right.raw_value
    return bool(left.contents() == right.contents())


@dataclass(frozen=True)
class FastTensor:
    name: str
    tensor_type: GGMLQuantizationType
    shape: NDArray[np.uint64]
    n_elements: int
    n_bytes: int
    data_offset: int
    data: NDArray[Any]


class FastGGUFReader:
    def __init__(self, path: PathLike[str] | str, mode: Literal["r", "r+", "c"] = "r") -> None:
        self.fields: OrderedDict[str, FastField] = OrderedDict()
        self.tensors: list[FastTensor] = []
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self._mm: np.memmap[Any, Any] | None = np.memmap(path, mode=mode)
        self._base: NDArray[np.uint8] | None = np.asarray(self._mm)
        self._view: memoryview | None = self._base.data.cast("B")
        view = self._view
        nbytes = view.nbytes
        if nbytes < 24:
            self.close()
            raise ValueError("GGUF file truncated before header")

        (magic,) = struct.unpack_from("<I", view, 0)
        if magic != GGUF_MAGIC:
            self.close()
            raise ValueError("GGUF magic invalid")

        (raw_version,) = struct.unpack_from(_HOST_ENDIAN + "I", view, 4)
        self.byte_order: Literal["I", "S"] = "I"
        if raw_version & 65535 == 0:
            self.byte_order = "S"
            endian: EndianPrefix = ">" if _HOST_ENDIAN == "<" else "<"
            (version,) = struct.unpack_from(endian + "I", view, 4)
        else:
            endian = _HOST_ENDIAN
            version = raw_version
        if version not in READER_SUPPORTED_VERSIONS:
            self.close()
            raise ValueError(f"Sorry, file appears to be version {version} which we cannot handle")
        self.endian: EndianPrefix = endian
        self.endianess = GGUFEndian.LITTLE if endian == "<" else GGUFEndian.BIG

        unpack_u32 = struct.Struct(endian + "I").unpack_from
        unpack_u64 = struct.Struct(endian + "Q").unpack_from
        tensor_count, kv_count = struct.unpack_from(endian + "QQ", view, 8)
        self.fields["GGUF.version"] = FastField(
            4, "GGUF.version", [GGUFValueType.UINT32], synthetic=int(version), endian=endian
        )
        self.fields["GGUF.tensor_count"] = FastField(
            8,
            "GGUF.tensor_count",
            [GGUFValueType.UINT64],
            synthetic=int(tensor_count),
            endian=endian,
        )
        self.fields["GGUF.kv_count"] = FastField(
            16, "GGUF.kv_count", [GGUFValueType.UINT64], synthetic=int(kv_count), endian=endian
        )

        offs = 24
        try:
            for _ in range(kv_count):
                orig_offs = offs
                if offs + 8 > nbytes:
                    raise ValueError("truncated GGUF metadata key length")
                (klen,) = unpack_u64(view, offs)
                kstart = offs + 8
                kend = kstart + klen
                if kend + 4 > nbytes:
                    raise ValueError("truncated GGUF metadata key or type")
                key = bytes(view[kstart:kend]).decode("utf-8")
                if key in self.fields:
                    raise KeyError(f"Duplicate {key} already in list at offset {orig_offs}")
                (raw_kv_type,) = unpack_u32(view, kend)
                val_start = kend + 4
                val_end, types, alen = _scan_value(
                    view, val_start, raw_kv_type, unpack_u32, unpack_u64, nbytes
                )
                self.fields[key] = FastField(
                    orig_offs,
                    key,
                    types,
                    raw_kv=view[orig_offs:val_end],
                    val_rel=val_start - orig_offs,
                    endian=endian,
                    array_len=alen,
                )
                offs = val_end

            raw_tensors: list[tuple[str, NDArray[np.uint64], GGMLQuantizationType, int]] = []
            seen_tensors: set[str] = set()
            for _ in range(tensor_count):
                if offs + 8 > nbytes:
                    raise ValueError("truncated GGUF tensor name length")
                (nlen,) = unpack_u64(view, offs)
                nstart = offs + 8
                nend = nstart + nlen
                if nend + 4 > nbytes:
                    raise ValueError("truncated GGUF tensor info")
                tname = bytes(view[nstart:nend]).decode("utf-8")
                if tname in seen_tensors:
                    raise ValueError(f"Found duplicated tensor with name {tname}")
                seen_tensors.add(tname)
                (n_dims,) = unpack_u32(view, nend)
                dstart = nend + 4
                dend = dstart + 8 * n_dims
                if dend + 12 > nbytes:
                    raise ValueError("truncated GGUF tensor dimensions or footer")
                dims_tuple = struct.unpack_from(f"{endian}{n_dims}Q", view, dstart)
                dims = np.asarray(dims_tuple, dtype=np.uint64)
                (raw_dtype,) = unpack_u32(view, dend)
                (rel_offset,) = unpack_u64(view, dend + 4)
                ggml_type = GGMLQuantizationType(raw_dtype)
                raw_tensors.append((tname, dims, ggml_type, int(rel_offset)))
                offs = dend + 12

            new_align = self.fields.get("general.alignment")
            if new_align is not None:
                if new_align.types != [GGUFValueType.UINT32]:
                    raise ValueError("Bad type for general.alignment field")
                align_val = int(new_align.contents())
                if align_val == 0 or (align_val & (align_val - 1)) != 0:
                    raise ValueError("Invalid alignment: must be a non-zero power of two")
                self.alignment = align_val

            padding = offs % self.alignment
            if padding != 0:
                offs += self.alignment - padding
            self.data_offset = offs

            base = self._base
            assert base is not None
            for tname, dims, ggml_type, rel_offset in raw_tensors:
                n_elems = 1
                for d in dims.tolist():
                    n_elems *= int(d)
                np_dims: tuple[int, ...] = tuple(int(d) for d in reversed(dims.tolist()))
                block_size, type_size = GGML_QUANT_SIZES[ggml_type]
                n_bytes_t = n_elems * type_size // block_size
                data_offs = self.data_offset + rel_offset
                data_end = data_offs + n_bytes_t
                if data_end > nbytes:
                    raise ValueError(f"GGUF tensor data extends past EOF: {tname}")
                item_scalar = _TENSOR_DTYPE.get(ggml_type)
                if item_scalar is not None:
                    item_dtype = np.dtype(item_scalar).newbyteorder(endian)
                    data = base[data_offs:data_end].view(dtype=item_dtype).reshape(np_dims)
                else:
                    if not np_dims:
                        raise ValueError(
                            f"quantized GGUF tensor requires at least 1 dimension: {tname}"
                        )
                    byte_shape = tuple(
                        int(v) for v in quant_shape_to_byte_shape(np_dims, ggml_type)
                    )
                    data = base[data_offs:data_end].reshape(byte_shape)
                self.tensors.append(
                    FastTensor(
                        name=tname,
                        tensor_type=ggml_type,
                        shape=dims,
                        n_elements=n_elems,
                        n_bytes=n_bytes_t,
                        data_offset=data_offs,
                        data=data,
                    )
                )
        except BaseException:
            self.close()
            raise

    def get_field(self, key: str) -> FastField | None:
        return self.fields.get(key)

    def get_tensor(self, idx: int) -> FastTensor:
        return self.tensors[idx]

    def close(self) -> None:
        self.fields.clear()
        self.tensors.clear()
        if self._view is not None:
            self._view.release()
            self._view = None
        self._base = None
        self._mm = None

    def __enter__(self) -> FastGGUFReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def open_gguf(path: PathLike[str] | str) -> FastGGUFReader:
    return FastGGUFReader(path)


@dataclass(frozen=True)
class _RawKV:
    payload: bytes | bytearray | memoryview


@dataclass(frozen=True)
class _EncodedKV:
    value: Any
    vtype: GGUFValueType
    sub_type: GGUFValueType | None = None


@dataclass(frozen=True)
class _WriteTensor:
    shape: tuple[int, ...]
    dtype: GGMLQuantizationType
    nbytes: int


def _encode_str_bytes(value: Any) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, memoryview):
        return value.tobytes()
    raise TypeError(f"GGUF string value must be str or bytes-like, got {type(value).__name__}")


def _validate_alignment(val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError("Bad type for general.alignment field")
    align = int(val)
    if not 0 < align <= 0xFFFFFFFF or (align & (align - 1)) != 0:
        raise ValueError("Invalid alignment: must be a non-zero power of two")
    return align


def _pack_scalar(endian: EndianPrefix, vtype: GGUFValueType, value: Any) -> bytes:
    fmt = _SCALAR_SPECS[vtype][0]
    prefix = "" if vtype == GGUFValueType.BOOL else endian
    return struct.pack(prefix + fmt, value)


def _pack_str(endian: EndianPrefix, value: Any) -> bytes:
    encoded = _encode_str_bytes(value)
    return struct.pack(endian + "Q", len(encoded)) + encoded


def _validate_raw_kv(
    key: str, raw_kv: bytes | bytearray | memoryview, endian: EndianPrefix
) -> tuple[list[GGUFValueType], int, int | None]:
    if not isinstance(raw_kv, (bytes, bytearray, memoryview)):
        raise TypeError("raw GGUF field payload must be bytes-like")
    view = memoryview(raw_kv).cast("B")
    nbytes = view.nbytes
    prefix = _pack_str(endian, key)
    val_type_offs = len(prefix)
    val_start = val_type_offs + 4
    if nbytes < val_start or bytes(view[:val_type_offs]) != prefix:
        raise ValueError("raw GGUF field key mismatch or truncated header: " + key)
    unpack_u32 = struct.Struct(endian + "I").unpack_from
    unpack_u64 = struct.Struct(endian + "Q").unpack_from
    (raw_type,) = unpack_u32(view, val_type_offs)
    end, types, alen = _scan_value(view, val_start, raw_type, unpack_u32, unpack_u64, nbytes)
    if end != nbytes:
        raise ValueError("raw GGUF field has trailing bytes: " + key)
    return types, val_start, alen


def decode_raw_kv(
    key: str, raw_kv: bytes | memoryview, endian: EndianPrefix = "<"
) -> tuple[str, object, int, int | None]:
    types, val_start, alen = _validate_raw_kv(key, raw_kv, endian)
    field = FastField(
        0,
        key,
        types,
        raw_kv=memoryview(raw_kv).cast("B"),
        val_rel=val_start,
        endian=endian,
        array_len=alen,
    )
    return (
        key,
        field.contents(),
        types[0].value,
        types[-1].value if len(types) > 1 else None,
    )


def _pack_value(
    endian: EndianPrefix,
    val: Any,
    vtype: GGUFValueType,
    *,
    add_vtype: bool,
    sub_type: GGUFValueType | None = None,
) -> bytes:
    parts: list[bytes] = []
    if add_vtype:
        parts.append(struct.pack(endian + "I", int(vtype)))
    if vtype in _SCALAR_SPECS:
        parts.append(_pack_scalar(endian, vtype, val))
        return b"".join(parts)
    if vtype == GGUFValueType.STRING:
        parts.append(_pack_str(endian, val))
        return b"".join(parts)
    if vtype == GGUFValueType.ARRAY:
        if not isinstance(val, Sequence):
            raise ValueError("Invalid GGUF metadata array, expecting sequence")
        if len(val) == 0:
            raise ValueError("Invalid GGUF metadata array. Empty array")
        if sub_type is not None:
            ltype = sub_type
        elif isinstance(val, bytes):
            ltype = GGUFValueType.UINT8
        else:
            ltype = GGUFValueType.get_type(val[0])
            if not all(GGUFValueType.get_type(item) is ltype for item in val[1:]):
                raise ValueError("All items in a GGUF array should be of the same type")
        parts.append(struct.pack(endian + "IQ", int(ltype), len(val)))
        scalar = _SCALAR_SPECS.get(ltype)
        if scalar is not None:
            fmt = scalar[0]
            prefix = "" if ltype == GGUFValueType.BOOL else endian
            parts.append(struct.pack(f"{prefix}{len(val)}{fmt}", *val))
            return b"".join(parts)
        if ltype == GGUFValueType.STRING:
            pack_u64 = struct.Struct(endian + "Q").pack
            for item in val:
                encoded = _encode_str_bytes(item)
                parts.append(pack_u64(len(encoded)))
                parts.append(encoded)
            return b"".join(parts)
        if ltype == GGUFValueType.ARRAY:
            for item in val:
                parts.append(_pack_value(endian, item, ltype, add_vtype=False))
            return b"".join(parts)
    raise ValueError("Invalid GGUF metadata value type or value")


class FastGGUFWriter:
    def __init__(
        self,
        path: PathLike[str] | str | None,
        arch: str,
        endianess: GGUFEndian = GGUFEndian.LITTLE,
    ) -> None:
        if path is not None:
            raise ValueError("FastGGUFWriter expects stream-backed writing (path=None)")
        self.fout: list[BinaryIO] | None = None
        self.state: object = WriterState.NO_FILE
        self.endianess = endianess
        self._endian: EndianPrefix = _endian_prefix(endianess)
        self.data_alignment: int = GGUF_DEFAULT_ALIGNMENT
        self._kv: OrderedDict[str, _RawKV | _EncodedKV] = OrderedDict()
        self._tensors: OrderedDict[str, _WriteTensor] = OrderedDict()
        self.add_string("general.architecture", arch)

    def add_key_value(
        self,
        key: str,
        val: object,
        vtype: object,
        sub_type: object | None = None,
    ) -> None:
        gtype = vtype if isinstance(vtype, GGUFValueType) else GGUFValueType(int(cast(int, vtype)))
        gsub: GGUFValueType | None = None
        if sub_type is not None:
            gsub = (
                sub_type
                if isinstance(sub_type, GGUFValueType)
                else GGUFValueType(int(cast(int, sub_type)))
            )
        new_alignment: int | None = None
        if key == "general.alignment":
            if gtype != GGUFValueType.UINT32:
                raise ValueError("Bad type for general.alignment field")
            new_alignment = _validate_alignment(val)
        self._kv[key] = _EncodedKV(val, gtype, gsub)
        if new_alignment is not None:
            self.data_alignment = new_alignment

    def add_raw_field(
        self, key: str, raw_kv: bytes | bytearray | memoryview, *, copy: bool = True
    ) -> None:
        types, val_start, _ = _validate_raw_kv(key, raw_kv, self._endian)
        new_alignment: int | None = None
        if key == "general.alignment":
            if types != [GGUFValueType.UINT32]:
                raise ValueError("Bad type for general.alignment field")
            (align_val,) = struct.unpack_from(self._endian + "I", raw_kv, val_start)
            new_alignment = _validate_alignment(align_val)
        payload: bytes | bytearray | memoryview = (
            bytes(raw_kv) if copy and not isinstance(raw_kv, bytes) else raw_kv
        )
        self._kv[key] = _RawKV(payload)
        if new_alignment is not None:
            self.data_alignment = new_alignment

    def copy_fields(
        self,
        reader: FastGGUFReader,
        *,
        skip: Collection[str] = (),
        skip_prefixes: tuple[str, ...] = ("GGUF.",),
        copy: bool = True,
    ) -> None:
        for key, field in reader.fields.items():
            if key in skip or key.startswith(skip_prefixes):
                continue
            if not field.types:
                raise ValueError("source metadata has no declared type: " + key)
            if reader.endian == self._endian and field.raw_kv is not None:
                payload: bytes | memoryview = bytes(field.raw_kv) if copy else field.raw_kv
                self._kv[key] = _RawKV(payload)
                if key == "general.alignment":
                    self.data_alignment = reader.alignment
            else:
                self.add_key_value(
                    key,
                    field.contents(),
                    field.types[0],
                    field.types[-1] if len(field.types) > 1 else None,
                )

    def add_uint8(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT8)

    def add_int8(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT8)

    def add_uint16(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT16)

    def add_int16(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT16)

    def add_uint32(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT32)

    def add_int32(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT32)

    def add_float32(self, key: str, val: float) -> None:
        self.add_key_value(key, val, GGUFValueType.FLOAT32)

    def add_uint64(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.UINT64)

    def add_int64(self, key: str, val: int) -> None:
        self.add_key_value(key, val, GGUFValueType.INT64)

    def add_float64(self, key: str, val: float) -> None:
        self.add_key_value(key, val, GGUFValueType.FLOAT64)

    def add_bool(self, key: str, val: bool) -> None:
        self.add_key_value(key, val, GGUFValueType.BOOL)

    def add_string(self, key: str, val: str) -> None:
        if not val:
            return
        self.add_key_value(key, val, GGUFValueType.STRING)

    def add_array(self, key: str, val: Sequence[object]) -> None:
        if len(val) == 0:
            return
        self.add_key_value(key, val, GGUFValueType.ARRAY)

    def add_custom_alignment(self, alignment: int | np.integer[Any]) -> None:
        valid = _validate_alignment(alignment)
        self.add_uint32("general.alignment", valid)

    def add_tensor(
        self,
        name: str,
        tensor: NDArray[Any],
        raw_shape: Sequence[int] | None = None,
        raw_dtype: object = None,
    ) -> None:
        if self.state is not WriterState.NO_FILE:
            raise ValueError(f"Expected output file to be not yet opened, got {self.state}")
        if name in self._tensors:
            raise ValueError(f"Duplicated tensor name {name!r}")
        shape = tuple(int(v) for v in (raw_shape if raw_shape is not None else tensor.shape))
        if raw_dtype is None:
            dtype = _NP_TO_GGML.get(tensor.dtype)
            if dtype is None:
                raise ValueError(
                    "Only F16, F32, F64, I8, I16, I32, I64 tensors are supported for now"
                )
        else:
            dtype = (
                raw_dtype
                if isinstance(raw_dtype, GGMLQuantizationType)
                else GGMLQuantizationType(int(cast(int, raw_dtype)))
            )
            if tensor.dtype == np.uint8:
                shape = tuple(int(v) for v in quant_shape_from_byte_shape(shape, dtype))
        self._tensors[name] = _WriteTensor(shape=shape, dtype=dtype, nbytes=int(tensor.nbytes))

    def _stream(self) -> BinaryIO:
        if not self.fout:
            raise ValueError("GGUF writer output stream unavailable")
        return self.fout[0]

    def write_header_to_file(self) -> None:
        if self.state is not WriterState.EMPTY:
            raise ValueError(f"Expected output file to be empty, got {self.state}")
        out = self._stream()
        out.write(struct.pack("<I", GGUF_MAGIC))
        out.write(
            struct.pack(self._endian + "IQQ", GGUF_VERSION, len(self._tensors), len(self._kv))
        )
        out.flush()
        self.state = WriterState.HEADER

    def write_kv_data_to_file(self) -> None:
        if self.state is not WriterState.HEADER:
            raise ValueError(f"Expected output file to contain the header, got {self.state}")
        out = self._stream()
        endian = self._endian
        for key, entry in self._kv.items():
            if isinstance(entry, _RawKV):
                out.write(entry.payload)
            else:
                out.write(_pack_str(endian, key))
                out.write(
                    _pack_value(
                        endian,
                        entry.value,
                        entry.vtype,
                        add_vtype=True,
                        sub_type=entry.sub_type,
                    )
                )
        out.flush()
        self.state = WriterState.KV_DATA

    def write_ti_data_to_file(self) -> None:
        if self.state is not WriterState.KV_DATA:
            raise ValueError(f"Expected output file to contain KV data, got {self.state}")
        out = self._stream()
        endian = self._endian
        ti_bytes = bytearray()
        offset_tensor = 0
        for name, ti in self._tensors.items():
            ti_bytes += _pack_str(endian, name)
            n_dims = len(ti.shape)
            ti_bytes += struct.pack(endian + "I", n_dims)
            for j in range(n_dims):
                ti_bytes += struct.pack(endian + "Q", ti.shape[n_dims - 1 - j])
            ti_bytes += struct.pack(endian + "IQ", int(ti.dtype), offset_tensor)
            offset_tensor += _ggml_pad(ti.nbytes, self.data_alignment)
        out.write(ti_bytes)
        out.flush()
        self.state = WriterState.TI_DATA

    def write_padding(self, output: BinaryIO, size: int) -> None:
        pad = _ggml_pad(size, self.data_alignment) - size
        if pad:
            output.write(b"\x00" * pad)
