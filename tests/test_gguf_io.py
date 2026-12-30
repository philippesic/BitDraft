import io
import math
import os
import struct
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import gguf
import numpy as np
import torch
from gguf.constants import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFEndian,
    GGUFValueType,
)
from numpy.typing import NDArray

from bitdraft.model.export import ExportTensor, stream_gguf, verify_gguf
from bitdraft.model.gguf_io import FastGGUFReader, FastGGUFWriter, fields_equal, open_gguf
from bitdraft.model.shortlist import _verify_rows_only
from bitdraft.wsp.export import _pack_quant


def _write_fast(
    writer: FastGGUFWriter, tensors: Sequence[tuple[str, NDArray[Any], object]]
) -> bytes:
    buf = io.BytesIO()
    for name, arr, dtype in tensors:
        writer.add_tensor(name, arr, raw_dtype=dtype)
    writer.fout = [buf]
    writer.state = gguf.WriterState.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_padding(buf, buf.tell())
    for _, arr, _ in tensors:
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        buf.write(raw.data.cast("B"))
        writer.write_padding(buf, raw.nbytes)
    return buf.getvalue()


def _write_ref(
    writer: gguf.GGUFWriter,
    tensors: Sequence[tuple[str, NDArray[Any], GGMLQuantizationType | None]],
) -> bytes:
    buf = io.BytesIO()
    for name, arr, dtype in tensors:
        writer.add_tensor(name, arr, raw_dtype=dtype)
    writer.fout = cast(list[io.BufferedWriter], [buf])
    writer.state = gguf.WriterState.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_padding(buf, buf.tell())
    for _, arr, _ in tensors:
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        buf.write(raw.data.cast("B"))
        writer.write_padding(buf, raw.nbytes)
    return buf.getvalue()


class TestFastGGUFIO(unittest.TestCase):
    def test_all_scalar_array_string_nested_and_tensor_types_exact_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "all_types.gguf"
            rw = gguf.GGUFWriter(None, "dflash")
            fw = FastGGUFWriter(None, "dflash")

            kvs: list[tuple[str, object, GGUFValueType, GGUFValueType | None]] = [
                ("k.u8", 250, GGUFValueType.UINT8, None),
                ("k.i8", -42, GGUFValueType.INT8, None),
                ("k.u16", 60000, GGUFValueType.UINT16, None),
                ("k.i16", -12345, GGUFValueType.INT16, None),
                ("k.u32", 3_000_000_000, GGUFValueType.UINT32, None),
                ("k.i32", -1_000_000_000, GGUFValueType.INT32, None),
                ("k.f32", 1.25, GGUFValueType.FLOAT32, None),
                ("k.u64", (1 << 60) + 7, GGUFValueType.UINT64, None),
                ("k.i64", -(1 << 55) - 9, GGUFValueType.INT64, None),
                ("k.f64", -3.141592653589793, GGUFValueType.FLOAT64, None),
                ("k.bool_t", True, GGUFValueType.BOOL, None),
                ("k.bool_f", False, GGUFValueType.BOOL, None),
                ("k.str_utf8", "hello Ġ中文🚀", GGUFValueType.STRING, None),
                ("k.arr_i32", [-3, 0, 7, 248077], GGUFValueType.ARRAY, GGUFValueType.INT32),
                ("k.arr_u16", [1, 2, 65535], GGUFValueType.ARRAY, GGUFValueType.UINT16),
                ("k.arr_f32", [-0.5, 0.0, 2.25], GGUFValueType.ARRAY, GGUFValueType.FLOAT32),
                ("k.arr_bool", [True, False, True], GGUFValueType.ARRAY, GGUFValueType.BOOL),
                (
                    "k.arr_str",
                    ["alpha", "", "Ġhello", "日本語", "🎉"],
                    GGUFValueType.ARRAY,
                    GGUFValueType.STRING,
                ),
                ("k.arr_bytes", b"\x00\x01\xfe\xff", GGUFValueType.ARRAY, GGUFValueType.UINT8),
                ("k.nested", [[1, 2], [3, 4]], GGUFValueType.ARRAY, None),
            ]
            for key, val, vt, st in kvs:
                rw.add_key_value(key, val, vt, st)
                fw.add_key_value(key, val, vt, st)
            rw.add_string("k.empty_str", "")
            fw.add_string("k.empty_str", "")
            rw.add_array("k.empty_arr", [])
            fw.add_array("k.empty_arr", [])
            rw.add_array("k.inferred_i32", [10, 20, 30])
            fw.add_array("k.inferred_i32", [10, 20, 30])

            rng = np.random.default_rng(17)
            tensors: list[tuple[str, NDArray[Any], GGMLQuantizationType | None]] = [
                ("t.f32", rng.standard_normal((3, 4)).astype(np.float32), GGMLQuantizationType.F32),
                ("t.f16", rng.standard_normal((2, 4)).astype(np.float16), GGMLQuantizationType.F16),
                ("t.i8", rng.integers(-128, 127, (2, 8), dtype=np.int8), GGMLQuantizationType.I8),
                ("t.i32", rng.integers(-9, 9, (4,), dtype=np.int32), GGMLQuantizationType.I32),
                (
                    "t.q4k",
                    rng.integers(0, 256, (2, 144), dtype=np.uint8),
                    GGMLQuantizationType.Q4_K,
                ),
                (
                    "t.q6k",
                    rng.integers(0, 256, (2, 210), dtype=np.uint8),
                    GGMLQuantizationType.Q6_K,
                ),
            ]
            ref_bytes = _write_ref(rw, tensors)
            fast_bytes = _write_fast(fw, tensors)
            self.assertEqual(fast_bytes, ref_bytes)

            path.write_bytes(ref_bytes)
            ref_reader = gguf.GGUFReader(str(path))
            with open_gguf(path) as fast_reader:
                self.assertEqual(list(fast_reader.fields), list(ref_reader.fields))
                self.assertEqual(fast_reader.alignment, ref_reader.alignment)
                self.assertEqual(fast_reader.data_offset, ref_reader.data_offset)
                for key in ref_reader.fields:
                    ff, rf = fast_reader.fields[key], ref_reader.fields[key]
                    self.assertEqual(ff.types, rf.types, key)
                    self.assertEqual(ff.contents(), rf.contents(), key)
                    self.assertIs(type(ff.contents()), type(rf.contents()), key)
                    self.assertTrue(fields_equal(ff, ff), key)
                for key in ("k.arr_str", "k.arr_i32", "k.arr_bool", "k.nested"):
                    ff, rf = fast_reader.fields[key], ref_reader.fields[key]
                    self.assertEqual(ff.contents(0), rf.contents(0))
                    self.assertEqual(ff.contents(-1), rf.contents(-1))
                    self.assertEqual(ff.contents(slice(1, 3)), rf.contents(slice(1, 3)))
                    self.assertEqual(ff.contents(slice(None, None, -1)), rf.contents()[::-1])
                    with self.assertRaises(IndexError):
                        ff.contents(999)
                self.assertEqual(len(fast_reader.tensors), len(ref_reader.tensors))
                for ft, rt in zip(fast_reader.tensors, ref_reader.tensors, strict=True):
                    self.assertEqual(ft.name, rt.name)
                    self.assertEqual(ft.tensor_type, rt.tensor_type)
                    self.assertTrue(np.array_equal(ft.shape, rt.shape))
                    self.assertEqual(ft.n_elements, rt.n_elements)
                    self.assertEqual(ft.n_bytes, rt.n_bytes)
                    self.assertEqual(ft.data_offset, rt.data_offset)
                    self.assertEqual(ft.data.shape, rt.data.shape)
                    self.assertEqual(ft.data.dtype, rt.data.dtype)
                    self.assertTrue(np.array_equal(ft.data, rt.data))

                fw2 = FastGGUFWriter(None, "dflash")
                fw2.copy_fields(fast_reader, skip={"general.architecture"})
                rebuilt = _write_fast(
                    fw2, [(t.name, t.data, t.tensor_type) for t in fast_reader.tensors]
                )
                self.assertEqual(rebuilt, ref_bytes)

            empty_arr_path = Path(tmp) / "empty_arr.gguf"
            empty_arr_kv = (
                struct.pack("<Q", 1)
                + b"e"
                + struct.pack("<IIQ", int(GGUFValueType.ARRAY), int(GGUFValueType.INT32), 0)
            )
            empty_arr_path.write_bytes(
                struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, 1) + empty_arr_kv
            )
            ref_e = gguf.GGUFReader(str(empty_arr_path))
            with open_gguf(empty_arr_path) as fast_e:
                self.assertEqual(fast_e.fields["e"].types, ref_e.fields["e"].types)
                self.assertEqual(fast_e.fields["e"].contents(), ref_e.fields["e"].contents())
                self.assertEqual(fast_e.fields["e"].contents(), [])

    def test_big_endian_and_v2_and_custom_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            be_path = Path(tmp) / "big_endian.gguf"
            rw = gguf.GGUFWriter(None, "dflash", endianess=GGUFEndian.BIG)
            rw.add_custom_alignment(64)
            rw.add_uint32("k.u32", 0x12345678)
            rw.add_array("k.arr_i32", [1, -2, 300])
            rw.add_array("k.arr_str", ["be", "utf8-β"])
            arr_f32 = np.array([[1.5, -2.25], [3.0, 0.5]], dtype=np.float32)
            rw.add_tensor("w", arr_f32)
            buf = io.BytesIO()
            rw.fout = cast(list[io.BufferedWriter], [buf])
            rw.state = gguf.WriterState.EMPTY
            rw.write_header_to_file()
            rw.write_kv_data_to_file()
            rw.write_ti_data_to_file()
            rw.write_padding(buf, buf.tell())
            buf.write(arr_f32.byteswap(inplace=False).tobytes())
            rw.write_padding(buf, arr_f32.nbytes)
            be_path.write_bytes(buf.getvalue())

            ref = gguf.GGUFReader(str(be_path))
            with open_gguf(be_path) as fast:
                self.assertEqual(fast.byte_order, "S")
                self.assertEqual(fast.endianess, GGUFEndian.BIG)
                self.assertEqual(fast.alignment, 64)
                for key in ref.fields:
                    self.assertEqual(fast.fields[key].contents(), ref.fields[key].contents())
                self.assertTrue(np.array_equal(fast.tensors[0].data, ref.tensors[0].data))
                fw_le = FastGGUFWriter(None, "dflash")
                fw_le.copy_fields(fast, skip={"general.architecture"})
                le_path = Path(tmp) / "reencoded_le.gguf"
                le_path.write_bytes(
                    _write_fast(fw_le, [("w", np.ascontiguousarray(arr_f32), None)])
                )
            with open_gguf(le_path) as le_r:
                self.assertEqual(le_r.fields["k.u32"].contents(), 0x12345678)
                self.assertEqual(le_r.fields["k.arr_i32"].contents(), [1, -2, 300])
                self.assertEqual(le_r.fields["k.arr_str"].contents(), ["be", "utf8-β"])

            v2_path = Path(tmp) / "v2.gguf"
            v2_bytes = struct.pack("<IIQQ", GGUF_MAGIC, 2, 0, 0)
            v2_path.write_bytes(v2_bytes)
            with open_gguf(v2_path) as v2_r:
                self.assertEqual(v2_r.fields["GGUF.version"].contents(), 2)
                self.assertEqual(v2_r.tensors, [])

    def test_fields_equal_float_and_bool_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "f1.gguf", Path(tmp) / "f2.gguf"
            w1, w2 = FastGGUFWriter(None, "dflash"), FastGGUFWriter(None, "dflash")
            w1.add_float32("zero", 0.0)
            w2.add_float32("zero", -0.0)
            w1.add_float32("nan_v", float("nan"))
            w2.add_float32("nan_v", float("nan"))
            w1.add_bool("flag", True)
            w2.add_bool("flag", True)
            w1.add_array("strs", ["a", "b"])
            w2.add_array("strs", ["a", "c"])
            w1.add_bool("cross_b_u", True)
            w2.add_uint32("cross_b_u", 1)
            w1.add_float32("cross_f_u", 1.0)
            w2.add_uint32("cross_f_u", 1)
            p1.write_bytes(_write_fast(w1, []))
            raw2 = bytearray(_write_fast(w2, []))
            # Flip canonical bool byte 0x01 to non-canonical 0x02 for "flag"
            marker = b"flag" + struct.pack("<I", int(GGUFValueType.BOOL)) + b"\x01"
            idx = raw2.index(marker)
            raw2[idx + len(marker) - 1] = 2
            p2.write_bytes(bytes(raw2))

            with open_gguf(p1) as r1, open_gguf(p2) as r2:
                self.assertTrue(fields_equal(r1.fields["zero"], r2.fields["zero"]))
                self.assertTrue(math.isnan(r1.fields["nan_v"].contents()))
                self.assertFalse(fields_equal(r1.fields["nan_v"], r2.fields["nan_v"]))
                self.assertTrue(fields_equal(r1.fields["flag"], r2.fields["flag"]))
                self.assertFalse(fields_equal(r1.fields["strs"], r2.fields["strs"]))
                self.assertFalse(fields_equal(r1.fields["cross_b_u"], r2.fields["cross_b_u"]))
                self.assertFalse(fields_equal(r1.fields["cross_f_u"], r2.fields["cross_f_u"]))

    def test_malformed_and_corrupted_ggufs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def check_bad(name: str, payload: bytes, exc: type[Exception] = ValueError) -> None:
                p = root / name
                p.write_bytes(payload)
                with self.assertRaises(exc, msg=name):
                    FastGGUFReader(p)

            check_bad("empty.gguf", b"")
            check_bad("short.gguf", b"GGUF\x03\x00\x00\x00")
            check_bad("bad_magic.gguf", struct.pack("<IIQQ", 0x12345678, GGUF_VERSION, 0, 0))
            check_bad("bad_ver.gguf", struct.pack("<IIQQ", GGUF_MAGIC, 99, 0, 0))
            check_bad("trunc_kv.gguf", struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, 1))
            # Duplicate KV key
            kv_entry = (
                struct.pack("<Q", 1) + b"a" + struct.pack("<II", int(GGUFValueType.UINT32), 1)
            )
            check_bad(
                "dup_kv.gguf",
                struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, 2) + kv_entry + kv_entry,
                KeyError,
            )
            # Truncated string array
            str_arr = (
                struct.pack("<Q", 1)
                + b"s"
                + struct.pack("<IIQ", int(GGUFValueType.ARRAY), int(GGUFValueType.STRING), 2)
                + struct.pack("<Q", 2)
                + b"hi"
                + struct.pack("<Q", 100)
                + b"short"
            )
            check_bad(
                "trunc_str_arr.gguf",
                struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, 1) + str_arr,
            )
            # Bad alignment (not power of two)
            bad_align = (
                struct.pack("<Q", len("general.alignment"))
                + b"general.alignment"
                + struct.pack("<II", int(GGUFValueType.UINT32), 3)
            )
            check_bad(
                "bad_align.gguf",
                struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, 1) + bad_align,
            )
            # 1D tensor info: name="t", n_dims=1, dim0=16, dtype=F32, offset=0 (needs 64 bytes)
            t_info = (
                struct.pack("<Q", 1)
                + b"t"
                + struct.pack("<IQIQ", 1, 16, int(GGMLQuantizationType.F32), 0)
            )
            check_bad(
                "trunc_tensor.gguf",
                struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 1, 0) + t_info,
            )
            # Duplicate tensor name
            check_bad(
                "dup_tensor.gguf",
                struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 2, 0)
                + t_info
                + t_info
                + b"\x00" * 128,
            )

            # Nested arrays at exact MAX_ARRAY_DEPTH (32 ARRAY layers) must both open and decode;
            # 33+ ARRAY layers must fail closed on open with ValueError, not RecursionError.
            def nested_arr_payload(wrappers: int, *, as_string: bool = False) -> bytes:
                leaf = (
                    struct.pack("<IQQ", int(GGUFValueType.STRING), 1, 2) + b"ok"
                    if as_string
                    else struct.pack("<IQ", int(GGUFValueType.UINT8), 1) + b"\x01"
                )
                return (
                    struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 0, 1)
                    + struct.pack("<Q", 1)
                    + b"n"
                    + struct.pack("<I", int(GGUFValueType.ARRAY))
                    + struct.pack("<IQ", int(GGUFValueType.ARRAY), 1) * (wrappers - 1)
                    + leaf
                )

            for suffix, as_str, expected in (("u8", False, [1]), ("str", True, ["ok"])):
                depth32_path = root / f"nested_32_{suffix}.gguf"
                depth32_path.write_bytes(nested_arr_payload(32, as_string=as_str))
                ref_d32 = gguf.GGUFReader(str(depth32_path))
                with open_gguf(depth32_path) as fast_d32:
                    self.assertEqual(fast_d32.fields["n"].contents(), expected)
                    self.assertEqual(
                        fast_d32.fields["n"].contents(), ref_d32.fields["n"].contents()
                    )
                check_bad(f"nested_33_{suffix}.gguf", nested_arr_payload(33, as_string=as_str))
            check_bad("deep_nested.gguf", nested_arr_payload(41))
            # 0-D quantized tensor must fail cleanly with ValueError, not IndexError.
            q4k_0d = (
                struct.pack("<Q", 1)
                + b"q"
                + struct.pack("<IIQ", 0, int(GGMLQuantizationType.Q4_K), 0)
            )
            check_bad(
                "q4k_0d.gguf",
                struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 1, 0) + q4k_0d + b"\x00" * 64,
            )
            # 0-D unquantized F32 tensor must succeed and match upstream GGUFReader.
            f32_0d_path = root / "f32_0d.gguf"
            f32_0d_info = (
                struct.pack("<Q", 1)
                + b"s"
                + struct.pack("<IIQ", 0, int(GGMLQuantizationType.F32), 0)
            )
            f32_0d_hdr = struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 1, 0) + f32_0d_info
            pad = (-len(f32_0d_hdr)) % 32
            f32_0d_path.write_bytes(f32_0d_hdr + b"\x00" * pad + struct.pack("<f", 3.5))
            ref_0d = gguf.GGUFReader(str(f32_0d_path))
            with open_gguf(f32_0d_path) as fast_0d:
                self.assertEqual(fast_0d.tensors[0].data.shape, ())
                self.assertTrue(np.array_equal(fast_0d.tensors[0].data, ref_0d.tensors[0].data))

    def test_writer_validation_atomic_rollback_and_raw_field_guards(self) -> None:
        w = FastGGUFWriter(None, "dflash")
        w.add_custom_alignment(np.uint32(64))
        self.assertEqual(w.data_alignment, 64)
        w.add_key_value("general.alignment", np.uint32(64), GGUFValueType.UINT32)
        self.assertEqual(w.data_alignment, 64)

        # Non-string values for STRING / ARRAY[STRING] must raise TypeError, never NUL bytes.
        w_bad_str = FastGGUFWriter(None, "dflash")
        w_bad_str.add_key_value("bad", 5, GGUFValueType.STRING)
        with self.assertRaises(TypeError):
            _write_fast(w_bad_str, [])
        w_bad_arr = FastGGUFWriter(None, "dflash")
        w_bad_arr.add_key_value("bad", [5], GGUFValueType.ARRAY, GGUFValueType.STRING)
        with self.assertRaises(TypeError):
            _write_fast(w_bad_arr, [])

        # Invalid general.alignment updates must fail without poisoning _kv or data_alignment.
        for bad_val, bad_type in (
            (3, GGUFValueType.UINT32),
            (0, GGUFValueType.UINT32),
            (1 << 32, GGUFValueType.UINT32),
            (True, GGUFValueType.UINT32),
            (64, GGUFValueType.INT32),
        ):
            with self.assertRaises(ValueError):
                w.add_key_value("general.alignment", bad_val, bad_type)
            self.assertEqual(w.data_alignment, 64)
        with self.assertRaises(ValueError):
            w.add_custom_alignment(1 << 32)
        self.assertEqual(w.data_alignment, 64)

        # add_raw_field must validate key prefix, framing, trailing bytes, and alignment atomically.
        valid_a = struct.pack("<Q", 1) + b"a" + struct.pack("<II", int(GGUFValueType.UINT32), 7)
        with self.assertRaises(ValueError):
            w.add_raw_field("foo", b"garbage_not_gguf")
        with self.assertRaises(ValueError):
            w.add_raw_field("b", valid_a)
        with self.assertRaises(ValueError):
            w.add_raw_field("a", valid_a + b"\x00")
        with self.assertRaises(TypeError):
            w.add_raw_field("a", cast(Any, 123))
        wrong_key_33 = (
            struct.pack("<Q", 17)
            + b"not.the.alignment"
            + struct.pack("<II", int(GGUFValueType.UINT32), 128)
        )
        with self.assertRaises(ValueError):
            w.add_raw_field("general.alignment", wrong_key_33)
        bad_align_raw = (
            struct.pack("<Q", len("general.alignment"))
            + b"general.alignment"
            + struct.pack("<II", int(GGUFValueType.UINT32), 3)
        )
        with self.assertRaises(ValueError):
            w.add_raw_field("general.alignment", bad_align_raw)
        self.assertEqual(w.data_alignment, 64)

        # Detached copy=True on add_raw_field isolates against caller bytearray mutation.
        mutable = bytearray(valid_a)
        w.add_raw_field("a", mutable)
        mutable[:] = b"\x00" * len(mutable)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "checked.gguf"
            p.write_bytes(_write_fast(w, []))
            with open_gguf(p) as r:
                self.assertEqual(r.alignment, 64)
                self.assertEqual(r.fields["a"].contents(), 7)
                self.assertNotIn("foo", r.fields)
                self.assertNotIn("b", r.fields)

    def test_copy_fields_detaches_from_reader_close_and_source_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "detach.gguf"
            w0 = FastGGUFWriter(None, "dflash")
            w0.add_string("k.s", "original-payload-value")
            w0.add_array("k.toks", ["a", "b", "c", "Ġ中文"])
            w0.add_array("k.ids", [1, 2, 3, 4])
            arr = np.arange(8, dtype=np.float32).reshape(2, 4)
            ref_bytes = _write_fast(w0, [("t", arr, GGMLQuantizationType.F32)])
            path.write_bytes(ref_bytes)

            with open_gguf(path) as reader:
                fw_nocopy = FastGGUFWriter(None, "dflash")
                fw_nocopy.copy_fields(reader, skip={"general.architecture"}, copy=False)
                self.assertEqual(
                    _write_fast(
                        fw_nocopy,
                        [(t.name, t.data, t.tensor_type) for t in reader.tensors],
                    ),
                    ref_bytes,
                )
                del fw_nocopy
                fw_overwrite = FastGGUFWriter(None, "dflash")
                fw_overwrite.copy_fields(reader, skip={"general.architecture"})
                fw_truncate = FastGGUFWriter(None, "dflash")
                fw_truncate.copy_fields(reader, skip={"general.architecture"})
                saved_tensors = [
                    (t.name, np.array(t.data, copy=True), t.tensor_type) for t in reader.tensors
                ]

            resolved = str(path.resolve())
            self.assertNotIn(resolved, Path("/proc/self/maps").read_text(encoding="utf-8"))
            open_fds = [
                os.readlink(entry)
                for entry in Path("/proc/self/fd").iterdir()
                if entry.is_symlink()
            ]
            self.assertNotIn(resolved, open_fds)

            # Overwriting and truncating the source file after close must neither corrupt nor SIGBUS.
            path.write_bytes(b"X" * len(ref_bytes))
            self.assertEqual(_write_fast(fw_overwrite, saved_tensors), ref_bytes)
            path.write_bytes(b"")
            self.assertEqual(_write_fast(fw_truncate, saved_tensors), ref_bytes)

    def test_w1m_gguf_metadata_lazy_legacy_contract_and_setter(self) -> None:
        from bitdraft.model.export import export_w1m
        from bitdraft.model.weights import load_w1m
        from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            raw_snapshot = model.gguf_raw_metadata
            self.assertTrue(len(raw_snapshot) > 0)
            self.assertEqual(model._gguf_metadata, ())
            decoded = dict((k, v) for k, v, _, _ in model.gguf_metadata)
            self.assertEqual(decoded["dflash.block_count"], 1)
            # Re-assigning gguf_metadata clears raw metadata and takes effect in export_w1m.
            model.gguf_metadata = (*model.gguf_metadata, ("custom.tag", "ok", 8, None))
            self.assertEqual(model.gguf_raw_metadata, ())
            out = root / "custom.gguf"
            export_w1m(model, out)
            with open_gguf(out) as r:
                self.assertEqual(r.fields["custom.tag"].contents(), "ok")
            # Directly assigning gguf_raw_metadata clears _gguf_metadata so both agree.
            raw_tag = (
                struct.pack("<Q", len("raw.tag"))
                + b"raw.tag"
                + struct.pack("<IQ", int(GGUFValueType.STRING), 3)
                + b"raw"
            )
            model.gguf_raw_metadata = (*raw_snapshot, ("raw.tag", raw_tag))
            self.assertEqual(model._gguf_metadata, ())
            decoded_after = dict((k, v) for k, v, _, _ in model.gguf_metadata)
            self.assertEqual(decoded_after["raw.tag"], "raw")
            self.assertNotIn("custom.tag", decoded_after)
            out_raw = root / "custom_raw.gguf"
            export_w1m(model, out_raw)
            with open_gguf(out_raw) as r:
                self.assertEqual(r.fields["raw.tag"].contents(), "raw")
                self.assertNotIn("custom.tag", r.fields)

    def test_load_release_bundle_closes_target_gguf_on_error(self) -> None:
        from bitdraft.model.export import export_w1m
        from bitdraft.model.weights import load_w1m
        from bitdraft.wsp.quantize import load_release_bundle
        from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            drafter = root / "drafter.gguf"
            export_w1m(model, drafter)
            bad_target = root / "bad_target.gguf"
            bad_target.write_bytes(_write_fast(FastGGUFWriter(None, "qwen35"), []))
            with self.assertRaisesRegex(ValueError, "target GGUF missing token_embd.weight"):
                load_release_bundle(drafter, target_gguf=bad_target)
            for p in (drafter, bad_target):
                resolved = str(p.resolve())
                self.assertNotIn(resolved, Path("/proc/self/maps").read_text(encoding="utf-8"))
                open_fds = [
                    os.readlink(entry)
                    for entry in Path("/proc/self/fd").iterdir()
                    if entry.is_symlink()
                ]
                self.assertNotIn(resolved, open_fds)

    def test_verify_gguf_and_shortlist_rows_catch_single_bit_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(23)
            head = rng.integers(0, 256, (10, 144), dtype=np.uint8)
            tokens = (1, 4, 7)
            selected = np.ascontiguousarray(head[np.asarray(tokens, dtype=np.int64)])
            out = root / "sl.gguf"
            writer = FastGGUFWriter(None, "dflash")
            writer.add_bool("dflash.component.tied", True)
            writer.add_bool("dflash.vocab_shortlist.rows_only", True)
            writer.add_array("dflash.vocab_shortlist", list(tokens))
            tensors = [
                ExportTensor("token_embd.shortlist", selected, GGMLQuantizationType.Q4_K, "Q4_K")
            ]
            stream_gguf(out, writer, tensors)
            verify_gguf(out, tensors)
            ok = _verify_rows_only(out, tokens, head)
            self.assertEqual(ok["rows_compared"], 3)

            # Flip 1 byte in row 1 (token 4) on disk and verify both validators catch it precisely.
            corrupted = bytearray(out.read_bytes())
            with open_gguf(out) as r:
                self.assertIsNone(r.fields["GGUF.version"].value_offset)
                sl_off = r.fields["dflash.vocab_shortlist"].value_offset
                tied_off = r.fields["dflash.component.tied"].value_offset
                self.assertIsNotNone(sl_off)
                self.assertIsNotNone(tied_off)
                assert tied_off is not None
                self.assertEqual(out.read_bytes()[tied_off : tied_off + 1], b"\x01")
                offset = r.tensors[0].data_offset + 144 + 7
            corrupted[offset] ^= 0x01
            out.write_bytes(bytes(corrupted))
            with self.assertRaisesRegex(ValueError, "GGUF readback verification failed"):
                verify_gguf(out, tensors)
            with self.assertRaisesRegex(
                ValueError, "shortlist-only row 1 differs from export row 4"
            ):
                _verify_rows_only(out, tokens, head)

    def test_wsp_lut_pack_quant_matches_reference_shift_path(self) -> None:
        gen = torch.Generator().manual_seed(31)
        for bits, out_bits in ((2, 2), (2, 4), (3, 3), (3, 4), (4, 4)):
            rows, groups = 16, 4
            scales = torch.randn((rows, groups), generator=gen).half()
            zeros = torch.randn((rows, groups), generator=gen).half()
            packed = torch.randint(
                0, 256, (rows, groups * bits * 16), generator=gen, dtype=torch.uint8
            )
            tensors = {"p_scale": scales, "p_zero": zeros, "p_packed": packed}
            fast = _pack_quant(tensors, "p_", bits, out_bits)

            # Independent reference computation using explicit bit shifts
            affine = torch.stack((scales, zeros), dim=-1).contiguous().view(torch.uint8)
            shifts = torch.arange(8, dtype=torch.uint8)
            codes = ((packed.reshape(rows, groups, bits * 16).unsqueeze(-1) >> shifts) & 1).reshape(
                rows, groups, 128, bits
            )
            planes = (
                (codes.transpose(2, 3).reshape(rows, groups, bits, 16, 8) << shifts)
                .sum(dim=-1, dtype=torch.uint8)
                .reshape(rows, groups, bits * 16)
            )
            if out_bits > bits:
                planes = torch.cat(
                    (
                        planes,
                        torch.zeros((rows, groups, 16 * (out_bits - bits)), dtype=torch.uint8),
                    ),
                    dim=-1,
                )
            ref = torch.cat((affine, planes), dim=-1).reshape(rows, -1)
            self.assertTrue(
                torch.equal(fast, ref), f"mismatch for bits={bits}, out_bits={out_bits}"
            )
