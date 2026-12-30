from __future__ import annotations

import json
import os
import stat
import struct
import sys
from pathlib import Path
from typing import Any, cast

import gguf
import numpy as np
import pytest
from gguf.constants import GGMLQuantizationType, GGUFEndian, GGUFValueType

from bitdraft.cli import main as cli_main
from bitdraft.io import atomic_write_bytes, integer, record, sequence, sha256_bytes, sha256_file
from bitdraft.model.a8 import (
    DERIVED_KEY,
    ROWS_ONLY_KEY,
    SCHEMA,
    SHORTLIST_FROZEN_KEY,
    SHORTLIST_KEY,
    SHORTLIST_SIZE_KEY,
    SHORTLIST_TARGET_TABLE_KEY,
    TIED_KEY,
    WSP_VERSION_KEY,
    export_a8_gguf,
    verify_a8_gguf,
)
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf
from bitdraft.model.shortlist import pack_shortlist_i32


def _write_gguf(
    path: Path,
    kvs: list[tuple[str, object, GGUFValueType, GGUFValueType | None]],
    tensors: list[tuple[str, np.ndarray[Any, Any], GGMLQuantizationType]],
    *,
    endianess: GGUFEndian = GGUFEndian.LITTLE,
    version: int = 3,
) -> Path:
    writer = FastGGUFWriter(None, "dflash", endianess=endianess)
    for key, val, vtype, sub in kvs:
        writer.add_key_value(key, val, vtype, sub)
    for name, arr, qtype in tensors:
        writer.add_tensor(name, arr, raw_dtype=qtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as sink:
        writer.fout = [sink]
        writer.state = gguf.WriterState.EMPTY
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        writer.write_padding(sink, sink.tell())
        for _, arr, _ in tensors:
            raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            sink.write(raw.data.cast("B"))
            writer.write_padding(sink, raw.nbytes)
    if version != 3:
        blob = bytearray(path.read_bytes())
        endian = "<" if endianess == GGUFEndian.LITTLE else ">"
        struct.pack_into(endian + "I", blob, 4, version)
        path.write_bytes(bytes(blob))
    return path


def _synthetic_w1m_parts(
    *,
    layers: int = 2,
    n_embd: int = 256,
    n_ff: int = 256,
    vocab: int = 120,
    mask_id: int = 119,
    gu_bits: int = 4,
    down_bits: int = 8,
    wsp: bool = False,
    clip_as_fp16: bool = False,
    derived_shortlist: bool = False,
    extra_kvs: list[tuple[str, object, GGUFValueType, GGUFValueType | None]] | None = None,
    extra_tensors: list[tuple[str, np.ndarray[Any, Any], GGMLQuantizationType]] | None = None,
) -> tuple[
    list[tuple[str, object, GGUFValueType, GGUFValueType | None]],
    list[tuple[str, np.ndarray[Any, Any], GGMLQuantizationType]],
]:
    declared = sorted(
        f"blk.{i}.ffn_{part}.weight" for i in range(layers) for part in ("gate", "up", "down")
    )
    kvs: list[tuple[str, object, GGUFValueType, GGUFValueType | None]] = [
        ("dflash.block_count", layers, GGUFValueType.UINT32, None),
        ("dflash.embedding_length", n_embd, GGUFValueType.UINT32, None),
        ("dflash.feed_forward_length", n_ff, GGUFValueType.UINT32, None),
        ("dflash.w1ax.version", 2, GGUFValueType.UINT32, None),
        ("dflash.w1ax.activation_bits", 8, GGUFValueType.UINT32, None),
        ("dflash.w1ax.profile", f"ffn{layers * 3}", GGUFValueType.STRING, None),
        ("dflash.w1ax.bit_order", "little", GGUFValueType.STRING, None),
        ("dflash.w1ax.sign_rule", "nonnegative_is_one", GGUFValueType.STRING, None),
        ("dflash.w1ax.scale_rule", "f32_learned_nonnegative", GGUFValueType.STRING, None),
        ("dflash.w1ax.config_hash", "a" * 64, GGUFValueType.STRING, None),
        (TIED_KEY, True, GGUFValueType.BOOL, None),
        ("dflash.w1ax.tensors", declared, GGUFValueType.ARRAY, GGUFValueType.STRING),
        ("tokenizer.ggml.model", "gpt2", GGUFValueType.STRING, None),
        (
            "tokenizer.ggml.tokens",
            [f"tok_{i}" for i in range(vocab)],
            GGUFValueType.ARRAY,
            GGUFValueType.STRING,
        ),
        ("tokenizer.ggml.mask_token_id", mask_id, GGUFValueType.UINT32, None),
    ]
    if derived_shortlist:
        sl_ids = list(range(100))
        kvs.extend(
            [
                (SHORTLIST_KEY, sl_ids, GGUFValueType.ARRAY, GGUFValueType.INT32),
                (SHORTLIST_SIZE_KEY, len(sl_ids), GGUFValueType.UINT32, None),
                (
                    SHORTLIST_FROZEN_KEY,
                    sha256_bytes(pack_shortlist_i32(sl_ids)),
                    GGUFValueType.STRING,
                    None,
                ),
                (ROWS_ONLY_KEY, True, GGUFValueType.BOOL, None),
                (DERIVED_KEY, int(GGMLQuantizationType.Q4_K.value), GGUFValueType.UINT32, None),
                (SHORTLIST_TARGET_TABLE_KEY, "14:" + "b" * 64, GGUFValueType.STRING, None),
            ]
        )
    if wsp:
        kvs.append((WSP_VERSION_KEY, 1, GGUFValueType.UINT32, None))

    tensors: list[tuple[str, np.ndarray[Any, Any], GGMLQuantizationType]] = []
    if wsp:
        tensors.append(
            ("fc.weight", np.full((n_embd, 16), 5, dtype=np.int8), GGMLQuantizationType.I8)
        )
        for layer in range(layers):
            for part in ("q", "k", "v", "output"):
                tensors.append(
                    (
                        f"blk.{layer}.attn_{part}.weight",
                        np.full((n_embd, 16), layer + 1, dtype=np.int8),
                        GGMLQuantizationType.I8,
                    )
                )
    else:
        tensors.append(
            ("fc.weight", np.zeros((n_embd, n_embd), dtype=np.float32), GGMLQuantizationType.F32)
        )

    if not derived_shortlist:
        q4_bytes = np.zeros((vocab, (n_embd // 256) * 144), dtype=np.uint8)
        tensors.append(("output.weight", q4_bytes, GGMLQuantizationType.Q4_K))

    for layer in range(layers):
        for part in ("gate", "up", "down"):
            base = f"blk.{layer}.ffn_{part}"
            bits = down_bits if part == "down" else gu_bits
            kvs.append((base + ".w1ax.bits", bits, GGUFValueType.UINT32, None))
            kvs.append((base + ".w1ax.mode", 2, GGUFValueType.UINT32, None))
            clip_val = 1.5 + layer * 0.25
            if clip_as_fp16:
                u16 = struct.unpack("<H", struct.pack("<e", clip_val))[0]
                kvs.append((base + ".w1ax.clip", int(u16), GGUFValueType.UINT16, None))
            else:
                kvs.append((base + ".w1ax.clip", clip_val, GGUFValueType.FLOAT32, None))
            k, rows = (n_ff, n_embd) if part == "down" else (n_embd, n_ff)
            tensors.append(
                (
                    base + ".w1a1_packed",
                    np.full((rows, k // 32), layer + 1, dtype=np.int32),
                    GGMLQuantizationType.I32,
                )
            )
            tensors.append(
                (base + ".w1a1_scale", np.ones((rows,), dtype=np.float32), GGMLQuantizationType.F32)
            )
            tensors.append(
                (
                    base + ".w1ax_midpoint",
                    np.zeros((rows,), dtype=np.float16),
                    GGMLQuantizationType.F16,
                )
            )
            if part != "up":
                tensors.append(
                    (base + ".w1ax_gain", np.ones((k,), dtype=np.float32), GGMLQuantizationType.F32)
                )

    if extra_kvs:
        kvs.extend(extra_kvs)
    if extra_tensors:
        tensors.extend(extra_tensors)
    return kvs, tensors


def _make_fake_expand(tmp_path: Path, *, fail: bool = False) -> Path:
    script = tmp_path / ("fake-expand-fail" if fail else "fake-expand")
    if fail:
        body = f"#!{sys.executable}\nimport sys\nsys.stderr.write('forced expand failure\\n')\nsys.exit(1)\n"
    else:
        repo_root = str(Path(__file__).resolve().parents[1])
        body = f"""#!{sys.executable}
import sys
from pathlib import Path
sys.path.insert(0, {repo_root!r})
import gguf, numpy as np
from gguf.constants import GGMLQuantizationType
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf

src_p, dst_p = Path(sys.argv[1]), Path(sys.argv[2])
if dst_p.exists():
    sys.stderr.write("output exists\\n")
    sys.exit(1)
with open_gguf(src_p) as r:
    if "dflash.wsp.version" not in r.fields:
        sys.stderr.write("not wsp\\n")
        sys.exit(1)
    w = FastGGUFWriter(None, "dflash")
    w.copy_fields(r, skip={{"general.architecture", "dflash.wsp.version"}})
    expanded, payloads = 0, []
    for t in r.tensors:
        if t.tensor_type == GGMLQuantizationType.I8:
            arr = t.data.astype(np.float32)
            w.add_tensor(t.name, arr, raw_dtype=GGMLQuantizationType.F32)
            payloads.append(np.ascontiguousarray(arr).view(np.uint8).reshape(-1))
            expanded += 1
        else:
            arr = np.ascontiguousarray(t.data)
            w.add_tensor(t.name, arr, raw_dtype=t.tensor_type)
            payloads.append(arr.view(np.uint8).reshape(-1))
    with dst_p.open("wb") as out:
        w.fout = [out]
        w.state = gguf.WriterState.EMPTY
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        w.write_padding(out, out.tell())
        for buf in payloads:
            out.write(buf.data.cast("B"))
            w.write_padding(out, buf.nbytes)
print(f"{{expanded}} matrices expanded")
"""
    script.write_text(body, encoding="utf-8")
    os.chmod(script, 0o755)
    return script


def _replace_kv(
    kvs: list[tuple[str, object, GGUFValueType, GGUFValueType | None]],
    key: str,
    val: object,
    vtype: GGUFValueType | None = None,
    sub: GGUFValueType | None = None,
) -> list[tuple[str, object, GGUFValueType, GGUFValueType | None]]:
    return [
        (k, val, vtype or vt, sub if vtype is not None else st) if k == key else (k, v, vt, st)
        for k, v, vt, st in kvs
    ]


def test_export_and_verify_w1m_preserves_shortlist_guard_and_v2_header(tmp_path: Path) -> None:
    kvs, tensors = _synthetic_w1m_parts(
        layers=2, gu_bits=4, clip_as_fp16=True, derived_shortlist=True
    )
    src = _write_gguf(tmp_path / "src-w1m.gguf", kvs, tensors, version=2)
    src_sha_before = sha256_file(src)
    dst = tmp_path / "out" / "dst-a8.gguf"

    receipt = export_a8_gguf(src, dst)
    assert receipt["schema"] == SCHEMA
    assert receipt["verified"] is True
    assert receipt["mode"] == "paired"
    assert receipt["package_kind"] == "w1m"
    assert receipt["vocab_mode"] == "derived"
    assert receipt["layers"] == 2
    assert receipt["differing_bytes"] == 4
    assert receipt["payload_byte_identical"] is True
    assert receipt["shortlist_size"] == 100
    assert receipt["rows_only"] is True
    assert receipt["derived_type"] == 12
    assert receipt["target_table"] == "14:" + "b" * 64
    assert receipt["w1ax_config_hash"] == "a" * 64
    assert record(receipt["output"])["path"] == str(dst.resolve())
    assert sha256_file(src) == src_sha_before
    with open_gguf(dst) as r:
        assert r.fields["GGUF.version"].contents() == 2

    standalone = verify_a8_gguf(dst)
    assert standalone["mode"] == "standalone" and standalone["source"] is None
    assert record(standalone["output"])["sha256"] == record(receipt["output"])["sha256"]
    assert verify_a8_gguf(dst, source_gguf=src) == receipt


def test_export_and_verify_wsp_with_expand_binary(tmp_path: Path) -> None:
    kvs, tensors = _synthetic_w1m_parts(layers=2, gu_bits=4, wsp=True)
    src = _write_gguf(tmp_path / "src-wsp.gguf", kvs, tensors)
    dst = tmp_path / "dst-wsp-a8.gguf"
    expand_ok = _make_fake_expand(tmp_path, fail=False)
    expand_fail = _make_fake_expand(tmp_path, fail=True)

    receipt = export_a8_gguf(src, dst, expand_binary=expand_ok)
    assert receipt["package_kind"] == "wsp"
    assert receipt["wsp_version"] == 1
    assert receipt["differing_bytes"] == 4
    cpp = record(receipt["cpp_expand"])
    assert cpp["expanded_payload_byte_identical"] is True
    assert cpp["expanded_differing_bytes"] == 4
    assert "9 matrices expanded" in str(cpp["expand_stdout"])

    standalone = verify_a8_gguf(dst, expand_binary=expand_ok)
    assert (
        record(standalone["cpp_expand"])["expanded_payload_sha256"]
        == cpp["expanded_payload_sha256"]
    )

    blocked = tmp_path / "blocked.gguf"
    with pytest.raises(ValueError, match="WSP expand failed"):
        export_a8_gguf(src, blocked, expand_binary=expand_fail)
    assert not blocked.exists()

    non_exec = tmp_path / "not-exec"
    non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(non_exec, stat.S_IRUSR | stat.S_IWUSR)
    with pytest.raises(ValueError, match="not executable"):
        export_a8_gguf(src, blocked, expand_binary=non_exec)

    w1m_src = _write_gguf(tmp_path / "w1m.gguf", *_synthetic_w1m_parts(layers=1, gu_bits=4))
    with pytest.raises(ValueError, match="requires a WSP v1 GGUF"):
        export_a8_gguf(w1m_src, blocked, expand_binary=expand_ok)


def test_file_safety_and_overwrite_refusals(tmp_path: Path) -> None:
    src = _write_gguf(tmp_path / "src.gguf", *_synthetic_w1m_parts(layers=1, gu_bits=4))
    dst = tmp_path / "dst.gguf"

    with pytest.raises(ValueError, match="in-place edit refused"):
        export_a8_gguf(src, src, overwrite=True)
    hardlink = tmp_path / "hardlink.gguf"
    os.link(src, hardlink)
    with pytest.raises(ValueError, match="in-place edit refused"):
        export_a8_gguf(src, hardlink, overwrite=True)
    broken_link = tmp_path / "broken-link.gguf"
    broken_link.symlink_to(tmp_path / "nonexistent.gguf")
    with pytest.raises(ValueError, match="symlink"):
        export_a8_gguf(src, broken_link, overwrite=True)
    out_dir = tmp_path / "dir-as-out"
    out_dir.mkdir()
    with pytest.raises(ValueError, match="directory"):
        export_a8_gguf(src, out_dir, overwrite=True)

    export_a8_gguf(src, dst)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        export_a8_gguf(src, dst)
    assert export_a8_gguf(src, dst, overwrite=True)["verified"] is True

    with pytest.raises(ValueError, match="distinct files"):
        verify_a8_gguf(dst, source_gguf=dst)
    with pytest.raises(ValueError, match="missing GGUF"):
        verify_a8_gguf(dst, source_gguf=tmp_path / "missing.gguf")
    with pytest.raises(ValueError, match="expected regular GGUF"):
        verify_a8_gguf(out_dir)


def test_contract_and_tamper_refusals(tmp_path: Path) -> None:
    already_a8 = _write_gguf(tmp_path / "a8.gguf", *_synthetic_w1m_parts(layers=2, gu_bits=8))
    with pytest.raises(ValueError, match="already 8"):
        export_a8_gguf(already_a8, tmp_path / "double.gguf")
    assert verify_a8_gguf(already_a8)["verified"] is True

    bad_down = _write_gguf(
        tmp_path / "bad-down.gguf", *_synthetic_w1m_parts(layers=1, gu_bits=4, down_bits=4)
    )
    with pytest.raises(ValueError, match="ffn_down.w1ax.bits == 8"):
        export_a8_gguf(bad_down, tmp_path / "bad-down-out.gguf")

    kvs, tensors = _synthetic_w1m_parts(layers=1, gu_bits=4)
    bad_clip = _write_gguf(
        tmp_path / "bad-clip.gguf", _replace_kv(kvs, "blk.0.ffn_up.w1ax.clip", 2.5), tensors
    )
    with pytest.raises(ValueError, match="gate/up metadata mismatch"):
        export_a8_gguf(bad_clip, tmp_path / "bad-clip-out.gguf")

    neg_zero_kvs = _replace_kv(
        _replace_kv(
            _replace_kv(
                _replace_kv(kvs, "blk.0.ffn_gate.w1ax.mode", 0),
                "blk.0.ffn_up.w1ax.mode",
                0,
            ),
            "blk.0.ffn_gate.w1ax.clip",
            0.0,
        ),
        "blk.0.ffn_up.w1ax.clip",
        -0.0,
    )
    neg_zero = _write_gguf(tmp_path / "neg-zero.gguf", neg_zero_kvs, tensors)
    with pytest.raises(ValueError, match="gate/up metadata mismatch"):
        export_a8_gguf(neg_zero, tmp_path / "neg-zero-out.gguf")

    for name, mod_kvs, mod_tensors, pattern in (
        (
            "v1.gguf",
            _replace_kv(kvs, "dflash.w1ax.version", 1),
            tensors,
            "dflash.w1ax.version == 2",
        ),
        (
            "no-cfg.gguf",
            [kv for kv in kvs if kv[0] != "dflash.w1ax.config_hash"],
            tensors,
            "config_hash",
        ),
        (
            "ws-cfg.gguf",
            _replace_kv(kvs, "dflash.w1ax.config_hash", "   "),
            tensors,
            "config_hash",
        ),
        (
            "untied.gguf",
            _replace_kv(kvs, TIED_KEY, False),
            tensors,
            "dflash.component.tied",
        ),
        (
            "no-mask.gguf",
            [kv for kv in kvs if kv[0] != "tokenizer.ggml.mask_token_id"],
            tensors,
            "mask_token_id",
        ),
        (
            "nan-clip.gguf",
            _replace_kv(
                _replace_kv(kvs, "blk.0.ffn_gate.w1ax.clip", float("nan")),
                "blk.0.ffn_up.w1ax.clip",
                float("nan"),
            ),
            tensors,
            "invalid quantizer clip bound",
        ),
        (
            "dense.gguf",
            kvs,
            [
                *tensors,
                (
                    "blk.0.ffn_gate.weight",
                    np.zeros((256, 256), dtype=np.float32),
                    GGMLQuantizationType.F32,
                ),
            ],
            "unpacked dense FFN tensor",
        ),
        (
            "up-gain.gguf",
            kvs,
            [
                *tensors,
                (
                    "blk.0.ffn_up.w1ax_gain",
                    np.ones((256,), dtype=np.float32),
                    GGMLQuantizationType.F32,
                ),
            ],
            "unexpected gain tensor",
        ),
        (
            "d2t.gguf",
            kvs,
            [*tensors, ("d2t", np.zeros((16,), dtype=np.int32), GGMLQuantizationType.I32)],
            "incompatible tensor",
        ),
    ):
        p = _write_gguf(tmp_path / name, mod_kvs, mod_tensors)
        with pytest.raises(ValueError, match=pattern):
            export_a8_gguf(p, tmp_path / f"out-{name}")

    wsp_kvs, wsp_tensors = _synthetic_w1m_parts(layers=1, gu_bits=4, wsp=True)
    stray_i8 = _write_gguf(
        tmp_path / "stray-i8.gguf",
        [kv for kv in wsp_kvs if kv[0] != WSP_VERSION_KEY],
        wsp_tensors,
    )
    with pytest.raises(ValueError, match="unexpected I8 tensor"):
        export_a8_gguf(stray_i8, tmp_path / "stray-i8-out.gguf")

    # Ensure non-zero alignment padding before data_offset so tampering the padding byte is deterministic.
    pad_kvs = [*kvs, ("custom.pad_probe", "x", GGUFValueType.STRING, None)]
    src = _write_gguf(tmp_path / "good-src.gguf", pad_kvs, tensors)
    good_a8 = tmp_path / "good-a8.gguf"
    receipt = export_a8_gguf(src, good_a8)

    tampered_payload = tmp_path / "tampered-payload.gguf"
    raw = bytearray(good_a8.read_bytes())
    raw[-1] ^= 0x01
    tampered_payload.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="unexpected byte diff"):
        verify_a8_gguf(tampered_payload, source_gguf=src)

    # Large mismatched payload (> max_diffs differing bytes) fails fast with bounded memory.
    mass_diff = tmp_path / "mass-diff-payload.gguf"
    raw_mass = bytearray(good_a8.read_bytes())
    data_offset = integer(receipt["data_offset"])
    for pos in range(data_offset, min(len(raw_mass), data_offset + 256)):
        raw_mass[pos] ^= 0xFF
    mass_diff.write_bytes(bytes(raw_mass))
    with pytest.raises(ValueError, match="more than 64 bytes differ"):
        verify_a8_gguf(mass_diff, source_gguf=src)

    tampered_meta = tmp_path / "tampered-meta.gguf"
    raw_meta = bytearray(good_a8.read_bytes())
    idx = raw_meta.index(b"a" * 64)
    raw_meta[idx] = ord("f")
    tampered_meta.write_bytes(bytes(raw_meta))
    with pytest.raises(ValueError, match="unexpected metadata/header byte diff"):
        verify_a8_gguf(tampered_meta, source_gguf=src)

    assert good_a8.read_bytes()[data_offset - 1] == 0
    tampered_pad = tmp_path / "tampered-pad.gguf"
    raw_pad = bytearray(good_a8.read_bytes())
    raw_pad[data_offset - 1] ^= 0xFF
    tampered_pad.write_bytes(bytes(raw_pad))
    with pytest.raises(ValueError, match="unexpected metadata/header byte diff"):
        verify_a8_gguf(tampered_pad, source_gguf=src)


def test_truncated_tensors_and_binary_guards_fail_closed(tmp_path: Path) -> None:
    # Truncated scalar (I32) and quantized (Q4_K) tensor payloads must fail closed on both export and verify.
    for derived_flag, label in ((False, "q4k-head"), (True, "i32-ffn")):
        src = _write_gguf(
            tmp_path / f"trunc-{label}-a4.gguf",
            *_synthetic_w1m_parts(layers=1, gu_bits=4, derived_shortlist=derived_flag),
        )
        a8_ok = tmp_path / f"trunc-{label}-a8.gguf"
        export_a8_gguf(src, a8_ok)

        trunc_a4 = tmp_path / f"trunc-{label}-a4-cut.gguf"
        trunc_a4.write_bytes(src.read_bytes()[:-1])
        with pytest.raises(ValueError, match="extends past EOF"):
            export_a8_gguf(trunc_a4, tmp_path / f"never-{label}.gguf")

        trunc_a8 = tmp_path / f"trunc-{label}-a8-cut.gguf"
        trunc_a8.write_bytes(a8_ok.read_bytes()[:-1])
        with pytest.raises(ValueError, match="extends past EOF"):
            verify_a8_gguf(trunc_a8)

    # Non-canonical bool bytes (0x02) on validated bool keys must fail closed.
    der_a8 = _write_gguf(
        tmp_path / "bool-a8.gguf",
        *_synthetic_w1m_parts(layers=1, gu_bits=8, derived_shortlist=True),
    )
    with open_gguf(der_a8) as r:
        tied_off = r.fields[TIED_KEY].value_offset
        rows_off = r.fields[ROWS_ONLY_KEY].value_offset
    assert tied_off is not None and rows_off is not None
    for name, off in (("bad-tied-bool.gguf", tied_off), ("bad-rows-bool.gguf", rows_off)):
        blob = bytearray(der_a8.read_bytes())
        blob[off] = 2
        p = tmp_path / name
        p.write_bytes(bytes(blob))
        with pytest.raises(ValueError, match="invalid GGUF bool"):
            verify_a8_gguf(p)

    # Big-endian GGUF refused before <I byte patching.
    be_a4 = _write_gguf(
        tmp_path / "be-a4.gguf",
        *_synthetic_w1m_parts(layers=1, gu_bits=4),
        endianess=GGUFEndian.BIG,
    )
    with pytest.raises(ValueError, match="big-endian"):
        export_a8_gguf(be_a4, tmp_path / "be-out.gguf")

    # Duplicate KV key (KeyError from FastGGUFReader) maps cleanly to ValueError.
    dup_kv = tmp_path / "dup-kv.gguf"
    kv_blob = struct.pack("<Q", 1) + b"k" + struct.pack("<II", int(GGUFValueType.UINT32), 1)
    dup_kv.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + kv_blob + kv_blob)
    with pytest.raises(ValueError, match="malformed GGUF header"):
        verify_a8_gguf(dup_kv)

    # 0-tensor alignment padding truncation and unaligned tensor offset fail closed.
    zero_pad_trunc = tmp_path / "zero-pad-trunc.gguf"
    zero_pad_trunc.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
    with pytest.raises(ValueError, match="alignment padding exceeds file size"):
        verify_a8_gguf(zero_pad_trunc)

    unaligned = tmp_path / "unaligned-tensor.gguf"
    t_info = struct.pack("<Q", 1) + b"x" + struct.pack("<IQQIQ", 2, 1, 1, 0, 1)
    hdr_body = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + t_info
    pad = (-len(hdr_body)) % 32
    unaligned.write_bytes(hdr_body + b"\x00" * pad + b"\x00" * 64)
    with pytest.raises(ValueError, match="unaligned tensor offset"):
        verify_a8_gguf(unaligned)


def test_cross_contract_shortlist_and_partial_wsp_fail_closed(tmp_path: Path) -> None:
    # Gap 1: malformed shortlist / target_table / no_vocab must fail closed in a8-verify and a8-export.
    der_kvs, der_tensors = _synthetic_w1m_parts(layers=1, gu_bits=8, derived_shortlist=True)
    for name, mod_kvs, pattern in (
        (
            "u32-sl.gguf",
            _replace_kv(
                der_kvs, SHORTLIST_KEY, list(range(100)), GGUFValueType.ARRAY, GGUFValueType.UINT32
            ),
            "INT32 array",
        ),
        (
            "bad-tt-name.gguf",
            _replace_kv(der_kvs, SHORTLIST_TARGET_TABLE_KEY, "Q6_K:" + "b" * 64),
            "target_table",
        ),
        (
            "bad-tt-hole.gguf",
            _replace_kv(der_kvs, SHORTLIST_TARGET_TABLE_KEY, "4:" + "b" * 64),
            "unknown ggml_type",
        ),
        (
            "bad-tt-upper.gguf",
            _replace_kv(der_kvs, SHORTLIST_TARGET_TABLE_KEY, "14:" + "B" * 64),
            "target_table",
        ),
        (
            "no-vocab.gguf",
            _replace_kv(der_kvs, "tokenizer.ggml.model", "no_vocab"),
            "no_vocab",
        ),
        (
            "bad-frozen-sha.gguf",
            _replace_kv(der_kvs, SHORTLIST_FROZEN_KEY, "0" * 64),
            "frozen_sha256",
        ),
    ):
        p = _write_gguf(tmp_path / name, mod_kvs, der_tensors)
        with pytest.raises(ValueError, match=pattern):
            verify_a8_gguf(p)

    # target_table or derived_type without rows_only=True must fail closed.
    full_kvs, full_tensors = _synthetic_w1m_parts(layers=1, gu_bits=8, derived_shortlist=False)
    sl_ids = list(range(100))
    sl_base = [
        *full_kvs,
        (SHORTLIST_KEY, sl_ids, GGUFValueType.ARRAY, GGUFValueType.INT32),
        (SHORTLIST_SIZE_KEY, len(sl_ids), GGUFValueType.UINT32, None),
    ]
    tt_no_rows = _write_gguf(
        tmp_path / "tt-no-rows.gguf",
        [*sl_base, (SHORTLIST_TARGET_TABLE_KEY, "14:" + "b" * 64, GGUFValueType.STRING, None)],
        full_tensors,
    )
    with pytest.raises(ValueError, match="target_table requires rows_only"):
        verify_a8_gguf(tt_no_rows)

    der_no_rows = _write_gguf(
        tmp_path / "der-no-rows.gguf",
        [*sl_base, (DERIVED_KEY, 12, GGUFValueType.UINT32, None)],
        full_tensors,
    )
    with pytest.raises(ValueError, match="derived_type requires rows_only"):
        verify_a8_gguf(der_no_rows)

    # Gap 2: partial WSP (missing fc.weight or an attn matrix as I8) fails closed without --expand-binary.
    wsp_kvs, wsp_tensors = _synthetic_w1m_parts(layers=1, gu_bits=4, wsp=True)
    partial_no_fc = [
        (
            ("fc.weight", np.zeros((256, 256), dtype=np.float32), GGMLQuantizationType.F32)
            if name == "fc.weight"
            else (name, arr, qt)
        )
        for name, arr, qt in wsp_tensors
    ]
    partial_fc_path = _write_gguf(tmp_path / "partial-wsp-fc.gguf", wsp_kvs, partial_no_fc)
    with pytest.raises(ValueError, match="incomplete WSP v1 GGUF"):
        export_a8_gguf(partial_fc_path, tmp_path / "partial-fc-out.gguf")

    partial_no_k = [
        (
            (name, np.zeros((256, 256), dtype=np.float32), GGMLQuantizationType.F32)
            if name == "blk.0.attn_k.weight"
            else (name, arr, qt)
        )
        for name, arr, qt in wsp_tensors
    ]
    partial_k_path = _write_gguf(tmp_path / "partial-wsp-k.gguf", wsp_kvs, partial_no_k)
    with pytest.raises(ValueError, match="incomplete WSP v1 GGUF"):
        export_a8_gguf(partial_k_path, tmp_path / "partial-k-out.gguf")


def test_cli_a8_export_and_verify_dispatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = _write_gguf(
        tmp_path / "cli-src.gguf", *_synthetic_w1m_parts(layers=2, gu_bits=4, wsp=True)
    )
    dst = tmp_path / "cli-dst.gguf"
    expand = _make_fake_expand(tmp_path)

    assert cli_main(["a8-export", str(src), str(dst), "--expand-binary", str(expand)]) == 0
    exp_out = record(json.loads(capsys.readouterr().out))
    assert exp_out["verified"] is True
    assert exp_out["differing_bytes"] == 4
    assert len(sequence(exp_out["target_keys"])) == 4

    assert (
        cli_main(["a8-verify", str(dst), "--source", str(src), "--expand-binary", str(expand)]) == 0
    )
    assert record(json.loads(capsys.readouterr().out)) == exp_out

    assert cli_main(["a8-verify", str(dst)]) == 0
    assert record(json.loads(capsys.readouterr().out))["mode"] == "standalone"


@pytest.mark.numerical
def test_unified_w1ax_validation_across_shortlist_wsp_and_quantize(tmp_path: Path) -> None:
    import torch

    from bitdraft.io import read_json
    from bitdraft.model.export import ExportTensor, export_w1m, stream_gguf
    from bitdraft.model.shortlist import build_shortlist, verify_shortlist_gguf
    from bitdraft.model.weights import NativeArray, load_w1m
    from bitdraft.wsp.export import export_wsp_gguf, verify_wsp_gguf
    from bitdraft.wsp.quantize import (
        build_fc_package,
        build_joint_package,
        collect_activations,
        collect_hessians,
        load_release_bundle,
    )
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    geom = tiny_geometry(layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128)
    inputs = make_tiny_inputs(tmp_path, geometry=geom, vocab=32, mask=31, records=1)
    base_w1m = tmp_path / "base-w1m.gguf"
    export_w1m(load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), base_w1m)
    sl_i32 = tmp_path / "frozen.i32"
    atomic_write_bytes(sl_i32, pack_shortlist_i32([0, 2, 5, 9, 15, 20]))

    def _rewrite(
        src_path: Path,
        dst_path: Path,
        *,
        skip: set[str],
        extra: list[tuple[str, object, GGUFValueType]],
    ) -> Path:
        with open_gguf(src_path) as r:
            w = FastGGUFWriter(None, "dflash")
            w.copy_fields(r, skip={"general.architecture", *skip})
            for k, v, vt in extra:
                w.add_key_value(k, v, vt)
            tensors = [
                ExportTensor(
                    t.name,
                    cast(NativeArray, np.ascontiguousarray(t.data)),
                    t.tensor_type,
                    t.tensor_type.name,
                )
                for t in r.tensors
            ]
        stream_gguf(dst_path, w, tensors)
        return dst_path

    raw_meta = inputs.corpus.parent / Path(
        str(record(record(sequence(read_json(inputs.corpus)["records"])[0])["metadata"])["path"])
    )
    bundle_ok = load_release_bundle(base_w1m, target_gguf=inputs.vocabulary)
    cpu = torch.device("cpu")
    hessians, _ = collect_hessians(bundle_ok, [raw_meta], cpu, max_tokens_per_capture=32)
    fc_pkg = build_fc_package(
        tmp_path / "fc-pkg", bundle_ok, hessians, cpu, raw_captures=[raw_meta], name="fc"
    )
    act_stats, _ = collect_activations(
        bundle_ok, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
    )
    pkg = build_joint_package(
        tmp_path / "pkg",
        bundle_ok,
        act_stats,
        [raw_meta],
        cpu,
        fc_package=fc_pkg,
        v0_head5_int4=False,
        slots=4,
        name="tiny",
    )

    # 0. Corpus shortlist with fewer distinct labels than requested --size must stay self-consistent across all verifiers.
    small_sl_dir = tmp_path / "small-corpus-sl"
    small_rec = build_shortlist(
        base_w1m, inputs.corpus, small_sl_dir, size=1000, rows_only=True, derived=True
    )
    small_rows = int(str(small_rec["rows"]))
    assert small_rows < 1000
    small_der = small_sl_dir / "drafter-shortlist-derived.gguf"
    with open_gguf(small_der) as r:
        assert r.fields[SHORTLIST_SIZE_KEY].contents() == small_rows
    verify_shortlist_gguf(small_der, source_path=base_w1m)
    small_der_a8 = tmp_path / "small-corpus-a8.gguf"
    export_a8_gguf(small_der, small_der_a8)
    verify_a8_gguf(small_der_a8, source_gguf=small_der)
    small_der_wsp = tmp_path / "small-corpus-wsp.gguf"
    export_wsp_gguf(small_der, pkg, small_der_wsp)
    verify_wsp_gguf(small_der_wsp, small_der, pkg, target_vocab_size=32)

    # 1. Valid FP16 UINT16 clip decodes identically across shortlist, wsp, a8, and load_release_bundle.
    fp16_u16 = int(struct.unpack("<H", struct.pack("<e", 1.5))[0])
    fp16_w1m = _rewrite(
        base_w1m,
        tmp_path / "fp16-w1m.gguf",
        skip={"blk.0.ffn_gate.w1ax.clip", "blk.0.ffn_up.w1ax.clip"},
        extra=[
            ("blk.0.ffn_gate.w1ax.clip", fp16_u16, GGUFValueType.UINT16),
            ("blk.0.ffn_up.w1ax.clip", fp16_u16, GGUFValueType.UINT16),
        ],
    )
    fp16_bundle = load_release_bundle(fp16_w1m, target_gguf=inputs.vocabulary)
    assert fp16_bundle.ffn_layers[0].gu_clip == pytest.approx(1.5)
    build_shortlist(
        fp16_w1m,
        None,
        tmp_path / "fp16-sl",
        rows_only=False,
        derived=True,
        shortlist_i32=sl_i32,
        full=False,
    )
    verify_shortlist_gguf(
        tmp_path / "fp16-sl" / "drafter-shortlist-derived.gguf", source_path=fp16_w1m
    )
    fp16_wsp = tmp_path / "fp16-wsp.gguf"
    export_wsp_gguf(fp16_w1m, pkg, fp16_wsp)
    verify_wsp_gguf(fp16_wsp, fp16_w1m, pkg)
    export_a8_gguf(fp16_w1m, tmp_path / "fp16-a8.gguf")

    # 2. Cross-contract W1Ax errors fail closed across shortlist, wsp/export, and wsp/quantize.
    neg_zero = _rewrite(
        base_w1m,
        tmp_path / "neg-zero.gguf",
        skip={
            "blk.0.ffn_gate.w1ax.mode",
            "blk.0.ffn_up.w1ax.mode",
            "blk.0.ffn_gate.w1ax.clip",
            "blk.0.ffn_up.w1ax.clip",
        },
        extra=[
            ("blk.0.ffn_gate.w1ax.mode", 0, GGUFValueType.UINT32),
            ("blk.0.ffn_up.w1ax.mode", 0, GGUFValueType.UINT32),
            ("blk.0.ffn_gate.w1ax.clip", 0.0, GGUFValueType.FLOAT32),
            ("blk.0.ffn_up.w1ax.clip", -0.0, GGUFValueType.FLOAT32),
        ],
    )
    bad_mode = _rewrite(
        base_w1m,
        tmp_path / "bad-mode.gguf",
        skip={"blk.0.ffn_up.w1ax.mode"},
        extra=[("blk.0.ffn_up.w1ax.mode", 1, GGUFValueType.UINT32)],
    )
    missing_up = _rewrite(
        base_w1m, tmp_path / "missing-up.gguf", skip={"blk.0.ffn_up.w1ax.bits"}, extra=[]
    )
    bad_down_bits = _rewrite(
        base_w1m,
        tmp_path / "bad-down.gguf",
        skip={"blk.0.ffn_down.w1ax.bits"},
        extra=[("blk.0.ffn_down.w1ax.bits", 3, GGUFValueType.UINT32)],
    )
    for bad_path in (neg_zero, bad_mode, missing_up, bad_down_bits):
        with pytest.raises(ValueError):
            build_shortlist(bad_path, None, tmp_path / f"sl-{bad_path.stem}", shortlist_i32=sl_i32)
        with pytest.raises(ValueError):
            export_wsp_gguf(bad_path, pkg, tmp_path / f"wsp-{bad_path.stem}.gguf")
        with pytest.raises(ValueError):
            load_release_bundle(bad_path, target_gguf=inputs.vocabulary)

    # verify_wsp_gguf also enforces W1Ax v2 on the compact WSP output itself.
    bad_compact_wsp = _rewrite(
        fp16_wsp,
        tmp_path / "bad-compact-wsp.gguf",
        skip={"blk.0.ffn_up.w1ax.mode"},
        extra=[("blk.0.ffn_up.w1ax.mode", 1, GGUFValueType.UINT32)],
    )
    with pytest.raises(ValueError, match="gate/up metadata mismatch"):
        verify_wsp_gguf(bad_compact_wsp, fp16_w1m, pkg)


@pytest.mark.numerical
def test_full_stack_commutativity_and_all_three_verifiers(tmp_path: Path) -> None:
    import torch

    from bitdraft.io import read_json
    from bitdraft.model.export import export_w1m
    from bitdraft.model.shortlist import build_shortlist, verify_shortlist_gguf
    from bitdraft.model.weights import load_w1m
    from bitdraft.wsp.export import export_wsp_gguf, verify_wsp_gguf
    from bitdraft.wsp.quantize import (
        build_fc_package,
        build_joint_package,
        collect_activations,
        collect_hessians,
        load_release_bundle,
    )
    from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry

    geom = tiny_geometry(layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128)
    inputs = make_tiny_inputs(tmp_path, geometry=geom, vocab=32, mask=31, records=1)
    model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)

    base_w1m = tmp_path / "base-w1m.gguf"
    export_w1m(model, base_w1m)
    with open_gguf(base_w1m) as r:
        assert r.fields["blk.0.ffn_gate.w1ax.bits"].contents() == 4
        assert r.fields["blk.0.ffn_up.w1ax.bits"].contents() == 4
        assert r.fields["blk.0.ffn_down.w1ax.bits"].contents() == 8

    sl_i32 = tmp_path / "frozen.i32"
    atomic_write_bytes(sl_i32, pack_shortlist_i32([0, 2, 5, 9, 15, 20]))

    # Build a full 1 + 4*L (5-matrix) WSP package including fc.weight.
    raw_meta = inputs.corpus.parent / Path(
        str(record(record(sequence(read_json(inputs.corpus)["records"])[0])["metadata"])["path"])
    )
    cpu = torch.device("cpu")
    bundle = load_release_bundle(base_w1m, target_gguf=inputs.vocabulary)
    hessians, _ = collect_hessians(bundle, [raw_meta], cpu, max_tokens_per_capture=32)
    fc_pkg = build_fc_package(
        tmp_path / "fc-pkg", bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
    )
    act_stats, _ = collect_activations(
        bundle, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
    )
    pkg = build_joint_package(
        tmp_path / "joint-pkg",
        bundle,
        act_stats,
        [raw_meta],
        cpu,
        fc_package=fc_pkg,
        v0_head5_int4=False,
        slots=4,
        name="full-wsp",
    )

    # Path 1: w1m -> a8 -> shortlist --derived --target -> wsp
    w1m_a8 = tmp_path / "w1m-a8.gguf"
    export_a8_gguf(base_w1m, w1m_a8)
    build_shortlist(
        w1m_a8,
        None,
        tmp_path / "p1-sl",
        rows_only=False,
        derived=True,
        shortlist_i32=sl_i32,
        full=False,
        target_path=inputs.vocabulary,
    )
    w1m_a8_der = tmp_path / "p1-sl" / "drafter-shortlist-derived.gguf"
    wsp_a8_der_p1 = tmp_path / "p1-wsp-a8-derived.gguf"
    export_wsp_gguf(w1m_a8_der, pkg, wsp_a8_der_p1)

    # Path 2: w1m -> shortlist --derived --target -> wsp -> a8
    build_shortlist(
        base_w1m,
        None,
        tmp_path / "p2-sl",
        rows_only=False,
        derived=True,
        shortlist_i32=sl_i32,
        full=False,
        target_path=inputs.vocabulary,
    )
    w1m_a4_der = tmp_path / "p2-sl" / "drafter-shortlist-derived.gguf"
    wsp_a4_der = tmp_path / "p2-wsp-a4-derived.gguf"
    export_wsp_gguf(w1m_a4_der, pkg, wsp_a4_der)
    wsp_a8_der_p2 = tmp_path / "p2-wsp-a8-derived.gguf"
    export_a8_gguf(wsp_a4_der, wsp_a8_der_p2)

    # Byte-exact commutativity across the entire combined export stack.
    assert sha256_file(wsp_a8_der_p1) == sha256_file(wsp_a8_der_p2)

    # Full-vocab A8 WSP parent for shortlist-verify cross-check.
    wsp_a8_full = tmp_path / "wsp-a8-full.gguf"
    export_wsp_gguf(w1m_a8, pkg, wsp_a8_full)

    # All three maintained verifiers pass on the combined A8 derived WSP package.
    a8_rec = verify_a8_gguf(wsp_a8_der_p1, source_gguf=wsp_a4_der)
    assert a8_rec["package_kind"] == "wsp"
    assert a8_rec["vocab_mode"] == "derived"
    assert a8_rec["differing_bytes"] == 2
    assert a8_rec["target_table"] is not None

    sl_rec = verify_shortlist_gguf(
        wsp_a8_der_p1,
        source_path=wsp_a8_full,
        shortlist_i32=sl_i32,
        target_path=inputs.vocabulary,
        require_target_table=True,
    )
    assert sl_rec["is_wsp"] is True and sl_rec["mode"] == "derived"

    wsp_rec = verify_wsp_gguf(wsp_a8_der_p1, w1m_a8_der, pkg, target_vocab_size=32)
    assert wsp_rec["packed_matrices"] == 5
    assert wsp_rec["packed_bytes_verified"] is True
    assert wsp_rec["vocab_mode"] == "derived"
    assert wsp_rec["target_table"] == a8_rec["target_table"]

    bundle_a8 = load_release_bundle(w1m_a8, target_gguf=inputs.vocabulary)
    assert bundle_a8.ffn_layers[0].gu_bits == 8
    assert bundle_a8.ffn_layers[0].down_bits == 8
