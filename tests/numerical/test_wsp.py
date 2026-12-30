import json
import os
import stat
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import gguf
import numpy as np
import torch
from gguf.constants import GGUFValueType

from bitdraft.io import Record, atomic_write_bytes, integer, read_json, record, sequence, write_json
from bitdraft.model.export import export_w1m
from bitdraft.model.gguf_io import open_gguf
from bitdraft.model.shortlist import (
    SHORTLIST_FROZEN_KEY,
    SHORTLIST_KEY,
    SHORTLIST_TARGET_TABLE_KEY,
    build_shortlist,
    pack_shortlist_i32,
    verify_shortlist_gguf,
)
from bitdraft.model.weights import load_w1m
from bitdraft.train.fusing import fuse_corpus
from bitdraft.wsp.export import export_wsp_gguf, verify_wsp_gguf
from bitdraft.wsp.formats import (
    apply_sparse_residuals,
    decode_binary_affine,
    decode_int_group,
    decode_matrix,
    decode_two_plane,
    encode_binary_affine,
    encode_int_group,
    encode_sparse_residuals,
    encode_two_plane,
    load_package,
    pack_bits_1,
    pack_int_codes,
    save_package,
    unpack_bits_1,
    unpack_int_codes,
)
from bitdraft.wsp.polish import PolishableMatrix, forward_drafter_diff, polish_package
from bitdraft.wsp.quantize import (
    ReleaseDrafter,
    apply_package_to_drafter,
    build_fc_package,
    build_joint_package,
    collect_activations,
    collect_hessians,
    load_release_bundle,
    load_wsp_capture,
)
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


def _first_meta(corpus_json: Path) -> Path:
    return corpus_json.parent / Path(
        str(record(record(sequence(read_json(corpus_json)["records"])[0])["metadata"])["path"])
    )


class TestWspPipeline(unittest.TestCase):
    def test_formats_pack_unpack_and_decode_matrix(self) -> None:
        cpu, gen = torch.device("cpu"), torch.Generator().manual_seed(13)
        signs = torch.where(torch.randn((4, 32), generator=gen) >= 0, 1.0, -1.0)
        self.assertTrue(torch.equal(unpack_bits_1(pack_bits_1(signs), 4, 32), signs))
        for bits in (2, 3, 4):
            codes = torch.randint(0, 1 << bits, (4, 32), generator=gen, dtype=torch.uint8)
            self.assertTrue(
                torch.equal(
                    unpack_int_codes(pack_int_codes(codes, bits), 4, 32, bits).to(torch.uint8),
                    codes,
                )
            )

        w = torch.randn((8, 64), generator=gen) * 0.2
        ba_spec, ba_t = encode_binary_affine(w, group_size=32, n_iters=2)
        ba_rec, _ = decode_binary_affine(ba_spec, ba_t, cpu)
        tp_rec, _ = decode_two_plane(*encode_two_plane(w, group_size=32), cpu)
        ig_spec, ig_t = encode_int_group(w, bits=3, group_size=32)
        ig_rec, _ = decode_int_group(ig_spec, ig_t, cpu)
        self.assertLess((ig_rec - w).square().mean().item(), (tp_rec - w).square().mean().item())
        self.assertLess((tp_rec - w).square().mean().item(), (ba_rec - w).square().mean().item())

        delta = torch.randn((8, 2), generator=gen) * 0.1
        with_sp, _ = apply_sparse_residuals(ig_rec, encode_sparse_residuals(delta, [0, 5]), "", cpu)
        self.assertTrue(
            torch.allclose(with_sp[:, [0, 5]], ig_rec[:, [0, 5]] + delta.half().float())
        )

        merged = {f"m__h0_{k}": v for k, v in ba_t.items()} | {
            f"m__h1_{k}": v for k, v in ig_t.items()
        }
        hm_spec: Record = {"format": "head_mixed", "shape": [16, 64], "parts": [ba_spec, ig_spec]}
        hm_rec, _ = decode_matrix(hm_spec, merged, "m__", torch.zeros((16, 64)), 512, cpu)
        self.assertTrue(torch.equal(hm_rec[:8], ba_rec) and torch.equal(hm_rec[8:], ig_rec))

        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg"
            save_package(pkg, {"name": "demo", "matrices": {"m": hm_spec}}, merged)
            _, loaded = load_package(pkg)
            torch.save(
                dict(loaded) | {"m__h0_packed": loaded["m__h0_packed"] ^ 1}, pkg / "tensors.pt"
            )
            with self.assertRaises(ValueError):
                load_package(pkg)

    def test_wsp_collect_build_and_polish_pipeline(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=1, hidden=256, intermediate=256, heads=4, kv_heads=2, head_dim=64
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=48, mask=47, records=2)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            build_shortlist(exp_gguf, inputs.corpus, root / "sl", size=None, rows_only=True)
            bundle = load_release_bundle(
                root / "sl" / "drafter-shortlist-only.gguf", target_gguf=inputs.vocabulary
            )
            fused_res = fuse_corpus(
                inputs.corpus,
                inputs.baseline,
                root / "fused",
                dtype="f16",
                rows=16,
                device="cpu",
                geometry=geom,
            )
            raw_meta = _first_meta(inputs.corpus)
            fused_meta = _first_meta(Path(str(record(fused_res["corpus"])["path"])))

            hessians, _ = collect_hessians(bundle, [raw_meta], cpu, max_tokens_per_capture=32)
            act_stats, _ = collect_activations(
                bundle, [fused_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            fc_pkg = build_fc_package(
                root / "fc", bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
            )
            joint_pkg = build_joint_package(
                root / "joint",
                bundle,
                act_stats,
                [fused_meta],
                cpu,
                fc_package=fc_pkg,
                v0_head5_int4=False,
                slots=4,
                name="joint",
            )
            _, acct = apply_package_to_drafter(joint_pkg, bundle, cpu)
            self.assertIn("fc.weight", record(acct["per_tensor"]))

            for obj in ("mse", "ce"):
                rec = polish_package(
                    joint_pkg,
                    root / f"pol-{obj}",
                    exp_gguf,
                    [fused_meta],
                    steps=2,
                    lr=1e-2,
                    grad_accum=1,
                    seed=7,
                    device="cpu",
                    objective=obj,
                    slots=4,
                    anchors_per_step=2,
                )
                self.assertGreater(float(str(rec["max_param_delta"])), 0.0)

    def test_wsp_export_and_verify_gguf(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=32, mask=31, records=1)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            build_shortlist(exp_gguf, inputs.corpus, root / "sl", size=None, rows_only=True)
            base_gguf = root / "sl" / "drafter-shortlist-only.gguf"
            bundle = load_release_bundle(base_gguf, target_gguf=inputs.vocabulary)
            raw_meta = _first_meta(inputs.corpus)
            hessians, _ = collect_hessians(bundle, [raw_meta], cpu, max_tokens_per_capture=32)
            fc_pkg = build_fc_package(
                root / "fc", bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
            )
            act_stats, _ = collect_activations(
                bundle, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            keep = max(2, len(bundle.shortlist_ids) - 2)
            pkg = build_joint_package(
                root / "pkg",
                bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=fc_pkg,
                vocab_trim_indices=torch.arange(keep, dtype=torch.int32),
                v0_head5_int4=False,
                slots=4,
                name="exp",
            )
            compact, expanded, sl = root / "c.gguf", root / "e.gguf", root / "s.i32"
            exp_receipt = export_wsp_gguf(
                base_gguf, pkg, compact, expand_f32=expanded, shortlist_i32=sl
            )
            from bitdraft.io import sha256_file

            base_sha = sha256_file(base_gguf)
            self.assertEqual(exp_receipt["schema"], "bitdraft-wsp-export-v1")
            self.assertEqual(exp_receipt["base_sha256"], base_sha)
            self.assertEqual(
                list(struct.unpack(f"<{keep}i", sl.read_bytes())), list(bundle.shortlist_ids[:keep])
            )
            ver_receipt = verify_wsp_gguf(compact, base_gguf, pkg, target_vocab_size=32)
            self.assertTrue(ver_receipt["shortlist_matches"])
            self.assertEqual(ver_receipt["schema"], "bitdraft-wsp-verify-v1")
            self.assertEqual(ver_receipt["base_sha256"], base_sha)
            manifest, pkg_t = load_package(pkg)
            by_name = {t.name: t for t in gguf.GGUFReader(str(expanded)).tensors}
            for mname, raw_spec in record(manifest["matrices"]).items():
                spec = record(raw_spec)
                shape = tuple(integer(v) for v in sequence(spec["shape"]))
                source_mat = bundle.fc_weight if mname == "fc.weight" else torch.zeros(shape)
                dec, _ = decode_matrix(spec, pkg_t, f"{mname}__", source_mat, 0, cpu)
                self.assertTrue(
                    torch.equal(
                        dec,
                        torch.from_numpy(
                            np.array(by_name[mname].data, copy=True).view(np.float32).reshape(shape)
                        ),
                    )
                )

    def test_wave3_wsp_export_and_verify_derived_and_full_table_shortlists(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=32, mask=31, records=1)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            build_shortlist(
                exp_gguf, inputs.corpus, root / "sl", size=None, rows_only=True, derived=True
            )
            derived_base = root / "sl" / "drafter-shortlist-derived.gguf"
            full_base = root / "sl" / "drafter-shortlist.gguf"
            rows_base = root / "sl" / "drafter-shortlist-only.gguf"

            bundle = load_release_bundle(rows_base, target_gguf=inputs.vocabulary)
            raw_meta = _first_meta(inputs.corpus)
            hessians, _ = collect_hessians(bundle, [raw_meta], cpu, max_tokens_per_capture=32)
            fc_pkg = build_fc_package(
                root / "fc-w3", bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
            )
            act_stats, _ = collect_activations(
                bundle, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            keep = max(2, len(bundle.shortlist_ids) - 2)
            pkg_trimmed = build_joint_package(
                root / "pkg-trim",
                bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=fc_pkg,
                vocab_trim_indices=torch.arange(keep, dtype=torch.int32),
                v0_head5_int4=False,
                slots=4,
                name="exp-trim",
            )
            pkg_untrimmed = build_joint_package(
                root / "pkg-full",
                bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=fc_pkg,
                vocab_trim_indices=None,
                v0_head5_int4=False,
                slots=4,
                name="exp-full",
            )

            # Verify derived AND full-table variants for BOTH trimmed and untrimmed packages
            for variant, base_gguf in (("derived", derived_base), ("full_table", full_base)):
                for label, pkg in (("trimmed", pkg_trimmed), ("untrimmed", pkg_untrimmed)):
                    compact = root / f"{variant}-{label}.gguf"
                    export_wsp_gguf(base_gguf, pkg, compact)
                    ver = verify_wsp_gguf(
                        compact,
                        base_gguf,
                        pkg,
                        target_vocab_size=32 if variant == "derived" else None,
                    )
                    self.assertTrue(ver["shortlist_matches"])
                    self.assertGreater(integer(ver["packed_matrices"]), 0)
                    reader = gguf.GGUFReader(str(compact))
                    t_names = {t.name for t in reader.tensors}
                    self.assertNotIn("token_embd.shortlist", t_names)
                    if variant == "derived":
                        self.assertNotIn("output.weight", t_names)
                        self.assertIs(
                            reader.fields["dflash.vocab_shortlist.rows_only"].contents(), True
                        )
                        self.assertIn("dflash.vocab_shortlist.derived_type", reader.fields)
                    else:
                        self.assertIn("output.weight", t_names)
                        self.assertNotIn("dflash.vocab_shortlist.derived_type", reader.fields)

            # Helper to rewrite a compact GGUF with mutated metadata or tensor payload
            def _rewrite_gguf(
                src: Path,
                dst: Path,
                *,
                override_kv: dict[str, object] | None = None,
                drop_kv: set[str] | None = None,
                flip_tensor: str | None = None,
            ) -> Path:
                r = gguf.GGUFReader(str(src))
                w = gguf.GGUFWriter(None, "dflash")
                drop = {"general.architecture"} | (drop_kv or set())
                overrides = override_kv or {}
                for k, field in r.fields.items():
                    if k.startswith("GGUF.") or k in drop or k in overrides:
                        continue
                    w.add_key_value(
                        k,
                        field.contents(),
                        field.types[0],
                        field.types[-1] if len(field.types) > 1 else None,
                    )
                for k, val in overrides.items():
                    if isinstance(val, bool):
                        w.add_bool(k, val)
                    elif isinstance(val, int):
                        w.add_uint32(k, val)
                    elif isinstance(val, list):
                        w.add_array(k, val)
                from typing import cast

                from bitdraft.wsp.export import U8Array, _write_gguf_buffers, _Writer

                payloads: list[U8Array] = []
                for t in r.tensors:
                    arr = np.array(t.data, copy=True)
                    if t.name == flip_tensor:
                        arr.view(np.uint8).reshape(-1)[0] ^= np.uint8(1)
                    w.add_tensor(t.name, arr, raw_dtype=t.tensor_type)
                    payloads.append(cast(U8Array, arr.view(np.uint8).reshape(-1)))
                with dst.open("wb") as sink:
                    _write_gguf_buffers(cast(_Writer, w), sink, payloads)
                return dst

            derived_compact = root / "derived-trimmed.gguf"
            full_compact = root / "full_table-trimmed.gguf"

            # Negative checks on derived shortlist compact GGUF
            bad_size = _rewrite_gguf(
                derived_compact,
                root / "bad-size.gguf",
                override_kv={"dflash.vocab_shortlist.size": keep + 1},
            )
            with self.assertRaisesRegex(ValueError, "shortlist size"):
                verify_wsp_gguf(bad_size, derived_base, pkg_trimmed, target_vocab_size=32)

            bad_ids = _rewrite_gguf(
                derived_compact,
                root / "bad-ids.gguf",
                override_kv={"dflash.vocab_shortlist": [0, 0] + [1] * max(0, keep - 2)},
            )
            with self.assertRaisesRegex(ValueError, "shortlist IDs"):
                verify_wsp_gguf(bad_ids, derived_base, pkg_trimmed, target_vocab_size=32)

            bad_dtype = _rewrite_gguf(
                derived_compact,
                root / "bad-dtype.gguf",
                override_kv={"dflash.vocab_shortlist.derived_type": 0},
            )
            with self.assertRaisesRegex(ValueError, "derived_type"):
                verify_wsp_gguf(bad_dtype, derived_base, pkg_trimmed, target_vocab_size=32)

            bad_rows_only = _rewrite_gguf(
                derived_compact,
                root / "bad-rows-only.gguf",
                override_kv={"dflash.vocab_shortlist.rows_only": False},
            )
            with self.assertRaisesRegex(ValueError, "rows_only"):
                verify_wsp_gguf(bad_rows_only, derived_base, pkg_trimmed, target_vocab_size=32)

            bad_tied = _rewrite_gguf(
                derived_compact,
                root / "bad-tied.gguf",
                override_kv={"dflash.component.tied": False},
            )
            with self.assertRaisesRegex(ValueError, "dflash.component.tied"):
                verify_wsp_gguf(bad_tied, derived_base, pkg_trimmed, target_vocab_size=32)

            # Negative check on full-table shortlist: mutating preserved output.weight fails
            bad_output = _rewrite_gguf(
                full_compact, root / "bad-output.gguf", flip_tensor="output.weight"
            )
            with self.assertRaisesRegex(ValueError, "preserved tensor modified: output.weight"):
                verify_wsp_gguf(bad_output, full_base, pkg_trimmed)

    def test_wave4_verify_wsp_gguf_tensor_type_shape_and_shortlist_bounds(self) -> None:
        from collections.abc import Mapping
        from typing import cast

        from bitdraft.wsp.export import U8Array, _write_gguf_buffers, _Writer

        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = 32
            geom = tiny_geometry(
                layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=vocab, mask=vocab - 1, records=1)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            # size=None emits dflash.vocab_shortlist.size == 0 (unrestricted sentinel)
            build_shortlist(
                exp_gguf, inputs.corpus, root / "sl", size=None, rows_only=True, derived=True
            )
            rows_base = root / "sl" / "drafter-shortlist-only.gguf"
            full_base = root / "sl" / "drafter-shortlist.gguf"
            derived_base = root / "sl" / "drafter-shortlist-derived.gguf"

            bundle = load_release_bundle(rows_base, target_gguf=inputs.vocabulary)
            raw_meta = _first_meta(inputs.corpus)
            hessians, _ = collect_hessians(bundle, [raw_meta], cpu, max_tokens_per_capture=32)
            fc_pkg = build_fc_package(
                root / "fc-w4", bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
            )
            act_stats, _ = collect_activations(
                bundle, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            pkg_untrimmed = build_joint_package(
                root / "pkg-untrimmed",
                bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=fc_pkg,
                vocab_trim_indices=None,
                v0_head5_int4=False,
                slots=4,
                name="w4-untrimmed",
            )

            rows_compact = root / "rows-untrimmed.gguf"
            full_compact = root / "full-untrimmed.gguf"
            derived_compact = root / "derived-untrimmed.gguf"
            export_wsp_gguf(rows_base, pkg_untrimmed, rows_compact)
            export_wsp_gguf(full_base, pkg_untrimmed, full_compact)
            export_wsp_gguf(derived_base, pkg_untrimmed, derived_compact)

            # Unrestricted sentinel size == 0 passes for all three variants
            self.assertEqual(
                gguf.GGUFReader(str(full_compact)).fields["dflash.vocab_shortlist.size"].contents(),
                0,
            )
            for comp, base, tv in (
                (rows_compact, rows_base, vocab),
                (full_compact, full_base, None),
                (derived_compact, derived_base, vocab),
            ):
                self.assertTrue(
                    verify_wsp_gguf(comp, base, pkg_untrimmed, target_vocab_size=tv)[
                        "shortlist_matches"
                    ]
                )

            def _rewrite(
                src: Path,
                dst: Path,
                *,
                override_kv: Mapping[
                    str, tuple[object, gguf.GGUFValueType, gguf.GGUFValueType | None]
                ]
                | None = None,
                override_dtype: Mapping[str, gguf.GGMLQuantizationType] | None = None,
                override_shape: Mapping[str, tuple[int, ...]] | None = None,
            ) -> Path:
                r = gguf.GGUFReader(str(src))
                w = gguf.GGUFWriter(None, "dflash")
                kvs = override_kv or {}
                dtypes = override_dtype or {}
                shapes_ov = override_shape or {}
                for k, field in r.fields.items():
                    if k.startswith("GGUF.") or k == "general.architecture" or k in kvs:
                        continue
                    w.add_key_value(
                        k,
                        field.contents(),
                        field.types[0],
                        field.types[-1] if len(field.types) > 1 else None,
                    )
                for k, (val, vtype, subtype) in kvs.items():
                    w.add_key_value(k, val, vtype, subtype)
                payloads: list[U8Array] = []
                for t in r.tensors:
                    arr = np.array(t.data, copy=True)
                    dtype = dtypes.get(t.name, t.tensor_type)
                    raw_shape = shapes_ov.get(t.name)
                    if raw_shape is not None:
                        w.add_tensor(t.name, arr, raw_shape=raw_shape, raw_dtype=dtype)
                    else:
                        w.add_tensor(t.name, arr, raw_dtype=dtype)
                    payloads.append(cast(U8Array, arr.view(np.uint8).reshape(-1)))
                with dst.open("wb") as sink:
                    _write_gguf_buffers(cast(_Writer, w), sink, payloads)
                return dst

            # 1. Q4_K -> Q4_0 swap (identical raw byte count AND identical logical shape!) fails
            #    for BOTH token_embd.shortlist (rows-only) AND output.weight (full-table).
            swapped_rows = _rewrite(
                rows_compact,
                root / "swapped-shortlist-q4_0.gguf",
                override_dtype={"token_embd.shortlist": gguf.GGMLQuantizationType.Q4_0},
            )
            with self.assertRaisesRegex(ValueError, "token_embd.shortlist tensor type mismatch"):
                verify_wsp_gguf(swapped_rows, rows_base, pkg_untrimmed, target_vocab_size=vocab)

            swapped_full = _rewrite(
                full_compact,
                root / "swapped-output-q4_0.gguf",
                override_dtype={"output.weight": gguf.GGMLQuantizationType.Q4_0},
            )
            with self.assertRaisesRegex(
                ValueError, "preserved tensor type mismatch: output.weight"
            ):
                verify_wsp_gguf(swapped_full, full_base, pkg_untrimmed)

            # 2. Logical shape swap with identical raw bytes on preserved tensor fails
            reshaped_scale = _rewrite(
                full_compact,
                root / "reshaped-scale.gguf",
                override_shape={"blk.0.ffn_gate.w1a1_scale": (1, geom.intermediate)},
            )
            with self.assertRaisesRegex(
                ValueError, "preserved tensor shape mismatch: blk.0.ffn_gate.w1a1_scale"
            ):
                verify_wsp_gguf(reshaped_scale, full_base, pkg_untrimmed)

            # 3. Duplicate, negative, and OOV shortlist IDs fail EVEN WHEN base and compact match
            orig_sl = [
                integer(v)
                for v in sequence(
                    gguf.GGUFReader(str(full_base)).fields["dflash.vocab_shortlist"].contents()
                )
            ]
            bad_cases = (
                ("dup", [orig_sl[0], orig_sl[0], *orig_sl[2:]], "invalid base shortlist IDs"),
                ("neg", [-1, *orig_sl[1:]], "invalid base shortlist IDs"),
                ("oov", [vocab, *orig_sl[1:]], "out-of-vocabulary base shortlist IDs"),
            )
            for label, bad_sl, pattern in bad_cases:
                kv_override = {
                    "dflash.vocab_shortlist": (
                        bad_sl,
                        gguf.GGUFValueType.ARRAY,
                        gguf.GGUFValueType.INT32,
                    )
                }
                bad_base = _rewrite(
                    full_base, root / f"bad-base-{label}.gguf", override_kv=kv_override
                )
                bad_comp = _rewrite(
                    full_compact, root / f"bad-comp-{label}.gguf", override_kv=kv_override
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    verify_wsp_gguf(bad_comp, bad_base, pkg_untrimmed)

            # Also verify OOV detection via tokenizer.ggml.tokens on derived GGUF (no output.weight)
            tok_meta = {
                "tokenizer.ggml.tokens": (
                    [f"t{i}" for i in range(vocab)],
                    gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.STRING,
                ),
                "dflash.vocab_shortlist": (
                    [vocab + 5, *orig_sl[1:]],
                    gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.INT32,
                ),
            }
            oov_der_base = _rewrite(derived_base, root / "oov-der-base.gguf", override_kv=tok_meta)
            oov_der_comp = _rewrite(
                derived_compact, root / "oov-der-comp.gguf", override_kv=tok_meta
            )
            with self.assertRaisesRegex(ValueError, "out-of-vocabulary base shortlist IDs"):
                verify_wsp_gguf(oov_der_comp, oov_der_base, pkg_untrimmed)

            # Nonzero dflash.vocab_shortlist.size smaller than len(shortlist) fails even if matching base
            small_size_kv = {
                "dflash.vocab_shortlist.size": (
                    len(orig_sl) - 1,
                    gguf.GGUFValueType.UINT32,
                    None,
                )
            }
            small_base = _rewrite(
                full_base, root / "small-size-base.gguf", override_kv=small_size_kv
            )
            small_comp = _rewrite(
                full_compact, root / "small-size-comp.gguf", override_kv=small_size_kv
            )
            with self.assertRaisesRegex(ValueError, "invalid base shortlist size"):
                verify_wsp_gguf(small_comp, small_base, pkg_untrimmed)

    def test_t15_polish_trainable_norms_fusion_validation_and_finite_guards(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=1, hidden=256, intermediate=256, heads=4, kv_heads=2, head_dim=64
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=48, mask=47, records=2)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            bundle = load_release_bundle(exp_gguf)
            drafter = ReleaseDrafter(bundle, cpu, simulate_q8_1=False)
            fused_res = fuse_corpus(
                inputs.corpus,
                inputs.baseline,
                root / "fused",
                dtype="f16",
                rows=16,
                device="cpu",
                geometry=geom,
            )
            fused_meta = _first_meta(Path(str(record(fused_res["corpus"])["path"])))
            cap = load_wsp_capture(fused_meta, hidden=geom.hidden)
            al = drafter.attn_layers[0]

            # 1. forward_drafter_diff resolves trainable attn_q_norm, attn_k_norm (both K paths), and ffn_norm
            norm_params = {
                "blk.0.attn_q_norm.weight": torch.nn.Parameter(al.q_norm.clone()),
                "blk.0.attn_k_norm.weight": torch.nn.Parameter(al.k_norm.clone()),
                "blk.0.ffn_norm.weight": torch.nn.Parameter(al.ffn_norm.clone()),
            }
            out_frozen = forward_drafter_diff(
                drafter, {}, {}, cap.features, cap.tokens, cap.anchors[:2], fused=True, slots=4
            )
            out_param = forward_drafter_diff(
                drafter,
                {},
                norm_params,
                cap.features,
                cap.tokens,
                cap.anchors[:2],
                fused=True,
                slots=4,
            )
            self.assertTrue(torch.allclose(out_frozen, out_param, atol=1e-6))
            out_param.square().mean().backward()
            for name in ("blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"):
                param = norm_params[name]
                self.assertIsNotNone(param.grad, f"missing grad for {name}")
                assert param.grad is not None
                self.assertGreater(float(param.grad.abs().max().item()), 0.0, name)
            self.assertIsNotNone(norm_params["blk.0.ffn_norm.weight"].grad)

            # Perturbing each resolved norm changes output (confirming norm_params overrides frozen al.*_norm)
            for name in (
                "blk.0.attn_q_norm.weight",
                "blk.0.attn_k_norm.weight",
                "blk.0.ffn_norm.weight",
            ):
                shifted_params = {
                    k: torch.nn.Parameter(v.detach().clone()) for k, v in norm_params.items()
                }
                with torch.no_grad():
                    shifted_params[name].mul_(2.5)
                out_shifted = forward_drafter_diff(
                    drafter,
                    {},
                    shifted_params,
                    cap.features,
                    cap.tokens,
                    cap.anchors[:2],
                    fused=True,
                    slots=4,
                )
                self.assertGreater(float((out_shifted - out_frozen).abs().max().item()), 1e-4, name)

            # 2. Polish rejects mismatched fusion_sha256 on fused captures
            raw_meta = _first_meta(inputs.corpus)
            act_stats, _ = collect_activations(
                bundle, [fused_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            joint_pkg = build_joint_package(
                root / "joint",
                bundle,
                act_stats,
                [fused_meta],
                cpu,
                fc_package=None,
                v0_head5_int4=False,
                slots=4,
                name="joint",
            )
            bad_meta_path = fused_meta.with_name("bad-fused-metadata.json")
            write_json(bad_meta_path, read_json(fused_meta) | {"fusion_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "fusion_sha256"):
                polish_package(
                    joint_pkg,
                    root / "pol-bad-fusion",
                    exp_gguf,
                    [bad_meta_path],
                    steps=1,
                    lr=1e-3,
                    grad_accum=1,
                    seed=7,
                    device="cpu",
                    objective="mse",
                    slots=4,
                    anchors_per_step=2,
                )

            # 3. Polish rejects nonfinite loss before backward
            from unittest.mock import patch

            import bitdraft.wsp.polish as polish_mod

            backward_called = False
            orig_fwd = polish_mod.forward_drafter_diff
            orig_bwd = torch.autograd.backward

            def _nan_fwd(*args: object, **kwargs: object) -> torch.Tensor:
                out = orig_fwd(*args, **kwargs)  # type: ignore[arg-type]
                return out * float("nan")

            def _spy_bwd(*args: object, **kwargs: object) -> None:
                nonlocal backward_called
                backward_called = True
                orig_bwd(*args, **kwargs)  # type: ignore[arg-type]

            with (
                patch.object(polish_mod, "forward_drafter_diff", _nan_fwd),
                patch.object(torch.autograd, "backward", _spy_bwd),
                self.assertRaisesRegex(ValueError, "nonfinite polish loss"),
            ):
                polish_package(
                    joint_pkg,
                    root / "pol-nan",
                    exp_gguf,
                    [fused_meta],
                    steps=1,
                    lr=1e-3,
                    grad_accum=1,
                    seed=7,
                    device="cpu",
                    objective="mse",
                    slots=4,
                    anchors_per_step=2,
                )
            self.assertFalse(backward_called)

            # 4. Polish rejects nonfinite gradient before Adam step (finite loss, NaN grad)
            orig_weight = PolishableMatrix.weight

            def _nan_grad_weight(self: PolishableMatrix) -> torch.Tensor:
                w = orig_weight(self)
                if w.requires_grad:
                    w.register_hook(lambda g: torch.full_like(g, float("nan")))
                return w

            with (
                patch.object(PolishableMatrix, "weight", _nan_grad_weight),
                self.assertRaisesRegex(ValueError, "nonfinite polish gradient"),
            ):
                polish_package(
                    joint_pkg,
                    root / "pol-nan-grad",
                    exp_gguf,
                    [fused_meta],
                    steps=1,
                    lr=1e-3,
                    grad_accum=1,
                    seed=7,
                    device="cpu",
                    objective="mse",
                    slots=4,
                    anchors_per_step=2,
                )
            self.assertFalse((root / "pol-nan-grad").exists())

            # 5. PolishableMatrix.export_tensors rejects FP16 overflow and nonfinite (-inf/+inf/nan) before clamping
            gen = torch.Generator().manual_seed(9)
            w = torch.randn((4, 32), generator=gen) * 0.2
            ba_spec, ba_t = encode_binary_affine(w, group_size=32, n_iters=1)
            mod = PolishableMatrix(ba_spec, {f"m__{k}": v for k, v in ba_t.items()}, "m__", cpu)
            assert mod.scale is not None
            with torch.no_grad():
                mod.scale.fill_(1e5)
            with self.assertRaisesRegex(ValueError, "nonfinite exported polish tensor"):
                mod.export_tensors("m__")
            for bad_val in (float("-inf"), float("inf"), float("nan")):
                with torch.no_grad():
                    mod.scale.fill_(bad_val)
                with self.assertRaisesRegex(ValueError, "nonfinite polish parameter"):
                    mod.export_tensors("m__")

            # 6. polish_package rejects -inf / +inf / nan trainable parameters BEFORE max_param_delta, clamping, or save_package
            orig_adamw_step = torch.optim.AdamW.step

            for label, bad_val in (
                ("neg_inf", float("-inf")),
                ("pos_inf", float("inf")),
                ("nan", float("nan")),
            ):

                def _poison_step(
                    opt_self: torch.optim.AdamW, closure: object = None, _val: float = bad_val
                ) -> object:
                    res = orig_adamw_step(opt_self, closure)
                    with torch.no_grad():
                        opt_self.param_groups[0]["params"][0].fill_(_val)
                    return res

                bad_out = root / f"pol-bad-param-{label}"
                with (
                    patch.object(torch.optim.AdamW, "step", _poison_step),
                    self.assertRaisesRegex(ValueError, "nonfinite polish parameter"),
                ):
                    polish_package(
                        joint_pkg,
                        bad_out,
                        exp_gguf,
                        [fused_meta],
                        steps=1,
                        lr=1e-3,
                        grad_accum=1,
                        seed=7,
                        device="cpu",
                        objective="mse",
                        slots=4,
                        anchors_per_step=2,
                    )
                self.assertFalse(bad_out.exists())

    def test_wave5_verify_wsp_gguf_norm_strict_and_vocab_bound(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = 32
            geom = tiny_geometry(
                layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=vocab, mask=vocab - 1, records=1)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            build_shortlist(
                exp_gguf, inputs.corpus, root / "sl", size=None, rows_only=True, derived=True
            )
            rows_base = root / "sl" / "drafter-shortlist-only.gguf"
            full_base = root / "sl" / "drafter-shortlist.gguf"
            derived_base = root / "sl" / "drafter-shortlist-derived.gguf"

            bundle = load_release_bundle(rows_base, target_gguf=inputs.vocabulary)
            raw_meta = _first_meta(inputs.corpus)
            hessians, _ = collect_hessians(bundle, [raw_meta], cpu, max_tokens_per_capture=32)
            fc_pkg = build_fc_package(
                root / "fc-w5", bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
            )
            act_stats, _ = collect_activations(
                bundle, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            pkg = build_joint_package(
                root / "pkg-base",
                bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=fc_pkg,
                vocab_trim_indices=None,
                v0_head5_int4=False,
                slots=4,
                name="w5-base",
            )
            manifest, pkg_tensors = load_package(pkg)
            norm_name = "blk.0.attn_norm.weight"
            norm_key = f"norm__{norm_name}"
            norm_vals = torch.ones((geom.hidden,), dtype=torch.float32)
            norm_vals[0] = 0.0  # +0.0 in IEEE-754 float32
            manifest_with_norm: Record = dict(manifest) | {"norms": {norm_name: norm_key}}
            pkg_norm = root / "pkg-norm"
            save_package(pkg_norm, manifest_with_norm, dict(pkg_tensors) | {norm_key: norm_vals})

            rows_compact = root / "rows-compact.gguf"
            full_compact = root / "full-compact.gguf"
            derived_compact = root / "derived-compact.gguf"
            export_wsp_gguf(rows_base, pkg_norm, rows_compact)
            export_wsp_gguf(full_base, pkg_norm, full_compact)
            export_wsp_gguf(derived_base, pkg_norm, derived_compact)

            # 1. Missing vocab bound on rows-only / derived shortlist GGUF is rejected
            with self.assertRaisesRegex(ValueError, "cannot resolve vocabulary size bound"):
                verify_wsp_gguf(rows_compact, rows_base, pkg_norm)
            with self.assertRaisesRegex(ValueError, "cannot resolve vocabulary size bound"):
                verify_wsp_gguf(derived_compact, derived_base, pkg_norm)

            # Explicit target_vocab_size resolves bound, rejects OOV, and rejects mismatch
            self.assertTrue(
                verify_wsp_gguf(rows_compact, rows_base, pkg_norm, target_vocab_size=vocab)[
                    "shortlist_matches"
                ]
            )
            self.assertTrue(
                verify_wsp_gguf(full_compact, full_base, pkg_norm, target_vocab_size=vocab)[
                    "shortlist_matches"
                ]
            )
            max_sl = max(
                integer(v)
                for v in sequence(
                    gguf.GGUFReader(str(rows_base)).fields["dflash.vocab_shortlist"].contents()
                )
            )
            with self.assertRaisesRegex(ValueError, "out-of-vocabulary"):
                verify_wsp_gguf(rows_compact, rows_base, pkg_norm, target_vocab_size=max_sl)
            with self.assertRaisesRegex(ValueError, "differs from target_vocab_size"):
                verify_wsp_gguf(full_compact, full_base, pkg_norm, target_vocab_size=vocab + 1)

            # 2. F64 package norm against F32 compact GGUF is rejected
            pkg_f64 = root / "pkg-norm-f64"
            save_package(
                pkg_f64,
                manifest_with_norm,
                dict(pkg_tensors) | {norm_key: norm_vals.to(torch.float64)},
            )
            with self.assertRaisesRegex(ValueError, "norm tensor dtype mismatch"):
                verify_wsp_gguf(full_compact, full_base, pkg_f64)

            # 3. -0.0 package norm against +0.0 compact GGUF is rejected byte-exactly
            neg_zero_norm = norm_vals.clone()
            neg_zero_norm[0] = -0.0
            self.assertTrue(np.array_equal(norm_vals.numpy(), neg_zero_norm.numpy()))
            pkg_neg_zero = root / "pkg-norm-negzero"
            save_package(
                pkg_neg_zero,
                manifest_with_norm,
                dict(pkg_tensors) | {norm_key: neg_zero_norm},
            )
            with self.assertRaisesRegex(ValueError, "norm tensor mismatch"):
                verify_wsp_gguf(full_compact, full_base, pkg_neg_zero)

            # 4. Reject integer tokenizer.ggml.tokens, standalone token_type, d2t tensor, and dflash.d2t
            def _clone_with(
                src: Path,
                dst: Path,
                *,
                extra_kv: tuple[tuple[str, object, gguf.GGUFValueType], ...] = (),
                extra_d2t: bool = False,
            ) -> Path:
                rdr = gguf.GGUFReader(str(src))
                w = gguf.GGUFWriter(str(dst), str(rdr.fields["general.architecture"].contents()))
                for k, f in rdr.fields.items():
                    if k.startswith("GGUF.") or k == "general.architecture":
                        continue
                    vtype = f.types[0]
                    sub = f.types[1] if len(f.types) > 1 else None
                    w.add_key_value(k, f.contents(), vtype, sub)
                for k, val, vtype in extra_kv:
                    w.add_key_value(k, val, gguf.GGUFValueType.ARRAY, vtype)
                for t in rdr.tensors:
                    w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
                if extra_d2t:
                    w.add_tensor(
                        "d2t",
                        np.arange(vocab, dtype=np.int64),
                        raw_dtype=gguf.GGMLQuantizationType.I64,
                    )
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                return dst

            int_tok_base = _clone_with(
                rows_base,
                root / "int-tok-base.gguf",
                extra_kv=(
                    ("tokenizer.ggml.tokens", list(range(vocab + 10)), gguf.GGUFValueType.INT32),
                ),
            )
            int_tok_compact = _clone_with(
                rows_compact,
                root / "int-tok-compact.gguf",
                extra_kv=(
                    ("tokenizer.ggml.tokens", list(range(vocab + 10)), gguf.GGUFValueType.INT32),
                ),
            )
            with self.assertRaisesRegex(ValueError, "tokenizer.ggml.tokens must be a STRING array"):
                verify_wsp_gguf(int_tok_compact, int_tok_base, pkg_norm)

            tt_base = _clone_with(
                rows_base,
                root / "tt-base.gguf",
                extra_kv=(
                    ("tokenizer.ggml.token_type", [1] * (vocab + 10), gguf.GGUFValueType.INT32),
                ),
            )
            tt_compact = _clone_with(
                rows_compact,
                root / "tt-compact.gguf",
                extra_kv=(
                    ("tokenizer.ggml.token_type", [1] * (vocab + 10), gguf.GGUFValueType.INT32),
                ),
            )
            with self.assertRaisesRegex(ValueError, "cannot resolve vocabulary size bound"):
                verify_wsp_gguf(tt_compact, tt_base, pkg_norm)

            d2t_meta_base = _clone_with(
                rows_base,
                root / "d2t-meta-base.gguf",
                extra_kv=(("dflash.d2t", list(range(vocab + 5)), gguf.GGUFValueType.INT32),),
            )
            d2t_meta_compact = _clone_with(
                rows_compact,
                root / "d2t-meta-compact.gguf",
                extra_kv=(("dflash.d2t", list(range(vocab + 5)), gguf.GGUFValueType.INT32),),
            )
            with self.assertRaisesRegex(ValueError, "reduced-vocabulary d2t"):
                verify_wsp_gguf(d2t_meta_compact, d2t_meta_base, pkg_norm)

            d2t_ten_base = _clone_with(rows_base, root / "d2t-ten-base.gguf", extra_d2t=True)
            d2t_ten_compact = _clone_with(
                rows_compact, root / "d2t-ten-compact.gguf", extra_d2t=True
            )
            with self.assertRaisesRegex(ValueError, "reduced-vocabulary d2t"):
                verify_wsp_gguf(d2t_ten_compact, d2t_ten_base, pkg_norm, target_vocab_size=vocab)

            # 5. Removing both shortlist ID arrays while retaining token_embd.shortlist / metadata fails
            def _strip_sl_ids(src: Path, dst: Path) -> Path:
                rdr = gguf.GGUFReader(str(src))
                w = gguf.GGUFWriter(str(dst), str(rdr.fields["general.architecture"].contents()))
                for k, f in rdr.fields.items():
                    if k.startswith("GGUF.") or k in {
                        "general.architecture",
                        "dflash.vocab_shortlist",
                    }:
                        continue
                    vtype = f.types[0]
                    sub = f.types[1] if len(f.types) > 1 else None
                    w.add_key_value(k, f.contents(), vtype, sub)
                for t in rdr.tensors:
                    w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                return dst

            with self.assertRaisesRegex(ValueError, "missing shortlist metadata"):
                verify_wsp_gguf(
                    _strip_sl_ids(rows_compact, root / "no-sl-compact.gguf"),
                    _strip_sl_ids(rows_base, root / "no-sl-base.gguf"),
                    pkg_norm,
                    target_vocab_size=vocab,
                )

            # 6. Derived shortlist with F32 derived_type or extra token_embd.weight fails WSP verification
            def _clone_derived(
                src: Path, dst: Path, *, derived_override: int | None = None, add_te: bool = False
            ) -> Path:
                rdr = gguf.GGUFReader(str(src))
                w = gguf.GGUFWriter(str(dst), str(rdr.fields["general.architecture"].contents()))
                for k, f in rdr.fields.items():
                    if k.startswith("GGUF.") or k == "general.architecture":
                        continue
                    if k == "dflash.vocab_shortlist.derived_type" and derived_override is not None:
                        w.add_uint32(k, derived_override)
                        continue
                    vtype = f.types[0]
                    sub = f.types[1] if len(f.types) > 1 else None
                    w.add_key_value(k, f.contents(), vtype, sub)
                for t in rdr.tensors:
                    w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
                if add_te:
                    w.add_tensor(
                        "token_embd.weight",
                        np.zeros((vocab, geom.hidden), dtype=np.float32),
                        raw_dtype=gguf.GGMLQuantizationType.F32,
                    )
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                return dst

            with self.assertRaisesRegex(ValueError, "invalid dflash.vocab_shortlist.derived_type"):
                verify_wsp_gguf(
                    _clone_derived(derived_compact, root / "f32-der-c.gguf", derived_override=0),
                    _clone_derived(derived_base, root / "f32-der-b.gguf", derived_override=0),
                    pkg_norm,
                    target_vocab_size=vocab,
                )
            with self.assertRaisesRegex(ValueError, "must omit token_embd.shortlist"):
                verify_wsp_gguf(
                    _clone_derived(derived_compact, root / "te-der-c.gguf", add_te=True),
                    _clone_derived(derived_base, root / "te-der-b.gguf", add_te=True),
                    pkg_norm,
                    target_vocab_size=vocab,
                )

    def test_wsp_export_and_verify_derived_base_and_guards(self) -> None:
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=1, hidden=1024, intermediate=256, heads=2, kv_heads=1, head_dim=128
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=32, mask=31, records=1)
            exp_gguf = root / "drafter.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp_gguf
            )
            frozen_ids = (0, 2, 4, 6, 8, 10, 12, 14)
            sl_i32 = root / "frozen.i32"
            atomic_write_bytes(sl_i32, pack_shortlist_i32(frozen_ids))

            der_dir = root / "w1m-derived"
            build_shortlist(
                exp_gguf,
                None,
                der_dir,
                rows_only=False,
                derived=True,
                shortlist_i32=sl_i32,
                full=False,
                target_path=inputs.vocabulary,
            )
            derived_base = der_dir / "drafter-shortlist-derived.gguf"

            with self.assertRaisesRegex(ValueError, "derived shortlist drafter"):
                load_release_bundle(derived_base)

            full_bundle = load_release_bundle(exp_gguf, target_gguf=inputs.vocabulary)
            raw_meta = _first_meta(inputs.corpus)
            hessians, _ = collect_hessians(full_bundle, [raw_meta], cpu, max_tokens_per_capture=32)
            fc_pkg = build_fc_package(
                root / "fc-der", full_bundle, hessians, cpu, raw_captures=[raw_meta], name="fc"
            )
            act_stats, _ = collect_activations(
                full_bundle, [raw_meta], [raw_meta], cpu, simulate_q8_1=False, slots=4
            )
            pkg_untrimmed = build_joint_package(
                root / "pkg-untrimmed",
                full_bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=fc_pkg,
                vocab_trim_indices=None,
                v0_head5_int4=False,
                slots=4,
                name="untrimmed",
            )
            # Partial WSP package (missing fc.weight) must fail closed in export_wsp_gguf.
            pkg_partial = build_joint_package(
                root / "pkg-partial",
                full_bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=None,
                vocab_trim_indices=None,
                v0_head5_int4=False,
                slots=4,
                name="partial",
            )
            with self.assertRaisesRegex(ValueError, "incomplete or invalid WSP v1 package"):
                export_wsp_gguf(derived_base, pkg_partial, root / "partial-blocked.gguf")
            # Path A: derived W1_M -> wsp-export -> derived WSP
            wsp_path_a = root / "wsp-derived-a.gguf"
            exp_f32 = root / "wsp-derived-a-f32.gguf"
            exp_receipt = export_wsp_gguf(
                derived_base, pkg_untrimmed, wsp_path_a, expand_f32=exp_f32
            )
            self.assertEqual(exp_receipt["vocab_mode"], "derived")
            ver_a = verify_wsp_gguf(wsp_path_a, derived_base, pkg_untrimmed, target_vocab_size=32)
            self.assertEqual(ver_a["vocab_mode"], "derived")
            self.assertTrue(ver_a["packed_bytes_verified"])
            self.assertIn("target_table", ver_a)
            with open_gguf(wsp_path_a) as r:
                self.assertEqual(
                    r.fields[SHORTLIST_KEY].types, [GGUFValueType.ARRAY, GGUFValueType.INT32]
                )
                self.assertIn(SHORTLIST_TARGET_TABLE_KEY, r.fields)

            # Verify CLI wsp-verify --expand-binary keeps stdout valid JSON when expand prints a banner.
            from bitdraft.cli import main as cli_main

            fake_expand = root / "fake-expand"
            atomic_write_bytes(
                fake_expand,
                (
                    f"#!{sys.executable}\nimport shutil, sys\nfrom pathlib import Path\n"
                    "import gguf\n"
                    "src, dst = Path(sys.argv[1]), Path(sys.argv[2])\n"
                    "if dst.exists(): sys.exit(1)\n"
                    "r = gguf.GGUFReader(str(src))\n"
                    "if 'dflash.wsp.version' not in r.fields: sys.exit(1)\n"
                    f"shutil.copyfile({str(exp_f32)!r}, dst)\n"
                    "print('25 matrices expanded, 209715200 coefficients')\n"
                ).encode(),
            )
            os.chmod(fake_expand, stat.S_IRWXU)
            buf = StringIO()
            with redirect_stdout(buf):
                rc_cli = cli_main(
                    [
                        "wsp-verify",
                        str(wsp_path_a),
                        str(derived_base),
                        str(pkg_untrimmed),
                        "--expand-binary",
                        str(fake_expand),
                        "--target-vocab-size",
                        "32",
                    ]
                )
            self.assertEqual(rc_cli, 0)
            cli_ver = json.loads(buf.getvalue())
            self.assertTrue(cli_ver["cpp_expansion_matches"])
            self.assertEqual(
                cli_ver["expand_stdout"], "25 matrices expanded, 209715200 coefficients"
            )

            # Path B: full W1_M -> wsp-export -> full WSP -> frozen shortlist --derived -> derived WSP
            wsp_full = root / "wsp-full.gguf"
            export_wsp_gguf(exp_gguf, pkg_untrimmed, wsp_full)
            wsp_der_dir = root / "wsp-derived-b"
            build_shortlist(
                wsp_full,
                None,
                wsp_der_dir,
                rows_only=False,
                derived=True,
                shortlist_i32=sl_i32,
                full=False,
                target_path=inputs.vocabulary,
            )
            wsp_path_b = wsp_der_dir / "drafter-shortlist-derived.gguf"
            ver_b_wsp = verify_wsp_gguf(
                wsp_path_b, derived_base, pkg_untrimmed, target_vocab_size=32
            )
            self.assertEqual(ver_b_wsp["vocab_mode"], "derived")
            ver_b_sl = verify_shortlist_gguf(
                wsp_path_b,
                source_path=wsp_full,
                shortlist_i32=sl_i32,
                target_path=inputs.vocabulary,
                require_target_table=True,
            )
            self.assertTrue(ver_b_sl["is_wsp"])

            # Trimmed WSP on a derived base drops stale frozen_sha256 and preserves target_table.
            pkg_trimmed = build_joint_package(
                root / "pkg-trimmed",
                full_bundle,
                act_stats,
                [raw_meta],
                cpu,
                fc_package=fc_pkg,
                vocab_trim_indices=torch.tensor([0, 2, 5, 7], dtype=torch.int32),
                v0_head5_int4=False,
                slots=4,
                name="trimmed",
            )
            wsp_trimmed = root / "wsp-derived-trimmed.gguf"
            export_wsp_gguf(derived_base, pkg_trimmed, wsp_trimmed)
            with open_gguf(wsp_trimmed) as r:
                self.assertEqual(r.fields[SHORTLIST_KEY].contents(), [0, 4, 10, 14])
                self.assertNotIn(SHORTLIST_FROZEN_KEY, r.fields)
                self.assertIn(SHORTLIST_TARGET_TABLE_KEY, r.fields)
            self.assertEqual(
                verify_wsp_gguf(wsp_trimmed, derived_base, pkg_trimmed, target_vocab_size=32)[
                    "vocab_mode"
                ],
                "derived",
            )

            # Negative guards: already-WSP base, WSP into load_release_bundle, trim on unshortlisted base, and 1-byte I8 tamper.
            with self.assertRaisesRegex(ValueError, "already a WSP export"):
                export_wsp_gguf(wsp_full, pkg_untrimmed, root / "double-wsp.gguf")
            with self.assertRaisesRegex(ValueError, "not a WSP v1 export"):
                load_release_bundle(wsp_full)
            with self.assertRaisesRegex(ValueError, "no dflash.vocab_shortlist"):
                export_wsp_gguf(exp_gguf, pkg_trimmed, root / "trim-no-sl.gguf")
            tampered = bytearray(wsp_path_a.read_bytes())
            with open_gguf(wsp_path_a) as r:
                packed_t = next(t for t in r.tensors if t.tensor_type.name == "I8")
                tampered[packed_t.data_offset + 7] ^= 0x01
            bad_wsp = root / "tampered-wsp.gguf"
            bad_wsp.write_bytes(bytes(tampered))
            with self.assertRaisesRegex(ValueError, "packed WSP matrix payload mismatch"):
                verify_wsp_gguf(bad_wsp, derived_base, pkg_untrimmed, target_vocab_size=32)
