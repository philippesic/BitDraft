import inspect
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import torch
from gguf.constants import GGUFValueType

from bitdraft.config import BinaryCalibration, Sample, TrainConfig
from bitdraft.io import (
    Record,
    atomic_write_bytes,
    file_ref,
    read_json,
    record,
    sequence,
    sha256_file,
    write_json,
)
from bitdraft.model.a8 import export_a8_gguf, verify_a8_gguf
from bitdraft.model.export import (
    ExportTensor,
    _verify_finite,
    export_plain,
    export_w1m,
    packed_signs,
    stream_gguf,
)
from bitdraft.model.gguf_io import FastGGUFWriter, open_gguf
from bitdraft.model.shortlist import (
    DERIVED_KEY,
    FROZEN_SHORTLIST_RULE,
    ROWS_ONLY_KEY,
    ROWS_TENSOR,
    SHORTLIST_FROZEN_KEY,
    SHORTLIST_KEY,
    SHORTLIST_MIXTURE_KEY,
    SHORTLIST_QUANTIZER_KEY,
    SHORTLIST_RULE_KEY,
    SHORTLIST_SOURCE_KEY,
    SHORTLIST_TARGET_TABLE_KEY,
    build_shortlist,
    label_frequencies,
    load_shortlist_i32,
    pack_shortlist_i32,
    parse_target_table,
    verify_shortlist_gguf,
)
from bitdraft.model.w1m import Layer, Projection
from bitdraft.model.weights import load_w1m, quant_type
from bitdraft.train.diagnostics import evaluate_dev_checkpoint
from bitdraft.train.trainer import run_training
from bitdraft.wsp.quantize import ReleaseDrafter, load_release_bundle
from tests.numerical.fixtures import (
    encode_q4_k,
    encode_q6_k,
    make_tiny_inputs,
    tiny_geometry,
    write_tiny_gguf,
)


class TestExportAndShortlist(unittest.TestCase):
    def test_packed_signs_word_bit_packing(self) -> None:
        gen = torch.Generator().manual_seed(9)
        mat = torch.randn((3, 37), generator=gen)
        mat[0, 0], mat[0, 1], mat[0, 2] = 0.0, -0.001, 0.001
        packed = packed_signs(mat)
        self.assertEqual(packed.shape, (3, 8))
        words = np.ascontiguousarray(packed).view(np.uint32)
        for r in range(3):
            for c in range(64):
                self.assertEqual(
                    int((words[r, c // 32] >> np.uint32(c % 32)) & np.uint32(1)),
                    int(mat[r, c].item() >= 0.0) if c < 37 else 0,
                )

    def test_export_w1m_roundtrip_and_readback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            out = Path(tmp) / "w1m.gguf"
            receipt = export_w1m(model, out, metadata={"config_hash": "ab" * 32})
            self.assertEqual(receipt["format"], "w1ax-v2")
            reader = gguf.GGUFReader(str(out))
            fields = {k: v.contents() for k, v in reader.fields.items()}
            self.assertEqual(
                (
                    fields["dflash.w1ax.version"],
                    fields["blk.0.ffn_gate.w1ax.bits"],
                    fields["blk.0.ffn_down.w1ax.bits"],
                ),
                (2, 4, 8),
            )
            self.assertIn("blk.0.ffn_gate.w1a1_packed", {t.name for t in reader.tensors})

            model_a8 = load_w1m(
                inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom, gate_up_bits=8
            )
            out_a8 = Path(tmp) / "w1m-a8.gguf"
            receipt_a8 = export_w1m(model_a8, out_a8, metadata={"config_hash": "cd" * 32})
            self.assertEqual(receipt_a8["format"], "w1ax-v2")
            reader_a8 = gguf.GGUFReader(str(out_a8))
            fields_a8 = {k: v.contents() for k, v in reader_a8.fields.items()}
            self.assertEqual(
                (
                    fields_a8["blk.0.ffn_gate.w1ax.bits"],
                    fields_a8["blk.0.ffn_up.w1ax.bits"],
                    fields_a8["blk.0.ffn_down.w1ax.bits"],
                ),
                (8, 8, 8),
            )
            self.assertEqual(receipt_a8["bytes"], receipt["bytes"])

            big = torch.zeros((4200, 4), dtype=torch.float32)
            model.register_buffer("_test_large_table", big, persistent=False)
            _verify_finite(model)
            big[4150, 2] = float("nan")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                _verify_finite(model)

    def test_export_plain_reproduces_baseline_byte_identically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                geometry=geom,
                plain=True,
                latent_multiple=None,
            )
            out = Path(tmp) / "plain.gguf"
            self.assertEqual(
                export_plain(model, inputs.baseline, inputs.quantizer, out)["format"], "plain"
            )
            self.assertEqual(out.read_bytes(), inputs.baseline.read_bytes())

    def test_label_frequencies_and_build_shortlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            freqs = label_frequencies(inputs.corpus)
            with self.assertRaises(ValueError):
                label_frequencies(inputs.dev_corpus)
            raw = read_json(inputs.corpus)
            heldout = write_json(
                Path(tmp) / "h.json",
                dict(raw)
                | {
                    "records": [
                        dict(record(sequence(raw["records"])[0])) | {"aliases": ["heldout24"]}
                    ]
                },
            )
            with self.assertRaises(ValueError):
                label_frequencies(heldout)

            exp = Path(tmp) / "export.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp
            )
            mixed_heldout = write_json(
                Path(tmp) / "h-mixed.json",
                dict(raw)
                | {
                    "records": [
                        dict(record(sequence(raw["records"])[0]))
                        | {"aliases": ["prefix-HeldOut24-alias"]}
                    ]
                },
            )
            with self.assertRaises(ValueError):
                build_shortlist(exp, mixed_heldout, Path(tmp) / "shortlist-blocked", size=10)
            sl_dir = Path(tmp) / "shortlist"
            build_shortlist(exp, inputs.corpus, sl_dir, size=10, rows_only=True, derived=True)
            expected = sorted(tok for tok, _ in freqs[:10])
            self.assertEqual(
                list(struct.unpack(f"<{len(expected)}i", (sl_dir / "shortlist.i32").read_bytes())),
                expected,
            )
            self.assertEqual(
                gguf.GGUFReader(str(sl_dir / "drafter-shortlist.gguf"))
                .fields[SHORTLIST_KEY]
                .contents(),
                expected,
            )
            rows_r = gguf.GGUFReader(str(sl_dir / "drafter-shortlist-only.gguf"))
            self.assertIs(rows_r.fields[ROWS_ONLY_KEY].contents(), True)
            self.assertIn(ROWS_TENSOR, {t.name for t in rows_r.tensors})
            der_r = gguf.GGUFReader(str(sl_dir / "drafter-shortlist-derived.gguf"))
            self.assertEqual(der_r.fields[DERIVED_KEY].contents(), quant_type("Q4_K").value)
            self.assertIs(der_r.fields[ROWS_ONLY_KEY].contents(), True)
            self.assertIs(der_r.fields["dflash.component.tied"].contents(), True)
            self.assertNotIn(ROWS_TENSOR, {t.name for t in der_r.tensors})
            self.assertNotIn("output.weight", {t.name for t in der_r.tensors})
            full_r = gguf.GGUFReader(str(sl_dir / "drafter-shortlist.gguf"))
            self.assertIs(full_r.fields["dflash.component.tied"].contents(), True)
            self.assertNotIn(ROWS_ONLY_KEY, full_r.fields)
            self.assertNotIn(DERIVED_KEY, full_r.fields)
            self.assertIn("output.weight", {t.name for t in full_r.tensors})
            self.assertNotIn(ROWS_TENSOR, {t.name for t in full_r.tensors})

    def test_t18_w1ax_v2_decoded_ffn_matches_live_w1m_with_nontrivial_params(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(root, geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            gen = torch.Generator().manual_seed(123)
            with torch.no_grad():
                for module in model.blocks:
                    block = cast(Layer, module)
                    gate = cast(Projection, block.gate)
                    up = cast(Projection, block.up)
                    down = cast(Projection, block.down)
                    gate.log_gain.copy_(torch.randn(gate.log_gain.shape, generator=gen) * 0.25)
                    gate.log_clip.fill_(0.35)
                    down.log_gain.copy_(torch.randn(down.log_gain.shape, generator=gen) * 0.2)
                    down.log_clip.fill_(-0.25)
                    for proj in (gate, up, down):
                        proj.scale.copy_(torch.rand(proj.scale.shape, generator=gen) * 0.4 + 0.05)
                        proj.midpoint.copy_(torch.randn(proj.midpoint.shape, generator=gen) * 0.08)
                        proj.latent_sign.copy_(
                            torch.randn(proj.latent_sign.shape, generator=gen).clamp(-1.0, 1.0)
                        )
            out = root / "trained-w1m.gguf"
            export_w1m(model, out, metadata={"config_hash": "cd" * 32})
            bundle = load_release_bundle(out)
            drafter = ReleaseDrafter(bundle, torch.device("cpu"), simulate_q8_1=False)
            x = torch.randn((5, geom.hidden), generator=gen) * 0.4
            with torch.no_grad():
                for idx, (module, fl) in enumerate(
                    zip(model.blocks, drafter.ffn_layers, strict=True)
                ):
                    block = cast(Layer, module)
                    gate = cast(Projection, block.gate)
                    self.assertGreater(float((fl.gu_gain - 1.0).abs().max().item()), 0.1)
                    self.assertGreater(float(fl.gate_mid.abs().max().item()), 0.05)
                    self.assertNotAlmostEqual(fl.gu_clip, 1.0, places=2)
                    self.assertNotAlmostEqual(fl.down_clip, 1.0, places=2)
                    live_ffn = block.feed_forward(x) - x
                    norm_x = (
                        x
                        * torch.rsqrt(x.square().mean(-1, keepdim=True) + geom.epsilon)
                        * block.ffn_norm
                    )
                    decoded_ffn = drafter.ffn(norm_x, fl)
                    self.assertTrue(
                        torch.allclose(live_ffn, decoded_ffn, atol=1e-5),
                        f"layer {idx} FFN mismatch",
                    )
                    self.assertEqual(gate.bits, fl.gu_bits)

    def test_t08_shortlist_min3_wrapper_and_ranking_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, records=2)
            exp = root / "export.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp
            )

            # Ordinary corpus preserves legacy min_labels=15, slots=16 default
            ord_res = build_shortlist(exp, inputs.corpus, root / "sl-ord", size=10, rows_only=False)
            self.assertEqual(ord_res["ranking_policy"], {"min_labels": 15, "slots": 16})
            self.assertEqual(
                read_json(root / "sl-ord" / "shortlist.json")["ranking_policy"],
                {"min_labels": 15, "slots": 16},
            )

            # fused-replay-min3-v1 wrapper defaults to min_labels=3, slots=4
            wrapper = write_json(
                root / "min3-wrapper.json",
                {
                    "schema": "fused-replay-min3-v1",
                    "source": file_ref(inputs.corpus, root),
                    "protected": [],
                },
            )
            wrap_freqs = label_frequencies(wrapper)
            explicit_freqs = label_frequencies(inputs.corpus, min_labels=3, slots=4)
            self.assertEqual(wrap_freqs, explicit_freqs)
            wrap_res = build_shortlist(exp, wrapper, root / "sl-wrap", size=10, rows_only=False)
            self.assertEqual(wrap_res["ranking_policy"], {"min_labels": 3, "slots": 4})

            # Wrapper protected exclusion is enforced
            blocked_wrapper = write_json(
                root / "blocked-wrapper.json",
                {
                    "schema": "fused-replay-min3-v1",
                    "source": file_ref(inputs.corpus, root),
                    "protected": ["train-0"],
                },
            )
            with self.assertRaisesRegex(ValueError, "protected"):
                label_frequencies(blocked_wrapper)

            # Tampered wrapper source pin is rejected (verify=True)
            tampered_wrapper = write_json(
                root / "tampered-wrapper.json",
                {
                    "schema": "fused-replay-min3-v1",
                    "source": file_ref(inputs.corpus, root) | {"sha256": "0" * 64},
                },
            )
            with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                label_frequencies(tampered_wrapper)

            # Non-train records inside wrapped corpus remain rejected
            dev_wrapper = write_json(
                root / "dev-wrapper.json",
                {
                    "schema": "fused-replay-min3-v1",
                    "source": file_ref(inputs.dev_corpus, root),
                },
            )
            with self.assertRaisesRegex(ValueError, "TRAIN records only"):
                label_frequencies(dev_wrapper)

            # Matched-anchor screened corpus (not wrapped) resolves to (3, 4), records it, and replays identically
            from bitdraft.data.protection import canonical_identity
            from bitdraft.data.screen import admission
            from bitdraft.io import resolve_ref, string
            from bitdraft.supervision import prompt_identity

            raw = read_json(inputs.corpus)
            row_a, row_b = (record(r) for r in sequence(raw["records"]))
            meta_a_path = resolve_ref(row_a["metadata"], root, verify=True)
            meta_b_path = resolve_ref(row_b["metadata"], root, verify=True)
            meta_a = read_json(meta_a_path)
            meta_b = read_json(meta_b_path)
            blocked = sorted({"heldout24"})

            def _screen_row(row: Record, meta: Record, stem: str) -> Record:
                scr = admission(
                    row,
                    prompt_identity(meta),
                    string(raw["target_sha256"]),
                    canonical_identity(blocked),
                    "fit",
                    "a" * 64,
                    "b" * 64,
                )
                m = dict(meta) | {"screen_sha256": canonical_identity(scr)}
                m_path = write_json(root / f"{stem}-meta.json", m)
                return dict(row) | {"screen": scr, "metadata": file_ref(m_path, root)}

            screened_a = _screen_row(row_a, meta_a, "screen-a")
            screened_b = _screen_row(row_b, meta_b, "screen-b")
            matched_corpus = write_json(
                root / "matched-corpus.json",
                raw
                | {
                    "records": [
                        screened_a | {"matched_anchors": [4, 7]},
                        screened_b | {"matched_anchors": [4, 7]},
                    ],
                    "expected_train": 2,
                    "protected": blocked,
                },
            )
            matched_res = build_shortlist(
                exp, matched_corpus, root / "sl-matched", size=10, rows_only=False
            )
            recorded_policy = record(matched_res["ranking_policy"])
            self.assertEqual(recorded_policy, {"min_labels": 3, "slots": 4})
            self.assertEqual(
                read_json(root / "sl-matched" / "shortlist.json")["ranking_policy"],
                {"min_labels": 3, "slots": 4},
            )
            replay_res = build_shortlist(
                exp,
                matched_corpus,
                root / "sl-matched-replay",
                size=10,
                rows_only=False,
                min_labels=int(str(recorded_policy["min_labels"])),
                slots=int(str(recorded_policy["slots"])),
            )
            self.assertEqual(replay_res["ranking_policy"], recorded_policy)
            self.assertEqual(
                (root / "sl-matched" / "shortlist.i32").read_bytes(),
                (root / "sl-matched-replay" / "shortlist.i32").read_bytes(),
            )
            self.assertEqual(
                read_json(root / "sl-matched" / "shortlist.json")["tokens_sha256"],
                read_json(root / "sl-matched-replay" / "shortlist.json")["tokens_sha256"],
            )

            # Mixed matched-anchor + standard records without explicit override rejected as ambiguous
            mixed_corpus = write_json(
                root / "mixed-corpus.json",
                raw
                | {
                    "records": [screened_a | {"matched_anchors": [4, 7]}, screened_b],
                    "expected_train": 2,
                    "protected": blocked,
                },
            )
            with self.assertRaisesRegex(ValueError, "mixes matched-anchor"):
                label_frequencies(mixed_corpus)
            with self.assertRaisesRegex(ValueError, "mixes matched-anchor"):
                label_frequencies(mixed_corpus, min_labels=3)
            with self.assertRaisesRegex(ValueError, "mixes matched-anchor"):
                label_frequencies(mixed_corpus, slots=4)
            with self.assertRaisesRegex(ValueError, "mixes matched-anchor"):
                build_shortlist(exp, mixed_corpus, root / "sl-mixed-bad", size=10, rows_only=False)
            mixed_ok = build_shortlist(
                exp,
                mixed_corpus,
                root / "sl-mixed-ok",
                size=10,
                rows_only=False,
                min_labels=3,
                slots=4,
            )
            self.assertEqual(mixed_ok["ranking_policy"], {"min_labels": 3, "slots": 4})

    def test_t16_export_plain_verifies_live_frozen_operands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, records=1)
            model = load_w1m(
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                geometry=geom,
                plain=True,
                latent_multiple=None,
            )
            with torch.no_grad():
                model.fusion.operand[0, 0] += 0.5
            with self.assertRaisesRegex(ValueError, "frozen execution/export operands disagree"):
                export_plain(model, inputs.baseline, inputs.quantizer, root / "bad-fc.gguf")

            model2 = load_w1m(
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                geometry=geom,
                plain=True,
                latent_multiple=None,
            )
            with torch.no_grad():
                cast(Layer, model2.blocks[0]).query.operand[0, 0] += 0.5
            with self.assertRaisesRegex(ValueError, "frozen execution/export operands disagree"):
                export_plain(model2, inputs.baseline, inputs.quantizer, root / "bad-attn.gguf")

    def test_frozen_shortlist_provenance_target_guard_and_incompatibilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(layers=1)
            inputs = make_tiny_inputs(root, geometry=geom, vocab=64, mask=63, records=1)
            exp = root / "export.gguf"
            export_w1m(
                load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom), exp
            )
            frozen_ids = (0, 2, 5, 9, 17, 31, 40, 62)
            sl_i32 = root / "frozen.i32"
            atomic_write_bytes(sl_i32, pack_shortlist_i32(frozen_ids))
            loaded_ids, loaded_sha = load_shortlist_i32(sl_i32, vocab_size=64)
            self.assertEqual(loaded_ids, frozen_ids)

            out_dir = root / "frozen-derived"
            receipt = build_shortlist(
                exp,
                None,
                out_dir,
                rows_only=False,
                derived=True,
                shortlist_i32=sl_i32,
                full=False,
                target_path=inputs.vocabulary,
            )
            self.assertEqual(receipt["mode"], "frozen")
            self.assertFalse((out_dir / "drafter-shortlist.gguf").exists())
            self.assertFalse((out_dir / "drafter-shortlist-only.gguf").exists())
            derived_path = out_dir / "drafter-shortlist-derived.gguf"
            self.assertTrue(derived_path.is_file())

            with open_gguf(derived_path) as r:
                self.assertEqual(
                    r.fields[SHORTLIST_KEY].types, [GGUFValueType.ARRAY, GGUFValueType.INT32]
                )
                self.assertEqual(r.fields[SHORTLIST_KEY].contents(), list(frozen_ids))
                self.assertEqual(r.fields[SHORTLIST_FROZEN_KEY].contents(), loaded_sha)
                self.assertEqual(r.fields[SHORTLIST_RULE_KEY].contents(), FROZEN_SHORTLIST_RULE)
                self.assertNotIn(SHORTLIST_MIXTURE_KEY, r.fields)
                self.assertEqual(
                    r.fields[SHORTLIST_SOURCE_KEY].contents(),
                    f"token_embd.weight {sha256_file(inputs.vocabulary)}",
                )
                tt = str(r.fields[SHORTLIST_TARGET_TABLE_KEY].contents())
                tt_type, _ = parse_target_table(tt)
                self.assertEqual(tt_type, gguf.GGMLQuantizationType.Q4_K.value)

            verified = verify_shortlist_gguf(
                derived_path,
                source_path=exp,
                shortlist_i32=sl_i32,
                target_path=inputs.vocabulary,
                require_target_table=True,
            )
            self.assertEqual(verified["mode"], "derived")
            self.assertEqual(verified["rows"], len(frozen_ids))
            self.assertGreater(int(str(verified["non_vocab_tensors_matched"])), 0)
            self.assertEqual(
                record(verified["target_verification"])["row_verification"], "bit-exact-q4k"
            )

            # Reject silent incompatibilities: mixed corpus+frozen, size mismatch, bad i32, wrong target.
            with self.assertRaisesRegex(ValueError, "not both"):
                build_shortlist(
                    exp, inputs.corpus, root / "bad-both", shortlist_i32=sl_i32, derived=True
                )
            with self.assertRaisesRegex(ValueError, "refusing to truncate or rerank"):
                build_shortlist(
                    exp,
                    None,
                    root / "bad-size",
                    size=4,
                    shortlist_i32=sl_i32,
                    derived=True,
                    full=False,
                    rows_only=False,
                )
            for bad_name, bad_bytes in (
                ("empty.i32", b""),
                ("unaligned.i32", b"\x01\x00\x00"),
                ("unsorted.i32", struct.pack("<3i", 5, 2, 9)),
                ("dup.i32", struct.pack("<3i", 1, 2, 2)),
                ("neg.i32", struct.pack("<2i", -1, 2)),
                ("oob.i32", struct.pack("<2i", 0, 64)),
            ):
                p = root / bad_name
                p.write_bytes(bad_bytes)
                with self.assertRaises(ValueError):
                    load_shortlist_i32(p, vocab_size=64)

            # Flip 1 byte in target token_embd.weight -> rejected by both build and verify.
            wrong_target = root / "wrong-target.gguf"
            wrong_raw = bytearray(inputs.vocabulary.read_bytes())
            with open_gguf(inputs.vocabulary) as tr:
                te = tr.tensors[0]
                wrong_raw[te.data_offset + 5] ^= 0x01
            wrong_target.write_bytes(bytes(wrong_raw))
            with self.assertRaisesRegex(ValueError, "differs from drafter"):
                build_shortlist(
                    exp,
                    None,
                    root / "bad-target-build",
                    rows_only=False,
                    derived=True,
                    shortlist_i32=sl_i32,
                    full=False,
                    target_path=wrong_target,
                )
            with self.assertRaisesRegex(ValueError, "differs from drafter|target_table mismatch"):
                verify_shortlist_gguf(
                    derived_path, target_path=wrong_target, require_target_table=True
                )

            # Q6_K target requires --quantizer for bit-exact Q6_K->Q4_K verification.
            rng = np.random.default_rng(19)
            q6_mat = (rng.standard_normal((64, geom.hidden)) * 0.1).astype(np.float32)
            q6_bytes = encode_q6_k(q6_mat)
            q6_target = write_tiny_gguf(
                root / "q6-target.gguf", geom, {"token_embd.weight": (q6_bytes, "Q6_K")}, 63
            )
            q6_deq = (
                gguf.dequantize(q6_bytes, gguf.GGMLQuantizationType.Q6_K)
                .reshape(64, geom.hidden)
                .astype(np.float32)
            )
            q4_from_q6 = encode_q4_k(q6_deq)
            q4_vocab = write_tiny_gguf(
                root / "q4-from-q6.gguf", geom, {"output.weight": (q4_from_q6, "Q4_K")}, 63
            )
            q6_exp = root / "q6-export.gguf"
            export_w1m(load_w1m(inputs.source, inputs.baseline, q4_vocab, geometry=geom), q6_exp)

            q6_quantizer = root / "quantize-q6-to-q4"
            atomic_write_bytes(
                q6_quantizer,
                (
                    f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
                    "from typing import cast\nimport gguf\nimport numpy as np\n"
                    "FloatArray = np.ndarray\nByteArray = np.ndarray\n"
                    + inspect.getsource(encode_q4_k)
                    + "\n"
                    "_, src_t, dst_t, r, c, sp, dp, *_ = sys.argv\n"
                    "assert src_t == 'Q6_K' and dst_t == 'Q4_K'\n"
                    "raw = np.fromfile(sp, dtype=np.uint8).reshape(int(r), int(c) // 256 * 210)\n"
                    "f32 = gguf.dequantize(raw, gguf.GGMLQuantizationType.Q6_K).reshape(int(r), int(c)).astype(np.float32)\n"
                    "Path(dp).write_bytes(encode_q4_k(f32).tobytes())\n"
                ).encode("utf-8"),
            )
            os.chmod(q6_quantizer, 0o755)

            with self.assertRaisesRegex(ValueError, "pass --quantizer"):
                build_shortlist(
                    q6_exp,
                    None,
                    root / "q6-no-quant",
                    rows_only=False,
                    derived=True,
                    shortlist_i32=sl_i32,
                    full=False,
                    target_path=q6_target,
                )
            q6_out = root / "q6-derived"
            build_shortlist(
                q6_exp,
                None,
                q6_out,
                rows_only=False,
                derived=True,
                shortlist_i32=sl_i32,
                full=False,
                target_path=q6_target,
                quantizer_path=q6_quantizer,
            )
            q6_derived = q6_out / "drafter-shortlist-derived.gguf"
            with open_gguf(q6_derived) as r:
                self.assertEqual(
                    r.fields[SHORTLIST_QUANTIZER_KEY].contents(), sha256_file(q6_quantizer)
                )
                tt_id, _ = parse_target_table(str(r.fields[SHORTLIST_TARGET_TABLE_KEY].contents()))
                self.assertEqual(tt_id, gguf.GGMLQuantizationType.Q6_K.value)
            q6_ver = verify_shortlist_gguf(
                q6_derived,
                source_path=q6_exp,
                shortlist_i32=sl_i32,
                target_path=q6_target,
                quantizer_path=q6_quantizer,
                require_target_table=True,
            )
            self.assertEqual(
                record(q6_ver["target_verification"])["row_verification"], "bit-exact-quantizer"
            )
            with self.assertRaisesRegex(ValueError, "requires --source"):
                verify_shortlist_gguf(
                    q6_derived, target_path=q6_target, quantizer_path=q6_quantizer
                )

            # Reject no_vocab tokenizer, UINT32 shortlist wire type, and tampered frozen_sha256.
            with open_gguf(derived_path) as src_der:
                nv_w = FastGGUFWriter(None, "dflash")
                nv_w.copy_fields(src_der, skip={"general.architecture"})
                nv_w.add_string("tokenizer.ggml.model", "no_vocab")
                nv_path = root / "novocab.gguf"
                stream_gguf(
                    nv_path,
                    nv_w,
                    [
                        ExportTensor(
                            t.name,
                            np.ascontiguousarray(t.data),
                            t.tensor_type,
                            t.tensor_type.name,
                        )
                        for t in src_der.tensors
                    ],
                )
                u32_w = FastGGUFWriter(None, "dflash")
                u32_w.copy_fields(src_der, skip={"general.architecture", SHORTLIST_KEY})
                u32_w.add_key_value(
                    SHORTLIST_KEY, list(frozen_ids), GGUFValueType.ARRAY, GGUFValueType.UINT32
                )
                u32_path = root / "u32-sl.gguf"
                stream_gguf(
                    u32_path,
                    u32_w,
                    [
                        ExportTensor(
                            t.name,
                            np.ascontiguousarray(t.data),
                            t.tensor_type,
                            t.tensor_type.name,
                        )
                        for t in src_der.tensors
                    ],
                )
                bad_sha_w = FastGGUFWriter(None, "dflash")
                bad_sha_w.copy_fields(src_der, skip={"general.architecture", SHORTLIST_FROZEN_KEY})
                bad_sha_w.add_string(SHORTLIST_FROZEN_KEY, "0" * 64)
                bad_sha_path = root / "bad-sha.gguf"
                stream_gguf(
                    bad_sha_path,
                    bad_sha_w,
                    [
                        ExportTensor(
                            t.name,
                            np.ascontiguousarray(t.data),
                            t.tensor_type,
                            t.tensor_type.name,
                        )
                        for t in src_der.tensors
                    ],
                )
            with self.assertRaisesRegex(ValueError, "no_vocab"):
                verify_shortlist_gguf(nv_path)
            with self.assertRaisesRegex(ValueError, "INT32 array"):
                verify_shortlist_gguf(u32_path)
            with self.assertRaisesRegex(ValueError, "frozen_sha256"):
                verify_shortlist_gguf(bad_sha_path)
            with self.assertRaisesRegex(ValueError, "target_table"):
                parse_target_table("Q6_K:" + "0" * 64)
            with self.assertRaisesRegex(ValueError, "target_table"):
                parse_target_table("99999:" + "0" * 64)

            # A8 precision compatibility: all-8-bit FFN metadata passes and is preserved; mismatched gate/up fails closed.
            with open_gguf(exp) as src_exp:
                a8_w = FastGGUFWriter(None, "dflash")
                a8_w.copy_fields(
                    src_exp,
                    skip={
                        "general.architecture",
                        "blk.0.ffn_gate.w1ax.bits",
                        "blk.0.ffn_up.w1ax.bits",
                    },
                )
                a8_w.add_uint32("blk.0.ffn_gate.w1ax.bits", 8)
                a8_w.add_uint32("blk.0.ffn_up.w1ax.bits", 8)
                a8_exp = root / "a8-export.gguf"
                stream_gguf(
                    a8_exp,
                    a8_w,
                    [
                        ExportTensor(
                            t.name,
                            np.ascontiguousarray(t.data),
                            t.tensor_type,
                            t.tensor_type.name,
                        )
                        for t in src_exp.tensors
                    ],
                )
                bad_a8_w = FastGGUFWriter(None, "dflash")
                bad_a8_w.copy_fields(
                    src_exp,
                    skip={"general.architecture", "blk.0.ffn_gate.w1ax.bits"},
                )
                bad_a8_w.add_uint32("blk.0.ffn_gate.w1ax.bits", 8)
                bad_a8_exp = root / "bad-a8-export.gguf"
                stream_gguf(
                    bad_a8_exp,
                    bad_a8_w,
                    [
                        ExportTensor(
                            t.name,
                            np.ascontiguousarray(t.data),
                            t.tensor_type,
                            t.tensor_type.name,
                        )
                        for t in src_exp.tensors
                    ],
                )
            a8_out = root / "a8-derived"
            build_shortlist(
                a8_exp,
                None,
                a8_out,
                rows_only=False,
                derived=True,
                shortlist_i32=sl_i32,
                full=False,
                target_path=inputs.vocabulary,
            )
            a8_derived = a8_out / "drafter-shortlist-derived.gguf"
            with open_gguf(a8_derived) as r:
                self.assertEqual(r.fields["blk.0.ffn_gate.w1ax.bits"].contents(), 8)
                self.assertEqual(r.fields["blk.0.ffn_up.w1ax.bits"].contents(), 8)
            verify_shortlist_gguf(
                a8_derived,
                source_path=a8_exp,
                shortlist_i32=sl_i32,
                target_path=inputs.vocabulary,
                require_target_table=True,
            )
            with self.assertRaisesRegex(ValueError, "gate/up metadata mismatch"):
                build_shortlist(
                    bad_a8_exp,
                    None,
                    root / "bad-a8-derived",
                    rows_only=False,
                    derived=True,
                    shortlist_i32=sl_i32,
                    full=False,
                    target_path=inputs.vocabulary,
                )

    def test_trained_full_a8_col_gptq_to_guarded_derived_shortlist_and_verify_seam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geom = tiny_geometry(
                layers=2, hidden=256, intermediate=256, heads=4, kv_heads=2, head_dim=64
            )
            inputs = make_tiny_inputs(root, geometry=geom, vocab=64, mask=63, records=2)

            train_out = root / "train-full-a8"
            cfg = TrainConfig(
                source=inputs.source,
                baseline=inputs.baseline,
                vocabulary=inputs.vocabulary,
                corpus=inputs.corpus,
                output=train_out,
                device="cpu",
                seed=8101,
                updates=2,
                slots=4,
                checkpoint_every=1,
                log_every=1,
                geometry=geom.to_dict(),
                calibration=Sample(2, 2, 13),
                gate_up_bits=8,
                calibration_policy=BinaryCalibration(
                    mode="col_gptq",
                    damp_gate_up=0.25,
                    damp_down=0.50,
                    passes_gate_up=2,
                    passes_down=2,
                ),
            )
            summary = run_training(cfg)
            self.assertEqual(summary["outcome"], "budget-reached")
            trained_gguf = Path(str(record(summary["export"])["path"]))
            self.assertTrue(trained_gguf.is_file())
            ckpt_path = train_out / str(summary["checkpoint"])
            self.assertTrue(ckpt_path.is_file())

            # Dev checkpoint evaluation threads gate_up_bits=8 and rejects gate_up_bits=4 mismatch.
            dev_res = evaluate_dev_checkpoint(cfg, inputs.dev_corpus, checkpoint=ckpt_path, slots=4)
            self.assertEqual(record(dev_res["evaluated_weights"])["updates"], 2)
            cfg_a4 = TrainConfig(
                source=inputs.source,
                baseline=inputs.baseline,
                vocabulary=inputs.vocabulary,
                corpus=inputs.corpus,
                output=root / "train-a4-mismatch",
                device="cpu",
                seed=8101,
                updates=2,
                slots=4,
                geometry=geom.to_dict(),
                gate_up_bits=4,
            )
            with self.assertRaisesRegex(ValueError, "gate_up_bits mismatch"):
                evaluate_dev_checkpoint(cfg_a4, inputs.dev_corpus, checkpoint=ckpt_path, slots=4)

            # Standalone A8 verification passes on trained full-A8 GGUF and confirms non-unit w1ax_gain.
            ver_full_a8 = verify_a8_gguf(trained_gguf)
            self.assertTrue(ver_full_a8["verified"])
            self.assertEqual(ver_full_a8["vocab_mode"], "full")
            trained_gains: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float32]]] = {}
            with open_gguf(trained_gguf) as r:
                for layer in range(geom.layers):
                    for part in ("gate", "up", "down"):
                        self.assertEqual(
                            r.fields[f"blk.{layer}.ffn_{part}.w1ax.bits"].contents(), 8
                        )
                for t in r.tensors:
                    if t.name.endswith(".w1ax_gain"):
                        arr = np.array(t.data, dtype=np.float32, copy=True)
                        self.assertGreater(
                            float(np.max(np.abs(arr - 1.0))),
                            1e-3,
                            f"expected non-unit col_gptq w1ax_gain for {t.name}",
                        )
                        trained_gains[t.name] = arr
            self.assertEqual(len(trained_gains), geom.layers * 2)

            # a8-export refuses already-A8 trained models cleanly without mutating outputs or w1ax_gain.
            refused_out = root / "refused-re-a8.gguf"
            with self.assertRaisesRegex(ValueError, "already 8"):
                export_a8_gguf(trained_gguf, refused_out)
            self.assertFalse(refused_out.exists())

            # Build guarded compact derived shortlist (both corpus-ranked and frozen shortlist.i32).
            corpus_der_dir = root / "compact-derived-corpus"
            corpus_sl = build_shortlist(
                trained_gguf,
                inputs.corpus,
                corpus_der_dir,
                size=16,
                rows_only=False,
                derived=True,
                full=False,
                target_path=inputs.vocabulary,
            )
            self.assertEqual(corpus_sl["mode"], "corpus")
            self.assertIn("ranking_policy", corpus_sl)
            corpus_derived = corpus_der_dir / "drafter-shortlist-derived.gguf"
            self.assertTrue(corpus_derived.is_file())

            frozen_ids = (0, 2, 5, 9, 17, 31, 40, 62)
            sl_i32 = root / "frozen.i32"
            atomic_write_bytes(sl_i32, pack_shortlist_i32(frozen_ids))
            frozen_der_dir = root / "compact-derived-frozen"
            frozen_sl = build_shortlist(
                trained_gguf,
                None,
                frozen_der_dir,
                rows_only=False,
                derived=True,
                shortlist_i32=sl_i32,
                full=False,
                target_path=inputs.vocabulary,
            )
            self.assertEqual(frozen_sl["mode"], "frozen")
            frozen_derived = frozen_der_dir / "drafter-shortlist-derived.gguf"
            self.assertTrue(frozen_derived.is_file())

            for label, compact_gguf, sl_arg in (
                ("corpus", corpus_derived, None),
                ("frozen", frozen_derived, sl_i32),
            ):
                ver_sl = verify_shortlist_gguf(
                    compact_gguf,
                    source_path=trained_gguf,
                    shortlist_i32=sl_arg,
                    target_path=inputs.vocabulary,
                    require_target_table=True,
                )
                self.assertEqual(ver_sl["mode"], "derived", label)
                self.assertIsNotNone(record(ver_sl["provenance"])["target_table"], label)

                ver_a8 = verify_a8_gguf(compact_gguf)
                self.assertTrue(ver_a8["verified"], label)
                self.assertEqual(ver_a8["vocab_mode"], "derived", label)
                self.assertIsNotNone(ver_a8["target_table"], label)

                with self.assertRaisesRegex(ValueError, "already 8"):
                    export_a8_gguf(compact_gguf, root / f"refused-compact-{label}.gguf")

                with open_gguf(compact_gguf) as r:
                    for layer in range(geom.layers):
                        for part in ("gate", "up", "down"):
                            self.assertEqual(
                                r.fields[f"blk.{layer}.ffn_{part}.w1ax.bits"].contents(), 8
                            )
                    compact_gains = {
                        t.name: np.array(t.data, dtype=np.float32, copy=True)
                        for t in r.tensors
                        if t.name.endswith(".w1ax_gain")
                    }
                    self.assertEqual(set(compact_gains), set(trained_gains))
                    for name, expected_gain in trained_gains.items():
                        self.assertTrue(
                            np.array_equal(compact_gains[name], expected_gain),
                            f"{label} derived shortlist altered {name}",
                        )
