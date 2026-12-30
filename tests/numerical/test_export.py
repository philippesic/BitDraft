import struct
import tempfile
import unittest
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import torch

from bitdraft.io import Record, file_ref, read_json, record, sequence, write_json
from bitdraft.model.export import _verify_finite, export_plain, export_w1m, packed_signs
from bitdraft.model.shortlist import (
    DERIVED_KEY,
    ROWS_ONLY_KEY,
    ROWS_TENSOR,
    SHORTLIST_KEY,
    build_shortlist,
    label_frequencies,
)
from bitdraft.model.w1m import Layer, Projection
from bitdraft.model.weights import load_w1m, quant_type
from bitdraft.wsp.quantize import ReleaseDrafter, load_release_bundle
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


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
