import struct
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
import torch

from bitdraft.io import read_json, record, sequence, write_json
from bitdraft.model.export import export_plain, export_w1m, packed_signs
from bitdraft.model.shortlist import (
    DERIVED_KEY,
    ROWS_ONLY_KEY,
    ROWS_TENSOR,
    SHORTLIST_KEY,
    build_shortlist,
    label_frequencies,
)
from bitdraft.model.weights import load_w1m, quant_type
from tests.numerical.fixtures import make_tiny_inputs, tiny_geometry


class TestExportAndShortlist(unittest.TestCase):
    def test_packed_signs_word_bit_packing(self) -> None:
        gen = torch.Generator().manual_seed(9)
        for rows, cols in ((3, 37), (4, 64)):
            mat = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
            mat[0, 0] = 0.0
            mat[0, 1] = -0.001
            mat[0, 2] = 0.001
            packed = packed_signs(mat)
            words_per_row = (cols + 31) // 32
            self.assertEqual(packed.dtype, np.uint8)
            self.assertEqual(packed.shape, (rows, words_per_row * 4))
            words = np.ascontiguousarray(packed).view(np.uint32)
            for r in range(rows):
                for c in range(words_per_row * 32):
                    bit = int((words[r, c // 32] >> np.uint32(c % 32)) & np.uint32(1))
                    expected = int(mat[r, c].item() >= 0.0) if c < cols else 0
                    self.assertEqual(bit, expected)
        with self.assertRaises(ValueError):
            packed_signs(torch.zeros((2, 4), dtype=torch.float16))

    def test_export_w1m_roundtrip_and_readback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            out_path = Path(tmp) / "w1m.gguf"
            cfg_hash = "ab" * 32
            receipt = export_w1m(model, out_path, metadata={"config_hash": cfg_hash})
            self.assertEqual(receipt["format"], "w1ax-v2")
            self.assertEqual(receipt["config_hash"], cfg_hash)

            reader = gguf.GGUFReader(str(out_path))
            fields = {k: v.contents() for k, v in reader.fields.items()}
            self.assertEqual(fields["dflash.w1ax.version"], 2)
            self.assertEqual(fields["dflash.w1ax.profile"], "ffn6")
            self.assertEqual(fields["dflash.w1ax.config_hash"], cfg_hash)
            self.assertIs(fields["dflash.w1ax.private_head"], True)
            self.assertIs(fields["dflash.component.tied"], True)
            self.assertEqual(fields["blk.0.ffn_gate.w1ax.bits"], 4)
            self.assertEqual(fields["blk.0.ffn_up.w1ax.bits"], 4)
            self.assertEqual(fields["blk.0.ffn_down.w1ax.bits"], 8)
            names = {t.name for t in reader.tensors}
            self.assertIn("blk.0.ffn_gate.w1a1_packed", names)
            self.assertIn("blk.0.ffn_gate.w1ax_gain", names)
            self.assertNotIn("blk.0.ffn_up.w1ax_gain", names)
            self.assertIn("output.weight", names)

            plain_model = load_w1m(
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                geometry=geom,
                plain=True,
                latent_multiple=None,
            )
            with self.assertRaises(ValueError):
                export_w1m(plain_model, Path(tmp) / "refused.gguf")

    def test_export_plain_reproduces_baseline_byte_identically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=1)
            plain_model = load_w1m(
                inputs.source,
                inputs.baseline,
                inputs.vocabulary,
                geometry=geom,
                plain=True,
                latent_multiple=None,
            )
            out_path = Path(tmp) / "plain.gguf"
            receipt = export_plain(plain_model, inputs.baseline, inputs.quantizer, out_path)
            self.assertEqual(receipt["format"], "plain")
            self.assertEqual(out_path.read_bytes(), inputs.baseline.read_bytes())

    def test_label_frequencies_and_build_shortlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            geom = tiny_geometry(layers=2)
            inputs = make_tiny_inputs(Path(tmp), geometry=geom, records=2)
            freqs = label_frequencies(inputs.corpus)
            self.assertGreater(len(freqs), 0)
            for (tok_a, cnt_a), (tok_b, cnt_b) in zip(freqs, freqs[1:], strict=False):
                self.assertTrue(cnt_a > cnt_b or (cnt_a == cnt_b and tok_a < tok_b))

            with self.assertRaises(ValueError):
                label_frequencies(inputs.dev_corpus)

            raw_corpus = read_json(inputs.corpus)
            heldout_row = dict(record(sequence(raw_corpus["records"])[0])) | {
                "aliases": ["heldout24"]
            }
            heldout_manifest = write_json(
                Path(tmp) / "heldout-corpus.json",
                dict(raw_corpus) | {"records": [heldout_row]},
            )
            with self.assertRaises(ValueError):
                label_frequencies(heldout_manifest)

            model = load_w1m(inputs.source, inputs.baseline, inputs.vocabulary, geometry=geom)
            exp_path = Path(tmp) / "export.gguf"
            export_w1m(model, exp_path)
            sl_dir = Path(tmp) / "shortlist"
            result = build_shortlist(
                exp_path, inputs.corpus, sl_dir, size=10, rows_only=True, derived=True
            )
            expected_tokens = sorted(tok for tok, _ in freqs[:10])
            sidecar = (sl_dir / "shortlist.i32").read_bytes()
            unpacked = list(struct.unpack(f"<{len(expected_tokens)}i", sidecar))
            self.assertEqual(unpacked, expected_tokens)
            self.assertEqual(result["rows"], len(expected_tokens))

            full_reader = gguf.GGUFReader(str(sl_dir / "drafter-shortlist.gguf"))
            self.assertEqual(full_reader.fields[SHORTLIST_KEY].contents(), expected_tokens)
            self.assertIn("output.weight", {t.name for t in full_reader.tensors})

            rows_reader = gguf.GGUFReader(str(sl_dir / "drafter-shortlist-only.gguf"))
            self.assertIs(rows_reader.fields[ROWS_ONLY_KEY].contents(), True)
            rows_names = {t.name for t in rows_reader.tensors}
            self.assertIn(ROWS_TENSOR, rows_names)
            self.assertNotIn("output.weight", rows_names)

            derived_reader = gguf.GGUFReader(str(sl_dir / "drafter-shortlist-derived.gguf"))
            self.assertEqual(
                derived_reader.fields[DERIVED_KEY].contents(), quant_type("Q4_K").value
            )
            derived_names = {t.name for t in derived_reader.tensors}
            self.assertNotIn("output.weight", derived_names)
            self.assertNotIn(ROWS_TENSOR, derived_names)
