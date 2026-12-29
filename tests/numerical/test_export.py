import struct
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
import torch

from bitdraft.io import read_json, record, sequence, write_json
from bitdraft.model.export import _verify_finite, export_plain, export_w1m, packed_signs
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
            self.assertNotIn(ROWS_TENSOR, {t.name for t in der_r.tensors})
