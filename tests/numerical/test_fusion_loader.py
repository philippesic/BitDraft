import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gguf
import numpy as np
import torch

from bitdraft.contracts import Record
from bitdraft.data import Artifact
from bitdraft.model import Geometry
from bitdraft.numerical.fusing import fusion_table
from bitdraft.numerical.weights import fusion_identity, load_w1m, shapes, table_names
from bitdraft.records import reference
from tests.numerical.test_model import gguf_fixture

LOADER_GEOMETRY = Geometry(hidden=256, intermediate=256, heads=32, kv_heads=1, head_dim=8, layers=1)

BUDGET = 64 * 1024 * 1024


def frozen_tables(path: Path, q6: bool, short: str = "") -> Artifact:
    writer = gguf.GGUFWriter(str(path), "dflash")
    for index, name in enumerate(table_names(LOADER_GEOMETRY)):
        rows, columns = shapes(LOADER_GEOMETRY)[name]
        six = q6 if index == 0 else index % 2 == 1
        kind = gguf.GGMLQuantizationType.Q6_K if six else gguf.GGMLQuantizationType.Q4_K
        width = 210 if six else 144
        data = np.ones((rows - int(name == short), columns // 256, width), dtype=np.uint8)
        data[:, :, -2:] = [0, 60]
        data[:, :, :2] = [0, 60]
        writer.add_tensor(name, data.reshape(len(data), -1), raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return Artifact.capture(path)


class FusionLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.head = gguf_fixture(self.root, LOADER_GEOMETRY, 13)
        self.baseline = frozen_tables(self.root / "baseline.gguf", False)
        self.raw: Record = {
            "geometry": {
                "hidden": 256,
                "intermediate": 256,
                "heads": 32,
                "kv_heads": 1,
                "head_dim": 8,
                "layers": 1,
            },
            "source": reference(self.source),
            "vocabulary": reference(self.head),
            "frozen_baseline": reference(self.baseline),
            "frozen_format": "baseline-k",
            "memory_bytes": BUDGET,
            "device": "cpu",
            "rows": 512,
            "fused_dtype": "float16",
            "maximum_relative_l2": 0.01,
        }

    def test_only_fc_decoded_and_matches_full_model(self) -> None:
        for baseline in (self.baseline, frozen_tables(self.root / "six.gguf", True)):
            self.raw["frozen_baseline"] = reference(baseline)
            expected = load_w1m(
                self.source, self.head, BUDGET, LOADER_GEOMETRY, None, "baseline-k", baseline
            ).fusion.operand
            self.assertTrue(bool(expected.any()))
            with (
                patch("gguf.dequantize", wraps=gguf.dequantize) as decode,
                patch("bitdraft.numerical.fusing.load_w1m", side_effect=AssertionError),
            ):
                result = fusion_table(self.raw, self.root)
                decode.assert_called_once()
                self.assertTrue(result.direct_baseline)
            self.assertTrue(torch.equal(result.operand, expected))
            self.assertEqual(result.sha256, fusion_identity(expected))
            self.assertEqual(result.description["frozen_baseline"], reference(baseline))

    def test_authentication_budget_and_attention_shape(self) -> None:
        for key, value in (
            ("source", self.source),
            ("vocabulary", self.head),
            ("frozen_baseline", self.baseline),
        ):
            self.raw[key] = {**reference(value), "sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                fusion_table(self.raw, self.root)
            self.raw[key] = reference(value)
        self.raw["memory_bytes"] = 1
        with self.assertRaisesRegex(ValueError, "memory budget"):
            fusion_table(self.raw, self.root)
        self.raw["memory_bytes"] = BUDGET
        self.raw["frozen_baseline"] = reference(
            frozen_tables(self.root / "short.gguf", False, "blk.0.attn_q.weight")
        )
        with self.assertRaisesRegex(ValueError, "geometry differs"):
            fusion_table(self.raw, self.root)

    def test_nonfinite_discarded_weights(self) -> None:
        for key, value, name, offset, bad in (
            ("source", self.source, "blk.0.ffn_gate.weight", 0, b"\x80\x7f"),
            ("vocabulary", self.head, "token_embd.weight", 2, b"\x00\x7c"),
            ("frozen_baseline", self.baseline, "blk.0.attn_q.weight", 208, b"\x00\x7c"),
            ("frozen_baseline", self.baseline, "fc.weight", 0, b"\x00\x7c"),
        ):
            item = next(t for t in gguf.GGUFReader(str(value.path)).tensors if t.name == name)
            data = bytearray(value.path.read_bytes())
            start = int(item.data_offset) + offset
            data[start : start + 2] = bad
            path = self.root / (name + ".gguf")
            path.write_bytes(data)
            self.raw[key] = reference(Artifact.capture(path))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                fusion_table(self.raw, self.root)
            self.raw[key] = reference(value)

    def test_taps_mask_and_extreme_source_table(self) -> None:
        reader = gguf.GGUFReader(str(self.source.path))
        for field, error in (
            ("dflash.target_layers", "tap semantics"),
            ("tokenizer.ggml.mask_token_id", "vocabulary geometry"),
        ):
            data = bytearray(self.source.path.read_bytes())
            entry = reader.fields[field]
            offset = int(entry.offset) + sum(
                int(part.nbytes) for part in entry.parts[: entry.data[0]]
            )
            data[offset] = 99
            path = self.root / (field + ".gguf")
            path.write_bytes(data)
            self.raw["source"] = reference(Artifact.capture(path))
            with self.assertRaisesRegex(ValueError, error):
                fusion_table(self.raw, self.root)
        fc = next(t for t in reader.tensors if t.name == "fc.weight")
        data = bytearray(self.source.path.read_bytes())
        start = int(fc.data_offset)
        data[start : start + 2] = bytes.fromhex("0048")
        path = self.root / "large.gguf"
        path.write_bytes(data)
        self.raw["source"] = reference(Artifact.capture(path))
        with patch("bitdraft.numerical.fusing.load_w1m", wraps=load_w1m) as full:
            fusion_table(self.raw, self.root)
            full.assert_called_once()

    def test_other_modes_use_full_loader(self) -> None:
        with (
            patch("bitdraft.numerical.fusing.baseline_fusion", side_effect=AssertionError),
            patch("bitdraft.numerical.fusing.load_w1m", wraps=load_w1m) as full,
        ):
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                self.raw["initialization"] = {**reference(self.source), "sha256": "0" * 64}
                fusion_table(self.raw, self.root)
            del self.raw["initialization"], self.raw["frozen_baseline"]
            self.raw["memory_bytes"] = BUDGET
            self.raw["frozen_format"] = "Q4_0"
            fusion_table(self.raw, self.root)
            self.assertEqual(full.call_count, 2)
