import tempfile
import unittest
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import torch

from bitdraft.model import Geometry, Layer, Table
from bitdraft.numerical.weights import shapes
from tests.numerical.baseline import load_baseline
from tests.numerical.test_model import authenticated


def q4_k(
    rows: int, columns: int, generator: np.random.Generator
) -> "np.ndarray[tuple[int, ...], np.dtype[np.uint8]]":
    data = generator.integers(0, 256, (rows, columns // 256 * 144), dtype=np.uint8)
    blocks = data.reshape(rows, columns // 256, 144)
    blocks[:, :, 0:4] = np.array([0.01, 0.002], dtype=np.float16).view(np.uint8)
    return data


def baseline_fixture(root: Path, cfg: Geometry, untied: bool = False) -> tuple[Path, Path]:
    generator = np.random.default_rng(3)
    drafter = root / "baseline.gguf"
    writer = gguf.GGUFWriter(str(drafter), "dflash")
    writer.add_array("dflash.target_layers", [2, 6, 10, 14, 18, 22, 26, 30])
    writer.add_uint32("tokenizer.ggml.mask_token_id", 19)
    for name, shape in shapes(cfg).items():
        if len(shape) == 1:
            values = (1 + generator.standard_normal(shape) * 0.1).astype(np.float32)
            writer.add_tensor(name, values, raw_dtype=gguf.GGMLQuantizationType.F32)
        else:
            writer.add_tensor(
                name, q4_k(shape[0], shape[1], generator), raw_dtype=gguf.GGMLQuantizationType.Q4_K
            )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    target = root / "target.gguf"
    writer = gguf.GGUFWriter(str(target), "qwen35")
    writer.add_tensor(
        "token_embd.weight",
        q4_k(20, cfg.hidden, generator),
        raw_dtype=gguf.GGMLQuantizationType.Q4_K,
    )
    if untied:
        writer.add_tensor(
            "output.weight",
            q4_k(20, cfg.hidden, generator),
            raw_dtype=gguf.GGMLQuantizationType.Q4_K,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return drafter, target


class TestBaselineModel(unittest.TestCase):
    def test_baseline_tables_are_dequantized_plain_linear_layers(self) -> None:
        torch.set_num_threads(1)
        cfg = Geometry(hidden=256, intermediate=256, heads=32, kv_heads=8, head_dim=8, layers=2)
        with tempfile.TemporaryDirectory(prefix="binary-baseline-") as directory:
            root = Path(directory)
            drafter_path, target_path = baseline_fixture(root, cfg)
            model = load_baseline(
                authenticated(drafter_path), authenticated(target_path), 1 << 30, cfg
            )
            reader = gguf.GGUFReader(str(drafter_path))
            for item in reader.tensors:
                shape = tuple(int(v) for v in reversed(item.shape))
                expected = torch.tensor(
                    gguf.dequantize(item.data, item.tensor_type).reshape(shape),
                    dtype=torch.float32,
                )
                key = name(item.name)
                actual = (
                    model.get_buffer(key) if key.endswith(".operand") else model.get_parameter(key)
                )
                self.assertTrue(torch.equal(actual, expected), item.name)
            table = gguf.GGUFReader(str(target_path)).tensors[0]
            vocabulary = gguf.dequantize(table.data, table.tensor_type).reshape(20, 256)
            self.assertTrue(torch.equal(model.vocabulary, torch.tensor(vocabulary)))
            self.assertEqual(model.mask, 19)
            block = cast(Layer, model.blocks[0])
            for part in ("gate", "up", "down"):
                self.assertIsInstance(getattr(block, part), Table)
            value = torch.randn((4, 256), generator=torch.Generator().manual_seed(1))
            linear = torch.nn.functional.linear
            silu = torch.nn.functional.silu
            with torch.no_grad():
                served = block.down.forward(
                    silu(block.gate.forward(value)) * block.up.forward(value)
                )
                gate, up, down = (
                    model.get_buffer(f"blocks.0.{part}.operand") for part in ("gate", "up", "down")
                )
                reference = linear(silu(linear(value, gate)) * linear(value, up), down)
            self.assertTrue(torch.equal(served, reference))
            self.assertFalse(any(parameter.requires_grad for parameter in model.parameters()))
            features = torch.randn((12, 8 * 256), generator=torch.Generator().manual_seed(2))
            with torch.no_grad():
                logits = model.forward(features, tuple(range(12)), 6, 4)
            self.assertEqual(tuple(logits.shape), (4, 20))
            self.assertTrue(bool(torch.isfinite(logits).all()))
            untied = root / "untied"
            untied.mkdir()
            drafter_path, target_path = baseline_fixture(untied, cfg, untied=True)
            with self.assertRaisesRegex(ValueError, "output table"):
                load_baseline(authenticated(drafter_path), authenticated(target_path), 1 << 30, cfg)
            with self.assertRaisesRegex(ValueError, "coverage"):
                load_baseline(
                    authenticated(drafter_path),
                    authenticated(target_path),
                    1 << 30,
                    Geometry(
                        hidden=256, intermediate=256, heads=32, kv_heads=8, head_dim=8, layers=1
                    ),
                )


def name(tensor: str) -> str:
    if tensor == "fc.weight":
        return "fusion.operand"
    if tensor == "enc.output_norm.weight":
        return "encoder_norm"
    if tensor == "output_norm.weight":
        return "output_norm"
    _, index, part, _ = tensor.split(".")
    modules = {
        "attn_q": "query.operand",
        "attn_k": "key.operand",
        "attn_v": "value.operand",
        "attn_output": "output.operand",
        "ffn_gate": "gate.operand",
        "ffn_up": "up.operand",
        "ffn_down": "down.operand",
        "attn_norm": "attn_norm",
        "attn_q_norm": "q_norm",
        "attn_k_norm": "k_norm",
        "ffn_norm": "ffn_norm",
    }
    return f"blocks.{index}.{modules[part]}"
