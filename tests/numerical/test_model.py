import gc
import hashlib
import importlib.metadata
import json
import os
import signal
import struct
import tempfile
import tomllib
import unittest
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import torch
from torch import nn

from bitdraft.checkpoints.store import StateRef, Store
from bitdraft.clock import Monotonic
from bitdraft.contracts import Record, integer, number, record, sequence
from bitdraft.data import Artifact, Supervision, TailWindow, Window
from bitdraft.identity import source_identity
from bitdraft.intent import Intent
from bitdraft.lifecycle import Journal
from bitdraft.model import (
    W1M,
    Geometry,
    Layer,
    Projection,
    bound_latents,
    cache_storage,
    hard_sign,
    rms,
    rope,
)
from bitdraft.numerical.captures import Capture, CaptureCache, CaptureSpec, load_capture
from bitdraft.numerical.corpus import Corpus
from bitdraft.numerical.entry import admission, run_leased
from bitdraft.numerical.export import export_w1m, packed_signs
from bitdraft.numerical.weights import (
    exported_tables,
    is_table,
    load_w1m,
    prepare_initialization,
    q4_0_codes,
    shapes,
    table_names,
)
from bitdraft.numerical.worker import TensorWorker, checkpoint_accounting, label_weights
from bitdraft.processes import ProcessIdentity
from bitdraft.records import artifact, canonical, read, reference
from bitdraft.training import (
    Blocks,
    Budget,
    Grouping,
    Optimization,
    Schedule,
    default_step_sizes,
)


def tiny_model(window: int = 4096) -> tuple[W1M, torch.Tensor]:
    torch.set_num_threads(1)
    cfg = Geometry(hidden=4, intermediate=8, heads=2, kv_heads=1, head_dim=2, window=window)
    generator = torch.Generator().manual_seed(17)
    tensors = {
        "fc.weight": torch.randn((4, 32), generator=generator) * 0.1,
        "enc.output_norm.weight": torch.ones(4),
        "output_norm.weight": torch.ones(4),
    }
    for index in range(6):
        for name, shape in {
            "attn_norm": (4,),
            "attn_q_norm": (2,),
            "attn_k_norm": (2,),
            "ffn_norm": (4,),
            "attn_q": (4, 4),
            "attn_k": (2, 4),
            "attn_v": (2, 4),
            "attn_output": (4, 4),
            "ffn_gate": (8, 4),
            "ffn_up": (8, 4),
            "ffn_down": (4, 8),
        }.items():
            tensors[f"blk.{index}.{name}.weight"] = (
                torch.ones(shape)
                if len(shape) == 1
                else torch.randn(shape, generator=generator) * 0.1
            )
    model = W1M(tensors, torch.randn((20, 4), generator=generator), 19, cfg)
    features = torch.randn((20, 32), generator=generator)
    return model, features


def gguf_fixture(root: Path, cfg: Geometry, seed: int | None = None) -> tuple[Artifact, Artifact]:
    source = root / "source.gguf"
    writer = gguf.GGUFWriter(str(source), "dflash")
    writer.add_array("dflash.target_layers", [2, 6, 10, 14, 18, 22, 26, 30])
    writer.add_uint32("tokenizer.ggml.mask_token_id", 19)
    generator = np.random.default_rng(seed)
    for name, shape in shapes(cfg).items():
        data = (
            np.ones(shape, dtype=np.float32)
            if seed is None or len(shape) == 1
            else (generator.standard_normal(shape) * 0.1).astype(np.float32)
        )
        encoded = gguf.quantize(data, gguf.GGMLQuantizationType.BF16)
        writer.add_tensor(name, encoded, raw_dtype=gguf.GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    vocabulary = root / "vocabulary.gguf"
    writer = gguf.GGUFWriter(str(vocabulary), "qwen35")
    head = np.zeros((20, 144), dtype=np.uint8)
    if seed is not None:
        head = generator.integers(0, 256, (20, 144), dtype=np.uint8)
        head[:, 0:4] = np.array([0.01, 0.0], dtype=np.float16).view(np.uint8)
    writer.add_tensor("token_embd.weight", head, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    source_ref = Artifact(
        source, hashlib.sha256(source.read_bytes()).hexdigest(), source.stat().st_size
    )
    vocabulary_ref = Artifact(
        vocabulary,
        hashlib.sha256(vocabulary.read_bytes()).hexdigest(),
        vocabulary.stat().st_size,
    )
    return source_ref, vocabulary_ref


def authenticated(path: Path) -> Artifact:
    return Artifact(path, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)


def fixture_corpus(root: Path, hidden: int) -> Artifact:
    files = []
    for tap in (2, 6, 10, 14, 18, 22, 26, 30):
        path = root / f"layer-{tap}.f32"
        path.write_bytes(np.full((24, hidden), tap / 32, dtype="<f4").tobytes())
        files.append(reference(authenticated(path)))
    metadata = root / "capture.json"
    metadata.write_bytes(
        canonical(
            {
                "taps": [2, 6, 10, 14, 18, 22, 26, 30],
                "feature_semantics": "zero_based_pre_block_input_all_tokens",
                "input_tokens": [0] * 24,
                "prompt_tokens": 8,
                "logit_positions": list(range(8, 24)),
                "greedy_ids": [1] * 15 + [19],
                "eog_ids": [19],
            }
        )
    )
    for name, values in (
        ("inputs.npy", [0] * 24),
        ("label_positions.npy", list(range(8, 24))),
        ("labels.npy", [1] * 15 + [19]),
    ):
        path = root / name
        np.save(path, np.asarray(values, dtype="int32"), allow_pickle=False)
        files.append(reference(authenticated(path)))
    source = root / "source.json"
    source.write_bytes(
        canonical(
            {
                "id": "one",
                "group_id": "one",
                "source": "synthetic-fixture",
                "role": "fit",
                "source_ancestry": {"fixture": "only"},
                "identities": {"rendered_sha256": "c" * 64},
                "pool": "unused_modern_reserved",
            }
        )
    )
    files.append(reference(authenticated(source)))
    manifest = root / "corpus.json"
    manifest.write_bytes(
        canonical(
            {
                "schema": 1,
                "target_sha256": "a" * 64,
                "protected": ["heldout24"],
                "expected_train": 1,
                "records": [
                    {
                        "id": "one",
                        "source": "synthetic-fixture",
                        "group": "one",
                        "topic": None,
                        "aliases": [],
                        "role": "train",
                        "ancestry": "verified",
                        "prior_use": "unobserved",
                        "metadata": reference(authenticated(metadata)),
                        "files": files,
                    }
                ],
            }
        )
    )
    return authenticated(manifest)


def fixture_index(root: Path, corpus: Artifact) -> tuple[Artifact, Record]:
    row = record(sequence(read(corpus.path)["records"])[0])
    metadata_ref = record(row["metadata"])
    metadata = read(Path(str(metadata_ref["path"])))
    exclusions = root / "exclusions.json"
    exclusions.write_bytes(canonical({"identities": ["heldout24"]}))
    receipt: Record = {
        "status": "VERIFIED_NATIVE_HARD_LABEL_CAPTURE",
        "id": "one",
        "group_id": "one",
        "metadata": metadata_ref,
        "files": row["files"],
        "greedy_vs_full_logits_argmax": True,
        "no_post_eog_labels": True,
        "taps": [2, 6, 10, 14, 18, 22, 26, 30],
        "feature_semantics": "zero_based_pre_block_input_all_tokens",
        "feature_shape": [24, 256],
        "windows": 2,
        "unique_label_positions_in_windows": 16,
        "unique_label_positions": 16,
        "verified_rows": 16,
        "sequences": 1,
    }
    proof = root / "proof.json"
    proof.write_bytes(canonical(receipt))
    index = root / "index.json"
    index.write_bytes(
        canonical(
            {
                "status": "ADMITTED_METADATA",
                "manifest_sha256": "b" * 64,
                "target_sha256": "a" * 64,
                "exclusions": reference(authenticated(exclusions)),
                "rows": [
                    {
                        "id": "one",
                        "receipt_pin": reference(authenticated(proof)),
                        "receipt": receipt,
                        "metadata": metadata,
                        "anchors": [8, 9],
                    }
                ],
                "sequences": 1,
                "windows": 2,
                "unique_labels_in_windows": 16,
                "note": "synthetic producer contract, not native qualification",
            }
        )
    )
    adapter: Record = {
        "kind": "he4fresh-index-v1",
        "logical_root": str(root),
        "metadata_root": str(root),
        "data_root": str(root),
        "manifest_sha256": "b" * 64,
        "target_sha256": "a" * 64,
        "exclusions": reference(authenticated(exclusions)),
        "sequences": 1,
        "windows": 2,
        "unique_positions": 16,
    }
    return authenticated(index), adapter


LOADER_GEOMETRY = Geometry(hidden=256, intermediate=256, heads=4, kv_heads=1, head_dim=8, layers=1)


@dataclass(frozen=True)
class LoaderFixture:
    source: Artifact
    vocabulary: Artifact
    initialization: Artifact
    corpus: Artifact
    intent: Record


def loader_fixture(root: Path) -> LoaderFixture:
    source_ref, vocabulary_ref = gguf_fixture(root, LOADER_GEOMETRY)
    prepared = prepare_initialization(
        source_ref, vocabulary_ref, 64 * 1024 * 1024, LOADER_GEOMETRY, root / "initialization"
    )
    initialization = artifact(prepared["materialized"], root)
    corpus_ref = fixture_corpus(root, 256)
    intent: Record = {
        "schema": 2,
        "objective": "exercise CPU source integration",
        "checkpoint_updates": 1,
        "checkpoint_seconds": 30,
        "hypothesis": "one finite update can be restored",
        "decision": "CPU plumbing qualification only",
        "risk": "synthetic source cannot establish native parity or learning usefulness",
        "authority_scope": "disposable-CPU-test",
        "source": reference(source_ref),
        "initialization": reference(initialization),
        "vocabulary": reference(vocabulary_ref),
        "corpus": reference(corpus_ref),
        "parent": None,
        "mode": "fresh",
        "budget": {"updates": 1, "wall_seconds": 60, "attempts": 2, "retries": 0},
        "memory_bytes": 64 * 1024 * 1024,
        "state_bytes": 8 * 1024 * 1024,
        "disk_reserve_bytes": 1,
        "backing_available_bytes": 256 * 1024 * 1024,
        "seed": 17,
        "device": "cpu",
        "science_policy": {
            "id": "synthetic-fixture-only",
            "min_unique_positions": 16,
            "max_mean_visits": 4,
        },
        "geometry": {
            "hidden": 256,
            "intermediate": 256,
            "heads": 4,
            "kv_heads": 1,
            "head_dim": 8,
            "layers": 1,
        },
        "code_sha256": source_identity(Path.cwd()),
    }
    return LoaderFixture(source_ref, vocabulary_ref, initialization, corpus_ref, intent)


def row_optimization() -> Record:
    return {
        "step_sizes": default_step_sizes(),
        "schedule": {
            "decay": "constant",
            "warmup_updates": 0,
            "start_update": 0,
            "final_update": None,
        },
        "latent_scale": {"kind": "row", "multiple": 3},
    }


def scenario_intent(root: Path) -> tuple[LoaderFixture, Record, Path]:
    loaded = loader_fixture(root)
    intent = {**loaded.intent, "optimization": row_optimization()}
    path = root / "intent.json"
    path.write_bytes(canonical(intent))
    return loaded, intent, path


class TestNumerical(unittest.TestCase):
    def test_short_capture_uses_explicit_partial_objective(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = Corpus(fixture_corpus(root, 4), 1, 32 * 1024 * 1024, 4)
            original = corpus.rows[0].capture
            metadata = read(original.metadata.path)
            metadata.update(
                {"prompt_tokens": 22, "logit_positions": [22, 23], "greedy_ids": [1, 19]}
            )
            original.metadata.path.write_bytes(canonical(metadata))
            files = tuple(ref for ref in original.files if ref.path.suffix == ".f32")
            spec = CaptureSpec("short", self.reference(original.metadata.path), files)
            self.assertEqual(load_capture(spec, 32 * 1024 * 1024, 4).windows, ())
            metadata["window_policy"] = "up-to-15"
            original.metadata.path.write_bytes(canonical(metadata))
            spec = CaptureSpec("short", self.reference(original.metadata.path), files)
            capture = load_capture(spec, 32 * 1024 * 1024, 4)
            self.assertEqual(tuple(len(window.labels) for window in capture.windows), (2, 1))

            class Samples:
                def sample(self, cursor: int) -> tuple[Capture, tuple[Supervision, ...]]:
                    return capture, capture.windows

            model, _ = self.tiny_model()
            worker = TensorWorker(model, Samples(), "explicit-partial-objective")
            self.assertEqual(
                worker.run(Monotonic(), Budget(1, 30, 1), lambda: False), "update-budget"
            )
            self.assertEqual(worker.updates, 1)
            self.assertIsNotNone(worker.progress.last_loss)
            self.assertEqual(worker.accounting.observed_labels, 3)

    def test_cache_storage_rounds_values_preserves_gradients(self) -> None:
        values = torch.tensor([0.1234567, -1.234567], requires_grad=True)
        upstream = torch.tensor([0.9876543, -0.456789])
        rounded = cache_storage(values)
        self.assertTrue(torch.equal(rounded, values.detach().half().float()))
        (rounded * upstream).sum().backward()
        self.assertIsNotNone(values.grad)
        self.assertTrue(torch.equal(cast(torch.Tensor, values.grad), upstream))
        self.assertFalse(torch.equal(upstream, upstream.half().float()))
        with self.assertRaises(ValueError):
            cache_storage(torch.tensor([70000.0]))

    def test_fp16_feature_loading_matches_explicit_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = Corpus(fixture_corpus(root, 8), 1, 32 * 1024 * 1024, 8)
            original = corpus.rows[0].capture
            expected = load_capture(original, 32 * 1024 * 1024, 8)
            typed = record(cast(object, json.loads(original.metadata.path.read_text())))
            typed["feature_dtype"] = "float16"
            original.metadata.path.write_bytes(canonical(typed))
            files = []
            for ref in original.files:
                if ref.path.suffix == ".f32":
                    half = ref.path.with_suffix(".f16")
                    values = cast(
                        np.ndarray[tuple[int, ...], np.dtype[np.float32]],
                        np.fromfile(ref.path, dtype="<f4"),
                    )
                    half.write_bytes(values.astype(np.float16).tobytes())
                    files.append(self.reference(half))
                else:
                    files.append(ref)
            spec = CaptureSpec(
                original.identity, self.reference(original.metadata.path), tuple(files)
            )
            actual = load_capture(spec, 32 * 1024 * 1024, 8)
            self.assertEqual(actual.features.dtype, torch.float16)
            self.assertTrue(torch.equal(actual.features, expected.features.half()))
            self.assertEqual(actual.windows, expected.windows)
            files[0].path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                load_capture(spec, 32 * 1024 * 1024, 8)

    def reference(self, path: Path) -> Artifact:
        return authenticated(path)

    def test_default_geometry_against_retained_header(self) -> None:
        header = read(Path("evidence/he4-initializer-header.json"))
        expected = {name: list(shape) for name, shape in shapes(Geometry()).items()}
        self.assertEqual(expected, header["tensor_shapes"])
        self.assertEqual(header["target_layers"], [2, 6, 10, 14, 18, 22, 26, 30])

    def test_projection_scalar_oracle(self) -> None:
        project = tomllib.loads(Path("pyproject.toml").read_text())
        versions = dict(
            requirement.split("==", 1)
            for requirement in project["project"]["optional-dependencies"]["numerical"]
        )
        for name in ("torch", "gguf", "numpy"):
            self.assertEqual(importlib.metadata.version(name), versions[name])
        layer = Projection(
            torch.tensor([[0.2, -0.4]]),
            4,
            nn.Parameter(torch.zeros(2)),
            nn.Parameter(torch.tensor(0.0)),
        )
        value = layer.forward(torch.tensor([[0.1, 0.7]]))
        self.assertAlmostEqual(float(value.detach()), (1 - 5) * 0.3 / 7, places=6)
        value.sum().backward()
        assert layer.midpoint.grad is not None
        assert layer.latent_sign.grad is not None
        self.assertTrue(torch.allclose(layer.midpoint.grad, torch.tensor([6 / 7])))
        self.assertTrue(torch.allclose(layer.latent_sign.grad, torch.tensor([[0.3 / 7, 1.5 / 7]])))

    def test_sign_gradient_and_rotary_identity(self) -> None:
        source = torch.tensor([-2.0, -1.0, -0.0, 0.0, 1.0, 2.0], requires_grad=True)
        result = hard_sign(source)
        self.assertEqual(result.detach().tolist(), [-1, -1, 1, 1, 1, 1])
        result.sum().backward()
        assert source.grad is not None
        self.assertEqual(source.grad.tolist(), [0, 1, 1, 1, 1, 0])
        value = torch.tensor([[[3.0, 4.0]]])
        self.assertTrue(torch.equal(rope(value, torch.tensor([0]), 1e7), value))
        expected = value / (12.5 + 1e-6) ** 0.5
        self.assertTrue(torch.allclose(rms(value, torch.ones(2), 1e-6), expected))

    def test_sign_packing_independent_words(self) -> None:
        value = torch.full((1, 33), -1.0, dtype=torch.float32)
        value[0, 0] = -0.0
        value[0, 31] = 1
        value[0, 32] = 1
        actual = packed_signs(value).tobytes()
        self.assertEqual(actual, struct.pack("<II", 0x80000001, 1))
        self.assertEqual(struct.unpack("<ii", actual), (-2147483647, 1))
        for columns in (1, 7, 8, 31, 32, 33, 65):
            values = torch.randn(3, columns, generator=torch.Generator().manual_seed(columns))
            expected_words = []
            for row in values.tolist():
                for offset in range(0, columns, 32):
                    expected_words.append(
                        sum(
                            (1 << bit)
                            for bit, item in enumerate(row[offset : offset + 32])
                            if item >= 0
                        )
                    )
            self.assertEqual(
                packed_signs(values).tobytes(),
                struct.pack("<" + "I" * len(expected_words), *expected_words),
            )

    def test_historical_arithmetic_characterization(self) -> None:
        captured = record(
            cast(object, json.loads(Path("evidence/arithmetic-reference.json").read_text()))
        )
        expected_projection = record(captured["projection"])
        weight = torch.tensor([[0.2, -0.4, -1.0], [1.0, 1.4, -0.0]])
        value = torch.tensor([[0.1, 0.7, -0.2], [-0.3, 0.5, 1.2]], requires_grad=True)
        projection = Projection(
            weight,
            4,
            nn.Parameter(torch.tensor([0.1, -0.2, 0.3])),
            nn.Parameter(torch.tensor(0.7).log()),
        )
        with torch.no_grad():
            projection.midpoint.copy_(torch.tensor([0.05, -0.03]))
        output = projection.forward(value)
        output.sum().backward()
        self.assertTrue(
            torch.allclose(
                output, torch.tensor(expected_projection["output"]), atol=1e-7, rtol=1e-6
            )
        )
        assert value.grad is not None
        self.assertTrue(
            torch.allclose(
                value.grad, torch.tensor(expected_projection["input_grad"]), atol=1e-7, rtol=1e-6
            )
        )
        gradients = record(expected_projection["gradients"])
        for name, parameter in projection.named_parameters():
            assert parameter.grad is not None
            self.assertTrue(
                torch.allclose(parameter.grad, torch.tensor(gradients[name]), atol=1e-7, rtol=1e-6),
                name,
            )
        optimizer = torch.optim.AdamW(
            projection.parameters(), lr=1e-4, weight_decay=0, foreach=False
        )
        optimizer.step()
        updated = record(expected_projection["updated"])
        for name, parameter in projection.named_parameters():
            self.assertTrue(
                torch.allclose(parameter, torch.tensor(updated[name]), atol=1e-7, rtol=1e-6), name
            )
        cfg = Geometry(hidden=4, intermediate=8, heads=2, kv_heads=1, head_dim=2)
        tensor_shapes = {
            "attn_norm": (4,),
            "attn_q_norm": (2,),
            "attn_k_norm": (2,),
            "ffn_norm": (4,),
            "attn_q": (4, 4),
            "attn_k": (2, 4),
            "attn_v": (2, 4),
            "attn_output": (4, 4),
            "ffn_gate": (8, 4),
            "ffn_up": (8, 4),
            "ffn_down": (4, 8),
        }
        tensors = {
            "blk.0." + name + ".weight": torch.ones(shape)
            if len(shape) == 1
            else torch.sin(torch.arange(int(np.prod(shape)), dtype=torch.float32) * 0.37).reshape(
                shape
            )
            * 0.1
            for name, shape in tensor_shapes.items()
        }
        layer = Layer(tensors, "blk.0.", cfg)
        encoded = (
            torch.cos(torch.arange(12, dtype=torch.float32) * 0.23).reshape(3, 4) * 0.1
        ).requires_grad_()
        state = (
            torch.sin(torch.arange(64, dtype=torch.float32) * 0.13).reshape(16, 4) * 0.1
        ).requires_grad_()
        result = layer.forward(
            state,
            layer.context(encoded, torch.arange(3)),
            torch.arange(3, 19),
            torch.ones((16, 19), dtype=torch.bool),
        )
        result.sum().backward()
        expected_layer = record(
            read(Path("results/he4-checkpoint-migration/cache-layer-reference.json"))["layer"]
        )
        assert state.grad is not None and encoded.grad is not None
        for name, actual in (
            ("output", result),
            ("state_grad", state.grad),
            ("encoded_grad", encoded.grad),
        ):
            self.assertTrue(
                torch.allclose(actual, torch.tensor(expected_layer[name]), atol=1e-7, rtol=1e-6),
                name,
            )

    def tiny_model(self, window: int = 4096) -> tuple[W1M, torch.Tensor]:
        return tiny_model(window)

    def test_check_validates_every_token_against_current_vocabulary(self) -> None:
        model, features = self.tiny_model()
        tokens = tuple(range(20))
        model.check(features, tokens, (0,))
        for invalid in (False, True, -1, 20):
            with (
                self.subTest(token=invalid),
                self.assertRaisesRegex(ValueError, "invalid model inputs"),
            ):
                model.check(features, (*tokens[:-1], invalid), (0,))
        model.vocabulary = torch.cat((model.vocabulary, model.vocabulary[:1]))
        model.check(features, (*tokens[:-1], 20), (0,))

    def test_group_forward_matches_single_windows(self) -> None:
        for window in (4096, 5):
            model, features = self.tiny_model(window)
            tokens = tuple(range(20))
            for anchors in ((2,), (19,), (0, 3, 3, 9, 12, 19), (7, 1)):
                with torch.no_grad():
                    grouped = torch.nn.functional.linear(
                        model.group_hidden(features, tokens, anchors), model.vocabulary
                    )
                    for index, anchor in enumerate(anchors):
                        single = model.forward(features, tokens, anchor)
                        torch.testing.assert_close(grouped[index], single, rtol=0, atol=1e-5)
                        self.assertTrue(torch.equal(grouped[index].argmax(-1), single.argmax(-1)))
        with self.assertRaisesRegex(ValueError, "inputs"):
            model.group_hidden(features, tokens, ())
        with self.assertRaisesRegex(ValueError, "inputs"):
            model.group_hidden(features, tokens, (20,))
        with self.assertRaisesRegex(ValueError, "block size"):
            model.group_hidden(features, tokens, (2,), 17)

    def test_short_block_is_the_full_block_without_later_slots(self) -> None:
        model, features = self.tiny_model(5)
        cfg = model.geometry
        tokens = tuple(range(20))
        with torch.no_grad():
            for size in (2, 3, 4):
                grouped = torch.nn.functional.linear(
                    model.group_hidden(features, tokens, (2, 7, 12), size), model.vocabulary
                )
                for index, anchor in enumerate((2, 7, 12)):
                    positions = torch.arange(anchor, anchor + cfg.slots)
                    context = torch.arange(anchor)
                    keys = torch.cat((context, positions))
                    state = torch.nn.functional.embedding(
                        torch.tensor((tokens[anchor],) + (model.mask,) * (cfg.slots - 1)),
                        model.vocabulary,
                    )
                    encoded = rms(
                        model.fusion.forward(features[:anchor].float()),
                        model.encoder_norm,
                        cfg.epsilon,
                    )
                    for layer, module in enumerate(model.blocks):
                        block = cast(Layer, module)
                        allowed = (keys[None, :] < anchor + size) | (
                            keys[None, :] == positions[:, None]
                        )
                        if layer < cfg.layers - 1:
                            allowed &= (positions[:, None] - keys[None, :]).abs() < cfg.window
                        state = block.forward(
                            state, block.context(encoded, context), positions, allowed
                        )
                    masked = torch.nn.functional.linear(
                        rms(state, model.output_norm, cfg.epsilon), model.vocabulary
                    )[:size]
                    single = model.forward(features, tokens, anchor, size)
                    torch.testing.assert_close(single, masked, rtol=0, atol=1e-5)
                    torch.testing.assert_close(grouped[index], single, rtol=0, atol=1e-5)
                full = model.forward(features, tokens, 7)[:size]
                self.assertFalse(torch.allclose(full, model.forward(features, tokens, 7, size)))

    def test_group_gradient_is_mean_of_window_gradients(self) -> None:
        worker = self.fixture_worker("gradient")
        capture, windows = worker.samples.sample(0)
        parameters = dict(worker.model.named_parameters())

        def gradients(loss: torch.Tensor) -> dict[str, torch.Tensor]:
            result = {
                name: torch.zeros_like(value) if value.grad is None else value.grad.clone()
                for name, value in parameters.items()
            }
            worker.optimizer.zero_grad(set_to_none=True)
            return result

        worker.optimizer.zero_grad(set_to_none=True)
        grouped_loss = float(worker.group_loss(capture, windows))
        grouped = gradients(torch.zeros(()))
        singles: list[tuple[float, dict[str, torch.Tensor]]] = []
        for window in windows:
            loss = float(worker.group_loss(capture, (window,)))
            singles.append((loss, gradients(torch.zeros(()))))
            count = len(window.labels)
            logits = worker.model.forward(capture.features, capture.tokens, window.anchor)
            losses = torch.nn.functional.cross_entropy(
                logits[1 : 1 + count], torch.tensor(window.labels), reduction="none"
            )
            weights = torch.exp(-torch.arange(count) / 7)
            original = (losses * weights).sum() / weights.sum()
            original.backward()
            self.assertAlmostEqual(loss, float(original.detach()), places=5)
            for name, value in gradients(original).items():
                torch.testing.assert_close(singles[-1][1][name], value, rtol=1e-4, atol=1e-6)
        self.assertAlmostEqual(
            grouped_loss, sum(loss for loss, _ in singles) / len(windows), places=5
        )
        for name, value in grouped.items():
            mean = sum(gradient[name] for _, gradient in singles) / len(windows)
            torch.testing.assert_close(value, mean, rtol=1e-4, atol=1e-6)

    def test_sign_matches_previous_values_and_gradient(self) -> None:
        def previous(value: torch.Tensor) -> torch.Tensor:
            signs = torch.where(value >= 0, 1.0, -1.0)
            surrogate = value * (value.detach().abs() <= 1).to(value.dtype)
            return signs.detach() + (surrogate - surrogate.detach())

        one = torch.tensor(1.0)
        edges = torch.tensor([-2.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.0])
        edges = torch.cat(
            (
                edges,
                torch.nextafter(one, torch.tensor(2.0)).reshape(1),
                torch.nextafter(one, torch.tensor(0.0)).reshape(1),
                -torch.nextafter(one, torch.tensor(2.0)).reshape(1),
                -torch.nextafter(one, torch.tensor(0.0)).reshape(1),
                torch.randn(4096, generator=torch.Generator().manual_seed(3)) * 1.5,
            )
        )
        upstream = torch.randn(edges.shape, generator=torch.Generator().manual_seed(4))
        current_input = edges.clone().requires_grad_()
        previous_input = edges.clone().requires_grad_()
        current, old = hard_sign(current_input), previous(previous_input)
        self.assertTrue(torch.equal(current, old))
        (current * upstream).sum().backward()
        (old * upstream).sum().backward()
        assert current_input.grad is not None and previous_input.grad is not None
        self.assertTrue(torch.equal(current_input.grad, previous_input.grad))
        self.assertTrue(torch.equal(current_input.grad[:8] != 0, edges[:8].abs() <= 1))

    def test_tiny_six_layer_forward_and_update(self) -> None:
        model, features = self.tiny_model()
        for module in model.blocks:
            block = cast(Layer, module)
            self.assertIs(block.gate.log_gain, block.up.log_gain)
            self.assertIs(block.gate.log_clip, block.up.log_clip)
        logits = model.forward(features, tuple(range(20)), 2)
        self.assertEqual(tuple(logits.shape), (16, 20))
        self.assertTrue(bool(torch.isfinite(logits).all()))
        first = cast(Layer, model.blocks[0])
        gate = cast(Projection, first.gate)
        before = gate.latent_sign.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0, foreach=False)
        loss = torch.nn.functional.cross_entropy(logits[1:], torch.arange(3, 18))
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, gate.latent_sign))
        self.assertFalse(torch.cuda.is_initialized())

    def test_baseline_frozen_tables_export_and_branch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-frozen-") as directory:
            root = Path(directory)
            cfg = Geometry(hidden=256, intermediate=256, heads=32, kv_heads=8, head_dim=8, layers=1)
            source, vocabulary = gguf_fixture(root, cfg)
            corpus_ref = fixture_corpus(root, 256)
            old = load_w1m(source, vocabulary, 64 * 1024 * 1024, cfg)
            baseline_path = root / "baseline.gguf"
            writer = gguf.GGUFWriter(str(baseline_path), "dflash")
            expected = {}
            for index, (name, _, _) in enumerate(old.native_codes):
                if name == "output.weight":
                    continue
                kind = (
                    gguf.GGMLQuantizationType.Q4_K if index % 2 else gguf.GGMLQuantizationType.Q6_K
                )
                shape = shapes(cfg)[name]
                width = 144 if kind == gguf.GGMLQuantizationType.Q4_K else 210
                data = np.zeros((shape[0], shape[1] // 256 * width), dtype=np.uint8)
                writer.add_tensor(name, data, raw_dtype=kind)
                expected[name] = (kind, data.tobytes())
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            baseline = authenticated(baseline_path)
            model = load_w1m(
                source, vocabulary, 64 * 1024 * 1024, cfg, None, "baseline-k", baseline
            )
            corpus = Corpus(corpus_ref, 17, 64 * 1024 * 1024, 256)
            parent = TensorWorker(old, corpus, "old")
            state = parent.checkpoint(Store(root / "states"), 64 * 1024 * 1024)
            worker = TensorWorker(model, corpus, "new")
            self.assertEqual(model.parent_frozen_sha256, parent.frozen_sha256)
            with self.assertRaisesRegex(ValueError, "recipe"):
                worker.restore(state, 64 * 1024 * 1024)
            worker.restore(state, 64 * 1024 * 1024, "branch")
            self.assertIsNotNone(worker.frozen_transition)
            exported = export_w1m(
                worker,
                source,
                vocabulary,
                Store(root / "exports"),
                8 * 1024 * 1024,
                32 * 1024 * 1024,
            )
            for tensor in gguf.GGUFReader(str(exported.artifact.path)).tensors:
                if tensor.name in expected:
                    self.assertEqual(
                        (tensor.tensor_type, tensor.data.tobytes()), expected[tensor.name]
                    )
            child = worker.checkpoint(Store(root / "child"), 64 * 1024 * 1024)
            resumed_model = load_w1m(
                source, vocabulary, 64 * 1024 * 1024, cfg, None, "baseline-k", baseline
            )
            resumed = TensorWorker(resumed_model, corpus, "new")
            resumed.restore(child, 64 * 1024 * 1024)
            self.assertEqual(resumed.frozen_transition, worker.frozen_transition)
            with self.assertRaisesRegex(ValueError, "frozen"):
                resumed.restore(state, 64 * 1024 * 1024, "continue")
            with self.assertRaisesRegex(ValueError, "authenticated"):
                load_w1m(source, vocabulary, 64 * 1024 * 1024, cfg, None, "baseline-k")
            model.native_types = ()
            with self.assertRaisesRegex(ValueError, "frozen"):
                worker.verify_frozen()

    def test_gguf_loading_and_preflight(self) -> None:
        cfg = LOADER_GEOMETRY
        with tempfile.TemporaryDirectory(prefix="binary-loader-") as directory:
            root = Path(directory)
            loaded = loader_fixture(root)
            source_ref, vocabulary_ref = loaded.source, loaded.vocabulary
            initialization, corpus_ref = loaded.initialization, loaded.corpus
            with self.assertRaisesRegex(ValueError, "memory"):
                load_w1m(source_ref, vocabulary_ref, 0, cfg)
            model = load_w1m(source_ref, vocabulary_ref, 64 * 1024 * 1024, cfg)
            cached_model = load_w1m(
                source_ref, vocabulary_ref, 64 * 1024 * 1024, cfg, initialization
            )
            self.assertEqual(model.native_codes, cached_model.native_codes)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, cached_model.state_dict()[name]), name)
            with self.assertRaisesRegex(ValueError, "origin"):
                load_w1m(source_ref, source_ref, 64 * 1024 * 1024, cfg, initialization)
            self.assertEqual(model.mask, 19)
            block = cast(Layer, model.blocks[0])
            gate = cast(Projection, block.gate)
            self.assertTrue(torch.equal(gate.latent_sign, torch.ones((256, 256))))
            self.assertTrue(torch.equal(gate.scale, torch.ones(256)))
            corpus = Corpus(corpus_ref, 17, 64 * 1024 * 1024, 256)
            export_store = Store(root / "exports")
            exporter = TensorWorker(model, corpus, "export-fixture")
            exported = export_w1m(
                exporter,
                source_ref,
                vocabulary_ref,
                export_store,
                8 * 1024 * 1024,
                32 * 1024 * 1024,
            )
            cached_model.native_codes = ()
            independent = TensorWorker(cached_model, corpus, "export-fixture")
            self.assertEqual(independent.frozen_sha256, exporter.frozen_sha256)
            slow_export = export_w1m(
                independent,
                source_ref,
                vocabulary_ref,
                Store(root / "uncached-export"),
                8 * 1024 * 1024,
                32 * 1024 * 1024,
            )
            self.assertEqual(
                exported.artifact.path.read_bytes(), slow_export.artifact.path.read_bytes()
            )
            independent.model.native_codes = model.native_codes
            with self.assertRaisesRegex(ValueError, "frozen"):
                independent.verify_frozen()
            tensors = {
                tensor.name: tensor
                for tensor in gguf.GGUFReader(str(exported.artifact.path)).tensors
            }
            self.assertEqual(
                tensors["blk.0.ffn_gate.w1a1_packed"].data.tobytes(), b"\xff" * (256 * 256 // 8)
            )
            self.assertEqual(tensors["output.weight"].tensor_type.name, "Q4_K")
            self.assertEqual(tensors["output.weight"].data.tobytes(), b"\0" * (20 * 144))
            self.assertNotIn("token_embd.weight", tensors)
            with self.assertRaisesRegex(ValueError, "byte budget"):
                export_w1m(
                    exporter, source_ref, vocabulary_ref, export_store, 100, 32 * 1024 * 1024
                )
            self.assertEqual(export_store.latest("export-fixture"), exported)
            self.assertEqual(corpus.count, 2)
            self.assertEqual(corpus.unique_positions, 16)
            self.assertEqual((corpus.groups_per_pass, corpus.windows_per_update), (1, 2))
            expected = [corpus.locate(i)[1] for i in range(5)]
            self.assertEqual(expected[0], (8, 9))
            self.assertEqual(corpus.locate(0)[1], corpus.locate(corpus.groups_per_pass)[1])
            self.assertEqual(
                expected,
                [Corpus(corpus_ref, 17, 64 * 1024 * 1024, 256).locate(i)[1] for i in range(5)],
            )
            self.assertEqual(corpus.exposure(4)["mean_visits_upper_bound"], 120 / 16)
            single = Corpus(corpus_ref, 17, 64 * 1024 * 1024, 256, grouping=Grouping(1, 1))
            self.assertEqual((single.groups_per_pass, single.labels_per_update), (2, 15))
            self.assertEqual(sorted(single.locate(i)[1] for i in range(2)), [(8,), (9,)])
            intent = dict(loaded.intent)
            intent_path = root / "intent.json"
            intent_path.write_bytes(canonical(intent))
            sealed = Intent.load(intent_path)
            self.assertEqual(sealed.grouping, Grouping())
            intent_path.write_bytes(canonical({**intent, "frozen_format": "Q4_0"}))
            self.assertEqual(Intent.load(intent_path).recipe, sealed.recipe)
            intent_path.write_bytes(
                canonical(
                    {
                        **intent,
                        "frozen_format": "baseline-k",
                        "frozen_baseline": reference(source_ref),
                    }
                )
            )
            self.assertNotEqual(Intent.load(intent_path).recipe, sealed.recipe)
            intent_path.write_bytes(canonical({**intent, "frozen_format": "baseline-k"}))
            with self.assertRaisesRegex(ValueError, "authenticated"):
                Intent.load(intent_path)
            grouped = dict(intent)
            grouped["grouping"] = {"max_windows": 1, "activation_bytes": 1, "device_bytes": 2}
            intent_path.write_bytes(canonical(grouped))
            self.assertEqual(Intent.load(intent_path).grouping, Grouping(1, 1, 2))
            self.assertNotEqual(Intent.load(intent_path).recipe, sealed.recipe)
            for invalid in (
                {"max_windows": 0, "activation_bytes": 1, "device_bytes": 1},
                {"max_windows": 1, "activation_bytes": 2, "device_bytes": 1},
                {"max_windows": 1, "activation_bytes": 1},
            ):
                grouped["grouping"] = invalid
                intent_path.write_bytes(canonical(grouped))
                with self.assertRaises(ValueError):
                    Intent.load(intent_path)
            self.assertEqual(sealed.blocks, Blocks())
            stated = dict(intent)
            for value, same in (
                ({"slots": {"16": 1.0}, "position_weights": "decay"}, True),
                ({"slots": {"3": 2.0, "16": 1.0}, "position_weights": "decay"}, False),
            ):
                stated["blocks"] = value
                intent_path.write_bytes(canonical(stated))
                self.assertEqual(Intent.load(intent_path).recipe == sealed.recipe, same)
            self.assertEqual(Intent.load(intent_path).blocks, Blocks({3: 2.0, 16: 1.0}))
            for broken_blocks in (
                {"slots": {"1": 1.0}, "position_weights": "decay"},
                {"slots": {"03": 1.0}, "position_weights": "decay"},
                {"slots": {"4": 0.0}, "position_weights": "decay"},
                {"slots": {}, "position_weights": "decay"},
                {"slots": {"4": 1.0}, "position_weights": "reach"},
                {"slots": {"4": 1.0}},
            ):
                stated["blocks"] = broken_blocks
                intent_path.write_bytes(canonical(stated))
                with self.assertRaises(ValueError):
                    Intent.load(intent_path)
            stated["development"] = reference(corpus_ref)
            stated["blocks"] = {"slots": {"4": 1.0}, "position_weights": "reach"}
            intent_path.write_bytes(canonical(stated))
            with self.assertRaisesRegex(ValueError, "position weights must be decay"):
                Intent.load(intent_path)
            intent_path.write_bytes(canonical(dict(intent, round_states={})))
            with self.assertRaisesRegex(ValueError, "exact fields"):
                Intent.load(intent_path)
            self.assertEqual(sealed.optimization, Optimization())
            optimized = dict(intent)
            settings: Record = {
                "step_sizes": default_step_sizes(),
                "schedule": {
                    "decay": "constant",
                    "warmup_updates": 0,
                    "start_update": 0,
                    "final_update": None,
                },
                "latent_scale": {"kind": "raw"},
            }
            optimized["optimization"] = settings
            intent_path.write_bytes(canonical(optimized))
            self.assertEqual(Intent.load(intent_path).recipe, sealed.recipe)
            settings = {
                "step_sizes": {**default_step_sizes(), "sign": 4e-3},
                "schedule": {
                    "decay": "cosine",
                    "warmup_updates": 0,
                    "start_update": 0,
                    "final_update": 1,
                },
                "latent_scale": {"kind": "row", "multiple": 3},
            }
            optimized["optimization"] = settings
            intent_path.write_bytes(canonical(optimized))
            parsed = Intent.load(intent_path)
            self.assertEqual(
                parsed.optimization,
                Optimization(
                    {**default_step_sizes(), "sign": 4e-3}, Schedule("cosine", 0, 0, 1), 3.0
                ),
            )
            self.assertNotEqual(parsed.recipe, sealed.recipe)
            self.assertEqual(
                record(admission(parsed, corpus)["optimization"])["latent_multiple"], 3.0
            )
            for broken in (
                {**settings, "latent_scale": {"kind": "column", "multiple": 3}},
                {**settings, "latent_scale": {"kind": "row"}},
                {**settings, "schedule": {**record(settings["schedule"]), "final_update": 0}},
                {**settings, "schedule": {**record(settings["schedule"]), "decay": "linear"}},
                {**settings, "step_sizes": {"sign": 1e-3}},
                {key: value for key, value in settings.items() if key != "schedule"},
            ):
                optimized["optimization"] = broken
                intent_path.write_bytes(canonical(optimized))
                with self.assertRaises(ValueError):
                    Intent.load(intent_path)
            optimized["optimization"] = settings
            optimized["budget"] = {"updates": 2, "wall_seconds": 60, "attempts": 2, "retries": 0}
            intent_path.write_bytes(canonical(optimized))
            with self.assertRaisesRegex(ValueError, "final update"):
                admission(Intent.load(intent_path), corpus)
            editable = sealed.raw
            editable["authority_scope"] = "altered"
            self.assertEqual(sealed.raw["authority_scope"], "disposable-CPU-test")

    def test_model_update_budget_stops_campaign_without_live_captures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-loader-") as directory:
            root = Path(directory)
            loaded, intent, intent_path = scenario_intent(root)
            intent["science_policy"] = {
                "id": "synthetic-fixture-only",
                "min_unique_positions": 16,
                "max_mean_visits": 8,
            }
            index_ref, adapter = fixture_index(root, loaded.corpus)
            intent.update(
                corpus=reference(index_ref),
                input_adapter=adapter,
                model_update_seconds=1e-12,
                budget={"updates": 3, "wall_seconds": 60, "attempts": 4, "retries": 0},
            )
            intent_path.write_bytes(canonical(intent))
            bounded = root / "bounded-campaign"
            admitted = Intent.load(intent_path)
            bounded_receipt = admitted.seal(bounded / "intents")
            journal = Journal(bounded)
            journal.append(
                {
                    "kind": "started",
                    "attempt": "test",
                    "intent": admitted.sha256,
                    "controller": cast(Record, asdict(ProcessIdentity.read(os.getppid()))),
                }
            )
            journal.append(
                {
                    "kind": "process",
                    "attempt": "test",
                    "owner": cast(Record, asdict(ProcessIdentity.read(os.getpid()))),
                }
            )
            outcomes: list[str] = []
            live: list[int] = []

            class NativeBoundary:
                def start(self, worker: TensorWorker) -> None:
                    self.ready = worker.ready

                def limit(self) -> float:
                    return 1000.0

                def protected(self, kind: str) -> tuple[str, ...]:
                    return ()

                def evaluate(
                    self, worker: TensorWorker, state: StateRef, exported: StateRef, outcome: str
                ) -> None:
                    gc.collect()
                    live.append(sum(type(item) is Capture for item in gc.get_objects()))
                    outcomes.append(outcome)

                def resumed(self) -> None:
                    pass

            handlers = {value: signal.getsignal(value) for value in (signal.SIGINT, signal.SIGTERM)}
            try:
                run_leased(bounded_receipt, bounded, "test", NativeBoundary())
            finally:
                for value, handler in handlers.items():
                    signal.signal(value, handler)
            self.assertEqual(outcomes, ["model-update-budget"])
            self.assertEqual(live, [0])
            final = record(journal.report()["worker"])
            self.assertEqual(final["updates"], 1)
            self.assertGreater(number(record(final["accounting"])["successful_update_seconds"]), 0)

    def test_capture_tail_budget_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-capture-") as directory:
            root = Path(directory)

            def reference(path: Path) -> Artifact:
                return Artifact(
                    path, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size
                )

            files = []
            for tap in (2, 6, 10, 14, 18, 22, 26, 30):
                path = root / f"layer-{tap}.f32"
                path.write_bytes(np.full((24, 4), tap, dtype="<f4").tobytes())
                files.append(reference(path))
            for name, values in (
                ("inputs.npy", list(range(24))),
                ("label_positions.npy", list(range(8, 24))),
                ("labels.npy", list(range(100, 115)) + [999]),
            ):
                path = root / name
                np.save(path, np.asarray(values, dtype="int32"), allow_pickle=False)
                files.append(reference(path))
            metadata = {
                "taps": [2, 6, 10, 14, 18, 22, 26, 30],
                "feature_semantics": "zero_based_pre_block_input_all_tokens",
                "input_tokens": list(range(24)),
                "prompt_tokens": 8,
                "logit_positions": list(range(8, 24)),
                "greedy_ids": list(range(100, 115)) + [999],
                "eog_ids": [999],
            }
            path = root / "capture.json"
            path.write_text(json.dumps(metadata))
            original_metadata = path.read_bytes()
            spec = CaptureSpec("one", reference(path), tuple(files))
            capture = load_capture(spec, 128 * 1024, hidden=4)
            self.assertEqual([w.anchor for w in capture.windows], [8, 9])
            self.assertEqual(capture.windows[-1].labels[-1], 999)
            self.assertEqual(float(capture.features[0, 4]), 6)
            self.assertLessEqual(capture.bytes, 128 * 1024)
            with self.assertRaisesRegex(ValueError, "budget"):
                load_capture(spec, 32, hidden=4)
            cache = CaptureCache(128 * 1024, hidden=4)
            for index in range(5):
                cache.get(CaptureSpec(str(index), spec.metadata, spec.files))
                self.assertEqual(len(cache.entries), 1)
            cache.clear()
            self.assertEqual(len(cache.entries), 0)
            self.assertTrue(torch.equal(cache.get(spec).features, capture.features))
            cast(list[int], metadata["greedy_ids"])[0] = 1000
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "disagreement"):
                load_capture(
                    CaptureSpec("changed", reference(path), tuple(files)), 128 * 1024, hidden=4
                )
            path.write_bytes(original_metadata)
            files[0].path.write_bytes(b"x" * files[0].size)
            with self.assertRaisesRegex(ValueError, "content"):
                load_capture(spec, 128 * 1024, hidden=4)

    def fixture_worker(
        self,
        identity: str,
        device: str = "cpu",
        optimization: Optimization | None = None,
        blocks: Blocks | None = None,
        sizes: tuple[int, ...] | None = None,
    ) -> TensorWorker:
        model, features = self.tiny_model()
        model.to(device)
        windows: tuple[Supervision, ...] = (
            Window("fixture", 2, tuple(range(3, 18))),
            Window("fixture", 4, tuple(range(5, 20))),
            TailWindow("fixture", 17, (18, 19)),
        )
        capture = Capture(tuple(range(20)), features, windows)

        class Source:
            def sample(self, cursor: int) -> tuple[Capture, tuple[Supervision, ...]]:
                if cursor < 0:
                    raise ValueError("negative cursor")
                return capture, windows[cursor % 2 :]

        if optimization is not None and optimization.latent_multiple is not None:
            bound_latents(model, optimization.latent_multiple)
        return TensorWorker(
            model,
            Source(),
            identity,
            optimization=optimization,
            blocks=blocks,
            block_slots=None if sizes is None else lambda cursor: sizes[cursor % len(sizes)],
        )

    def test_physical_pieces_share_one_mean_and_adam_step(self) -> None:
        reference = self.fixture_worker("reference")
        capture, _ = reference.samples.sample(0)
        windows = tuple(TailWindow("fixture", i, (i + 1, i + 2, i + 3)) for i in range(1, 8))
        capture = replace(capture, windows=windows)
        expected = reference.update(capture, windows, 4)
        for limit, count in [(1, 7), (3, 3), (7, 1)]:
            split = self.fixture_worker("split")
            actual = split.update(replace(capture, piece_limit=limit), windows, 4)
            self.assertAlmostEqual(expected, actual, places=5)
            self.assertEqual(
                (split.pieces, split.max_pieces, split.split_steps), (count, count, int(count > 1))
            )
            self.assertEqual((split.updates, split.optimizer_updates, split.cursor), (1, 1, 1))
            self.assertAlmostEqual(split.last_gradient_norm, reference.last_gradient_norm, places=5)
            for a, b in zip(reference.model.parameters(), split.model.parameters(), strict=True):
                if a.grad is not None:
                    torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)
                    for field in ("exp_avg", "exp_avg_sq", "step"):
                        torch.testing.assert_close(
                            reference.optimizer.state[a][field],
                            split.optimizer.state[b][field],
                            atol=1e-6,
                            rtol=1e-4,
                        )
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_decay_weights_normalize_each_window(self) -> None:
        lengths = (3, 15, 1, 3, 15)
        parts = []
        for length in lengths:
            weights = torch.exp(-torch.arange(length) / 7)
            parts.append(weights / weights.sum() / len(lengths))
        self.assertTrue(torch.equal(label_weights(lengths), torch.cat(parts)))

    def test_random_blocks_resume_exactly(self) -> None:
        blocks = Blocks({3: 1.0, 5: 1.0, 16: 1.0})
        sizes = (3, 16, 5)
        with self.assertRaisesRegex(ValueError, "sampler"):
            self.fixture_worker("mixed", blocks=blocks)
        with tempfile.TemporaryDirectory() as directory:
            original = self.fixture_worker("mixed", blocks=blocks, sizes=sizes)
            original.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            parent = original.checkpoint(Store(Path(directory) / "states"), 4 * 1024 * 1024)
            original.run(Monotonic(), Budget(4, 60, 4), lambda: False)
            self.assertEqual(original.accounting.observed_labels, 6 + 17 + 10 + 4)
            resumed = self.fixture_worker("mixed", blocks=blocks, sizes=sizes)
            resumed.restore(parent, 8 * 1024 * 1024)
            resumed.run(Monotonic(), Budget(4, 60, 4), lambda: False)
            expected = dict(original.model.named_parameters())
            for name, value in resumed.model.named_parameters():
                self.assertTrue(torch.equal(value, expected[name]), name)
            moments = original.optimizer.state_dict()["state"]
            for key, state in resumed.optimizer.state_dict()["state"].items():
                self.assertTrue(torch.equal(state["exp_avg_sq"], moments[key]["exp_avg_sq"]))

    def test_offload_preserves_optimizer_rng_and_refuses_mutation(self) -> None:
        worker = self.fixture_worker("offload")
        worker.run(Monotonic(), Budget(1, 60, 1), lambda: False)
        before = torch.get_rng_state().clone()
        parameters = {
            name: value.detach().clone() for name, value in worker.model.named_parameters()
        }
        optimizer = {
            key: {
                name: value.clone() if torch.is_tensor(value) else value
                for name, value in state.items()
            }
            for key, state in worker.optimizer.state_dict()["state"].items()
        }
        with worker.offload() as info:
            self.assertEqual(info["cuda_allocated_bytes"], 0)
            self.assertFalse(worker.ready)
            torch.manual_seed(99)
            torch.rand(100, generator=torch.Generator().manual_seed(99))
            with self.assertRaises(ValueError):
                worker.step(worker.cursor)
        self.assertTrue(worker.ready)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for name, value in worker.model.named_parameters():
            self.assertTrue(torch.equal(value, parameters[name]))
        for key, state in worker.optimizer.state_dict()["state"].items():
            for name, value in state.items():
                self.assertTrue(torch.equal(value, optimizer[key][name]))
        with tempfile.TemporaryDirectory(prefix="binary-offload-") as directory:
            saved = worker.checkpoint(Store(Path(directory)), 4 * 1024 * 1024)
            expected = self.fixture_worker("offload")
            expected.restore(saved, 4 * 1024 * 1024)
            with worker.offload(
                release_gradients=True, retain_frozen=True, publication=saved
            ) as info:
                self.assertTrue(info["retained_frozen"])
                self.assertEqual(info["backing_state"], saved.artifact.sha256)
                self.assertTrue(all(value.grad is None for value in worker.model.parameters()))
            expected.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            worker.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            self.assertEqual(worker.progress.last_loss, expected.progress.last_loss)
            for name, value in worker.model.named_parameters():
                self.assertTrue(torch.equal(value, dict(expected.model.named_parameters())[name]))
            for key, state in worker.optimizer.state_dict()["state"].items():
                for name, value in state.items():
                    self.assertTrue(
                        torch.equal(value, expected.optimizer.state_dict()["state"][key][name])
                    )
            with self.assertRaisesRegex(ValueError, "current durable"):
                with worker.offload(release_gradients=True, retain_frozen=True, publication=saved):
                    pass
        bad = self.fixture_worker("offload-mutation")
        with self.assertRaisesRegex(ValueError, "frozen"):
            with bad.offload():
                bad.model.vocabulary.add_(1)
        self.assertFalse(bad.ready)

    def test_native_leader_waits_for_full_resume_budget(self) -> None:
        from benchmarks.resident import Evaluations

        with tempfile.TemporaryDirectory(prefix="binary-promotion-") as directory:
            for seconds in (121.0, 100.0):
                root = Path(directory) / str(int(seconds))
                hook = object.__new__(Evaluations)
                hook.store = Store(root)
                hook.raw = {"maximum_pause_seconds": 120}
                hook.status = {
                    "provisional_fast_leader": {"state": "old"},
                    "pending_selection": {"state": "new"},
                }
                journal = Journal(root / "0001-training")
                journal.append({"kind": "started", "attempt": "test", "controller": {"pid": 1}})
                journal.append(
                    {
                        "kind": "training-boundary",
                        "attempt": "test",
                        "boot": "boot",
                        "monotonic": 0.0,
                        "outcome": "model-update-time",
                    }
                )
                journal.append(
                    {
                        "kind": "training-ready",
                        "attempt": "test",
                        "boot": "boot",
                        "monotonic": seconds,
                    }
                )
                if seconds > 120:
                    with self.assertRaisesRegex(ValueError, "exceeded budget"):
                        hook.resumed()
                    self.assertEqual(hook.status["provisional_fast_leader"], {"state": "old"})
                    self.assertIn("pending_selection", hook.status)
                else:
                    hook.resumed()
                    self.assertEqual(hook.status["provisional_fast_leader"], {"state": "new"})
                    self.assertNotIn("pending_selection", hook.status)

    def test_tensor_resume_next_update_and_branch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-resume-") as directory:
            store = Store(Path(directory))
            original = self.fixture_worker("recipe")
            original.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            parent = original.checkpoint(store, 4 * 1024 * 1024)
            parent_bytes = parent.artifact.path.read_bytes()
            original.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            expected_loss = original.progress.last_loss
            expected = {
                name: value.detach().clone() for name, value in original.model.named_parameters()
            }
            resumed = self.fixture_worker("recipe")
            resumed.restore(parent, 8 * 1024 * 1024)
            self.assertEqual(resumed.updates, 1)
            resumed.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            self.assertEqual(resumed.progress.last_loss, expected_loss)
            for name, value in resumed.model.named_parameters():
                self.assertTrue(torch.equal(value, expected[name]), name)
            self.assertEqual(parent.artifact.path.read_bytes(), parent_bytes)
            spent = original.progress.wall_seconds
            original.restore(parent, 8 * 1024 * 1024)
            self.assertEqual(
                (
                    original.progress.updates,
                    original.progress.attempts,
                    original.progress.discarded,
                ),
                (1, 2, 1),
            )
            self.assertGreaterEqual(original.progress.wall_seconds, spent)
            original.run(Monotonic(), Budget(2, 60, 3), lambda: False)
            for name, value in original.model.named_parameters():
                self.assertTrue(torch.equal(value, expected[name]), name)

            branch = self.fixture_worker("changed-recipe")
            branch.restore(parent, 8 * 1024 * 1024, mode="branch")
            self.assertEqual((branch.updates, branch.cursor, branch.optimizer_updates), (1, 0, 0))
            self.assertFalse(branch.optimizer.state)
            branch.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            self.assertEqual((branch.updates, branch.cursor, branch.optimizer_updates), (2, 1, 1))
            self.assertIn(parent.artifact.sha256, branch.lineage)
            broken = self.fixture_worker("recipe")
            broken.progress.needs_recovery = True
            with self.assertRaisesRegex(ValueError, "incomplete"):
                broken.checkpoint(Store(Path(directory) / "invalid"), 4 * 1024 * 1024)
            state = torch.load(parent.artifact.path, map_location="cpu", weights_only=True)
            self.assertEqual((state["schema"], state["position_weights"]), (5, None))
            weighted = dict(state, position_weights=[1.0] * 15)
            retired = Store(Path(directory) / "retired").commit_with(
                lambda output: torch.save(weighted, output), "recipe", 1, 4 * 1024 * 1024
            )
            with self.assertRaisesRegex(ValueError, "development-weighted"):
                checkpoint_accounting(retired, 8 * 1024 * 1024)
            with self.assertRaisesRegex(ValueError, "development-weighted"):
                self.fixture_worker("recipe").restore(retired, 8 * 1024 * 1024)
            self.assertNotIn("vocabulary", state["model"])
            self.assertNotIn("fusion.operand", state["model"])
            self.assertEqual(state["frozen_sha256"], original.frozen_sha256)
            legacy_state = dict(state)
            legacy_state.pop("position_weights")
            for schema in (4, 3):
                if schema == 3:
                    legacy_state.pop("accounting")
                legacy_state["schema"] = schema
                legacy_reference = Store(Path(directory) / f"schema-{schema}").commit_with(
                    lambda output: torch.save(legacy_state, output), "recipe", 1, 4 * 1024 * 1024
                )
                legacy_worker = self.fixture_worker("recipe")
                legacy_worker.restore(legacy_reference, 8 * 1024 * 1024)
                legacy_worker.run(Monotonic(), Budget(2, 60, 2), lambda: False)
                for name, value in legacy_worker.model.named_parameters():
                    self.assertTrue(torch.equal(value, expected[name]), name)
            first_state = next(iter(state["optimizer"]["state"].values()))
            square = first_state["exp_avg_sq"]
            first_state["exp_avg_sq"] = torch.full_like(square, -1)
            negative = Store(Path(directory) / "negative").commit_with(
                lambda output: torch.save(state, output), "recipe", 1, 4 * 1024 * 1024
            )
            with self.assertRaisesRegex(ValueError, "negative optimizer second moment"):
                self.fixture_worker("recipe").restore(negative, 8 * 1024 * 1024)
            first_state["exp_avg_sq"] = square
            first_state["exp_avg"] = torch.zeros((1,))
            malformed = Store(Path(directory) / "malformed").commit_with(
                lambda output: torch.save(state, output), "recipe", 1, 4 * 1024 * 1024
            )
            with self.assertRaisesRegex(ValueError, "moment geometry"):
                self.fixture_worker("recipe").restore(malformed, 8 * 1024 * 1024)

    def test_previous_optimizer_layout_continues_and_branches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = self.fixture_worker("previous-code")
            previous.optimizer = torch.optim.AdamW(
                [
                    {"params": group["params"], "lr": group["lr"], "name": group["name"]}
                    for group in previous.optimizer.param_groups
                ],
                weight_decay=0,
                foreach=False,
            )
            previous.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            parent = previous.checkpoint(Store(root / "previous"), 4 * 1024 * 1024)
            saved = torch.load(parent.artifact.path, weights_only=True)
            self.assertEqual(saved["schema"], 5)
            self.assertEqual(
                {
                    (group["foreach"], group["fused"])
                    for group in saved["optimizer"]["param_groups"]
                },
                {(False, None)},
            )
            for mode in ("continue", "branch"):
                worker = self.fixture_worker("grouped-recipe")
                worker.restore(parent, 8 * 1024 * 1024, mode=mode)
                self.assertEqual(worker.cursor, 0)
                self.assertTrue(all(group["fused"] for group in worker.optimizer.param_groups))
                self.assertEqual(worker.optimizer_updates, 1 if mode == "continue" else 0)
                worker.run(Monotonic(), Budget(3, 60, 3), lambda: False)
                self.assertEqual((worker.updates, worker.cursor), (3, 2))
                self.assertEqual(worker.accounting.observed_labels, 32 + 32 + 17)
                steps = {
                    float(state["step"])
                    for state in worker.optimizer.state_dict()["state"].values()
                }
                self.assertEqual(steps, {3.0 if mode == "continue" else 2.0})
                child = worker.checkpoint(Store(root / mode), 4 * 1024 * 1024)
                resumed = self.fixture_worker("grouped-recipe")
                resumed.restore(child, 8 * 1024 * 1024)
                self.assertEqual(resumed.cursor, 2)

    def test_schedule_multiplier_values_and_refusals(self) -> None:
        self.assertEqual([Schedule().multiplier(u) for u in (0, 1, 10**6)], [1.0, 1.0, 1.0])
        warm = Schedule("constant", 4, 10)
        self.assertEqual([warm.multiplier(u) for u in range(10, 16)], [0.25, 0.5, 0.75, 1, 1, 1])
        cosine = Schedule("cosine", 2, 0, 6)
        values = [cosine.multiplier(u) for u in range(6)]
        self.assertEqual(values[:3], [0.5, 1.0, 1.0])
        self.assertAlmostEqual(values[4], 0.5)
        self.assertTrue(all(b < a for a, b in zip(values[2:], values[3:], strict=False)))
        self.assertGreater(values[5], 0)
        for updates in (6, 7):
            with self.assertRaisesRegex(ValueError, "final update"):
                cosine.multiplier(updates)
        with self.assertRaisesRegex(ValueError, "start"):
            warm.multiplier(9)
        for invalid in (
            lambda: Schedule("cosine", 2, 0, 2),
            lambda: Schedule("cosine", 0, 5, None),
            lambda: Schedule("constant", 0, 0, 5),
            lambda: Schedule("constant", -1),
            lambda: Optimization({**default_step_sizes(), "sign": 0.0}),
            lambda: Optimization({"sign": 1e-3}),
            lambda: Optimization(latent_multiple=0.0),
        ):
            with self.assertRaises(ValueError):
                invalid()

    def test_scheduled_step_sizes_resume_exactly_and_continue_with_new_rates(self) -> None:
        rates = {**default_step_sizes(), "sign": 2e-3, "norm": 3e-5}
        recipe = Optimization(rates, Schedule("cosine", 1, 0, 4))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = self.fixture_worker("scheduled", optimization=recipe)
            observed: list[dict[str, float]] = []
            for updates in range(1, 4):
                original.run(Monotonic(), Budget(updates, 60, updates), lambda: False)
                observed.append(
                    {str(g["name"]): float(g["lr"]) for g in original.optimizer.param_groups}
                )
                if updates == 1:
                    parent = original.checkpoint(Store(root / "scheduled"), 4 * 1024 * 1024)
            for index, rates_now in enumerate(observed):
                factor = recipe.schedule.multiplier(index)
                self.assertEqual(rates_now, {k: v * factor for k, v in rates.items()})
            self.assertLess(observed[2]["sign"], observed[1]["sign"])
            expected = {k: v.detach().clone() for k, v in original.model.named_parameters()}
            resumed = self.fixture_worker("scheduled", optimization=recipe)
            resumed.restore(parent, 8 * 1024 * 1024)
            resumed.run(Monotonic(), Budget(3, 60, 3), lambda: False)
            self.assertEqual(resumed.progress.last_loss, original.progress.last_loss)
            for name, value in resumed.model.named_parameters():
                self.assertTrue(torch.equal(value, expected[name]), name)
            with self.assertRaisesRegex(ValueError, "final update"):
                original.run(Monotonic(), Budget(5, 60, 5), lambda: False)

            default = self.fixture_worker("default")
            default.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            old = default.checkpoint(Store(root / "default"), 4 * 1024 * 1024)
            changed = Optimization({**default_step_sizes(), "sign": 4e-3})
            for mode in ("continue", "branch"):
                worker = self.fixture_worker("changed-rates", optimization=changed)
                worker.restore(old, 8 * 1024 * 1024, mode=mode)
                worker.run(Monotonic(), Budget(2, 60, 2), lambda: False)
                sign = next(g for g in worker.optimizer.param_groups if g["name"] == "sign")
                self.assertEqual(sign["lr"], 4e-3)
                child = worker.checkpoint(Store(root / mode), 4 * 1024 * 1024)
                again = self.fixture_worker("changed-rates", optimization=changed)
                again.restore(child, 8 * 1024 * 1024)
                self.assertEqual(again.updates, 2)

    def test_bounded_latents_keep_initial_outputs_and_stay_clamped(self) -> None:
        raw, features = self.tiny_model()
        bounded, _ = self.tiny_model()
        bound_latents(bounded, 3.0)
        tokens = tuple(range(20))
        with torch.no_grad():
            self.assertTrue(
                torch.equal(raw.forward(features, tokens, 2), bounded.forward(features, tokens, 2))
            )
            self.assertTrue(
                torch.equal(
                    raw.group_hidden(features, tokens, (2, 9)),
                    bounded.group_hidden(features, tokens, (2, 9)),
                )
            )
        for (name, before), after in zip(raw.named_parameters(), bounded.parameters(), strict=True):
            if name.endswith("latent_sign"):
                self.assertEqual(
                    packed_signs(before).tobytes(), packed_signs(after).tobytes(), name
                )
                self.assertLessEqual(float(after.detach().abs().max()), 1.0)
                row_mean = before.abs().mean(-1, keepdim=True)
                expected = (before / (3 * row_mean)).clamp(-1, 1)
                self.assertTrue(torch.equal(after, expected), name)
            else:
                self.assertTrue(torch.equal(before, after), name)
        projection = Projection(
            torch.tensor([[0.0, -0.0, 2.0, -14.0], [0.0, 0.0, 0.0, 0.0]]),
            4,
            nn.Parameter(torch.zeros(4)),
            nn.Parameter(torch.tensor(0.0)),
        )
        bound_latents(projection, 2.0)
        self.assertEqual(projection.latent_sign.tolist(), [[0.0, -0.0, 0.25, -1.0], [0.0] * 4])
        self.assertEqual(hard_sign(projection.latent_sign).tolist(), [[1, 1, 1, -1], [1] * 4])

        large = {**default_step_sizes(), "sign": 0.5}
        unclamped = self.fixture_worker("raw-large", optimization=Optimization(large))
        clamped = self.fixture_worker(
            "bounded-large", optimization=Optimization(large, latent_multiple=3.0)
        )
        for worker in (unclamped, clamped):
            worker.run(Monotonic(), Budget(4, 60, 4), lambda: False)
        latents = [
            module.latent_sign
            for module in clamped.model.modules()
            if isinstance(module, Projection)
        ]
        values = torch.cat([value.detach().flatten() for value in latents])
        self.assertLessEqual(float(values.abs().max()), 1.0)
        self.assertTrue(bool((values.abs() == 1).any()))
        raw_values = torch.cat(
            [
                module.latent_sign.detach().flatten()
                for module in unclamped.model.modules()
                if isinstance(module, Projection)
            ]
        )
        self.assertGreater(float(raw_values.abs().max()), 1.0)
        clamped.optimizer.zero_grad(set_to_none=True)
        capture, windows = clamped.samples.sample(0)
        clamped.group_loss(capture, windows)
        endpoint = [
            (value.grad[value.abs() == 1] != 0).any()
            for value in latents
            if value.grad is not None and bool((value.abs() == 1).any())
        ]
        self.assertTrue(bool(torch.stack(endpoint).any()))

    def test_short_blocks_admit_only_reachable_positions(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loaded = loader_fixture(root)
            path = root / "intent.json"
            intent = dict(loaded.intent, blocks=Blocks({4: 1.0}).encode())
            path.write_bytes(canonical(intent))
            parsed = Intent.load(path)
            corpus = Corpus(loaded.corpus, 17, 64 * 1024 * 1024, 256, blocks=parsed.blocks)
            exposure = corpus.exposure(4)
            self.assertEqual(exposure["stored_distinct_positions"], 16)
            self.assertEqual(exposure["distinct_positions"], 4)
            self.assertEqual(exposure["mean_visits_upper_bound"], 6)
            with self.assertRaisesRegex(ValueError, "minimum distinct-data"):
                admission(parsed, corpus)
            policy = record(intent["science_policy"])
            policy.update(min_unique_positions=4, max_mean_visits=2)
            path.write_bytes(canonical(intent))
            with self.assertRaisesRegex(ValueError, "maximum data-reuse"):
                admission(Intent.load(path), corpus)
            policy["max_mean_visits"] = 3
            path.write_bytes(canonical(intent))
            accepted = admission(Intent.load(path), corpus)
            self.assertEqual(record(accepted["exposure"])["maximum_attempt_mean_visits"], 3)
            corpus.rows = (
                replace(
                    corpus.rows[0],
                    anchors=(1, 2, 10, 15),
                    label_lengths=(3, 1, 2, 15),
                    unique_positions=20,
                ),
            )
            corpus._index(17, 64 * 1024 * 1024, 256, 0)
            self.assertEqual((corpus.stored_positions, corpus.unique_positions), (20, 8))

    def test_plain_grouping_covers_each_window_once_per_pass(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as directory:
            corpus = Corpus(
                fixture_corpus(Path(directory), 4),
                5,
                32 * 1024 * 1024,
                4,
                grouping=Grouping(4),
            )
            template = corpus.rows[0]
            corpus.rows = tuple(
                replace(
                    template,
                    prompt=replace(template.prompt, identity=f"row-{index}"),
                    anchors=tuple(range(10, 10 + count)),
                    label_lengths=(),
                    unique_positions=count + 14 if count else 0,
                )
                for index, count in enumerate((5, 1, 12, 0, 3))
            )
            corpus._index(5, 32 * 1024 * 1024, 4, 0)
            self.assertEqual(corpus.limits, (4, 1, 4, 1, 3))
            self.assertEqual((corpus.groups_per_pass, corpus.windows_per_update), (7, 4))
            self.assertFalse(corpus.members)
            self.assertEqual(
                [(corpus.locate(i)[0].prompt.identity, corpus.locate(i)[1]) for i in range(7)],
                [
                    ("row-4", (10, 11, 12)),
                    ("row-1", (10,)),
                    ("row-2", (10, 18, 20, 21)),
                    ("row-0", (12, 13, 14)),
                    ("row-0", (10, 11)),
                    ("row-2", (11, 16, 17, 19)),
                    ("row-2", (12, 13, 14, 15)),
                ],
            )
            seen: list[tuple[str, int]] = []
            for cursor in range(corpus.groups_per_pass):
                row, anchors = corpus.locate(cursor)
                self.assertTrue(1 <= len(anchors) <= 4)
                self.assertEqual(list(anchors), sorted(anchors))
                seen.extend((row.prompt.identity, anchor) for anchor in anchors)
            expected = [
                (f"row-{index}", 10 + offset)
                for index, count in enumerate((5, 1, 12, 0, 3))
                for offset in range(count)
            ]
            self.assertEqual(sorted(seen), sorted(expected))
            self.assertEqual(corpus.locate(7), corpus.locate(0))
            self.assertEqual(
                sorted(len(corpus.locate(cursor)[1]) for cursor in range(7)), [1, 2, 3, 3, 4, 4, 4]
            )
            self.assertEqual({corpus.slots(cursor) for cursor in range(7)}, {16})
            corpus.blocks = Blocks({4: 1.0})
            corpus._index(5, 32 * 1024 * 1024, 4, 0)
            self.assertEqual(corpus.limits, (5, 1, 12, 1, 3))
            self.assertEqual((corpus.groups_per_pass, corpus.labels_per_update), (4, 36))
            self.assertEqual((corpus.stored_positions, corpus.unique_positions), (77, 29))
            corpus.grouping = Grouping(8)
            corpus.blocks = Blocks({2: 1.0, 16: 2.0})
            corpus._index(5, 32 * 1024 * 1024, 4, 0)
            self.assertEqual(corpus.block_limits[2], (5, 1, 12, 1, 3))
            plan = [(corpus.slots(c), corpus.locate(c)) for c in range(corpus.groups_per_pass)]
            self.assertEqual(
                [(slots, row.prompt.identity, anchors) for slots, (row, anchors) in plan],
                [
                    (16, "row-4", (10, 11, 12)),
                    (16, "row-2", (11, 12, 13, 14, 15, 19)),
                    (2, "row-2", (10, 16, 17, 18, 20, 21)),
                    (16, "row-1", (10,)),
                    (16, "row-0", (10, 11, 12, 13, 14)),
                ],
            )
            self.assertEqual({slots for slots, _ in plan}, {2, 16})
            reachable = {
                (row.prompt.identity, anchor + offset)
                for slots, (row, anchors) in plan
                for anchor in anchors
                for offset in range(slots - 1)
            }
            self.assertEqual(corpus.unique_positions, len(reachable))
            self.assertLess(corpus.unique_positions, corpus.stored_positions)
            seen = []
            for slots, (row, anchors) in plan:
                limit = corpus.block_limits[slots][corpus.rows.index(row)]
                self.assertTrue(1 <= len(anchors) <= limit)
                seen.extend((row.prompt.identity, anchor) for anchor in anchors)
            self.assertEqual(sorted(seen), sorted(expected))
            again = Corpus.__new__(Corpus)
            again.__dict__.update(corpus.__dict__)
            again._index(5, 32 * 1024 * 1024, 4, 0)
            self.assertEqual(again.group_slots, corpus.group_slots)
            self.assertEqual(again.locate(3), corpus.locate(3))
            self.assertEqual(corpus.slots(corpus.groups_per_pass + 1), corpus.slots(1))

    def test_group_positions_fit_the_largest_row(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as directory:
            corpus = Corpus(fixture_corpus(Path(directory), 4), 5, 32 * 1024 * 1024, 4)
            template = corpus.rows[0]
            for count, width in ((65536, 2), (65537, 8)):
                anchors = tuple(range(100000, 100000 + count))
                corpus.rows = (
                    replace(
                        template, anchors=anchors, label_lengths=(), unique_positions=count + 14
                    ),
                )
                corpus._index(5, 32 * 1024 * 1024, 4, 0)
                corpus.locate(0)
                self.assertEqual(corpus.members.itemsize, width)
                self.assertEqual(max(corpus.members), count - 1)
                self.assertEqual(corpus.starts[-1], count)
                self.assertEqual(corpus.locate(corpus.groups_per_pass), corpus.locate(0))

    def test_continuation_keeps_optimizer_and_dataset_exposure_origin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = self.fixture_worker("old-recipe")
            original.accounting.dataset = "a" * 64
            original.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            parent = original.checkpoint(Store(root / "old"), 4 * 1024 * 1024)
            changed = self.fixture_worker("new-recipe")
            changed.accounting.dataset = "b" * 64
            changed.restore(parent, 8 * 1024 * 1024, mode="continue")
            self.assertEqual(changed.optimizer_updates, 1)
            self.assertEqual(changed.accounting.dataset_start_updates, 1)
            self.assertEqual(changed.accounting.dataset_labels, 0)
            self.assertEqual(changed.accounting.observed_labels, 32)
            changed.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            saved = changed.checkpoint(Store(root / "new"), 4 * 1024 * 1024)
            resumed = self.fixture_worker("new-recipe")
            resumed.accounting.dataset = "b" * 64
            resumed.restore(saved, 8 * 1024 * 1024)
            self.assertEqual(resumed.accounting.dataset_labels, 32)
            self.assertEqual(resumed.accounting.dataset_start_updates, 1)
            self.assertEqual(resumed.accounting.observed_labels, 64)
            self.assertEqual(resumed.accounting.encode(), changed.accounting.encode())
            wrong = self.fixture_worker("new-recipe")
            wrong.accounting.dataset = "c" * 64
            with self.assertRaisesRegex(ValueError, "dataset identity"):
                wrong.restore(saved, 8 * 1024 * 1024)

    def test_frozen_state_guards_and_schema_refusal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-frozen-") as directory:
            root = Path(directory)
            worker = self.fixture_worker("recipe")
            parent = worker.checkpoint(Store(root / "states"), 4 * 1024 * 1024)
            changed = self.fixture_worker("recipe")
            with torch.no_grad():
                changed.model.vocabulary[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "frozen source"):
                changed.checkpoint(Store(root / "changed"), 4 * 1024 * 1024)
            self.assertFalse(changed.ready)
            other = self.fixture_worker("recipe")
            with torch.no_grad():
                other.model.vocabulary[0, 0] += 1
            replacement = TensorWorker(other.model, other.samples, "recipe")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                replacement.restore(parent, 8 * 1024 * 1024)
            state = torch.load(parent.artifact.path, map_location="cpu", weights_only=True)
            state["schema"] = 2
            old = Store(root / "old").commit_with(
                lambda output: torch.save(state, output), "recipe", 0, 4 * 1024 * 1024
            )
            with self.assertRaisesRegex(ValueError, "unsupported tensor state"):
                self.fixture_worker("recipe").restore(old, 8 * 1024 * 1024)

    def test_diagnostic_categories_reconcile_without_changing_rng(self) -> None:
        from bitdraft.numerical.diagnostics import Diagnostics

        model, features = self.tiny_model()
        capture = Capture(tuple([1] * 20), features, (Window("sample", 0, tuple([1] * 15)),))

        class Cache(CaptureCache):
            def get(self, spec: CaptureSpec) -> Capture:
                return capture

        diagnostics = Diagnostics.__new__(Diagnostics)
        diagnostics.windows = tuple((str(index), 0) for index in range(120))
        reference = Artifact(Path("/unused"), "a" * 64, 1)
        diagnostics.specs = {
            str(index): CaptureSpec(str(index), reference, ()) for index in range(120)
        }
        diagnostics.categories = {
            str(index): "code" if index % 2 else "writing" for index in range(120)
        }
        diagnostics.cache = Cache(1024)
        diagnostics.groups = {}
        before = torch.get_rng_state()
        result = diagnostics.measure(model)
        groups = record(result["by_category"])
        self.assertEqual(sum(integer(record(value)["windows"]) for value in groups.values()), 120)
        self.assertEqual(
            sum(integer(record(value)["labels"]) for value in groups.values()), result["labels"]
        )
        self.assertEqual(
            record(groups["code"])["mean_loss"], record(groups["writing"])["mean_loss"]
        )
        leading = record(result["positions"])
        self.assertEqual(leading["windows"], [120] * 15)
        self.assertEqual(
            record(diagnostics.measure(model, 3)["positions"])["windows"], [120, 120] + [0] * 13
        )
        top1 = [number(value) for value in sequence(leading["top1"])]
        survival = [number(value) for value in sequence(leading["prefix_survival"])]
        self.assertEqual(survival[0], top1[0])
        self.assertTrue(all(0 <= value <= 1 for value in top1 + survival))
        self.assertTrue(all(b <= a for a, b in zip(survival, survival[1:], strict=False)))
        self.assertTrue(all(alive <= top for alive, top in zip(survival, top1, strict=True)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        extra = Diagnostics.__new__(Diagnostics)
        extra.windows = diagnostics.windows[:20]
        extra.specs = diagnostics.specs
        extra.categories = diagnostics.categories
        extra.cache = Cache(1024)
        extra.groups = {}
        diagnostics.groups = {"agentic-coding": extra, "thinking-on": extra}
        extended = diagnostics.measure(model)
        self.assertEqual({key: extended[key] for key in result}, result)
        self.assertEqual(record(record(extended["groups"])["agentic-coding"])["windows"], 20)
        self.assertGreaterEqual(number(extended["added_seconds"]), 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


TABLE_RATES = {**default_step_sizes(), "table": 1e-4}
OMITTED_RECIPE = "75522ef2453c56d78b8b8d5bfef298c2d0cb611d0fe97064be0a15663d62f2da"
OMITTED_OPTIMIZED_RECIPE = "f91f0ed820c22f3fbc33595acf66dbc6af6e22568dccf175206d87c2d14d115c"
OMITTED_FROZEN = "2497bf9e0074fbfffb8a8c59c68b74515d6c62d259b616d70bba0e8d64babe5e"
OMITTED_EXPORT = "8d76fc3fe04fe227b9ba193d4645b940c554339f6f94b426ad23ec6cc6723250"
TINY_FROZEN = "5027f6ecc69649f3490c41bb4c90a8568fe53d4aee85ce71d3314eca35b24a40"


def table_optimization() -> Record:
    return {**row_optimization(), "step_sizes": TABLE_RATES}


def execute_leased(intent_path: Path, output: Path) -> Intent:
    admitted = Intent.load(intent_path)
    receipt = admitted.seal(output / "intents")
    journal = Journal(output)
    journal.append(
        {
            "kind": "started",
            "attempt": "test",
            "intent": admitted.sha256,
            "controller": cast(Record, asdict(ProcessIdentity.read(os.getppid()))),
        }
    )
    journal.append(
        {
            "kind": "process",
            "attempt": "test",
            "owner": cast(Record, asdict(ProcessIdentity.read(os.getpid()))),
        }
    )
    handlers = {value: signal.getsignal(value) for value in (signal.SIGINT, signal.SIGTERM)}
    try:
        run_leased(receipt, output, "test")
    finally:
        for value, handler in handlers.items():
            signal.signal(value, handler)
    return admitted


def gguf_tables(path: Path) -> dict[str, tuple[str, bytes]]:
    return {
        tensor.name: (tensor.tensor_type.name, tensor.data.tobytes())
        for tensor in gguf.GGUFReader(str(path)).tensors
        if is_table(tensor.name)
    }


class TestTrainedTables(unittest.TestCase):
    def test_omitted_trained_tables_keep_recipe_fingerprint_and_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-tables-") as directory:
            root = Path(directory)
            loaded = loader_fixture(root)
            fixed = {
                key: {
                    "path": str(record(loaded.intent[key])["path"]),
                    "sha256": str(i) * 64,
                    "bytes": 7,
                }
                for i, key in enumerate(("source", "vocabulary", "corpus", "initialization"), 1)
            }
            base: Record = {**loaded.intent, **fixed, "code_sha256": "0" * 64}
            path = root / "intent.json"

            def parse(changes: Record) -> Intent:
                path.write_bytes(canonical({**base, **changes}))
                return Intent.load(path)

            self.assertEqual(parse({}).recipe, OMITTED_RECIPE)
            self.assertEqual(parse({"trained_tables": False}).recipe, OMITTED_RECIPE)
            self.assertFalse(parse({"trained_tables": False}).trained_tables)
            optimized: Record = {"optimization": row_optimization()}
            self.assertEqual(parse(optimized).recipe, OMITTED_OPTIMIZED_RECIPE)
            self.assertEqual(
                parse({**optimized, "trained_tables": False}).recipe, OMITTED_OPTIMIZED_RECIPE
            )
            trained = parse({"trained_tables": True, "optimization": table_optimization()})
            self.assertTrue(trained.trained_tables)
            self.assertEqual(trained.optimization.step_sizes["table"], 1e-4)
            self.assertNotIn(trained.recipe, (OMITTED_RECIPE, OMITTED_OPTIMIZED_RECIPE))
            larger = parse(
                {
                    "trained_tables": True,
                    "optimization": {
                        **row_optimization(),
                        "step_sizes": {**TABLE_RATES, "table": 1e-3},
                    },
                }
            )
            self.assertNotEqual(larger.recipe, trained.recipe)
            refusals: list[tuple[Record, str]] = [
                ({"trained_tables": True}, "explicit table step size"),
                ({"trained_tables": True, **optimized}, "explicit table step size"),
                ({"optimization": table_optimization()}, "requires trained_tables"),
                ({"trained_tables": 1, "optimization": table_optimization()}, "true or false"),
                (
                    {
                        "trained_tables": True,
                        "optimization": table_optimization(),
                        "frozen_format": "baseline-k",
                        "frozen_baseline": fixed["source"],
                    },
                    "baseline-k",
                ),
            ]
            for changes, message in refusals:
                with self.assertRaisesRegex(ValueError, message):
                    parse(changes)
            with self.assertRaisesRegex(ValueError, "step sizes"):
                Optimization({**TABLE_RATES, "other": 1e-4})
            corpus = Corpus(loaded.corpus, 17, 64 * 1024 * 1024, 256)
            for model in (
                load_w1m(loaded.source, loaded.vocabulary, 64 * 1024 * 1024, LOADER_GEOMETRY),
                load_w1m(
                    loaded.source,
                    loaded.vocabulary,
                    64 * 1024 * 1024,
                    LOADER_GEOMETRY,
                    loaded.initialization,
                    trained_tables=False,
                ),
            ):
                self.assertFalse(
                    any(name.endswith(".operand") for name, _ in model.named_parameters())
                )
                worker = TensorWorker(model, corpus, "export-fixture")
                self.assertEqual(worker.frozen_sha256, OMITTED_FROZEN)
                exported = export_w1m(
                    worker,
                    loaded.source,
                    loaded.vocabulary,
                    Store(root / ("export-" + str(id(model)))),
                    8 * 1024 * 1024,
                    32 * 1024 * 1024,
                )
                self.assertEqual(exported.artifact.sha256, OMITTED_EXPORT)
            tiny, _ = tiny_model()
            self.assertEqual(TensorWorker(tiny, corpus, "tiny").frozen_sha256, TINY_FROZEN)

    def test_trained_tables_export_resume_and_branch(self) -> None:
        cfg = LOADER_GEOMETRY
        memory = 64 * 1024 * 1024
        with tempfile.TemporaryDirectory(prefix="binary-tables-") as directory:
            root = Path(directory)
            source, vocabulary = gguf_fixture(root, cfg, seed=5)
            prepared = prepare_initialization(source, vocabulary, memory, cfg, root / "init")
            initialization = artifact(prepared["materialized"], root)
            corpus = Corpus(fixture_corpus(root, 256), 17, memory, 256, shape=cfg)
            frozen = load_w1m(source, vocabulary, memory, cfg)
            trained = load_w1m(source, vocabulary, memory, cfg, initialization, trained_tables=True)
            reader = gguf.GGUFReader(str(source.path))
            names = table_names(cfg)
            self.assertEqual(len(names), 5)
            for item in reader.tensors:
                if item.name in names:
                    decoded = torch.tensor(
                        gguf.dequantize(item.data, item.tensor_type)
                        .reshape(tuple(reversed([int(v) for v in item.shape])))
                        .astype("float32")
                    )
                    value = trained.get_parameter(names[item.name])
                    self.assertTrue(value.requires_grad)
                    self.assertTrue(torch.equal(value.detach(), decoded), item.name)
                    self.assertFalse(
                        torch.equal(value.detach(), frozen.get_buffer(names[item.name])), item.name
                    )
            self.assertEqual([name for name, _ in trained.named_buffers()], ["vocabulary"])
            self.assertEqual([name for name, _, _ in trained.native_codes], ["output.weight"])
            frozen_worker = TensorWorker(frozen, corpus, "frozen")
            self.assertEqual(trained.parent_frozen_sha256, frozen_worker.frozen_sha256)
            with self.assertRaisesRegex(ValueError, "table step size"):
                TensorWorker(trained, corpus, "trained")
            optimization = Optimization(TABLE_RATES, Schedule("cosine", 1, 0, 8))
            with self.assertRaisesRegex(ValueError, "requires trained tables"):
                TensorWorker(frozen, corpus, "frozen", optimization=optimization)
            with self.assertRaisesRegex(ValueError, "baseline-k"):
                load_w1m(source, vocabulary, memory, cfg, None, "baseline-k", source, True)

            def worker() -> TensorWorker:
                model = load_w1m(
                    source, vocabulary, memory, cfg, initialization, trained_tables=True
                )
                return TensorWorker(model, corpus, "trained", optimization=optimization)

            original = TensorWorker(trained, corpus, "trained", optimization=optimization)
            self.assertNotEqual(original.frozen_sha256, frozen_worker.frozen_sha256)
            exports = Store(root / "exports")
            frozen_export = export_w1m(
                frozen_worker, source, vocabulary, Store(root / "frozen-export"), 8 << 20, 32 << 20
            )
            initial_export = export_w1m(original, source, vocabulary, exports, 8 << 20, 32 << 20)
            uncached_model = load_w1m(source, vocabulary, memory, cfg, trained_tables=True)
            uncached_model.native_codes = ()
            uncached = TensorWorker(uncached_model, corpus, "trained", optimization=optimization)
            uncached_export = export_w1m(
                uncached, source, vocabulary, Store(root / "uncached"), 8 << 20, 32 << 20
            )
            expected_tables = gguf_tables(frozen_export.artifact.path)
            self.assertEqual(set(expected_tables), set(names))
            self.assertTrue(all(kind == "Q4_0" for kind, _ in expected_tables.values()))
            self.assertEqual(gguf_tables(initial_export.artifact.path), expected_tables)
            self.assertEqual(gguf_tables(uncached_export.artifact.path), expected_tables)
            group = next(g for g in original.optimizer.param_groups if g["name"] == "table")
            self.assertEqual(
                {id(value) for value in group["params"]},
                {id(trained.get_parameter(name)) for name in names.values()},
            )
            original.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            self.assertEqual(group["lr"], 1e-4 * optimization.schedule.multiplier(0))
            parent = original.checkpoint(Store(root / "states"), 16 * 1024 * 1024)
            original.run(Monotonic(), Budget(3, 60, 3), lambda: False)
            state = torch.load(parent.artifact.path, map_location="cpu", weights_only=True)
            self.assertTrue(set(names.values()) <= set(state["model"]))
            self.assertEqual(state["frozen_sha256"], original.frozen_sha256)
            resumed = worker()
            resumed.restore(parent, 64 * 1024 * 1024)
            resumed.run(Monotonic(), Budget(3, 60, 3), lambda: False)
            self.assertEqual(resumed.progress.last_loss, original.progress.last_loss)
            expected = dict(original.model.named_parameters())
            for name, value in resumed.model.named_parameters():
                self.assertTrue(torch.equal(value, expected[name]), name)
            moments = original.optimizer.state_dict()["state"]
            resumed_moments = resumed.optimizer.state_dict()["state"]
            self.assertEqual(set(resumed_moments), set(moments))
            for key, saved in resumed_moments.items():
                for field in ("exp_avg", "exp_avg_sq"):
                    self.assertTrue(torch.equal(saved[field], moments[key][field]))
            for name in names.values():
                self.assertFalse(
                    torch.equal(trained.get_parameter(name), worker().model.get_parameter(name))
                )
            final = export_w1m(original, source, vocabulary, exports, 8 << 20, 32 << 20)
            final_tables = gguf_tables(final.artifact.path)
            self.assertNotEqual(final_tables, expected_tables)
            for gguf_name, module in names.items():
                self.assertEqual(
                    final_tables[gguf_name],
                    ("Q4_0", q4_0_codes(trained.get_parameter(module).detach()).tobytes()),
                )
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                TensorWorker(load_w1m(source, vocabulary, memory, cfg), corpus, "trained").restore(
                    parent, 64 * 1024 * 1024, "branch"
                )

            frozen_worker.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            frozen_state = frozen_worker.checkpoint(Store(root / "frozen"), 16 * 1024 * 1024)
            for mode in ("resume", "continue"):
                with self.assertRaisesRegex(ValueError, "fingerprint|recipe"):
                    worker().restore(frozen_state, 64 * 1024 * 1024, mode)
            branch = worker()
            branch.restore(frozen_state, 64 * 1024 * 1024, "branch")
            transition = record(branch.frozen_transition)
            self.assertEqual(transition["tables"], "trained")
            self.assertEqual(transition["from"], frozen_worker.frozen_sha256)
            self.assertEqual(transition["to"], branch.frozen_sha256)
            self.assertEqual((branch.updates, branch.cursor, branch.optimizer_updates), (1, 0, 0))
            parent_parameters = dict(frozen_worker.model.named_parameters())
            fresh = worker().model
            for name, value in branch.model.named_parameters():
                source_value = (
                    fresh.get_parameter(name)
                    if name.endswith(".operand")
                    else parent_parameters[name]
                )
                self.assertTrue(torch.equal(value, source_value), name)
            branch.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            child = branch.checkpoint(Store(root / "branch"), 16 * 1024 * 1024)
            again = worker()
            again.restore(child, 64 * 1024 * 1024)
            self.assertEqual(again.frozen_transition, branch.frozen_transition)
            with torch.no_grad():
                branch.model.vocabulary[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "frozen"):
                branch.verify_frozen()

    def test_exported_table_diagnostics_and_device_budget(self) -> None:
        from bitdraft.numerical.diagnostics import Diagnostics

        cfg = LOADER_GEOMETRY
        memory = 64 * 1024 * 1024
        with tempfile.TemporaryDirectory(prefix="binary-tables-") as directory:
            root = Path(directory)
            small = Geometry(hidden=32, intermediate=32, heads=4, kv_heads=1, head_dim=8, layers=2)
            generator = torch.Generator().manual_seed(3)
            weights = {
                name: torch.ones(shape)
                if len(shape) == 1
                else torch.randn(shape, generator=generator) * 0.1
                for name, shape in shapes(small).items()
            }
            head = torch.randn((20, 32), generator=generator)
            model = W1M(weights, head, 19, small, trained_tables=True)
            features = torch.randn((24, small.taps * small.hidden), generator=generator)
            capture = Capture(tuple([1] * 24), features, (Window("sample", 6, tuple([1] * 15)),))

            class Cache(CaptureCache):
                def get(self, spec: CaptureSpec) -> Capture:
                    return capture

            diagnostics = Diagnostics.__new__(Diagnostics)
            diagnostics.windows = tuple((str(index), 6) for index in range(120))
            placeholder = Artifact(Path("/unused"), "a" * 64, 1)
            diagnostics.specs = {
                str(index): CaptureSpec(str(index), placeholder, ()) for index in range(120)
            }
            diagnostics.categories = {str(index): "code" for index in range(120)}
            diagnostics.cache = Cache(1024)
            diagnostics.groups = {}
            tables = exported_tables(model)
            self.assertEqual(set(tables), set(table_names(small).values()))
            versions = {name: value._version for name, value in model.named_parameters()}
            values = {name: value.detach().clone() for name, value in model.named_parameters()}
            full = diagnostics.measure(model)
            served = diagnostics.measure(model, tables=tables)
            self.assertNotEqual(full["mean_loss"], served["mean_loss"])
            for name, value in model.named_parameters():
                self.assertEqual(value._version, versions[name], name)
                self.assertTrue(torch.equal(value, values[name]), name)
            self.assertEqual(diagnostics.measure(model), full)
            replica = W1M(weights, head, 19, small, trained_tables=True)
            with torch.no_grad():
                for name, table in tables.items():
                    replica.get_parameter(name).copy_(table)
            self.assertEqual(diagnostics.measure(replica), served)

            from bitdraft.numerical.entry import device_admission

            loaded = loader_fixture(root)
            model = load_w1m(loaded.source, loaded.vocabulary, memory, cfg, trained_tables=True)
            path = root / "intent.json"
            intent = {
                **loaded.intent,
                "trained_tables": True,
                "optimization": table_optimization(),
                "grouping": {"max_windows": 32, "activation_bytes": 1024, "device_bytes": 1 << 30},
            }
            path.write_bytes(canonical(intent))
            admitted = Intent.load(path)
            corpus = Corpus(loaded.corpus, 17, memory, 256, shape=cfg)
            longest = max(max(row.anchors) for row in corpus.rows)
            frozen_bytes = 4 * model.vocabulary.numel()
            trained_bytes = 4 * sum(value.numel() for value in model.parameters())
            retained = 4 * cfg.taps * cfg.hidden * longest
            self.assertEqual(
                device_admission(admitted, corpus, model),
                frozen_bytes + 4 * trained_bytes + retained + 1024,
            )
            frozen_model = load_w1m(loaded.source, loaded.vocabulary, memory, cfg)
            frozen_demand = device_admission(admitted, corpus, frozen_model)
            self.assertEqual(
                frozen_demand,
                4 * sum(value.numel() for value in frozen_model.buffers())
                + 16 * sum(value.numel() for value in frozen_model.parameters())
                + 1024,
            )
            with self.assertRaisesRegex(ValueError, "lower activation_bytes or raise device_bytes"):
                Grouping(32, 1024, frozen_demand - 1).admit_device(
                    frozen_demand - 1024 - 16 * sum(v.numel() for v in frozen_model.parameters()),
                    4 * sum(value.numel() for value in frozen_model.parameters()),
                    0,
                )
            gib = 1024**3
            full_size = Grouping(32, 3 * gib, 14 * gib)
            self.assertLess(full_size.admit_device(3 * gib, int(1.6 * gib), 0), 14 * gib)
            with self.assertRaisesRegex(ValueError, "device_bytes"):
                full_size.admit_device(3 * gib, int(1.8 * gib), gib)

    def test_trained_tables_run_and_resume_through_the_worker_entry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-tables-") as directory:
            root = Path(directory)
            loaded, intent, path = scenario_intent(root)
            intent.update(
                trained_tables=True,
                state_bytes=32 * 1024 * 1024,
                optimization=table_optimization(),
                science_policy={
                    "id": "synthetic-fixture-only",
                    "min_unique_positions": 16,
                    "max_mean_visits": 8,
                },
            )
            path.write_bytes(canonical(intent))
            first = root / "first"
            admitted = execute_leased(path, first)
            journal = Journal(first)
            admission_row = record(journal.report()["admission"])
            self.assertIs(admission_row["trained_tables"], True)
            self.assertEqual(record(admission_row["optimization"])["step_sizes"], TABLE_RATES)
            state = Store(first / "states").latest(admitted.recipe)
            drafter = Store(first / "exports").latest(admitted.recipe)
            assert state is not None and drafter is not None
            self.assertEqual(state.updates, 1)
            saved = torch.load(state.artifact.path, map_location="cpu", weights_only=True)
            tables = gguf_tables(drafter.artifact.path)
            for gguf_name, module in table_names(LOADER_GEOMETRY).items():
                self.assertEqual(
                    tables[gguf_name], ("Q4_0", q4_0_codes(saved["model"][module]).tobytes())
                )
            intent.update(
                mode="resume",
                parent=reference(state.artifact),
                budget={"updates": 2, "wall_seconds": 60, "attempts": 3, "retries": 0},
            )
            path.write_bytes(canonical(intent))
            resumed = execute_leased(path, root / "second")
            self.assertEqual(resumed.recipe, admitted.recipe)
            latest = Store(root / "second" / "states").latest(resumed.recipe)
            assert latest is not None
            self.assertEqual(latest.updates, 2)
