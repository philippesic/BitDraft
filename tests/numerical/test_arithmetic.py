import math
import tempfile
import unittest
from pathlib import Path
from typing import Callable, cast

import torch

from bitdraft.checkpoints.store import Store
from bitdraft.clock import Monotonic
from bitdraft.contracts import Record, record
from bitdraft.intent import Intent
from bitdraft.model import (
    Layer,
    Projection,
    hard_sign,
    rope,
)
from bitdraft.numerical.worker import TensorWorker, checkpoint_accounting
from bitdraft.records import canonical
from bitdraft.training import Budget
from tests.numerical.test_features import snapshot, worker
from tests.numerical.test_model import OMITTED_RECIPE, loader_fixture


def failing(target: TensorWorker, damage: Callable[[TensorWorker], None]) -> BaseException:
    damage(target)
    before = snapshot(target.model)
    try:
        target.step(0)
    except (ValueError, RuntimeError) as error:
        caught: BaseException = error
    else:
        raise AssertionError("the update did not fail")
    for name, value in snapshot(target.model).items():
        if not torch.equal(value.view(torch.int32), before[name].view(torch.int32)):
            raise AssertionError("parameters changed before the error: " + name)
    if target.optimizer.state or target.optimizer_updates or target.updates:
        raise AssertionError("the optimizer stepped before the error")
    return caught


class TestUpdateChecks(unittest.TestCase):
    def assert_failed_update(
        self, damage: Callable[[TensorWorker], None], kind: type[BaseException], message: str
    ) -> None:
        error = failing(worker("reference"), damage)
        self.assertIsInstance(error, kind)
        self.assertIn(message, str(error))

    def test_nonfinite_quantizer_input(self) -> None:
        def damage(target: TensorWorker) -> None:
            with torch.no_grad():
                block = target.model.blocks[0]
                assert isinstance(block, Layer)
                block.ffn_norm.fill_(math.inf)

        self.assert_failed_update(damage, ValueError, "nonfinite quantizer input")

    def test_invalid_bound(self) -> None:
        for value in (-math.inf, math.inf, math.nan):

            def damage(target: TensorWorker, value: float = value) -> None:
                with torch.no_grad():
                    block = target.model.blocks[1]
                    assert isinstance(block, Layer)
                    cast(Projection, block.gate).log_clip.fill_(value)

            self.assert_failed_update(damage, ValueError, "invalid learned clipping bound")

    def test_f16_cache_overflow(self) -> None:
        def damage(target: TensorWorker) -> None:
            with torch.no_grad():
                block = target.model.blocks[2]
                assert isinstance(block, Layer)
                block.attn_norm.fill_(1e10)

        self.assert_failed_update(damage, ValueError, "F16 cache storage overflow")

    def test_nonfinite_loss(self) -> None:
        def damage(target: TensorWorker) -> None:
            with torch.no_grad():
                target.model.output_norm.fill_(math.inf)

        self.assert_failed_update(damage, ValueError, "nonfinite loss")

    def test_nonfinite_gradient_norm(self) -> None:
        def damage(target: TensorWorker) -> None:
            block = target.model.blocks[0]
            assert isinstance(block, Layer)
            cast(Projection, block.down).scale.register_hook(
                lambda gradient: torch.full_like(gradient, math.inf)
            )

        self.assert_failed_update(damage, RuntimeError, "non-finite")

    def test_rope_and_sign_surrogate_keep_their_values(self) -> None:
        generator = torch.Generator().manual_seed(5)
        value = torch.randn((7, 3, 8), generator=generator)
        positions = torch.arange(100, 107)
        width = value.shape[-1]
        frequency = torch.tensor(1e7, dtype=torch.float32).pow(
            -torch.arange(0, width, 2, dtype=torch.float32) / width
        )
        angle = positions.float()[:, None] * frequency
        angle = torch.cat((angle, angle), -1)[:, None, :]
        rotated = torch.cat((-value[..., 4:], value[..., :4]), -1)
        expected = value * angle.cos() + rotated * angle.sin()
        self.assertTrue(torch.equal(rope(value, positions, 1e7), expected))
        latent = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0]).requires_grad_()
        upstream = torch.tensor([1.0, -0.0, math.nan, math.inf, -math.inf, -2.0, -3.0, math.nan])
        hard_sign(latent).backward(upstream)
        assert latent.grad is not None
        previous = upstream * (latent.detach().abs() <= 1).to(upstream.dtype)
        self.assertTrue(torch.equal(latent.grad.view(torch.int32), previous.view(torch.int32)))


class TestArithmeticSetting(unittest.TestCase):
    def test_retired_training_modes_refused_and_reference_recipe_unchanged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-arithmetic-") as directory:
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
            self.assertEqual(parse({"arithmetic": "reference"}).recipe, OMITTED_RECIPE)
            for refused in ("fast-exact", "fast-exact-tf32ff", "tf32", True, None):
                with self.assertRaisesRegex(ValueError, "only reference training arithmetic"):
                    parse({"arithmetic": refused})
            previous = {
                "start_temperature": 0.01,
                "end_temperature": 8.0,
                "shape": "exponential",
                "soft_updates": 1,
                "step_size": 0.002,
                "start_check": {
                    "sample": {"sequences": 1, "windows": 2, "seed": 3},
                    "max_relative_error": 0.5,
                    "mean_relative_error": 0.01,
                },
            }
            with self.assertRaisesRegex(ValueError, "exact fields"):
                parse(
                    {
                        "gradual_precision": previous,
                        "budget": {"updates": 2, "wall_seconds": 60, "attempts": 3, "retries": 0},
                    }
                )

    def test_gradual_precision_checkpoints_refused_before_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = worker("reference")
            original.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            current = original.checkpoint(Store(root / "current"), 4 * 1024 * 1024)
            state = torch.load(current.artifact.path, weights_only=True)
            self.assertNotIn("precision", state)
            for phase, offset in (("soft", 0), ("hard", 1)):
                state["precision"] = {"phase": phase, "latent_step_offset": offset}
                retired = Store(root / phase).commit_with(
                    lambda output: torch.save(state, output), "reference", 1, 4 * 1024 * 1024
                )
                with self.assertRaisesRegex(ValueError, "gradual precision checkpoints"):
                    checkpoint_accounting(retired, 8 * 1024 * 1024)
                with self.assertRaisesRegex(ValueError, "gradual precision checkpoints"):
                    worker("reference").restore(retired, 8 * 1024 * 1024, mode="branch")
