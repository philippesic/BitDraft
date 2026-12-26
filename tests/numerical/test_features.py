import math
import tempfile
import unittest
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import torch
from torch import nn

from bitdraft.checkpoints.store import Store
from bitdraft.clock import Monotonic
from bitdraft.contracts import Record, integer, number, record
from bitdraft.data import Supervision, TailWindow, Window
from bitdraft.intent import Intent
from bitdraft.lifecycle import Journal
from bitdraft.model import (
    W1M,
    Layer,
    Projection,
    bound_latents,
    named_projections,
)
from bitdraft.numerical.calibration import (
    calibrate,
    choose_bound,
    fit_rows,
    rounding_error,
)
from bitdraft.numerical.captures import Capture
from bitdraft.numerical.corpus import Corpus
from bitdraft.numerical.export import export_w1m
from bitdraft.numerical.weights import load_w1m
from bitdraft.numerical.worker import TensorWorker, feature_parameters
from bitdraft.records import canonical, reference
from bitdraft.training import (
    Budget,
    Features,
    Optimization,
    Sample,
    Schedule,
    default_step_sizes,
)
from tests.numerical.test_model import (
    LOADER_GEOMETRY,
    OMITTED_RECIPE,
    execute_leased,
    gguf_fixture,
    loader_fixture,
    row_optimization,
    tiny_model,
)

BLANK = Features("fixed", "fixed", "off", "off")
SAMPLE = Sample(1, 2, 3)


def worker(
    identity: str,
    features: Features | None = None,
    telemetry: bool = False,
    optimization: Optimization | None = None,
) -> TensorWorker:
    model, inputs = tiny_model()
    windows: tuple[Supervision, ...] = (
        Window("fixture", 2, tuple(range(3, 18))),
        Window("fixture", 4, tuple(range(5, 20))),
        TailWindow("fixture", 17, (18, 19)),
    )
    capture = Capture(tuple(range(20)), inputs, windows)

    class Source:
        def sample(self, cursor: int) -> tuple[Capture, tuple[Supervision, ...]]:
            return capture, windows[cursor % 2 :]

    recipe = optimization or Optimization(
        {**default_step_sizes(), "sign": 0.05, "scale": 0.01, "midpoint": 0.01},
        latent_multiple=3.0,
    )
    if recipe.latent_multiple is not None:
        bound_latents(model, recipe.latent_multiple)
    return TensorWorker(
        model,
        Source(),
        identity,
        optimization=recipe,
        features=features,
        telemetry=telemetry,
    )


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.named_parameters()}


def optimized(target: TensorWorker) -> set[int]:
    return {
        id(parameter) for group in target.optimizer.param_groups for parameter in group["params"]
    }


def seeded(root: Path) -> tuple[Corpus, W1M, Record]:
    root.mkdir(parents=True, exist_ok=True)
    loaded = loader_fixture(root)
    (root / "seeded").mkdir()
    source, vocabulary = gguf_fixture(root / "seeded", LOADER_GEOMETRY, seed=5)
    corpus = Corpus(loaded.corpus, 17, 64 * 1024 * 1024, 256, shape=LOADER_GEOMETRY)
    model = load_w1m(source, vocabulary, 64 * 1024 * 1024, LOADER_GEOMETRY)
    intent = {key: value for key, value in loaded.intent.items() if key != "initialization"}
    return (
        corpus,
        model,
        {**intent, "source": reference(source), "vocabulary": reference(vocabulary)},
    )


class TestFeatureSwitches(unittest.TestCase):
    def test_each_switch_excludes_parameters_and_keeps_values(self) -> None:
        cases = {
            "scale": Features(scale="fixed"),
            "clip": Features(clip="fixed"),
            "gain": Features(gain="off"),
            "midpoint": Features(midpoint="off"),
        }
        for group, features in cases.items():
            target = worker("switch-" + group, features)
            frozen = feature_parameters(target.model, group)
            before = [value.detach().clone() for value in frozen]
            others = snapshot(target.model)
            self.assertTrue(frozen)
            self.assertFalse(optimized(target) & {id(value) for value in frozen}, group)
            self.assertNotIn(group, {g["name"] for g in target.optimizer.param_groups})
            target.run(Monotonic(), Budget(3, 60, 3), lambda: False)
            for value, initial in zip(frozen, before, strict=True):
                self.assertTrue(torch.equal(value, initial), group)
                self.assertNotIn(value, target.optimizer.state)
            if group in ("gain", "midpoint"):
                self.assertTrue(all(not bool(value.any()) for value in frozen))
            changed = [
                name
                for name, value in target.model.named_parameters()
                if not torch.equal(value, others[name])
            ]
            self.assertTrue(any(name.endswith("latent_sign") for name in changed), group)
        full = worker("full")
        self.assertEqual(
            {g["name"] for g in full.optimizer.param_groups},
            {"sign", "scale", "midpoint", "gain", "clip", "norm"},
        )
        blank = worker("blank", BLANK)
        self.assertEqual({g["name"] for g in blank.optimizer.param_groups}, {"sign", "norm"})

    def test_switch_states_resume_branch_and_refuse_nonidentity_parents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = worker("blank", BLANK)
            original.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            parent = original.checkpoint(Store(root / "blank"), 4 * 1024 * 1024)
            original.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            resumed = worker("blank", BLANK)
            resumed.restore(parent, 8 * 1024 * 1024)
            resumed.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            for name, value in resumed.model.named_parameters():
                self.assertTrue(torch.equal(value, dict(original.model.named_parameters())[name]))
            full = worker("full-from-blank")
            full.restore(parent, 8 * 1024 * 1024, "branch")
            full.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            with self.assertRaisesRegex(ValueError, "groups or rates"):
                worker("full-continue").restore(parent, 8 * 1024 * 1024, "continue")
            trained = worker("trained")
            trained.run(Monotonic(), Budget(1, 60, 1), lambda: False)
            learned = trained.checkpoint(Store(root / "trained"), 4 * 1024 * 1024)
            with self.assertRaisesRegex(ValueError, "not at identity"):
                worker("blank-branch", BLANK).restore(learned, 8 * 1024 * 1024, "branch")
            fixed = worker("fixed-branch", Features("fixed", "fixed"))
            fixed.restore(learned, 8 * 1024 * 1024, "branch")
            kept = [value.detach().clone() for value in feature_parameters(fixed.model, "scale")]
            fixed.run(Monotonic(), Budget(3, 60, 3), lambda: False)
            for value, initial in zip(feature_parameters(fixed.model, "scale"), kept, strict=True):
                self.assertTrue(torch.equal(value, initial))

    def test_blank_export_equals_the_trained_model(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-features-") as directory:
            root = Path(directory)
            loaded = loader_fixture(root)
            corpus = Corpus(loaded.corpus, 17, 64 * 1024 * 1024, 256)
            model = load_w1m(
                loaded.source,
                loaded.vocabulary,
                64 * 1024 * 1024,
                LOADER_GEOMETRY,
                loaded.initialization,
            )
            bound_latents(model, 3.0)
            with torch.no_grad():
                for _, projection in named_projections(model):
                    projection.log_clip.fill_(math.log(0.75))
            target = TensorWorker(
                model,
                corpus,
                "blank-export",
                optimization=Optimization({**default_step_sizes(), "sign": 0.05}, Schedule(), 3.0),
                features=BLANK,
            )
            target.run(Monotonic(), Budget(2, 60, 2), lambda: False)
            exported = export_w1m(
                target,
                loaded.source,
                loaded.vocabulary,
                Store(root / "exports"),
                8 * 1024 * 1024,
                32 * 1024 * 1024,
            )
            reader = gguf.GGUFReader(str(exported.artifact.path))
            tensors = {tensor.name: np.array(tensor.data) for tensor in reader.tensors}
            for name, projection in named_projections(model):
                index, part = name.split(".")[1], name.split(".")[2]
                base = f"blk.{index}.ffn_{part}"
                scale = torch.tensor(tensors[base + ".w1a1_scale"].reshape(-1))
                self.assertTrue(torch.equal(scale, projection.scale.detach()))
                self.assertFalse(bool(tensors[base + ".w1ax_midpoint"].any()))
                if part != "up":
                    self.assertTrue(bool((tensors[base + ".w1ax_gain"] == 1).all()))
                clip = reader.fields[base + ".w1ax.clip"].contents()
                self.assertEqual(clip, float(np.float32(math.exp(math.log(0.75)))))
                self.assertEqual(float(projection.log_clip.detach().exp()), clip)


def outlier_model(root: Path) -> tuple[Corpus, W1M]:
    corpus, model, _ = seeded(root)
    with torch.no_grad():
        block = cast(Layer, model.blocks[0])
        block.ffn_norm[:2] = 35.0
        cast(Projection, block.gate).latent_sign[:, :2] *= 0.01
        cast(Projection, block.up).latent_sign[:, :2] *= 0.01
    return corpus, model


def one_update(model: W1M, corpus: Corpus) -> tuple[float, float, float]:
    rates = {key: value / 16 for key, value in {**default_step_sizes(), "sign": 0.004}.items()}
    bound_latents(model, 3.0)
    target = TensorWorker(
        model,
        corpus,
        "one-update",
        optimization=Optimization(rates, Schedule(), 3.0),
        telemetry=True,
    )
    held = [parameter for group in target.optimizer.param_groups for parameter in group["params"]]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert {id(value) for value in held} == {id(value) for value in trainable}
    assert len(held) == len(trainable)
    capture, windows = corpus.sample(0)

    def loss() -> float:
        target.optimizer.zero_grad(set_to_none=True)
        return float(target.group_loss(capture, windows, 16))

    before = loss()
    target.run(Monotonic(), Budget(1, 60, 1), lambda: False)
    after = loss()
    for parameter in held:
        assert any(parameter is value for value in model.parameters())
    report = target.telemetry_record()
    assert report is not None
    zero = number(record(record(report["inputs"])["blocks.0.gate"])["zero_code_share"])
    return before, after, zero


class TestCalibration(unittest.TestCase):
    def test_calibrated_start_trains_like_a_start_on_massive_activation_inputs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-outliers-") as directory:
            root = Path(directory)
            corpus, plain = outlier_model(root / "plain")
            plain_before, plain_after, plain_zero = one_update(plain, corpus)
            self.assertLess(plain_zero, 0.5)
            _, calibrated = outlier_model(root / "calibrated")
            initial = [p.scale.detach().clone() for _, p in named_projections(calibrated)]
            calibrate(calibrated, corpus, Sample(1, 2, 3), Features(), 4, 64 * 1024 * 1024)
            for (name, projection), start in zip(
                named_projections(calibrated), initial, strict=True
            ):
                self.assertTrue(bool((projection.scale <= 16 * start).all()), name)
                self.assertTrue(bool((projection.midpoint.abs() <= 16 * start).all()), name)
            before, after, zero = one_update(calibrated, corpus)
            self.assertLess(zero, 0.5)
            self.assertLess(before, plain_before)
            self.assertLess(after, before)
            self.assertLess(plain_after, plain_before)

    def test_least_squares_rows_match_a_direct_solution(self) -> None:
        generator = torch.Generator().manual_seed(4)
        weight = torch.randn((5, 12), generator=generator)
        projection = Projection(
            weight, 8, nn.Parameter(torch.zeros(12)), nn.Parameter(torch.tensor(0.5))
        )
        inputs = [torch.randn((7, 12), generator=generator) + 0.3 for _ in range(3)]
        report = fit_rows(projection, inputs, weight, True, 1)
        values = (
            torch.cat(
                [projection.quantize(value)[0] * projection.quantize(value)[1] for value in inputs]
            )
            .detach()
            .double()
        )
        signs = torch.where(weight >= 0, 1.0, -1.0).double()
        target = values @ weight.double().T
        for row in range(5):
            design = torch.stack((values @ signs[row], values.sum(-1)), -1)
            solved = torch.linalg.lstsq(design, target[:, row : row + 1]).solution.reshape(-1)
            self.assertGreater(float(solved[0]), 0.0)
            expected = (float(solved[0]), float(solved[1]))
            self.assertAlmostEqual(float(projection.scale.detach()[row]), expected[0], places=4)
            self.assertAlmostEqual(float(projection.midpoint.detach()[row]), expected[1], places=4)
        self.assertLess(number(report["relative_residual"]), 1.0)
        scale_only = Projection(
            weight, 8, nn.Parameter(torch.zeros(12)), nn.Parameter(torch.tensor(0.5))
        )
        fit_rows(scale_only, inputs, weight, False, 1)
        self.assertFalse(bool(scale_only.midpoint.any()))
        product = values @ signs.T
        direct = ((product * target).sum(0) / product.square().sum(0)).clamp_min(0)
        self.assertTrue(torch.allclose(scale_only.scale.double(), direct, rtol=1e-5))

    def test_bound_minimizes_table_output_error_not_input_error(self) -> None:
        generator = torch.Generator().manual_seed(9)
        weight = torch.randn((6, 16), generator=generator) * 0.1
        weight[:, :2] *= 0.01
        projection = Projection(
            weight, 4, nn.Parameter(torch.zeros(16)), nn.Parameter(torch.tensor(0.0))
        )
        inputs = [torch.randn((20, 16), generator=generator) for _ in range(2)]
        for value in inputs:
            value[:, :2] = 35.0 * torch.sign(value[:, :2])
        chosen = choose_bound(projection, inputs, weight)

        def error(bound: float, tables: torch.Tensor) -> float:
            value = torch.tensor(bound, dtype=torch.float32)
            return sum(float(rounding_error(item, value, 7, tables)) for item in inputs)

        identity = torch.eye(16)
        for candidate in (1.0, 4.0, 35.0):
            self.assertLessEqual(error(chosen, weight), error(candidate, weight) * (1 + 1e-6))
        self.assertLess(chosen, 8.0)
        self.assertLess(error(35.0, identity), error(chosen, identity))
        with torch.no_grad():
            projection.log_clip.fill_(math.log(chosen))
        codes, _ = projection.quantize(torch.cat(inputs))
        self.assertLess(float((codes == 0).double().mean()), 0.5)

    def test_row_fit_keeps_degenerate_rows_inside_the_trust_limit(self) -> None:
        generator = torch.Generator().manual_seed(6)
        weight = torch.randn((4, 8), generator=generator) * 0.1
        projection = Projection(
            weight, 8, nn.Parameter(torch.zeros(8)), nn.Parameter(torch.tensor(2.0))
        )
        initial = projection.scale.detach().clone()
        inputs = [torch.zeros((5, 8))]
        inputs[0][:, :2] = 0.06
        source = weight.clone()
        source[:, 0] = 5.0
        report = fit_rows(projection, inputs, source, True, 1)
        scale = projection.scale.detach()
        self.assertTrue(bool(torch.isfinite(scale).all()))
        self.assertTrue(bool((scale <= 16 * initial).all()))
        self.assertTrue(bool((projection.midpoint.detach().abs() <= 16 * initial).all()))
        self.assertGreater(integer(report["kept_initial_scale_rows"]), 0)

    def test_calibration_is_deterministic_and_respects_switches(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-calibration-") as directory:
            root = Path(directory)
            corpus, first, _ = seeded(root)
            _, second, _ = seeded(root / "again")
            sample = Sample(1, 2, 5)
            one = calibrate(first, corpus, sample, Features(), 4, 64 * 1024 * 1024)
            two = calibrate(second, corpus, sample, Features(), 4, 64 * 1024 * 1024)
            self.assertEqual(canonical(one), canonical(two))
            for (name, value), other in zip(
                first.named_parameters(), second.parameters(), strict=True
            ):
                self.assertTrue(torch.equal(value, other), name)
            self.assertEqual(record(one["sample"])["windows"], 2)
            self.assertEqual(record(one["sample"])["role"], "train")
            gate = named_projections(first)[0][1]
            self.assertNotEqual(float(gate.log_clip.detach()), 0.0)
            self.assertTrue(bool(gate.midpoint.any()))
            for name, projection in named_projections(first):
                self.assertTrue(
                    torch.equal(
                        projection.latent_sign,
                        dict(second.named_parameters())[name + ".latent_sign"],
                    )
                )
            _, off, _ = seeded(root / "off")
            calibrate(off, corpus, sample, BLANK, 4, 64 * 1024 * 1024)
            self.assertFalse(any(bool(p.midpoint.any()) for _, p in named_projections(off)))
            self.assertFalse(any(bool(p.log_gain.any()) for _, p in named_projections(off)))
            changed = calibrate(
                seeded(root / "changed")[1],
                corpus,
                Sample(1, 2, 6),
                Features(),
                4,
                64 * 1024 * 1024,
            )
            self.assertNotEqual(
                record(changed["sample"])["sha256"], record(one["sample"])["sha256"]
            )


class TestTelemetry(unittest.TestCase):
    def test_telemetry_keeps_parameters_and_reports_each_family(self) -> None:
        plain = worker("telemetry")
        observed = worker("telemetry", telemetry=True)
        for target in (plain, observed):
            target.run(Monotonic(), Budget(3, 60, 3), lambda: False)
        self.assertEqual(plain.progress.last_loss, observed.progress.last_loss)
        for name, value in observed.model.named_parameters():
            self.assertTrue(torch.equal(value, dict(plain.model.named_parameters())[name]))
        self.assertTrue(all(p.statistics is None for _, p in named_projections(observed.model)))
        report = observed.telemetry_record()
        assert report is not None
        norms = record(report["gradient_norms"])
        combined = math.sqrt(sum(number(record(value)["last"]) ** 2 for value in norms.values()))
        self.assertAlmostEqual(combined, observed.last_gradient_norm, places=4)
        self.assertTrue({"scale", "midpoint", "gain", "clip", "norm", "sign"} <= set(norms))
        self.assertEqual(report["updates"], 3)
        clipping = record(report["clipping"])
        self.assertLessEqual(number(clipping["mean_factor"]), 1.0)
        signs = record(report["signs"])
        self.assertGreaterEqual(integer(signs["flipped"]), 0)
        self.assertEqual(len(record(signs["by_projection"])), 18)
        inputs = record(record(report["inputs"])["blocks.0.gate"])
        self.assertGreater(integer(inputs["inputs"]), 0)
        self.assertLessEqual(number(inputs["zero_code_share"]), 1.0)
        self.assertIsNone(report["memory"])
        follow = observed.telemetry_record()
        assert follow is not None
        self.assertEqual((follow["since_updates"], follow["updates"]), (3, 0))
        self.assertEqual(record(follow["signs"])["flipped"], 0)
        self.assertIsNone(worker("off").telemetry_record())


class TestIntentSettings(unittest.TestCase):
    def test_omitted_and_default_settings_keep_the_recipe_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-intent-") as directory:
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

            default_features: Record = {
                "features": {
                    "scale": "learned",
                    "clip": "learned",
                    "gain": "learned",
                    "midpoint": "learned",
                }
            }
            unchanged: list[Record] = [
                {},
                default_features,
                {"telemetry": True},
                {"telemetry": False, "initial_export": True},
            ]
            for changes in unchanged:
                self.assertEqual(parse(changes).recipe, OMITTED_RECIPE, changes)
            omitted = parse({})
            self.assertTrue(omitted.features.default)
            self.assertIsNone(omitted.calibration)
            self.assertFalse(omitted.telemetry or omitted.initial_export)
            blank = parse({"features": BLANK.encode()})
            self.assertEqual(blank.features, BLANK)
            calibrated = parse({"calibration": {"sample": SAMPLE.encode()}})
            self.assertEqual(calibrated.calibration, SAMPLE)
            recipes = {
                OMITTED_RECIPE,
                blank.recipe,
                calibrated.recipe,
                parse({"features": Features(scale="fixed").encode()}).recipe,
                parse({"calibration": {"sample": Sample(1, 2, 4).encode()}}).recipe,
            }
            self.assertEqual(len(recipes), 5)
            kept = parse(
                {
                    "optimization": {
                        **row_optimization(),
                        "step_sizes": {**default_step_sizes(), "sign": 0.004},
                        "schedule": {
                            "decay": "cosine",
                            "warmup_updates": 1,
                            "start_update": 0,
                            "final_update": 50,
                        },
                    },
                    "blocks": {"slots": {"4": 1.0}, "position_weights": "decay"},
                    "grouping": {
                        "max_windows": 32,
                        "activation_bytes": 3 * 1024**3,
                        "device_bytes": 14 * 1024**3,
                    },
                    "trained_tables": False,
                    "frozen_format": "baseline-k",
                    "frozen_baseline": fixed["source"],
                }
            )
            self.assertEqual(kept.optimization.step_sizes["sign"], 0.004)
            self.assertEqual(kept.optimization.latent_multiple, 3.0)
            self.assertEqual(kept.blocks.fixed, 4)
            self.assertEqual(kept.grouping.max_windows, 32)
            refusals: list[tuple[Record, str]] = [
                ({"features": {"scale": "fixed"}}, "features require"),
                ({"features": {**BLANK.encode(), "gain": "fixed"}}, "learned or off"),
                ({"features": {**BLANK.encode(), "scale": "off"}}, "learned or fixed"),
                ({"telemetry": 1}, "true or false"),
                ({"calibration": {"sample": {"sequences": 1, "windows": 2}}}, "sample requires"),
                ({"calibration": {"sample": {**SAMPLE.encode(), "windows": 0}}}, "windows"),
            ]
            for refused, message in refusals:
                with self.assertRaisesRegex(ValueError, message):
                    parse(refused)
            parent = {"path": str(path), "sha256": "9" * 64, "bytes": 1}
            modes: list[tuple[str, Record, str]] = [
                ("branch", {"calibration": {"sample": SAMPLE.encode()}}, "calibration"),
                ("resume", {"initial_export": True}, "initial_export"),
            ]
            for mode, changes, message in modes:
                with self.assertRaisesRegex(ValueError, message):
                    parse({**changes, "mode": mode, "parent": parent})


class TestEntry(unittest.TestCase):
    def test_calibrated_run_exports_update_zero_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="binary-entry-") as directory:
            root = Path(directory)
            _, _, base = seeded(root)
            intent: Record = {
                **base,
                "optimization": row_optimization(),
                "budget": {"updates": 2, "wall_seconds": 60, "attempts": 3, "retries": 0},
                "science_policy": {
                    "id": "synthetic-fixture-only",
                    "min_unique_positions": 16,
                    "max_mean_visits": 8,
                },
                "calibration": {"sample": SAMPLE.encode()},
                "telemetry": True,
                "initial_export": True,
                "features": Features(clip="fixed").encode(),
            }
            path = root / "intent.json"
            path.write_bytes(canonical(intent))
            first = execute_leased(path, root / "first")
            events = list(Journal(root / "first").events())
            kinds = [row.get("kind") for row in events]
            for kind in ("calibration", "initial-export"):
                self.assertIn(kind, kinds)
            calibrated = next(row for row in events if row.get("kind") == "calibration")
            self.assertIs(record(calibrated["fitted"])["scale"], True)
            initial = next(row for row in events if row.get("kind") == "initial-export")
            self.assertEqual(initial["updates"], 0)
            self.assertNotIn("precision", initial)
            exports = Store(root / "first" / "exports").latest(first.recipe)
            states = Store(root / "first" / "states").latest(first.recipe)
            assert exports is not None and states is not None
            self.assertEqual(states.updates, 2)
            saved = torch.load(states.artifact.path, weights_only=True)
            self.assertNotIn("precision", saved)
            intent.update(
                mode="resume",
                parent=reference(states.artifact),
                initial_export=False,
                budget={"updates": 3, "wall_seconds": 60, "attempts": 4, "retries": 0},
            )
            path.write_bytes(canonical(intent))
            resumed = execute_leased(path, root / "second")
            self.assertEqual(resumed.recipe, first.recipe)
